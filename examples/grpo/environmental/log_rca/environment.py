"""Editable-context GRPO environment for large-scale log parsing, observability RCA, and CI/CD forensics."""

import json
import math
import os
import pwd
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from examples.grpo.environmental.log_rca.grading import grade_response
from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolCallRefused, ToolParameter

EDIT_PREFIX = "Working context saved:\n"
BASH_OUTPUT_MARKER = "\n<<<HALO_COMMAND_OUTPUT>>>\n"
CONTEXT_FILENAME = "context.md"
SUPPORTED_CONTEXT_MODES = ("rewrite_context", "surgical_tools", "bash_context")
SURGICAL_EDIT_TOOLS = frozenset({"write_context", "append_context", "edit_context", "delete_context_lines"})
EDIT_TOOL_NAMES = frozenset({"rewrite_context", "run_bash", "run_python", *SURGICAL_EDIT_TOOLS})
EVIDENCE_TOOL_NAMES = frozenset({"list_files", "inspect_file", "search_logs", "run_python", "run_bash"})

DEFAULT_MAX_CONTEXT_CHARS = 2400
DEFAULT_MAX_TOOL_OUTPUT_CHARS = 3200
DEFAULT_PYTHON_TIMEOUT = 15.0
DEFAULT_PYTHON_FSIZE_BYTES = 64 * 1024 * 1024

_BASE_SYSTEM = (
    "You are an SRE and log-forensics engineer investigating a large telemetry or CI/CD incident. "
    "Read-only incident files are available directly in your working directory (for example, 'metrics.csv') "
    "as well as under './incident' (os.environ['INCIDENT_DIR']). "
    "Files may be megabytes in size and will be truncated if printed raw — use the inspection and execution tools "
    "to aggregate, filter, and verify hypotheses. "
)

_CONTEXT_SYSTEM_INSTRUCTIONS = {
    "rewrite_context": (
        "Use rewrite_context to preserve compact working notes (confirmed timestamps, service metrics, schemas, "
        "and hypotheses) and discard verbose earlier tool outputs. After rewriting, you see only the original task, "
        "your notes, and subsequent turns; do not re-run checks already confirmed in your notes. "
    ),
    "surgical_tools": (
        "Maintain compact working notes in './context.md' using write_context, append_context, edit_context, "
        "delete_context_lines, and read_context. Every edit to context.md compacts conversation history so you see "
        "only the original task, the current context.md under 'Your working notes:', and subsequent turns; do not "
        "re-run checks already confirmed in your notes. "
    ),
    "bash_context": (
        "You have run_bash (and run_python) in your scratch directory alongside read-only './incident' files. "
        "Maintain compact working notes by editing './context.md' directly (e.g., `cat <<'EOF' > context.md`, "
        "`printf ... >> context.md`, `sed -i ... context.md`). Whenever a command modifies './context.md', "
        "conversation history is compacted so you see only the original task, the current context.md under "
        "'Your working notes:', and subsequent turns; do not re-run checks already confirmed in your notes. "
    ),
}

_FINAL_ANSWER_SUFFIX = (
    "Once you have confirmed the root cause, reply immediately with the requested final JSON answer alone."
)

_DIAGNOSTIC_EDIT_PROMPTS = {
    "rewrite_context": (
        " For this diagnostic, inspect the incident, save concise notes with rewrite_context once, "
        "and once Your working notes already contain the answer respond directly with the final JSON."
    ),
    "surgical_tools": (
        " For this diagnostic, inspect the incident, save concise notes to context.md with write_context "
        "(or append_context/edit_context) once, and once Your working notes already contain the answer respond "
        "directly with the final JSON."
    ),
    "bash_context": (
        " For this diagnostic, inspect the incident, save concise notes by writing to ./context.md via run_bash "
        "(for example `cat <<'EOF' > context.md`) once, and once Your working notes already contain the answer "
        "respond directly with the final JSON."
    ),
}

SYSTEM = _BASE_SYSTEM + _CONTEXT_SYSTEM_INSTRUCTIONS["rewrite_context"] + _FINAL_ANSWER_SUFFIX


def accepted_edit(message: Message) -> bool:
    return message.role == "tool" and message.name in EDIT_TOOL_NAMES and message.content.startswith(EDIT_PREFIX)


def extract_edit_notes(message: Message) -> tuple[str, str]:
    """Split an accepted-edit tool reply into ``(notes, command_output)``."""
    body = message.content[len(EDIT_PREFIX) :]
    if BASH_OUTPUT_MARKER in body:
        notes, cmd_output = body.split(BASH_OUTPUT_MARKER, 1)
        return notes, cmd_output
    return body, ""


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}\n... [truncated {omitted} chars; narrow your query or aggregate in Python]"


def _guard_non_edit_output(output: str) -> str:
    """Ensure raw stdout from an ordinary tool call can never spoof ``EDIT_PREFIX``."""
    if output.startswith(EDIT_PREFIX):
        return f"[stdout]\n{output}"
    return output


def _resolve_incident_file(incident_dir: Path, relative_path: str) -> Path:
    if not relative_path or relative_path.startswith("/") or "\x00" in relative_path:
        raise ToolCallRefused("Use a relative file path inside the incident directory.")
    root = incident_dir.resolve()
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ToolCallRefused("Path escapes the incident directory.") from exc
    if not candidate.is_file():
        raise ToolCallRefused(f"File not found in incident directory: {relative_path}")
    return candidate


def _sanitized_subprocess_env(scratch_dir: Path, incident_dir: Path) -> dict[str, str]:
    """Minimal environment exposing only PATH, TMP/HOME scratch, and read-only INCIDENT_DIR."""
    return {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(scratch_dir),
        "TMPDIR": str(scratch_dir),
        "INCIDENT_DIR": str(incident_dir),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }


def _unprivileged_ids() -> tuple[int, int] | None:
    """When running as root inside a container, return ``nobody`` uid/gid so child scripts cannot bypass 0444."""
    if os.geteuid() != 0:
        return None
    entry = pwd.getpwnam("nobody")
    return entry.pw_uid, entry.pw_gid


def _apply_child_rlimits(timeout: float) -> None:
    cpu_seconds = max(1, math.ceil(timeout) + 1)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    resource.setrlimit(resource.RLIMIT_FSIZE, (DEFAULT_PYTHON_FSIZE_BYTES, DEFAULT_PYTHON_FSIZE_BYTES))


def _run_sandboxed_command(
    argv: list[str],
    scratch_dir: Path,
    incident_dir: Path,
    *,
    timeout: float,
    max_output_chars: int,
) -> str:
    drop_ids = _unprivileged_ids()
    popen_kwargs: dict = {
        "cwd": str(scratch_dir),
        "env": _sanitized_subprocess_env(scratch_dir, incident_dir),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "errors": "replace",
        "start_new_session": True,
        "preexec_fn": lambda: _apply_child_rlimits(timeout),
    }
    if drop_ids is not None:
        popen_kwargs["user"] = drop_ids[0]
        popen_kwargs["group"] = drop_ids[1]
    proc = subprocess.Popen(argv, **popen_kwargs)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return f"Execution timed out after {timeout:g}s. Filter or sample the data instead of scanning everything."
    parts: list[str] = []
    if stdout:
        parts.append(stdout)
    if stderr:
        parts.append(f"[stderr]\n{stderr}")
    if proc.returncode != 0:
        parts.append(f"[exit_code={proc.returncode}]")
    output = "\n".join(parts).strip() or "(no output)"
    return _truncate_text(output, max_output_chars)


def _run_python_subprocess(
    code: str,
    scratch_dir: Path,
    incident_dir: Path,
    *,
    timeout: float,
    max_output_chars: int,
) -> str:
    script = scratch_dir / ".halo_query.py"
    script.write_text(code, encoding="utf-8")
    os.chmod(script, 0o644)
    return _run_sandboxed_command(
        [sys.executable, str(script)],
        scratch_dir,
        incident_dir,
        timeout=timeout,
        max_output_chars=max_output_chars,
    )


def _run_bash_subprocess(
    command: str,
    scratch_dir: Path,
    incident_dir: Path,
    *,
    timeout: float,
    max_output_chars: int,
) -> str:
    return _run_sandboxed_command(
        ["/bin/bash", "-c", command],
        scratch_dir,
        incident_dir,
        timeout=timeout,
        max_output_chars=max_output_chars,
    )


class LogRCAEnvironment(AsyncNativeToolUseEnvironment):
    """Editable-context log/RCA environment with bounded execution, 3 CLM arms, and deterministic grading."""

    requires_answer = True
    rewrites_history_in_view = True

    def __init__(
        self,
        cases_dir: str,
        *,
        context_mode: str = "rewrite_context",
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        max_tool_output_chars: int = DEFAULT_MAX_TOOL_OUTPUT_CHARS,
        python_timeout: float = DEFAULT_PYTHON_TIMEOUT,
        prompt_for_edit: bool = False,
        audit_dir: str | None = None,
        **kwargs,
    ):
        if context_mode not in SUPPORTED_CONTEXT_MODES:
            raise ValueError(f"Unsupported context_mode {context_mode!r}; supported modes: {SUPPORTED_CONTEXT_MODES}")
        self.cases_dir = Path(cases_dir).resolve()
        self.context_mode = context_mode
        self.max_context_chars = max_context_chars
        self.max_tool_output_chars = max_tool_output_chars
        self.python_timeout = python_timeout
        self.audit_dir = Path(audit_dir) if audit_dir else None
        self._scratch_dirs: dict[int, Path] = {}

        tools = NativeToolRegistry()
        tools.register(
            NativeTool(
                "list_files",
                "List files and sizes in the incident directory.",
                [],
                handler=self._tool_list_files,
            )
        )
        tools.register(
            NativeTool(
                "inspect_file",
                "Read a bounded line range from a text/log/CSV file in the incident directory.",
                [
                    ToolParameter("path", "string", "Relative filename inside the incident directory."),
                    ToolParameter("start_line", "integer", "1-based starting line number.", required=False),
                    ToolParameter("num_lines", "integer", "Number of lines to read (max 80).", required=False),
                ],
                handler=self._tool_inspect_file,
            )
        )
        tools.register(
            NativeTool(
                "search_logs",
                "Search a text/log file with a regex pattern and return matching lines with line numbers.",
                [
                    ToolParameter("path", "string", "Relative filename inside the incident directory."),
                    ToolParameter("pattern", "string", "Regular expression pattern to search for."),
                    ToolParameter("max_matches", "integer", "Maximum matches to return (max 40).", required=False),
                ],
                handler=self._tool_search_logs,
            )
        )
        tools.register(
            NativeTool(
                "run_python",
                "Run Python in an isolated scratch workspace with read-only access to './incident' (INCIDENT_DIR).",
                [ToolParameter("code", "string", "Python source code to execute.")],
                handler=self._tool_run_python,
            )
        )
        self._register_context_tools(tools)

        system = _BASE_SYSTEM + _CONTEXT_SYSTEM_INSTRUCTIONS[context_mode] + _FINAL_ANSWER_SUFFIX
        if prompt_for_edit:
            system += _DIAGNOSTIC_EDIT_PROMPTS[context_mode]
        super().__init__(tool_registry=tools, system_prompt=system, max_tool_calls_per_turn=1, **kwargs)

    def _register_context_tools(self, tools: NativeToolRegistry) -> None:
        if self.context_mode == "rewrite_context":
            tools.register(
                NativeTool(
                    "rewrite_context",
                    "Replace the working conversation history with concise notes. An empty string clears history.",
                    [ToolParameter("text", "string", f"New working notes, up to {self.max_context_chars} chars.")],
                    handler=self._tool_rewrite_context,
                )
            )
            return
        if self.context_mode == "surgical_tools":
            tools.register(
                NativeTool(
                    "read_context",
                    "Read the current './context.md' working notes with 1-based line numbers.",
                    [],
                    handler=self._tool_read_context,
                )
            )
            tools.register(
                NativeTool(
                    "write_context",
                    "Overwrite './context.md' with concise working notes and compact conversation history.",
                    [
                        ToolParameter(
                            "content",
                            "string",
                            f"Full new content for context.md, up to {self.max_context_chars} characters.",
                        )
                    ],
                    handler=self._tool_write_context,
                )
            )
            tools.register(
                NativeTool(
                    "append_context",
                    "Append concise notes to './context.md' and compact conversation history.",
                    [ToolParameter("text", "string", "Text to append to context.md.")],
                    handler=self._tool_append_context,
                )
            )
            tools.register(
                NativeTool(
                    "edit_context",
                    "Replace one exact unique substring inside './context.md' and compact conversation history.",
                    [
                        ToolParameter("old_text", "string", "Exact existing substring to replace in context.md."),
                        ToolParameter("new_text", "string", "Replacement text (may be empty to delete)."),
                    ],
                    handler=self._tool_edit_context,
                )
            )
            tools.register(
                NativeTool(
                    "delete_context_lines",
                    "Delete a 1-based inclusive line range from './context.md' and compact conversation history.",
                    [
                        ToolParameter("start_line", "integer", "1-based first line to delete."),
                        ToolParameter("end_line", "integer", "1-based last line to delete (inclusive)."),
                    ],
                    handler=self._tool_delete_context_lines,
                )
            )
            return
        if self.context_mode == "bash_context":
            tools.register(
                NativeTool(
                    "run_bash",
                    "Run a bounded bash command in the scratch workspace (read-only './incident', writable "
                    f"'./context.md' up to {self.max_context_chars} chars). Editing './context.md' compacts history.",
                    [ToolParameter("command", "string", "Bash command to execute in the scratch directory.")],
                    handler=self._tool_run_bash,
                )
            )

    def _incident_dir_for(self, trajectory: Trajectory) -> Path:
        ctx = trajectory.info.get(CONTEXT_KEY) or {}
        case_id = ctx.get("case_id")
        if not isinstance(case_id, str) or not case_id or "/" in case_id or ".." in case_id:
            raise ToolCallRefused("Episode context is missing a valid case_id.")
        case_dir = (self.cases_dir / case_id).resolve()
        try:
            case_dir.relative_to(self.cases_dir)
        except ValueError as exc:
            raise ToolCallRefused("Invalid case_id path.") from exc
        if not case_dir.is_dir():
            raise ToolCallRefused(f"Staged incident directory not found for {case_id}.")
        return case_dir

    def _scratch_dir_for(self, trajectory: Trajectory, incident_dir: Path) -> Path:
        key = id(trajectory)
        existing = self._scratch_dirs.get(key)
        if existing is not None and existing.is_dir():
            return existing
        scratch = Path(tempfile.mkdtemp(prefix="halo_log_rca_"))
        local_incident = scratch / "incident"
        local_incident.mkdir(mode=0o755)
        for src in sorted(incident_dir.iterdir()):
            if not src.is_file():
                continue
            dst = local_incident / src.name
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            os.chmod(dst, 0o444)
            # Also link at scratch root so both open('metrics.csv') and open('incident/metrics.csv') work.
            os.symlink(dst, scratch / src.name)
        if self.context_mode in ("surgical_tools", "bash_context"):
            ctx_file = scratch / CONTEXT_FILENAME
            ctx_file.write_text("", encoding="utf-8")
            os.chmod(ctx_file, 0o644 if self.context_mode == "bash_context" else 0o444)
        drop_ids = _unprivileged_ids()
        if drop_ids is not None:
            os.chown(scratch, drop_ids[0], drop_ids[1])
            if self.context_mode == "bash_context":
                os.chown(scratch / CONTEXT_FILENAME, drop_ids[0], drop_ids[1])
            os.chmod(scratch, 0o700)
            os.chmod(local_incident, 0o555)
        self._scratch_dirs[key] = scratch
        return scratch

    def _active_incident_dir(self) -> tuple[Trajectory, Path]:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise ToolCallRefused("No active episode trajectory bound.")
        return trajectory, self._incident_dir_for(trajectory)

    def _context_file_for(self, trajectory: Trajectory, incident_dir: Path) -> Path:
        scratch = self._scratch_dir_for(trajectory, incident_dir)
        return scratch / CONTEXT_FILENAME

    def _read_context_file(self, ctx_file: Path) -> str:
        if not ctx_file.exists():
            return ""
        return ctx_file.read_text(encoding="utf-8")

    def _write_context_file(self, ctx_file: Path, content: str) -> None:
        if ctx_file.is_symlink():
            ctx_file.unlink()
        if ctx_file.exists():
            os.chmod(ctx_file, 0o644)
        ctx_file.write_text(content, encoding="utf-8")
        mode = 0o644 if self.context_mode == "bash_context" else 0o444
        os.chmod(ctx_file, mode)
        drop_ids = _unprivileged_ids()
        if drop_ids is not None and self.context_mode == "bash_context":
            os.chown(ctx_file, drop_ids[0], drop_ids[1])

    def _validate_and_commit_context(self, ctx_file: Path, new_content: str) -> str:
        if len(new_content) > self.max_context_chars:
            raise ToolCallRefused(f"Keep context.md within {self.max_context_chars} characters.")
        self._write_context_file(ctx_file, new_content)
        return EDIT_PREFIX + new_content

    def _capture_bash_context_edit(self, ctx_file: Path, before: str, output: str) -> str:
        """Validate ``context.md`` after a bash/python command in ``bash_context`` mode; compact if modified."""
        if ctx_file.is_symlink():
            ctx_file.unlink()
            self._write_context_file(ctx_file, before)
            raise ToolCallRefused("context.md must be a regular file, not a symlink; edit reverted.")
        if ctx_file.exists() and not ctx_file.is_file():
            if ctx_file.is_dir():
                shutil.rmtree(ctx_file, ignore_errors=True)
            else:
                ctx_file.unlink(missing_ok=True)
            self._write_context_file(ctx_file, before)
            raise ToolCallRefused("context.md must remain a regular file; edit reverted.")
        try:
            after = ctx_file.read_text(encoding="utf-8") if ctx_file.exists() else ""
        except UnicodeDecodeError as exc:
            self._write_context_file(ctx_file, before)
            raise ToolCallRefused("context.md must contain valid UTF-8 text; edit reverted.") from exc
        if len(after) > self.max_context_chars:
            self._write_context_file(ctx_file, before)
            raise ToolCallRefused(
                f"context.md grew to {len(after)} chars (limit {self.max_context_chars}); edit reverted. "
                "Keep context.md concise."
            )
        if not ctx_file.exists():
            self._write_context_file(ctx_file, "")
        if after != before:
            if output and output != "(no output)":
                return f"{EDIT_PREFIX}{after}{BASH_OUTPUT_MARKER}{output}"
            return EDIT_PREFIX + after
        return _guard_non_edit_output(output)

    def _tool_list_files(self) -> str:
        _, incident_dir = self._active_incident_dir()
        lines = []
        for path in sorted(incident_dir.iterdir()):
            if path.is_file():
                lines.append(f"{path.name}\t{path.stat().st_size} bytes")
        return "\n".join(lines) or "(empty incident directory)"

    def _tool_inspect_file(self, path: str, start_line: int = 1, num_lines: int = 40) -> str:
        if type(start_line) is not int or start_line < 1:
            raise ToolCallRefused("start_line must be an integer >= 1.")
        if type(num_lines) is not int or not 1 <= num_lines <= 80:
            raise ToolCallRefused("num_lines must be an integer between 1 and 80.")
        _, incident_dir = self._active_incident_dir()
        target = _resolve_incident_file(incident_dir, path)
        if target.suffix == ".parquet":
            raise ToolCallRefused("Parquet files are binary; inspect them using run_python with pyarrow or pandas.")
        collected: list[str] = []
        end_line = start_line + num_lines - 1
        with target.open("r", encoding="utf-8", errors="replace") as handle:
            for lineno, line in enumerate(handle, start=1):
                if lineno < start_line:
                    continue
                if lineno > end_line:
                    break
                collected.append(f"{lineno}: {line.rstrip()}")
        return _guard_non_edit_output(
            _truncate_text("\n".join(collected) or "(past end of file)", self.max_tool_output_chars)
        )

    def _tool_search_logs(self, path: str, pattern: str, max_matches: int = 20) -> str:
        if not pattern:
            raise ToolCallRefused("pattern must be non-empty.")
        if type(max_matches) is not int or not 1 <= max_matches <= 40:
            raise ToolCallRefused("max_matches must be an integer between 1 and 40.")
        try:
            compiled = re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            raise ToolCallRefused(f"Invalid regex pattern: {exc}") from exc
        _, incident_dir = self._active_incident_dir()
        target = _resolve_incident_file(incident_dir, path)
        if target.suffix == ".parquet":
            raise ToolCallRefused("Parquet files are binary; query them using run_python with pyarrow or pandas.")
        matches: list[str] = []
        with target.open("r", encoding="utf-8", errors="replace") as handle:
            for lineno, line in enumerate(handle, start=1):
                if compiled.search(line):
                    matches.append(f"{lineno}: {line.rstrip()}")
                    if len(matches) >= max_matches:
                        break
        return _guard_non_edit_output(_truncate_text("\n".join(matches) or "No matches.", self.max_tool_output_chars))

    def _tool_run_python(self, code: str) -> str:
        if not code.strip():
            raise ToolCallRefused("code must be non-empty.")
        trajectory, incident_dir = self._active_incident_dir()
        scratch = self._scratch_dir_for(trajectory, incident_dir)
        ctx_file = scratch / CONTEXT_FILENAME
        before = self._read_context_file(ctx_file) if self.context_mode == "bash_context" else ""
        output = _run_python_subprocess(
            code,
            scratch,
            scratch / "incident",
            timeout=self.python_timeout,
            max_output_chars=self.max_tool_output_chars,
        )
        if self.context_mode == "bash_context":
            return self._capture_bash_context_edit(ctx_file, before, output)
        return _guard_non_edit_output(output)

    def _tool_run_bash(self, command: str) -> str:
        if not command.strip():
            raise ToolCallRefused("command must be non-empty.")
        trajectory, incident_dir = self._active_incident_dir()
        scratch = self._scratch_dir_for(trajectory, incident_dir)
        ctx_file = scratch / CONTEXT_FILENAME
        before = self._read_context_file(ctx_file)
        output = _run_bash_subprocess(
            command,
            scratch,
            scratch / "incident",
            timeout=self.python_timeout,
            max_output_chars=self.max_tool_output_chars,
        )
        return self._capture_bash_context_edit(ctx_file, before, output)

    def _tool_rewrite_context(self, text: str) -> str:
        if len(text) > self.max_context_chars:
            raise ToolCallRefused(f"Keep the working context within {self.max_context_chars} characters.")
        return EDIT_PREFIX + text

    def _tool_read_context(self) -> str:
        trajectory, incident_dir = self._active_incident_dir()
        ctx_file = self._context_file_for(trajectory, incident_dir)
        content = self._read_context_file(ctx_file)
        if not content:
            return "(context.md is empty)"
        numbered = [f"{i}: {line}" for i, line in enumerate(content.splitlines(), start=1)]
        return "\n".join(numbered)

    def _tool_write_context(self, content: str) -> str:
        trajectory, incident_dir = self._active_incident_dir()
        ctx_file = self._context_file_for(trajectory, incident_dir)
        return self._validate_and_commit_context(ctx_file, content)

    def _tool_append_context(self, text: str) -> str:
        if not text:
            raise ToolCallRefused("text to append must be non-empty.")
        trajectory, incident_dir = self._active_incident_dir()
        ctx_file = self._context_file_for(trajectory, incident_dir)
        current = self._read_context_file(ctx_file)
        separator = "\n" if current and not current.endswith("\n") else ""
        return self._validate_and_commit_context(ctx_file, current + separator + text)

    def _tool_edit_context(self, old_text: str, new_text: str) -> str:
        if not old_text:
            raise ToolCallRefused("old_text must be non-empty.")
        trajectory, incident_dir = self._active_incident_dir()
        ctx_file = self._context_file_for(trajectory, incident_dir)
        current = self._read_context_file(ctx_file)
        matches = current.count(old_text)
        if matches == 0:
            raise ToolCallRefused("old_text was not found in context.md. Use read_context to inspect exact text.")
        if matches > 1:
            raise ToolCallRefused(
                f"old_text matched {matches} times in context.md; provide more surrounding context so it is unique."
            )
        updated = current.replace(old_text, new_text, 1)
        return self._validate_and_commit_context(ctx_file, updated)

    def _tool_delete_context_lines(self, start_line: int, end_line: int) -> str:
        if type(start_line) is not int or type(end_line) is not int or start_line < 1 or end_line < start_line:
            raise ToolCallRefused("start_line and end_line must be 1-based integers with 1 <= start_line <= end_line.")
        trajectory, incident_dir = self._active_incident_dir()
        ctx_file = self._context_file_for(trajectory, incident_dir)
        lines = self._read_context_file(ctx_file).splitlines()
        if not lines or end_line > len(lines):
            raise ToolCallRefused(
                f"Line range {start_line}..{end_line} is out of bounds for context.md ({len(lines)} lines)."
            )
        kept = [*lines[: start_line - 1], *lines[end_line:]]
        return self._validate_and_commit_context(ctx_file, "\n".join(kept))

    def _release_episode(self, episode_id: int) -> None:
        trajectory = self._trajectories.get(episode_id)
        if trajectory is None:
            return
        scratch = self._scratch_dirs.pop(id(trajectory), None)
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        for index in range(len(messages) - 1, -1, -1):
            if accepted_edit(messages[index]):
                original = next(i for i, message in enumerate(messages) if message.role == "user")
                question = messages[original]
                notes, cmd_output = extract_edit_notes(messages[index])
                body = f"{question.content}\n\nYour working notes:\n{notes}"
                if cmd_output and index == len(messages) - 1:
                    body += f"\n\nLast command output:\n{cmd_output}"
                current = replace(question, content=body)
                messages = [*messages[:original], current, *messages[index + 1 :]]
                break
        view = super().observation_view(messages)
        # Mistral's chat template rejects an assistant turn with empty content and no tool_calls (e.g. a cut-off turn).
        return [
            replace(m, content="(empty)") if m.role == "assistant" and not m.content and not m.tool_calls else m
            for m in view
        ]

    def _grade_episode(self, trajectory: Trajectory, context: dict | None = None) -> EpisodeGrade:
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        episode_ctx = trajectory.info.get(CONTEXT_KEY) or {}
        step_ctx = context or {}
        if ANSWER_KEY in step_ctx:
            expected = step_ctx[ANSWER_KEY]
            has_answer = True
        elif ANSWER_KEY in episode_ctx:
            expected = episode_ctx[ANSWER_KEY]
            has_answer = True
        else:
            expected = None
            has_answer = False
        if expected is None:
            return self._null_answer_grade(trajectory) if has_answer else EpisodeGrade(0.0)
        breakdown = grade_response(trajectory.info.get("final_response", ""), expected)
        trajectory.info["log_rca_exact_match"] = breakdown.exact_match
        return EpisodeGrade(breakdown.score)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        edits = captures = python_calls = bash_calls = surgical_calls = 0
        for message in trajectory.messages:
            if message.role == "tool":
                if message.name == "run_python":
                    python_calls += 1
                elif message.name == "run_bash":
                    bash_calls += 1
                elif message.name in SURGICAL_EDIT_TOOLS:
                    surgical_calls += 1
                if accepted_edit(message):
                    edits += 1
            elif (
                edits
                and message.role == "assistant"
                and not message.untrainable
                and message.prompt_token_ids
                and message.token_ids
                and message.token_logprobs
            ):
                captures += 1
        metrics["episode/context_edits"] = float(edits)
        metrics["episode/post_edit_captures"] = float(captures)
        metrics["episode/python_calls"] = float(python_calls)
        metrics["episode/bash_calls"] = float(bash_calls)
        metrics["episode/surgical_edit_calls"] = float(surgical_calls)
        metrics["outcome/exact_match"] = 1.0 if trajectory.info.get("log_rca_exact_match") else 0.0
        if captures and self.audit_dir:
            self._save_edit_capture(trajectory.messages)
        return metrics

    def _save_edit_capture(self, messages: Sequence[Message]) -> None:
        for i in range(1, len(messages) - 1):
            before, edit, after = messages[i - 1 : i + 2]
            if not accepted_edit(edit) or after.untrainable:
                continue
            if before.role != "assistant" or after.role != "assistant" or not after.token_ids:
                continue
            if not before.prompt_token_ids or not after.prompt_token_ids:
                continue
            evidence = [
                m.content
                for m in self.observation_view(messages[: i - 1])
                if m.role == "tool" and m.name in EVIDENCE_TOOL_NAMES
            ]
            if evidence:
                self.audit_dir.mkdir(parents=True, exist_ok=True)
                notes, _ = extract_edit_notes(edit)
                record = {
                    "evidence": evidence,
                    "notes": notes,
                    "before_prompt_ids": before.prompt_token_ids,
                    "after_prompt_ids": after.prompt_token_ids,
                    "edit_completion_ids": before.token_ids,
                    "next_completion_ids": after.token_ids,
                }
                (self.audit_dir / f"{uuid4().hex}.json").write_text(json.dumps(record), encoding="utf-8")


def create_environment(config: dict) -> LogRCAEnvironment:
    return LogRCAEnvironment(**config)
