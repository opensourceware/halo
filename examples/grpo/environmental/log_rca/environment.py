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
SUPPORTED_CONTEXT_MODES = ("rewrite_context",)
DEFAULT_MAX_CONTEXT_CHARS = 2400
DEFAULT_MAX_TOOL_OUTPUT_CHARS = 3200
DEFAULT_PYTHON_TIMEOUT = 15.0
DEFAULT_PYTHON_FSIZE_BYTES = 64 * 1024 * 1024

SYSTEM = (
    "You are an SRE and log-forensics engineer investigating a large telemetry or CI/CD incident. "
    "Read-only incident files are available directly in your working directory (for example, 'metrics.csv') "
    "as well as under './incident' (os.environ['INCIDENT_DIR']). "
    "Files may be megabytes in size and will be truncated if printed raw — use run_python (calling print(...) "
    "to output results), search_logs, inspect_file, and list_files to aggregate, filter, and verify hypotheses. "
    "Use rewrite_context to preserve compact working notes (confirmed timestamps, service metrics, schemas, "
    "and hypotheses) and discard verbose earlier tool outputs. After rewriting, you see only the original task, "
    "your notes, and subsequent turns; do not re-run checks already confirmed in your notes. "
    "Once you have confirmed the root cause, reply immediately with the requested final JSON answer alone."
)


def accepted_edit(message: Message) -> bool:
    return message.role == "tool" and message.name == "rewrite_context" and message.content.startswith(EDIT_PREFIX)


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}\n... [truncated {omitted} chars; narrow your query or aggregate in Python]"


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
    drop_ids = _unprivileged_ids()
    popen_kwargs: dict = {
        "cwd": str(scratch_dir),
        "env": _sanitized_subprocess_env(scratch_dir, incident_dir),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "start_new_session": True,
        "preexec_fn": lambda: _apply_child_rlimits(timeout),
    }
    if drop_ids is not None:
        popen_kwargs["user"] = drop_ids[0]
        popen_kwargs["group"] = drop_ids[1]
    proc = subprocess.Popen([sys.executable, str(script)], **popen_kwargs)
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


class LogRCAEnvironment(AsyncNativeToolUseEnvironment):
    """Editable-context log/RCA environment with bounded Python execution and deterministic grading."""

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
        tools.register(
            NativeTool(
                "rewrite_context",
                "Replace the working conversation history with concise notes. An empty string clears history.",
                [ToolParameter("text", "string", f"New working notes, up to {max_context_chars} characters.")],
                handler=self._tool_rewrite_context,
            )
        )

        system = SYSTEM
        if prompt_for_edit:
            system += (
                " For this diagnostic, inspect the incident, save concise notes with rewrite_context once, "
                "and once Your working notes already contain the answer respond directly with the final JSON."
            )
        super().__init__(tool_registry=tools, system_prompt=system, max_tool_calls_per_turn=1, **kwargs)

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
        drop_ids = _unprivileged_ids()
        if drop_ids is not None:
            os.chown(scratch, drop_ids[0], drop_ids[1])
            os.chmod(scratch, 0o700)
            os.chmod(local_incident, 0o555)
        self._scratch_dirs[key] = scratch
        return scratch

    def _active_incident_dir(self) -> tuple[Trajectory, Path]:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise ToolCallRefused("No active episode trajectory bound.")
        return trajectory, self._incident_dir_for(trajectory)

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
        return _truncate_text("\n".join(collected) or "(past end of file)", self.max_tool_output_chars)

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
        return _truncate_text("\n".join(matches) or "No matches.", self.max_tool_output_chars)

    def _tool_run_python(self, code: str) -> str:
        if not code.strip():
            raise ToolCallRefused("code must be non-empty.")
        trajectory, incident_dir = self._active_incident_dir()
        scratch = self._scratch_dir_for(trajectory, incident_dir)
        return _run_python_subprocess(
            code,
            scratch,
            scratch / "incident",
            timeout=self.python_timeout,
            max_output_chars=self.max_tool_output_chars,
        )

    def _tool_rewrite_context(self, text: str) -> str:
        if len(text) > self.max_context_chars:
            raise ToolCallRefused(f"Keep the working context within {self.max_context_chars} characters.")
        return EDIT_PREFIX + text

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
                notes = messages[index].content[len(EDIT_PREFIX) :]
                current = replace(question, content=f"{question.content}\n\nYour working notes:\n{notes}")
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
        edits = captures = python_calls = 0
        for message in trajectory.messages:
            if accepted_edit(message):
                edits += 1
            elif message.role == "tool" and message.name == "run_python":
                python_calls += 1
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
                if m.role == "tool" and m.name in {"list_files", "inspect_file", "search_logs", "run_python"}
            ]
            if evidence:
                self.audit_dir.mkdir(parents=True, exist_ok=True)
                record = {
                    "evidence": evidence,
                    "notes": edit.content[len(EDIT_PREFIX) :],
                    "before_prompt_ids": before.prompt_token_ids,
                    "after_prompt_ids": after.prompt_token_ids,
                    "edit_completion_ids": before.token_ids,
                    "next_completion_ids": after.token_ids,
                }
                (self.audit_dir / f"{uuid4().hex}.json").write_text(json.dumps(record), encoding="utf-8")


def create_environment(config: dict) -> LogRCAEnvironment:
    return LogRCAEnvironment(**config)
