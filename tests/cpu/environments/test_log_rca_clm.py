"""Behavior and security tests for Track 1 LogRCAEnvironment editable-context rollouts."""

import asyncio
import json
from pathlib import Path

import pytest

from examples.grpo.environmental.log_rca import environment
from examples.grpo.environmental.log_rca.datasets import build_synthetic_log_cases
from examples.grpo.environmental.log_rca.environment import LogRCAEnvironment
from examples.grpo.environmental.openresearcher.job import verify_engine_edit
from halo.environments.episodes.reasoning_effort import EpisodeEffort
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import TurnGeneration, play_episode


def tool_call(name: str, **args) -> dict:
    return {
        "token_ids": [7],
        "token_logprobs": [-0.25],
        "finish_reason": "stop",
        "tool_calls": [
            {"id": "CallLog123", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        ],
    }


def play_log_episode(tmp_path, *, capture: bool):
    cases_dir = tmp_path / "cases"
    rows = build_synthetic_log_cases(cases_dir, 3, seed=11, lines_per_case=200, split_tag="test")
    query_row = next(r for r in rows if r["task_kind"] == "log_query")
    expected = json.loads(query_row["answer"])["expected"]
    final_json = json.dumps(expected)

    env = LogRCAEnvironment(
        str(cases_dir),
        max_turns=8,
        max_context_chars=2400,
        max_tool_output_chars=1200,
        tool_success_reward=0.0,
        tool_error_penalty=0.0,
    )
    context = {"answer": query_row["answer"], "case_id": query_row["case_id"], "task_kind": query_row["task_kind"]}
    ids, resets = env.reset([query_row["question"]] * 2, [context, dict(context)])

    sent = []
    view = resets[0].observation
    py_probe = (
        "import os, pathlib\n"
        "lines = (pathlib.Path(os.environ['INCIDENT_DIR']) / 'access.log').read_text().splitlines()\n"
        "print('CANARY_LOG_EVIDENCE_COUNT', len(lines), lines[0])\n"
    )
    actions = [
        ("", tool_call("list_files")),
        ("", tool_call("run_python", code=py_probe)),
        ("", tool_call("rewrite_context", text=f"Confirmed counts from access.log: {final_json}")),
        ("", tool_call("rewrite_context", text="z" * 2401)),
        (final_json, {"token_ids": [8], "token_logprobs": [-0.1], "finish_reason": "stop"}),
    ]
    for n, (action, ctx) in enumerate(actions):
        sent.append(view)
        if capture:
            ctx["prompt_token_ids"] = list(bytes(json.dumps(view), "utf-8"))
        step = env.step(ids[:1], [action], [ctx])[0]
        view = step.observation
        if n == 1:
            assert "CANARY_LOG_EVIDENCE_COUNT" in str(view)
        elif n == 2:
            assert "CANARY_LOG_EVIDENCE_COUNT" not in str(view)
            assert "Confirmed counts from access.log" in view[-1]["content"]
            assert [m["role"] for m in view] == ["system", "user"]
        elif n == 3:
            assert "2400" in view[-1]["content"]
            assert "Confirmed counts from access.log" in str(view)

    traj, sibling = env.get_trajectories(ids)
    assert step.done and traj.total_reward == 1.0
    metrics = env.rollout_metrics(traj)
    assert metrics["episode/context_edits"] == 1.0
    assert metrics["episode/python_calls"] == 1.0
    assert metrics["outcome/exact_match"] == 1.0
    # Turn 3 (refused rewrite_context) is untrainable, so only turn 4 is a trainable post-edit capture.
    assert metrics["episode/post_edit_captures"] == (1.0 if capture else 0.0)
    assert env.rollout_metrics(sibling)["episode/context_edits"] == 0.0
    assert any("CANARY_LOG_EVIDENCE_COUNT" in m.content for m in traj.messages)
    env.cleanup(ids)
    return env, traj, sent, query_row


def test_log_rca_edits_and_sibling_isolation(tmp_path):
    play_log_episode(tmp_path, capture=False)


def test_log_rca_wrong_answer_scores_zero_not_default_one(tmp_path):
    cases_dir = tmp_path / "cases"
    row = build_synthetic_log_cases(cases_dir, 1, seed=31, lines_per_case=100, split_tag="wrong")[0]
    env = LogRCAEnvironment(str(cases_dir), max_turns=4, tool_success_reward=0.0, tool_error_penalty=0.0)
    ctx = {"answer": row["answer"], "case_id": row["case_id"], "task_kind": row["task_kind"]}
    ids, _ = env.reset([row["question"]], [ctx])
    step = env.step(
        ids,
        ['{"service": "definitely-wrong-svc", "fault": "nonexistent"}'],
        [{"token_ids": [8], "token_logprobs": [-0.1], "finish_reason": "stop"}],
    )[0]
    assert step.done and step.trajectory.total_reward == 0.0
    assert env.rollout_metrics(step.trajectory)["outcome/exact_match"] == 0.0
    env.cleanup(ids)


def test_log_rca_security_read_only_secret_sanitization_and_truncation(tmp_path, monkeypatch):
    monkeypatch.setenv("TOP_SECRET_API_KEY", "should-not-leak-999")
    cases_dir = tmp_path / "cases"
    row = build_synthetic_log_cases(cases_dir, 2, seed=5, lines_per_case=120, split_tag="sec")[1]
    env = LogRCAEnvironment(str(cases_dir), max_turns=8, max_tool_output_chars=250, python_timeout=1.0)
    ctx = {"answer": row["answer"], "case_id": row["case_id"], "task_kind": row["task_kind"]}
    ids, _ = env.reset([row["question"]], [ctx])

    # 1. Path traversal must be refused.
    step = env.step(ids, [""], [tool_call("inspect_file", path="../secret.txt")])[0]
    assert "escapes" in step.observation[-1]["content"].lower()

    # 2. Subprocess must not inherit host secrets, can read via cwd or ./incident, and cannot overwrite read-only files.
    probe = (
        "import os\n"
        "print('LEAK=' + str(os.environ.get('TOP_SECRET_API_KEY')))\n"
        "assert open('raw.log').readline() == open('incident/raw.log').readline()\n"
        "try:\n"
        "    open('incident/raw.log', 'w').write('corrupted')\n"
        "    print('WROTE')\n"
        "except PermissionError:\n"
        "    print('READONLY_OK')\n"
    )
    step = env.step(ids, [""], [tool_call("run_python", code=probe)])[0]
    reply = step.observation[-1]["content"]
    assert "LEAK=None" in reply and "should-not-leak-999" not in reply
    assert "READONLY_OK" in reply and "WROTE" not in reply
    assert "corrupted" not in (cases_dir / row["case_id"] / "raw.log").read_text()

    # 3. Verbose stdout must be truncated.
    step = env.step(ids, [""], [tool_call("run_python", code="print('A' * 2000)")])[0]
    assert "truncated" in step.observation[-1]["content"]

    # 4. Infinite loops must time out cleanly instead of hanging rollouts.
    step = env.step(ids, [""], [tool_call("run_python", code="import time; time.sleep(5)")])[0]
    assert "timed out" in step.observation[-1]["content"].lower()

    # 5. Unsupported context_mode must fail loudly.
    with pytest.raises(ValueError, match="Unsupported context_mode"):
        LogRCAEnvironment(str(cases_dir), context_mode="unknown_mode")

    # 6. Empty/cut-off assistant turns must never render as empty content without tool_calls (Mistral template 400).
    cut_step = env.step(ids, [""], [{"finish_reason": "length", "token_ids": [9], "token_logprobs": [-0.5]}])[0]
    assistants = [m for m in cut_step.observation if m["role"] == "assistant"]
    assert all(m.get("content") or m.get("tool_calls") for m in assistants)

    env.cleanup(ids)


def test_async_log_rca_engine_receives_edited_context(tmp_path):
    cases_dir = tmp_path / "cases"
    rows = build_synthetic_log_cases(cases_dir, 3, seed=19, lines_per_case=120, split_tag="async")
    query_row = next(r for r in rows if r["task_kind"] == "log_query")
    expected = json.loads(query_row["answer"])["expected"]
    final_json = json.dumps(expected)

    env = LogRCAEnvironment(
        str(cases_dir),
        max_turns=4,
        tool_success_reward=0.0,
        audit_dir=str(tmp_path / "edit-captures"),
    )
    sent = []

    async def request_turn(messages, config, effort):
        sent.append(messages)
        actions = [
            tool_call(
                "run_python",
                code="print('VERBOSE_EVIDENCE_ONE TWO THREE FOUR FIVE SIX SEVEN')",
            ),
            tool_call("rewrite_context", text=f"Answer ready: {final_json}"),
            {},
        ]
        action = actions[len(sent) - 1]
        return TurnGeneration(
            text="" if action else final_json,
            tool_calls=action.get("tool_calls", []),
            reasoning="",
            tokens=1,
            finish_reason="stop",
            token_ids=[7],
            token_logprobs=[-0.25],
            prompt_token_ids=list(json.dumps(messages).encode()),
        )

    result = asyncio.run(
        play_episode(
            env,
            query_row["question"],
            {"answer": query_row["answer"], "case_id": query_row["case_id"], "task_kind": query_row["task_kind"]},
            EpisodeEffort(None, None, 32),
            request_turn,
            RolloutConfig(capture_token_ids=True),
            log_prefix="test",
            keep_lost=lambda _: False,
        )
    )
    assert len(sent) == 3 and result.trajectory.total_reward == 1.0
    assert "VERBOSE_EVIDENCE_ONE" in str(sent[1]) and "VERBOSE_EVIDENCE_ONE" not in str(sent[2])
    assert "Answer ready:" in sent[2][-1]["content"]
    assert env.rollout_metrics(result.trajectory)["episode/post_edit_captures"] == 1.0
    verify_engine_edit(tmp_path, lambda ids: " ".join(m["content"] for m in json.loads(bytes(ids))))
    proof = json.loads((tmp_path / "verified-edit.json").read_text())
    assert "verbose_evidence_one" in proof["removed_evidence"]


def play_surgical_episode(tmp_path, *, capture: bool):
    cases_dir = tmp_path / "cases"
    rows = build_synthetic_log_cases(cases_dir, 3, seed=23, lines_per_case=180, split_tag="surgical")
    query_row = next(r for r in rows if r["task_kind"] == "log_query")
    expected = json.loads(query_row["answer"])["expected"]
    final_json = json.dumps(expected)

    env = LogRCAEnvironment(
        str(cases_dir),
        context_mode="surgical_tools",
        max_turns=12,
        max_context_chars=2400,
        max_tool_output_chars=1200,
        tool_success_reward=0.0,
        tool_error_penalty=0.0,
    )
    tool_names = {spec["function"]["name"] for spec in env.get_tools_schema()}
    assert {"write_context", "append_context", "edit_context", "delete_context_lines", "read_context"} <= tool_names
    assert "rewrite_context" not in tool_names and "run_bash" not in tool_names

    context = {"answer": query_row["answer"], "case_id": query_row["case_id"], "task_kind": query_row["task_kind"]}
    ids, resets = env.reset([query_row["question"]], [context])
    sent = []
    view = resets[0].observation
    actions = [
        ("", tool_call("run_python", code="print('SURGICAL_CANARY_EVIDENCE ALPHA BETA GAMMA DELTA')")),
        ("", tool_call("write_context", content="line1: draft hypothesis\nline2: duplicate\nline3: duplicate")),
        ("", tool_call("append_context", text=f"line4: confirmed={final_json}")),
        ("", tool_call("edit_context", old_text="duplicate", new_text="unique")),  # refused: non-unique
        ("", tool_call("edit_context", old_text="draft hypothesis", new_text="verified root cause")),
        ("", tool_call("delete_context_lines", start_line=2, end_line=3)),
        ("", tool_call("read_context")),
        (final_json, {"token_ids": [8], "token_logprobs": [-0.1], "finish_reason": "stop"}),
    ]
    for n, (action, ctx) in enumerate(actions):
        sent.append(view)
        if capture:
            ctx["prompt_token_ids"] = list(bytes(json.dumps(view), "utf-8"))
        step = env.step(ids, [action], [ctx])[0]
        view = step.observation
        if n == 0:
            assert "SURGICAL_CANARY_EVIDENCE" in str(view)
        elif n == 1:
            assert "SURGICAL_CANARY_EVIDENCE" not in str(view)
            assert "draft hypothesis" in view[-1]["content"]
            assert [m["role"] for m in view] == ["system", "user"]
        elif n == 3:
            assert "matched 2 times" in view[-1]["content"]
        elif n == 4:
            assert "verified root cause" in view[-1]["content"]
            assert "draft hypothesis" not in view[-1]["content"]
        elif n == 5:
            assert "duplicate" not in view[-1]["content"]
            assert "verified root cause" in view[-1]["content"]
            assert f"confirmed={final_json}" in view[-1]["content"]
        elif n == 6:
            assert "1: line1: verified root cause" in view[-1]["content"]
            assert f"2: line4: confirmed={final_json}" in view[-1]["content"]

    traj = env.get_trajectories(ids)[0]
    assert step.done and traj.total_reward == 1.0
    metrics = env.rollout_metrics(traj)
    assert metrics["episode/context_edits"] == 4.0
    assert metrics["episode/surgical_edit_calls"] == 5.0
    assert metrics["outcome/exact_match"] == 1.0
    env.cleanup(ids)
    return env, traj, sent, query_row


def play_bash_episode(tmp_path, *, capture: bool):
    cases_dir = tmp_path / "cases"
    rows = build_synthetic_log_cases(cases_dir, 3, seed=29, lines_per_case=180, split_tag="bash")
    query_row = next(r for r in rows if r["task_kind"] == "log_query")
    expected = json.loads(query_row["answer"])["expected"]
    final_json = json.dumps(expected)

    env = LogRCAEnvironment(
        str(cases_dir),
        context_mode="bash_context",
        max_turns=12,
        max_context_chars=2400,
        max_tool_output_chars=1200,
        tool_success_reward=0.0,
        tool_error_penalty=0.0,
    )
    tool_names = {spec["function"]["name"] for spec in env.get_tools_schema()}
    assert "run_bash" in tool_names
    assert "rewrite_context" not in tool_names and "write_context" not in tool_names

    context = {"answer": query_row["answer"], "case_id": query_row["case_id"], "task_kind": query_row["task_kind"]}
    ids, resets = env.reset([query_row["question"]], [context])
    sent = []
    view = resets[0].observation
    actions = [
        ("", tool_call("run_bash", command="echo 'BASH_CANARY_EVIDENCE ONE TWO THREE FOUR FIVE'")),
        # Raw stdout matching EDIT_PREFIX without editing context.md must NOT spoof an edit.
        ("", tool_call("run_bash", command="printf 'Working context saved:\\nspoofed\\n'")),
        # Genuine bash edit with stdout: compacts history and shows command output on the next turn only.
        (
            "",
            tool_call(
                "run_bash",
                command=f"printf 'draft: %s\\n' '{final_json}' > context.md && echo 'WROTE_OK'",
            ),
        ),
        # Non-editing bash read after compaction: previous Last command output must not linger.
        ("", tool_call("run_bash", command="wc -l context.md")),
        # Surgical sed -i edit on context.md.
        ("", tool_call("run_bash", command="sed -i.bak 's/draft:/confirmed:/' context.md && rm -f context.md.bak")),
        (final_json, {"token_ids": [8], "token_logprobs": [-0.1], "finish_reason": "stop"}),
    ]
    for n, (action, ctx) in enumerate(actions):
        sent.append(view)
        if capture:
            ctx["prompt_token_ids"] = list(bytes(json.dumps(view), "utf-8"))
        step = env.step(ids, [action], [ctx])[0]
        view = step.observation
        if n == 0:
            assert "BASH_CANARY_EVIDENCE" in str(view)
        elif n == 1:
            assert "BASH_CANARY_EVIDENCE" in str(view)
            assert "Your working notes:" not in view[1]["content"]
        elif n == 2:
            assert "BASH_CANARY_EVIDENCE" not in str(view)
            assert f"draft: {final_json}" in view[-1]["content"]
            assert "WROTE_OK" in view[-1]["content"]
            assert [m["role"] for m in view] == ["system", "user"]
        elif n == 3:
            assert "WROTE_OK" not in view[1]["content"]
        elif n == 4:
            assert f"confirmed: {final_json}" in view[-1]["content"]
            assert "draft:" not in view[-1]["content"]

    traj = env.get_trajectories(ids)[0]
    assert step.done and traj.total_reward == 1.0
    metrics = env.rollout_metrics(traj)
    assert metrics["episode/context_edits"] == 2.0
    assert metrics["episode/bash_calls"] == 5.0
    assert metrics["outcome/exact_match"] == 1.0
    env.cleanup(ids)
    return env, traj, sent, query_row


def test_surgical_tools_and_bash_context_modes(tmp_path):
    play_surgical_episode(tmp_path / "surgical", capture=False)
    play_bash_episode(tmp_path / "bash", capture=False)


def test_bash_context_security_reverts_symlinks_dirs_overflow_and_hides_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("TOP_SECRET_BASH_KEY", "bash-secret-777")
    cases_dir = tmp_path / "cases"
    row = build_synthetic_log_cases(cases_dir, 2, seed=41, lines_per_case=100, split_tag="bsec")[1]
    env = LogRCAEnvironment(
        str(cases_dir),
        context_mode="bash_context",
        max_turns=10,
        max_context_chars=120,
        python_timeout=1.0,
    )
    ctx = {"answer": row["answer"], "case_id": row["case_id"], "task_kind": row["task_kind"]}
    ids, _ = env.reset([row["question"]], [ctx])

    # Seed valid notes first.
    step = env.step(ids, [""], [tool_call("run_bash", command="printf 'safe notes' > context.md")])[0]
    assert "safe notes" in step.observation[-1]["content"]

    # 1. Symlink replacement must be refused and reverted.
    step = env.step(ids, [""], [tool_call("run_bash", command="rm -f context.md && ln -s /etc/hosts context.md")])[0]
    assert "symlink" in step.observation[-1]["content"].lower()

    # 2. Directory replacement must be refused and reverted.
    step = env.step(ids, [""], [tool_call("run_bash", command="rm -f context.md && mkdir context.md")])[0]
    assert "regular file" in step.observation[-1]["content"].lower()

    # 3. Size overflow must be refused and reverted to 'safe notes'.
    step = env.step(ids, [""], [tool_call("run_bash", command="python3 -c \"print('x'*200)\" > context.md")])[0]
    assert "reverted" in step.observation[-1]["content"].lower()

    # 4. Verify previous valid notes survived all rejected attacks and secrets are absent.
    step = env.step(
        ids, [""], [tool_call("run_bash", command="cat context.md && echo '|SECRET='\"${TOP_SECRET_BASH_KEY:-NONE}\"")]
    )[0]
    reply = step.observation[-1]["content"]
    assert "safe notes" in reply and "SECRET=NONE" in reply and "bash-secret-777" not in reply

    # 5. Timeout kills hung bash pipelines cleanly.
    step = env.step(ids, [""], [tool_call("run_bash", command="sleep 5")])[0]
    assert "timed out" in step.observation[-1]["content"].lower()

    env.cleanup(ids)


@pytest.mark.parametrize("context_mode", ["surgical_tools", "bash_context"])
def test_async_file_edit_arms_engine_receives_edited_context(tmp_path, context_mode):
    cases_dir = tmp_path / "cases"
    rows = build_synthetic_log_cases(cases_dir, 3, seed=37, lines_per_case=120, split_tag=context_mode)
    query_row = next(r for r in rows if r["task_kind"] == "log_query")
    expected = json.loads(query_row["answer"])["expected"]
    final_json = json.dumps(expected)

    env = LogRCAEnvironment(
        str(cases_dir),
        context_mode=context_mode,
        max_turns=4,
        tool_success_reward=0.0,
        audit_dir=str(tmp_path / "edit-captures"),
    )
    sent = []

    async def request_turn(messages, config, effort):
        sent.append(messages)
        if context_mode == "surgical_tools":
            edit_action = tool_call("write_context", content=f"Answer ready: {final_json}")
            probe_action = tool_call("run_python", code="print('FILE_ARM_EVIDENCE ONE TWO THREE FOUR FIVE')")
        else:
            edit_action = tool_call("run_bash", command=f"printf 'Answer ready: %s' '{final_json}' > context.md")
            probe_action = tool_call("run_bash", command="echo 'FILE_ARM_EVIDENCE ONE TWO THREE FOUR FIVE'")
        actions = [probe_action, edit_action, {}]
        action = actions[len(sent) - 1]
        return TurnGeneration(
            text="" if action else final_json,
            tool_calls=action.get("tool_calls", []),
            reasoning="",
            tokens=1,
            finish_reason="stop",
            token_ids=[7],
            token_logprobs=[-0.25],
            prompt_token_ids=list(json.dumps(messages).encode()),
        )

    result = asyncio.run(
        play_episode(
            env,
            query_row["question"],
            {"answer": query_row["answer"], "case_id": query_row["case_id"], "task_kind": query_row["task_kind"]},
            EpisodeEffort(None, None, 32),
            request_turn,
            RolloutConfig(capture_token_ids=True),
            log_prefix=f"test-{context_mode}",
            keep_lost=lambda _: False,
        )
    )
    assert len(sent) == 3 and result.trajectory.total_reward == 1.0
    assert "FILE_ARM_EVIDENCE" in str(sent[1]) and "FILE_ARM_EVIDENCE" not in str(sent[2])
    assert "Answer ready:" in sent[2][-1]["content"]
    assert env.rollout_metrics(result.trajectory)["episode/post_edit_captures"] == 1.0
    verify_engine_edit(tmp_path, lambda ids: " ".join(m["content"] for m in json.loads(bytes(ids))))
    proof = json.loads((tmp_path / "verified-edit.json").read_text())
    assert "file_arm_evidence" in proof["removed_evidence"]


def test_run_bash_returns_undecodable_output_instead_of_raising(tmp_path: Path) -> None:
    output = environment._run_bash_subprocess(
        "printf 'ok \\300\\n'", tmp_path, tmp_path, timeout=10.0, max_output_chars=1000
    )
    assert output == "ok \ufffd"
