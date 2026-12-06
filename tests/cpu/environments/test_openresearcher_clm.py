import asyncio
import json

from examples.grpo.environmental.openresearcher.corpus import Corpus, build_corpus
from examples.grpo.environmental.openresearcher.environment import OpenResearcherEnvironment
from examples.grpo.environmental.openresearcher.job import verify_engine_edit
from halo.environments.episodes.reasoning_effort import EpisodeEffort
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import TurnGeneration, play_episode


def build_index(tmp_path):
    rows = [
        {
            "query_id": 2,
            "query": "Who won?",
            "answer": "Ada",
            "gold_docs": [{"url": "example.com/a", "text": "Archived CANARY event won by Ada."}],
        },
        {
            "query_id": 5,
            "query": "Where?",
            "answer": "Perth",
            "gold_docs": [{"url": "example.com/b", "text": "A second event in Perth."}],
        },
    ]
    output = tmp_path / "corpus"
    build_corpus(rows, output, 2)
    assert len((output / "questions.jsonl").read_text().splitlines()) == 2
    return output / "documents.sqlite"


def call(name, **args):
    return {
        "token_ids": [7],
        "token_logprobs": [-0.25],
        "finish_reason": "stop",
        "tool_calls": [
            {"id": "Call12345", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        ],
    }


def play(index, capture):
    env = OpenResearcherEnvironment(str(index), max_turns=8, tool_success_reward=0, tool_error_penalty=0)
    ids, resets = env.reset(["Who won?"] * 2, [{"answer": "Ada"}] * 2)
    doc = Corpus(index).search("CANARY").split()[0]
    assert "CANARY" in Corpus(index).find(doc, "won")
    assert "second event" in Corpus(index).search("Perth")
    assert "No matches" in Corpus(index).search('"OR" NEAR unrelated')
    sent = []
    view = resets[0].observation
    actions = [
        ("", call("open", doc_id=doc)),
        ("", call("rewrite_context", text="winner Ada")),
        ("", call("rewrite_context", text="x" * 1801)),
        ("", call("rewrite_context", text="")),
        ("Ada", {"token_ids": [8], "token_logprobs": [-0.1], "finish_reason": "stop"}),
    ]
    for n, (action, ctx) in enumerate(actions):
        sent.append(view)
        if capture:
            ctx["prompt_token_ids"] = list(bytes(json.dumps(view), "utf-8"))
        step = env.step(ids[:1], [action], [ctx])[0]
        view = step.observation
        if n == 0:
            assert "CANARY" in str(view)
        elif n == 1:
            assert "CANARY" not in str(view) and "winner Ada" in view[-1]["content"]
            assert [m["role"] for m in view] == ["system", "user"]
        elif n == 2:
            assert "winner Ada" in str(view) and "1800" in view[-1]["content"]
        elif n == 3:
            assert "winner Ada" not in str(view) and "Who won?" in view[-1]["content"]
    traj, sibling = env.get_trajectories(ids)
    assert step.done and traj.total_reward == 1.0
    assert env.rollout_metrics(traj)["episode/context_edits"] == 2
    assert env.rollout_metrics(traj)["episode/post_edit_captures"] == (2 if capture else 0)
    assert env.rollout_metrics(sibling)["episode/context_edits"] == 0
    assert [m.to_dict() for m in sibling.messages] == resets[1].observation
    assert any("CANARY" in m.content for m in traj.messages)
    return env, traj, sent


def test_edits_apply_to_one_live_observation(tmp_path):
    play(build_index(tmp_path), capture=False)


def test_async_rollout_engine_receives_the_edited_context(tmp_path):
    index = build_index(tmp_path)
    env = OpenResearcherEnvironment(
        str(index), max_turns=4, tool_success_reward=0, audit_dir=str(tmp_path / "edit-captures")
    )
    doc = Corpus(index).search("CANARY").split()[0]
    sent = []

    async def request_turn(messages, config, effort):
        sent.append(messages)
        actions = [call("open", doc_id=doc), call("rewrite_context", text="Winner: Ada"), {}]
        action = actions[len(sent) - 1]
        return TurnGeneration(
            text="" if action else "Ada",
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
            "Who won?",
            {"answer": "Ada"},
            EpisodeEffort(None, None, 32),
            request_turn,
            RolloutConfig(capture_token_ids=True),
            log_prefix="test",
            keep_lost=lambda _: False,
        )
    )
    assert len(sent) == 3 and result.trajectory.total_reward == 1.0
    assert "CANARY" in str(sent[1]) and "CANARY" not in str(sent[2])
    assert "Winner: Ada" in sent[2][-1]["content"]
    assistants = [m for m in result.trajectory.messages if m.role == "assistant"]
    assert [bytes(m.prompt_token_ids) for m in assistants] == [json.dumps(view).encode() for view in sent]
    assert env.rollout_metrics(result.trajectory)["episode/post_edit_captures"] == 1
    verify_engine_edit(tmp_path, lambda ids: " ".join(m["content"] for m in json.loads(bytes(ids))))
    proof = json.loads((tmp_path / "verified-edit.json").read_text())
    assert "canary" in proof["removed_evidence"] and proof["retained_notes"] == "Winner: Ada"
