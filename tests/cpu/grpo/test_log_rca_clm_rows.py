"""Verify Track 1 LogRCAEnvironment per-turn GRPO rows match the edited prompt views across all 3 CLM arms."""

import json

import pytest

from halo.environments.rollouts.episode_loop import RolloutResult
from tests.cpu.environments.test_log_rca_clm import play_bash_episode, play_log_episode, play_surgical_episode
from tests.cpu.grpo.test_token_id_training import _render_stub


@pytest.mark.parametrize(
    ("player", "expected_completions"),
    [
        (play_log_episode, [[7], [7], [7], [7], [8]]),
        (play_surgical_episode, [[7], [7], [7], [7], [7], [7], [7], [8]]),
        (play_bash_episode, [[7], [7], [7], [7], [7], [8]]),
    ],
)
@pytest.mark.parametrize("capture", [False, True])
def test_log_rca_training_rows_use_the_edited_view_per_turn(tmp_path, player, expected_completions, capture):
    env, traj, sent, query_row = player(tmp_path, capture=capture)

    def render(messages, *_args, **_kwargs):
        assert not capture, "engine prompt IDs must win over reconstructed text"
        return list(bytes(json.dumps([m.to_dict(include_thinking=True) for m in messages]), "utf-8"))

    trainer = _render_stub(render)
    trainer._rollout_env = env
    rows = trainer._tokenize_trajectory_turns(RolloutResult(prompt=query_row["question"], trajectory=traj))
    assert [bytes(row.prompt_ids.tolist()) for row in rows] == [json.dumps(view).encode() for view in sent]
    assert [row.completion_ids.tolist() for row in rows] == expected_completions
