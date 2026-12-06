import json

import pytest

from halo.environments.rollouts.episode_loop import RolloutResult
from tests.cpu.environments.test_openresearcher_clm import build_index, play
from tests.cpu.grpo.test_token_id_training import _render_stub


@pytest.mark.parametrize("capture", [False, True])
def test_each_training_row_uses_the_view_that_generated_its_action(tmp_path, capture):
    env, traj, sent = play(build_index(tmp_path), capture=capture)

    def render(messages, *_args, **_kwargs):
        assert not capture, "engine prompt IDs must win over reconstructed text"
        return list(bytes(json.dumps([m.to_dict(include_thinking=True) for m in messages]), "utf-8"))

    trainer = _render_stub(render)
    trainer._rollout_env = env
    rows = trainer._tokenize_trajectory_turns(RolloutResult(prompt="Who won?", trajectory=traj))
    assert [bytes(row.prompt_ids.tolist()) for row in rows] == [json.dumps(view).encode() for view in sent]
    assert [row.completion_ids.tolist() for row in rows] == [[7], [7], [7], [7], [8]]
