"""Tests for the TextArena games domain of the log_rca clm pipeline: its split, its environment and its launch."""

import importlib.util
import json
import random

import pytest

from examples.grpo.environmental.log_rca import aws_job, games
from examples.grpo.environmental.log_rca.job import GAMES_MAX_MODEL_LEN, ROLLOUT_MAX_TOKENS, make_config
from halo.environments.episodes.episode_keys import EPISODE_ERROR_KEY, solve_verdict

needs_textarena = pytest.mark.skipif(
    importlib.util.find_spec("textarena") is None, reason="TextArena is installed only for the games domain"
)


def _move(move: str, tool: str = "make_move", argument: str = "move") -> dict:
    call = {
        "id": "CallGame123",
        "type": "function",
        "function": {"name": tool, "arguments": json.dumps({argument: move})},
    }
    return {"token_ids": [7], "token_logprobs": [-0.25], "finish_reason": "stop", "tool_calls": [call]}


def _sudoku_episode(seed: int = 3, *, board_sha: str | None = None):
    game, opening = games.start_game("Sudoku-v0-easy", seed)
    blanks = [(r, c) for r in range(9) for c in range(9) if game.game_board[r][c] == 0]
    moves = [f"[{r + 1} {c + 1} {game.full_grid[r][c]}]" for r, c in blanks]
    context = {
        "game_id": "Sudoku-v0-easy",
        "seed": seed,
        "board_sha": board_sha or games.board_sha(opening),
        "task_kind": "Sudoku",
    }
    env = games.TextArenaGameEnvironment(max_turns=40, tool_success_reward=0.0, tool_error_penalty=0.0)
    ids, _ = env.reset([opening], [context])
    return env, ids, moves


@needs_textarena
def test_solving_the_board_ends_the_episode_on_the_last_move_with_full_reward() -> None:
    env, ids, moves = _sudoku_episode()
    for move in moves[:-1]:
        step = env.step(ids, [""], [_move(move)])[0]
        assert not step.done
        assert "Board state" in step.observation[-1]["content"]
    step = env.step(ids, [""], [_move(moves[-1])])[0]
    assert step.done and step.trajectory.total_reward == pytest.approx(1.0 + 0.02 * len(moves))
    assert env.rollout_metrics(step.trajectory)["outcome/exact_match"] == 1.0
    assert solve_verdict(env.rollout_metrics(step.trajectory)) is True


@needs_textarena
def test_an_episode_that_stops_before_its_game_ends_scores_the_unfinished_penalty() -> None:
    env, ids, moves = _sudoku_episode()
    for move in moves[:2]:
        env.step(ids, [""], [_move(move)])
    step = env.step(ids, ["I give up."], [{"token_ids": [8], "token_logprobs": [-0.1], "finish_reason": "stop"}])[0]
    assert step.done
    assert step.trajectory.total_reward == pytest.approx(-0.5 + 0.02 * 2)
    assert env.rollout_metrics(step.trajectory)["game/moves"] == 2.0
    assert env.rollout_metrics(step.trajectory)["game/completion"] == pytest.approx(2 / len(moves))
    assert solve_verdict(env.rollout_metrics(step.trajectory)) is False


@needs_textarena
def test_a_reply_without_any_move_scores_the_unfinished_penalty() -> None:
    env, ids, _ = _sudoku_episode()
    step = env.step(ids, ["No move."], [{"token_ids": [8], "token_logprobs": [-0.1], "finish_reason": "stop"}])[0]
    assert step.done and step.trajectory.total_reward == pytest.approx(-0.5)


@needs_textarena
def test_a_game_lost_to_two_invalid_moves_in_a_row_scores_only_its_move_terms() -> None:
    env, ids, moves = _sudoku_episode()
    game, _ = games.start_game("Sudoku-v0-easy", 3)
    prefilled = next(f"[{r + 1} {c + 1} 1]" for r in range(9) for c in range(9) if game.game_board[r][c] != 0)
    env.step(ids, [""], [_move(moves[0])])
    assert not env.step(ids, [""], [_move(prefilled)])[0].done
    step = env.step(ids, [""], [_move(prefilled)])[0]
    assert step.done and step.trajectory.total_reward == pytest.approx(0.02)


@needs_textarena
def test_walking_back_and_forth_on_the_ice_earns_no_more_than_the_walk_to_the_goal() -> None:
    game, opening = games.start_game("FrozenLake-v0", 0)
    grid = game.state.game_state["grid"]
    there, back = ("[right]", "[left]") if grid[0][1] == "F" else ("[down]", "[up]")
    env = games.TextArenaGameEnvironment(max_turns=40, tool_success_reward=0.0, tool_error_penalty=0.0)
    context = {"game_id": "FrozenLake-v0", "seed": 0, "board_sha": games.board_sha(opening), "task_kind": "FrozenLake"}
    ids, _ = env.reset([opening], [context])
    for move in (there, back) * 5:
        assert not env.step(ids, [""], [_move(move)])[0].done
    step = env.step(ids, ["Done."], [{"token_ids": [8], "token_logprobs": [-0.1], "finish_reason": "stop"}])[0]
    start_to_goal = 6  # (0, 0) to (3, 3)
    assert step.done and step.trajectory.total_reward == pytest.approx(-0.5 + 0.02 * start_to_goal)


def test_every_played_game_says_how_many_of_its_moves_are_paid() -> None:
    assert set(games._PAID_MOVES) == set(games.PLAYED_GAMES) <= set(games.GAMES)


@needs_textarena
def test_an_episode_whose_context_outgrew_the_window_scores_the_overflow_penalty() -> None:
    env, ids, moves = _sudoku_episode()
    env.step(ids, [""], [_move(moves[0])])
    env._trajectories[ids[0]].info[EPISODE_ERROR_KEY] = "RolloutHTTPError: maximum context length exceeded"
    step = env.finalize_truncated(ids)[0]
    assert step.done and step.trajectory.total_reward == pytest.approx(-0.5 + 0.02)
    assert env.rollout_metrics(step.trajectory)["outcome/exact_match"] == 0.0


@needs_textarena
def test_the_prompts_editing_code_keeps_the_rules_and_only_the_latest_board() -> None:
    env, ids, moves = _sudoku_episode()
    assert games._KEEP_LATEST_BOARD in env.system_prompt
    for move in moves[:3]:
        view = env.step(ids, [""], [_move(move)])[0].observation
    assert sum(m["role"] == "tool" and "Board state" in m["content"] for m in view) == 3
    view = env.step(ids, [""], [_move(games._KEEP_LATEST_BOARD, tool="run_python", argument="code")])[0].observation
    assert sum(m["role"] == "tool" and "Board state" in m["content"] for m in view) == 1
    assert view[1]["role"] == "user" and "Sudoku" in view[1]["content"]
    turns = str(view[1:])
    assert moves[2] in turns and moves[0] not in turns and moves[1] not in turns
    step = env.step(ids, [""], [_move(moves[3])])[0]
    assert not step.done and "Board state" in step.observation[-1]["content"]


def test_the_prompts_editing_code_has_no_backslash_for_json_to_double() -> None:
    assert "\\" not in games._KEEP_LATEST_BOARD


@needs_textarena
def test_a_board_the_split_did_not_record_is_refused() -> None:
    env, ids, moves = _sudoku_episode(board_sha="0" * 16)
    step = env.step(ids, [""], [_move(moves[0])])[0]
    assert "did not record" in step.observation[-1]["content"]
    assert not step.done


@needs_textarena
def test_a_games_draws_do_not_depend_on_other_episodes_draws() -> None:
    replies = []
    for draws in (0, 17):
        game, _ = games.start_game("Minesweeper-v0-small", 5)
        for _ in range(draws):
            random.random()
        replies.append(games.play_move(game, 5, 0, "[2 2]"))
    assert replies[0] == replies[1]


@needs_textarena
def test_the_split_holds_disjoint_unique_seeded_boards_per_game(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(games, "GAMES", ("Sudoku-v0-easy", "Minesweeper-v0-small", "LightsOut-v0"))
    monkeypatch.setattr(games, "PLAYED_GAMES", games.GAMES)
    monkeypatch.setattr(games, "TRAIN_BOARDS_PER_GAME", 8)
    monkeypatch.setattr(games, "EVAL_BOARDS_PER_GAME", 2)
    manifest = games.build_games_split(tmp_path / "a")
    games.build_games_split(tmp_path / "b")
    for name in ("train.jsonl", "eval.jsonl"):
        assert (tmp_path / "a" / name).read_text() == (tmp_path / "b" / name).read_text()

    rows = {
        split: [json.loads(line) for line in (tmp_path / "a" / f"{split}.jsonl").read_text().splitlines()]
        for split in ("train", "eval")
    }
    assert (manifest["train_rows"], manifest["eval_rows"]) == (24, 6)
    for game_id in games.GAMES:
        train = [row for row in rows["train"] if row["game_id"] == game_id]
        held_out = [row for row in rows["eval"] if row["game_id"] == game_id]
        assert (len(train), len(held_out)) == (8, 2)
        assert not {row["seed"] for row in train} & {row["seed"] for row in held_out}
        if game_id not in games.LAID_OUT_ON_FIRST_MOVE:
            assert len({row["question"] for row in train + held_out}) == 10
    assert all(row["board_sha"] == games.board_sha(row["question"]) for row in rows["train"] + rows["eval"])


@needs_textarena
def test_a_played_games_boards_do_not_depend_on_which_games_are_played(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(games, "TRAIN_BOARDS_PER_GAME", 8)
    monkeypatch.setattr(games, "EVAL_BOARDS_PER_GAME", 2)
    seeds = []
    for played in (games.GAMES, ("FrozenLake-v0",)):
        monkeypatch.setattr(games, "PLAYED_GAMES", played)
        manifest = games.build_games_split(tmp_path / str(len(played)))
        seeds.append(manifest["games"]["FrozenLake-v0"])
    assert seeds[0] == seeds[1]
    assert manifest["train_rows"] == 8


def test_the_games_launch_installs_the_textarena_the_environment_plays() -> None:
    assert f"textarena=={games.TEXTARENA_VERSION}" in aws_job.GAMES_PIP_PACKAGES
    nodes = [
        aws_job.ClusterNode(
            name=f"node-{index}",
            instance_id=f"i-0000000000000000{index}",
            private_ip=f"10.0.1.1{index}",
            public_ip=f"54.1.2.1{index}",
            instance_type="p5.48xlarge",
            availability_zone="us-east-2a",
        )
        for index in range(2)
    ]
    cluster = aws_job.ClusterState(
        reservation_id=aws_job.DEFAULT_CAPACITY_RESERVATION_ID,
        region="us-east-2",
        ssh_user="ubuntu",
        ssh_key="/tmp/test.pem",
        remote_repo_dir="/home/ubuntu/halo-private",
        scratch_dir="/opt/dlami/nvme",
        nodes=nodes,
    )
    common = {
        "cluster": cluster,
        "topology": "two-node",
        "family": "ministral",
        "mode": "train",
        "scratch_dir": "/opt/dlami/nvme",
    }
    plan = aws_job.build_launch_plan(context_mode="clm", run_id="games", domain="games", **common)
    assert {spec["max_model_len"] for spec in plan["vllm_specs"]} == {aws_job.GAMES_MAX_MODEL_LEN}
    served = aws_job.build_vllm_serve_args(
        family="ministral", model_path="m", served_model_name="m", host="h", port=1, tp_size=2, max_model_len=8192
    )
    assert served[served.index("--max-model-len") + 1] == "8192"
    install = "pip install -q --no-deps textarena==0.7.4"
    assert install in plan["prepare_cmd"][-1] and "--domain games" in plan["prepare_cmd"][-1]
    assert plan["train_cmd"][-1].index(install) < plan["train_cmd"][-1].index("torchrun")

    logs = aws_job.build_launch_plan(context_mode="clm", run_id="logs", **common)
    assert {spec["max_model_len"] for spec in logs["vllm_specs"]} == {None}
    assert "pip install" not in logs["prepare_cmd"][-1] + logs["train_cmd"][-1]
    assert "--domain" not in logs["prepare_cmd"][-1]
    with pytest.raises(ValueError, match="only the clm arm"):
        aws_job.build_launch_plan(context_mode="rewrite_context", run_id="bad", domain="games", **common)


def test_make_config_points_the_games_domain_at_the_textarena_environment(tmp_path) -> None:
    cfg = make_config("ministral", "dummy/model", tmp_path / "run", smoke=False, context_mode="clm", domain="games")
    assert cfg["environment_type"] == "textarena_games"
    assert cfg["context_fields"] == ["game_id", "seed", "board_sha", "task_kind"]
    assert cfg["answer_field"] is None
    assert "cases_dir" not in cfg["environment_kwargs"]
    assert cfg["environment_kwargs"]["context_budget_tokens"] == GAMES_MAX_MODEL_LEN - ROLLOUT_MAX_TOKENS["ministral"]
    assert cfg["max_train_row_tokens"] == GAMES_MAX_MODEL_LEN == aws_job.GAMES_MAX_MODEL_LEN
    with pytest.raises(ValueError, match="only the clm arm"):
        make_config(
            "ministral", "dummy/model", tmp_path / "bad", smoke=False, context_mode="rewrite_context", domain="games"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
