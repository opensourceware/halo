"""TextArena single-player puzzles for the clm arm: the seeded train/eval split and the environment that plays it."""

import hashlib
import json
import random
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from examples.grpo.environmental.log_rca.environment import LogRCAEnvironment
from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY, EPISODE_ERROR_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolCallRefused, ToolParameter

TEXTARENA_VERSION = "0.7.4"
# Puzzles whose board TextArena re-renders after each valid move, whose layout changes with the seed, and which a
# player keeping only the latest board solves within an 8k window: at most 20 moves (Sudoku's 11 blanks, Lights
# Out's 20-move cap). Sokoban (up to 30 moves) and Rush Hour (no move cap) run longer.
GAMES = ("Sudoku-v0-easy", "Minesweeper-v0-small", "LightsOut-v0", "FrozenLake-v0")
# Minesweeper opens on the same blank board for every seed and lays its mines on the first move.
LAID_OUT_ON_FIRST_MOVE = frozenset({"Minesweeper-v0-small"})
# The games the split deals. Minesweeper and Lights Out are left out: the model solves almost none of their boards.
PLAYED_GAMES = ("Sudoku-v0-easy", "FrozenLake-v0")
# How many valid moves of a game as dealt earn ``valid_move_reward``: a Sudoku's blanks, a Frozen Lake's start-to-goal
# distance with holes ignored, so walking back and forth on the ice earns no more than walking to the goal.
_PAID_MOVES = {
    "Sudoku-v0-easy": lambda game: sum(cell == 0 for row in game.game_board for cell in row),
    "FrozenLake-v0": lambda game: game._bfs_distance_ignoring_holes(
        game.player_pos, game.state.game_state["goal_pos"], game.state.game_state["grid"]
    ),
}
TRAIN_BOARDS_PER_GAME = 150
EVAL_BOARDS_PER_GAME = 38
SPLIT_SEED = 42

# TextArena seeds and draws from the process-wide ``random``, so concurrent episodes take turns.
_GAME_LOCK = threading.Lock()

_GAME_SYSTEM = (
    "You are playing a single-player text puzzle game. Make each move by calling make_move with the move written "
    "exactly in the format the game asks for, such as '[2 3 9]' or '[up]'. Its reply says what happened and, after a "
    "valid move, shows the whole board as it now stands. Each valid move earns a small bonus. A second invalid move "
    "in a row ends the game and scores 0 for the board. "
)
# No backslashes: the model copies this into a JSON tool-call argument, where each must be doubled, and gets it wrong.
_KEEP_LATEST_BOARD = """blocks = []
for line in open('context.md').read().splitlines(keepends=True):
    if line.startswith('[[CTX_TURN ') or not blocks:
        blocks.append(line)
    else:
        blocks[-1] += line
heads = [b.splitlines()[0] for b in blocks]
moves = [i for i, h in enumerate(heads) if h.startswith('[[CTX_TURN ') and 'name=make_move' in h]
drop = {j for i in moves[:-1] for j in (i - 1, i) if 'role=user' not in heads[j]}
open('context.md', 'w').write(''.join(b for i, b in enumerate(blocks) if i not in drop))"""
_GAME_END_SUFFIX = (
    "\n\nYour context window is small, a few thousand tokens, and every move adds your reasoning and a whole new "
    "board to it. A turn that no longer fits ends the episode with a negative score, worse than any finished game, so "
    "edit ./context.md before it fills. Editing costs you nothing here: the latest board holds the entire state of "
    "the game, so no older board and no earlier move is needed to play on. Why editing helps:\n"
    "- A Sudoku game that keeps every board runs out of room before its last few blanks; one that keeps only the "
    "latest board has room for all of them.\n"
    "- Each older make_move turn, with the assistant turn that called it, is a board that no longer exists; deleting "
    "both frees the most room. Keep the first turn, which holds the rules.\n"
    "- A long chain of reasoning in a kept turn can become one line, such as 'R2C3 is 9: row 2 lacks only 9.'\n"
    "- A short note, such as 'Still empty: R2C6 R5C2 R8C9' or 'Holes: (1,1) (2,3)', saves working it out "
    "again from the board.\n"
    "This run_python code keeps the rules, your other turns and only the latest board with the move that made it:\n"
    f"{_KEEP_LATEST_BOARD}\n\n"
    "The episode ends when the game does. A reply without a tool call also ends it before the game does, and that "
    "scores as low as running out of room: play every game to its end."
)


def _observation_text(observation: list[tuple]) -> str:
    """The game's messages, without the echo of the player's own move."""
    return "\n".join(str(message) for sender, message, *_ in observation if sender != 0).strip()


def board_sha(opening: str) -> str:
    return hashlib.sha256(opening.encode("utf-8")).hexdigest()[:16]


def start_game(game_id: str, seed: int) -> tuple[Any, str]:
    """A fresh TextArena game dealt at ``seed`` and its opening observation."""
    import textarena  # noqa: PLC0415 - only the games domain installs TextArena

    with _GAME_LOCK:
        game = textarena.make(f"{game_id}-raw")
        game.reset(num_players=1, seed=seed)
        _, observation = game.get_observation()
    return game, _observation_text(observation)


def play_move(game: Any, seed: int, move_index: int, move: str) -> tuple[str, float | None, bool]:
    """The reply to ``move``, the game's final reward once it has ended (0 for a game lost to invalid moves, else
    TextArena's) and whether the game refused the move. Reseeding per move ties
    TextArena's draws to the seed and the moves played, not to other episodes' draws."""
    with _GAME_LOCK:
        random.seed(f"{seed}:{move_index}")
        errors = game.state.error_count
        done, _ = game.step(move)
        _, observation = game.get_observation()
        if not done:
            return _observation_text(observation), None, game.state.error_count > errors
        rewards, game_info = game.close()
    reason = game_info[0].get("reason")
    text = _observation_text(observation)
    invalid = bool(game_info[0].get("invalid_move"))
    reward = 0.0 if invalid else float(rewards[0])
    return (f"{text}\nGame over: {reason}" if reason else f"{text}\nGame over.").strip(), reward, invalid


def build_games_split(data_dir: Path) -> dict:
    """Write ``train.jsonl`` and ``eval.jsonl`` from each game's first unique seeded boards and return the manifest
    also written as ``split_manifest.json``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    needed = TRAIN_BOARDS_PER_GAME + EVAL_BOARDS_PER_GAME
    rng = random.Random(SPLIT_SEED)
    splits: dict[str, list[dict]] = {"train": [], "eval": []}
    manifest: dict[str, Any] = {"domain": "games", "textarena_version": TEXTARENA_VERSION, "games": {}}
    for game_id in GAMES:
        boards: list[dict] = []
        seen: set[str] = set()
        seed = 0
        while len(boards) < needed:
            _, opening = start_game(game_id, seed)
            key = f"{seed}" if game_id in LAID_OUT_ON_FIRST_MOVE else opening
            if key not in seen:
                seen.add(key)
                boards.append(
                    {
                        "question": opening,
                        "game_id": game_id,
                        "seed": seed,
                        "board_sha": board_sha(opening),
                        "task_kind": game_id.split("-")[0],
                    }
                )
            seed += 1
        rng.shuffle(boards)
        # Every game is drawn and shuffled, so a played game's boards do not depend on which games are played.
        if game_id not in PLAYED_GAMES:
            continue
        splits["train"] += boards[:TRAIN_BOARDS_PER_GAME]
        splits["eval"] += boards[TRAIN_BOARDS_PER_GAME:]
        manifest["games"][game_id] = {
            "train_seeds": sorted(row["seed"] for row in boards[:TRAIN_BOARDS_PER_GAME]),
            "eval_seeds": sorted(row["seed"] for row in boards[TRAIN_BOARDS_PER_GAME:]),
            "seeds_scanned": seed,
        }
    for split, name in (("train", "train.jsonl"), ("eval", "eval.jsonl")):
        rows = splits[split]
        rng.shuffle(rows)
        (data_dir / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        manifest[f"{split}_rows"] = len(rows)
    (data_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


@dataclass
class _GameSession:
    game: Any
    seed: int
    paid_moves: int
    moves: int = 0
    valid_moves: int = 0
    invalid_moves: int = 0
    final_reward: float | None = None


class TextArenaGameEnvironment(LogRCAEnvironment):
    """The clm arm over a TextArena puzzle: ``make_move`` plays the episode's seeded board and the episode ends with
    the game. A solve scores 1, a game lost to invalid moves 0, anything else half the game's completion fraction.
    Each valid move, up to the count in ``_PAID_MOVES``, adds ``valid_move_reward``; each invalid move adds
    ``invalid_move_reward``."""

    requires_answer = False
    SHAPING_COMPONENTS = ("context_overflow", "unfinished_game", "valid_moves", "invalid_moves")
    TASK_SYSTEM = _GAME_SYSTEM
    FINAL_SUFFIX = _GAME_END_SUFFIX

    def __init__(
        self,
        *,
        context_mode: str = "clm",
        context_overflow_reward: float = -0.5,
        unfinished_game_reward: float = -0.5,
        valid_move_reward: float = 0.02,
        invalid_move_reward: float = 0.0,
        **kwargs,
    ):
        """``context_overflow_reward`` replaces the game's score in an episode whose context outgrew the served
        window, ``unfinished_game_reward`` in one that ended before its game did; the move terms are added either
        way."""
        if context_mode != "clm":
            raise ValueError(f"The games domain runs only the clm arm, got context_mode={context_mode!r}")
        if context_overflow_reward > 0 or unfinished_game_reward > 0:
            raise ValueError(
                f"context_overflow_reward and unfinished_game_reward must be <= 0, got {context_overflow_reward} and "
                f"{unfinished_game_reward}"
            )
        if valid_move_reward < 0 or invalid_move_reward > 0:
            raise ValueError(
                f"valid_move_reward must be >= 0 and invalid_move_reward <= 0, got {valid_move_reward} and "
                f"{invalid_move_reward}"
            )
        self.context_overflow_reward = context_overflow_reward
        self.unfinished_game_reward = unfinished_game_reward
        self.valid_move_reward = valid_move_reward
        self.invalid_move_reward = invalid_move_reward
        self._sessions: dict[int, _GameSession] = {}
        # A game has no incident files, so every episode's workspace starts from this empty directory.
        super().__init__(tempfile.mkdtemp(prefix="halo_games_"), context_mode=context_mode, **kwargs)

    def _register_task_tools(self, tools: NativeToolRegistry) -> None:
        tools.register(
            NativeTool(
                "make_move",
                "Play one move in the game, written exactly in the format the game asks for.",
                [ToolParameter("move", "string", "The move, for example '[2 3 9]' or '[up]'.")],
                handler=self._tool_make_move,
            )
        )
        tools.register(
            NativeTool(
                "run_python",
                "Run Python in an isolated scratch workspace.",
                [ToolParameter("code", "string", "Python source code to execute.")],
                handler=self._tool_run_python,
            )
        )

    def _incident_dir_for(self, trajectory: Trajectory) -> Path:
        return self.cases_dir

    def _session_for(self, trajectory: Trajectory) -> _GameSession:
        session = self._sessions.get(id(trajectory))
        if session is not None:
            return session
        ctx = trajectory.info.get(CONTEXT_KEY) or {}
        game_id, seed = ctx.get("game_id"), ctx.get("seed")
        if game_id not in PLAYED_GAMES or seed is None:
            raise ToolCallRefused("Episode context is missing a valid game_id and seed.")
        game, opening = start_game(game_id, int(seed))
        if board_sha(opening) != ctx.get("board_sha"):
            raise RuntimeError(
                f"TextArena dealt {game_id} seed {seed} a board the split did not record; rebuild the split with "
                f"textarena=={TEXTARENA_VERSION}, the version the environment plays."
            )
        session = self._sessions[id(trajectory)] = _GameSession(game, int(seed), _PAID_MOVES[game_id](game))
        return session

    def _tool_make_move(self, move: str) -> str:
        if not move.strip():
            raise ToolCallRefused("move must be non-empty.")
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise ToolCallRefused("No active episode trajectory bound.")
        session = self._session_for(trajectory)
        if session.final_reward is not None:
            raise ToolCallRefused("The game is over.")
        reply, session.final_reward, invalid = play_move(session.game, session.seed, session.moves, move)
        session.moves += 1
        if invalid:
            session.invalid_moves += 1
        else:
            session.valid_moves += 1
        trajectory.info["game_moves"] = session.moves
        return reply or "(no reply from the game)"

    def _step_single(self, trajectory: Trajectory, action: str, context: dict | None = None) -> StepOutcome:
        return self._end_with_game(trajectory, super()._step_single(trajectory, action, context))

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict | None = None
    ) -> StepOutcome:
        return self._end_with_game(trajectory, await super()._step_single_async(trajectory, action, context))

    def _end_with_game(self, trajectory: Trajectory, outcome: StepOutcome) -> StepOutcome:
        session = self._sessions.get(id(trajectory))
        if outcome.done or session is None or session.final_reward is None:
            return outcome
        trajectory.info[COMPLETED_KEY] = True
        return outcome._replace(done=True)

    def _grade_episode(self, trajectory: Trajectory, context: dict | None = None) -> EpisodeGrade:
        """A context overflow, the one lost turn an episode is graded through, scores ``context_overflow_reward``
        and any other episode that ends before its game ``unfinished_game_reward``, each plus the move terms."""
        session = self._sessions.get(id(trajectory))
        shaping = {
            "context_overflow": 0.0,
            "unfinished_game": 0.0,
            "valid_moves": self.valid_move_reward * min(session.valid_moves, session.paid_moves) if session else 0.0,
            "invalid_moves": self.invalid_move_reward * session.invalid_moves if session else 0.0,
        }
        if session is None or session.final_reward is None:
            with _GAME_LOCK:
                completion = float(session.game._get_percentage_completion()) if session else 0.0
        else:
            completion = session.final_reward
        solved = completion >= 1.0
        trajectory.info["log_rca_exact_match"] = solved
        trajectory.info["game_completion"] = min(max(completion, 0.0), 1.0)
        if EPISODE_ERROR_KEY in trajectory.info:
            trajectory.info["log_rca_exact_match"] = False
            return EpisodeGrade(0.0, shaping={**shaping, "context_overflow": self.context_overflow_reward})
        if session is None or session.final_reward is None:
            return EpisodeGrade(0.0, shaping={**shaping, "unfinished_game": self.unfinished_game_reward})
        return EpisodeGrade(1.0 if solved else 0.5 * trajectory.info["game_completion"], shaping=shaping)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        metrics["game/moves"] = float(trajectory.info.get("game_moves", 0))
        metrics["game/completion"] = float(trajectory.info.get("game_completion", 0.0))
        metrics[SOLVE_RATE_KEY] = metrics["outcome/exact_match"]
        return metrics

    def _release_episode(self, episode_id: int) -> None:
        trajectory = self._trajectories.get(episode_id)
        if trajectory is not None:
            self._sessions.pop(id(trajectory), None)
        super()._release_episode(episode_id)


def create_environment(config: dict) -> TextArenaGameEnvironment:
    return TextArenaGameEnvironment(**config)
