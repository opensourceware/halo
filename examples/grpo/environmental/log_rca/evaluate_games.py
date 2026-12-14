"""Score a model on the held-out TextArena boards under ``games-eval.yaml``, through a running vLLM server or one
started on this machine's GPU."""

import argparse
import json
import logging
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from huggingface_hub import hf_hub_download

from examples.grpo.environmental.log_rca import games
from examples.grpo.environmental.log_rca.aws_job import GAMES_SERVED_NAME, build_games_vllm_command, vllm_server_env
from examples.grpo.environmental.log_rca.evaluate import build_eval_summary, wait_for_server_health
from halo.configs.script_arguments import DEFAULT_ANSWER_FIELD
from halo.entrypoints.generic_env_eval import run_generic_env_eval
from halo.environments.registry import register_environment

logger = logging.getLogger(__name__)

EVAL_DATASET = "manpk/TextArena-Puzzles-GRPO"
EVAL_FILE = "sudoku_frozenlake/eval.jsonl"
CONTRACT = Path(__file__).with_name("games-eval.yaml")
LOCAL_PORT = 8000


@contextmanager
def serve_locally(model: str, revision: str | None) -> Iterator[str]:
    """Run ``vllm serve`` for ``model`` on this machine and yield its OpenAI endpoint; stop it on exit."""
    command = build_games_vllm_command(model, revision, host="127.0.0.1", port=LOCAL_PORT)
    server = subprocess.Popen(command, env={**os.environ, **vllm_server_env("ministral")})
    try:
        yield f"http://127.0.0.1:{LOCAL_PORT}/v1"
    finally:
        server.terminate()
        server.wait(timeout=120)


def main(
    base_url: str, model: str, output_dir: Path, *, num_samples: int, max_workers: int, num_examples: int = 0
) -> dict:
    """Play each held-out board ``num_samples`` times; write ``results.json``, ``trajectories.jsonl`` and
    ``summary.json`` to ``output_dir`` and return the summary, whose ``success_rate`` is the solve rate."""
    register_environment("textarena_games", games.create_environment)
    output_dir.mkdir(parents=True, exist_ok=True)
    wait_for_server_health(base_url, timeout_seconds=1800.0)
    run_generic_env_eval(
        argparse.Namespace(
            env_type=None,
            training_config=str(CONTRACT),
            dataset=hf_hub_download(EVAL_DATASET, EVAL_FILE, repo_type="dataset"),
            config=None,
            split="train",
            prompt_field="question",
            answer_field=DEFAULT_ANSWER_FIELD,
            context_fields=["game_id", "seed", "board_sha", "task_kind"],
            group_by="game_id",
            id_field="board_sha",
            env_kwargs="{}",
            base_url=base_url,
            api_key="EMPTY",
            model=model,
            num_examples=num_examples,
            num_samples=num_samples,
            success_threshold=1.0,
            max_turns=None,
            temperature=None,
            top_p=None,
            max_tokens=None,
            request_timeout=None,
            max_workers=max_workers,
            output_path=str(output_dir / "results.json"),
            save_trajectories=str(output_dir / "trajectories.jsonl"),
            trajectory_dir=None,
        )
    )
    summary = build_eval_summary(json.loads((output_dir / "results.json").read_text(encoding="utf-8")))
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Held-out summary: %s", json.dumps(summary["overall"]))
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Score a model on the held-out Sudoku and Frozen Lake boards.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--serve", metavar="MODEL", help="Hub ID or path of a model to serve on this machine's GPU.")
    source.add_argument("--base-url", help="A running vLLM server's OpenAI endpoint, ending in /v1.")
    parser.add_argument("--revision", default=None, help="Model revision, with --serve.")
    parser.add_argument("--model", default=GAMES_SERVED_NAME, help="The served model name, with --base-url.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--max-workers", type=int, default=64)
    parser.add_argument("--num-examples", type=int, default=0, help="Cap on boards (0 = all).")
    cli = parser.parse_args()
    options = {"num_samples": cli.num_samples, "max_workers": cli.max_workers, "num_examples": cli.num_examples}
    if cli.serve:
        with serve_locally(cli.serve, cli.revision) as base_url:
            main(base_url, GAMES_SERVED_NAME, cli.output_dir, **options)
    else:
        main(cli.base_url, cli.model, cli.output_dir, **options)
