"""Run evaluate_games on Hugging Face Jobs: a vLLM job and a client job in one network group, outputs in a bucket."""

import argparse
import json
import logging
import shlex
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from huggingface_hub import HfApi, JobStage, Volume, get_token

from examples.grpo.environmental.log_rca.aws_job import (
    GAMES_MAX_MODEL_LEN,
    GAMES_PIP_PACKAGES,
    build_vllm_serve_args,
    pip_install_command,
    resolve_images,
    vllm_server_env,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[4]
SERVED_NAME = "policy"
PORT = 8000
SYNC_EXCLUDE = [".git/*", "*/__pycache__/*", "*.pyc", ".env", "aws_capacity_block_cluster.json", "agent-docs/assets/*"]
_DONE_STAGES = {JobStage.COMPLETED, JobStage.ERROR, JobStage.CANCELED, JobStage.DELETED}


def _wait_for(api: HfApi, job_id: str, poll_s: float = 30.0) -> str:
    while True:
        stage = api.inspect_job(job_id=job_id).status.stage
        if stage in _DONE_STAGES:
            return stage
        time.sleep(poll_s)


def main(cli: argparse.Namespace) -> None:
    api = HfApi()
    token = get_token()
    trainer_image, vllm_image = resolve_images("ministral")
    run = cli.name or f"games-eval-{uuid4().hex[:8]}"
    api.create_bucket(cli.bucket, private=True, exist_ok=True)
    api.sync_bucket(str(REPO_ROOT), f"hf://buckets/{cli.bucket}/code", exclude=SYNC_EXCLUDE, quiet=True)
    group = f"halo-games-eval-{run}"
    serve_args = build_vllm_serve_args(
        family="ministral",
        model_path=cli.model,
        served_model_name=SERVED_NAME,
        host="0.0.0.0",
        port=PORT,
        tp_size=1,
        max_model_len=GAMES_MAX_MODEL_LEN,
    )
    if cli.revision:
        serve_args += ["--revision", cli.revision]
    server = api.run_job(
        image=vllm_image,
        command=["vllm", "serve", *serve_args],
        env=vllm_server_env("ministral"),
        secrets={"HF_TOKEN": token},
        flavor=cli.flavor,
        timeout=cli.timeout,
        name=f"{run}-vllm",
        network_group=group,
        network_aliases=["vllm"],
    )
    base_url = f"http://${{HF_NETWORK_GROUP_PREFIX}}vllm:{PORT}/v1"
    client_cmd = " && ".join(
        [
            "set -e",
            "cp -r /outputs/code /tmp/code",
            "cd /tmp/code",
            pip_install_command(GAMES_PIP_PACKAGES),
            "python -u -m examples.grpo.environmental.log_rca.evaluate_games "
            f'--base-url "{base_url}" --model {SERVED_NAME} --output-dir /outputs/eval/{shlex.quote(run)} '
            f"--num-samples {cli.num_samples} --max-workers {cli.max_workers} --num-examples {cli.num_examples}",
        ]
    )
    client = api.run_job(
        image=trainer_image,
        command=["bash", "-lc", client_cmd],
        secrets={"HF_TOKEN": token},
        flavor="cpu-upgrade",
        timeout=cli.timeout,
        name=f"{run}-client",
        network_group=group,
        volumes=[Volume(type="bucket", source=cli.bucket, mount_path="/outputs")],
    )
    logger.info("server %s, client %s", server.url, client.url)
    try:
        stage = _wait_for(api, client.id)
    finally:
        api.cancel_job(job_id=server.id)
    logger.info("client finished: %s", stage)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "summary.json"
        api.download_bucket_files(cli.bucket, [(f"eval/{run}/summary.json", local)], raise_on_missing_files=True)
        logger.info("held-out summary: %s", json.dumps(json.loads(local.read_text())["overall"]))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Score a model on the held-out TextArena boards on HF Jobs.")
    parser.add_argument(
        "model", help="Hub ID of the model to serve, e.g. mistralai/Ministral-3-14B-Instruct-2512-BF16"
    )
    parser.add_argument("--revision", default=None)
    parser.add_argument("--bucket", required=True, help="namespace/name of the bucket for the code and the outputs")
    parser.add_argument("--name", default=None, help="Run name; the outputs land under eval/<name>/ in the bucket.")
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="3h")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--max-workers", type=int, default=64)
    parser.add_argument("--num-examples", type=int, default=0)
    main(parser.parse_args())
