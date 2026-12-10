"""Modal entrypoints for Track 1 (Logs + Code) editable-context GRPO."""

import contextlib
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import modal

app = modal.App("halo-log-rca-clm")
HERE = Path(__file__).resolve().parent
OPENRESEARCHER_DIR = HERE.parent / "openresearcher"
ROOT = HERE.parents[3]
REGISTRY = "public.ecr.aws/whitecircle/halo"
SMOKE_SECONDS = 2400


def _render_dockerfile(server_image: str, train_image: str) -> str:
    template = (OPENRESEARCHER_DIR / "Dockerfile.modal").read_text(encoding="utf-8")
    rendered_lines = []
    for line in template.splitlines():
        if line.startswith("ARG SERVER_IMAGE") or line.startswith("ARG TRAIN_IMAGE"):
            continue
        rendered_lines.append(line.replace("${SERVER_IMAGE}", server_image).replace("${TRAIN_IMAGE}", train_image))
    return "\n".join(rendered_lines) + "\n"


@contextlib.contextmanager
def _build_image(family: str) -> Iterator[modal.Image]:
    inkling = family == "inkling"
    training = "blackwell" if inkling else "hopper"
    serving = "0.1.dev25249" if inkling else "0.32.0"
    server_image = f"{REGISTRY}:vllm-{serving}-1.3.0"
    train_image = f"{REGISTRY}:{training}-1.3.0"
    with tempfile.TemporaryDirectory(prefix="halo_modal_df_") as tmp_dir:
        dockerfile_path = Path(tmp_dir) / "Dockerfile.modal"
        dockerfile_path.write_text(_render_dockerfile(server_image, train_image), encoding="utf-8")
        image = modal.Image.from_dockerfile(
            dockerfile_path,
            context_dir=OPENRESEARCHER_DIR,
            ignore=["**"],
        )
        for directory in ("halo", "scripts", "examples/grpo/environmental", "tests"):
            image = image.add_local_dir(
                ROOT / directory, f"/workspace/{directory}", ignore=["**/__pycache__/**", "**/*.pyc"]
            )
        yield image


def launch(
    family: str,
    mode: str,
    seconds: int,
    context_mode: str = "rewrite_context",
    max_steps: int | None = None,
    eval_steps: int | None = None,
    wandb_secret: str = "",
    train_gpus: int | None = None,
    serve_gpus: int | None = None,
    gpu_type: str = "",
) -> None:
    if family not in ("ministral", "inkling"):
        raise ValueError("Select ministral or inkling")
    inkling = family == "inkling"
    smoke = mode == "smoke"
    ntrain = train_gpus if train_gpus is not None else (4 if inkling else (1 if smoke else 2))
    nserve = serve_gpus if serve_gpus is not None else (2 if (inkling and smoke) else (4 if inkling else ntrain))
    resolved_gpu_type = gpu_type or ("B300" if inkling else "H100")
    total_gpus = ntrain + nserve
    volume = modal.Volume.from_name("halo-log-rca-runs", create_if_missing=True)
    run_id = f"{mode}-{family}-{context_mode}-{uuid4().hex[:10]}"
    sys.stdout.write(
        f"Volume halo-log-rca-runs, directory /{run_id} (gpu={resolved_gpu_type}:{total_gpus}, "
        f"train={ntrain}, serve={nserve})\n"
    )
    secrets = [modal.Secret.from_name(wandb_secret)] if wandb_secret else []
    with _build_image(family) as image:
        sandbox = modal.Sandbox.create(
            "bash",
            "-o",
            "pipefail",
            "-c",
            'python -u -m examples.grpo.environmental.log_rca.job "$1" "$2" "/results/$3" "$4" "$5" "$6" "$7" "$8" '
            '2>&1 | tee "/results/$3.log"',
            "halo",
            family,
            mode,
            run_id,
            context_mode,
            "" if max_steps is None else str(max_steps),
            "" if eval_steps is None else str(eval_steps),
            str(ntrain),
            str(nserve),
            app=app,
            image=image,
            gpu=f"{resolved_gpu_type}:{total_gpus}",
            cpu=(8, 16),
            memory=(131072, 384 * 1024 if inkling else 262144),
            volumes={"/results": volume},
            secrets=secrets,
            workdir="/workspace",
            env={"PYTHONPATH": "/workspace", "PYTHONUNBUFFERED": "1", "HF_HOME": "/results/hf_cache"},
            timeout=seconds,
            tags={"run": run_id, "mode": mode, "context_mode": context_mode},
        )
    sys.stdout.write(f"Sandbox {sandbox.object_id}\n")
    sys.stdout.flush()
    try:
        for line in sandbox.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        sandbox.wait()
        if sandbox.returncode != 0:
            raise RuntimeError(f"Sandbox exit {sandbox.returncode}. Logs are under {run_id} on the results volume.")
    finally:
        if sandbox.poll() is None:
            sandbox.terminate(wait=True)


@app.local_entrypoint()
def prefetch_model(model: str = "inkling") -> None:
    """Download model weights into the persistent Modal volume on a cheap CPU container (no GPU cost)."""
    models = {
        "ministral": "mistralai/Ministral-3-14B-Instruct-2512-BF16",
        "inkling": "thinkingmachines/Inkling-2-Small",
    }
    if model not in models:
        raise ValueError("Select ministral or inkling")
    repo_id = models[model]
    volume = modal.Volume.from_name("halo-log-rca-runs", create_if_missing=True)
    image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]")
    ignore_arg = '["consolidated*.safetensors"]' if model == "ministral" else "None"
    script = (
        "from huggingface_hub import HfApi, snapshot_download; "
        f"rev = HfApi().model_info({repo_id!r}).sha; "
        f"path = snapshot_download({repo_id!r}, revision=rev, ignore_patterns={ignore_arg}, max_workers=8); "
        'print(f"Cached {rev} at {path}", flush=True)'
    )
    sandbox = modal.Sandbox.create(
        "python",
        "-u",
        "-c",
        script,
        app=app,
        image=image,
        cpu=8,
        memory=32768,
        volumes={"/results": volume},
        env={"HF_HOME": "/results/hf_cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"},
        timeout=3600,
    )
    try:
        for line in sandbox.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        sandbox.wait()
        if sandbox.returncode != 0:
            raise RuntimeError(f"Prefetch sandbox exit {sandbox.returncode}")
    finally:
        if sandbox.poll() is None:
            sandbox.terminate(wait=True)


@app.local_entrypoint()
def smoke(
    model: str = "ministral",
    context_mode: str = "rewrite_context",
    train_gpus: int = 0,
    serve_gpus: int = 0,
    gpu_type: str = "",
) -> None:
    """Two GRPO steps over synthetic multi-file log incidents for ministral (16k) or inkling (32k)."""
    launch(
        model,
        "smoke",
        SMOKE_SECONDS,
        context_mode=context_mode,
        train_gpus=None if train_gpus <= 0 else train_gpus,
        serve_gpus=None if serve_gpus <= 0 else serve_gpus,
        gpu_type=gpu_type,
    )


@app.local_entrypoint()
def train(
    model: str,
    hours: int,
    context_mode: str = "rewrite_context",
    max_steps: int = -1,
    eval_steps: int = -1,
    wandb_secret: str = "",
    train_gpus: int = 0,
    serve_gpus: int = 0,
    gpu_type: str = "",
) -> None:
    """Full Track 1 training allocation with real RCAEval + synthetic train and OOD ops-lite + LogDx-CI eval."""
    if not 1 <= hours <= 24:
        raise ValueError("Set hours between 1 and 24 for the training allocation")
    launch(
        model,
        "train",
        hours * 3600,
        context_mode=context_mode,
        max_steps=None if max_steps < 0 else max_steps,
        eval_steps=None if eval_steps <= 0 else eval_steps,
        wandb_secret=wandb_secret,
        train_gpus=None if train_gpus <= 0 else train_gpus,
        serve_gpus=None if serve_gpus <= 0 else serve_gpus,
        gpu_type=gpu_type,
    )


@app.local_entrypoint()
def evaluate(
    model: str,
    checkpoint: str = "",
    num_examples: int = 0,
    num_samples: int = 1,
    max_workers: int = 32,
    context_mode: str = "rewrite_context",
    hours: int = 2,
) -> None:
    """Evaluate a base model or saved checkpoint on the held-out OOD dev set using serving-only GPUs."""
    if model not in ("ministral", "inkling"):
        raise ValueError("Select ministral or inkling")
    if not 1 <= hours <= 12:
        raise ValueError("Set hours between 1 and 12 for evaluation")
    inkling = model == "inkling"
    volume = modal.Volume.from_name("halo-log-rca-runs", create_if_missing=True)
    tag = "ckpt" if checkpoint else "base"
    run_id = f"eval-{model}-{tag}-{context_mode}-{uuid4().hex[:10]}"
    sys.stdout.write(f"Volume halo-log-rca-runs, directory /{run_id}\n")
    ckpt_flag = ' --checkpoint "$6"' if checkpoint else ""
    with _build_image(model) as image:
        sandbox = modal.Sandbox.create(
            "bash",
            "-o",
            "pipefail",
            "-c",
            'python -u -m examples.grpo.environmental.log_rca.evaluate "$1" "/results/$2" '
            '--context-mode "$3" --num-examples "$4" --num-samples "$5" --max-workers "$7"'
            f'{ckpt_flag} 2>&1 | tee "/results/$2.log"',
            "halo",
            model,
            run_id,
            context_mode,
            str(num_examples),
            str(num_samples),
            checkpoint,
            str(max_workers),
            app=app,
            image=image,
            gpu="B300:2" if inkling else "H100:1",
            cpu=(8, 16),
            memory=(131072, 262144),
            volumes={"/results": volume},
            workdir="/workspace",
            env={"PYTHONPATH": "/workspace", "PYTHONUNBUFFERED": "1", "HF_HOME": "/results/hf_cache"},
            timeout=hours * 3600,
            tags={"run": run_id, "mode": "eval", "context_mode": context_mode},
        )
    sys.stdout.write(f"Sandbox {sandbox.object_id}\n")
    sys.stdout.flush()
    try:
        for line in sandbox.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        sandbox.wait()
        if sandbox.returncode != 0:
            raise RuntimeError(
                f"Eval sandbox exit {sandbox.returncode}. Logs are under {run_id} on the results volume."
            )
    finally:
        if sandbox.poll() is None:
            sandbox.terminate(wait=True)
