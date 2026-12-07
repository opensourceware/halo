"""Modal entrypoints for Track 1 (Logs + Code) editable-context GRPO."""

import sys
from pathlib import Path
from uuid import uuid4

import modal

app = modal.App("halo-log-rca-clm")
HERE = Path(__file__).resolve().parent
OPENRESEARCHER_DIR = HERE.parent / "openresearcher"
ROOT = HERE.parents[3]
REGISTRY = "public.ecr.aws/whitecircle/halo"
SMOKE_SECONDS = 1500


def launch(family: str, mode: str, seconds: int, context_mode: str = "rewrite_context") -> None:
    if family not in ("ministral", "inkling"):
        raise ValueError("Select ministral or inkling")
    inkling = family == "inkling"
    training = "blackwell" if inkling else "hopper"
    serving = "0.1.dev25249" if inkling else "0.32.0"
    image = modal.Image.from_dockerfile(
        OPENRESEARCHER_DIR / "Dockerfile.modal",
        context_dir=OPENRESEARCHER_DIR,
        ignore=["**"],
        build_args={"SERVER_IMAGE": f"{REGISTRY}:vllm-{serving}-1.3.0", "TRAIN_IMAGE": f"{REGISTRY}:{training}-1.3.0"},
    )
    for directory in ("halo", "scripts", "examples/grpo/environmental", "tests"):
        image = image.add_local_dir(
            ROOT / directory, f"/workspace/{directory}", ignore=["**/__pycache__/**", "**/*.pyc"]
        )
    volume = modal.Volume.from_name("halo-log-rca-runs", create_if_missing=True)
    run_id = f"{mode}-{family}-{context_mode}-{uuid4().hex[:10]}"
    sys.stdout.write(f"Volume halo-log-rca-runs, directory /{run_id}\n")
    sandbox = modal.Sandbox.create(
        "bash",
        "-o",
        "pipefail",
        "-c",
        'python -u -m examples.grpo.environmental.log_rca.job "$1" "$2" "/results/$3" "$4" '
        '2>&1 | tee "/results/$3.log"',
        "halo",
        family,
        mode,
        run_id,
        context_mode,
        app=app,
        image=image,
        gpu="B300:4" if inkling else "H100:2",
        cpu=(4, 16 if inkling else 8),
        memory=(65536, 384 * 1024 if inkling else 128 * 1024),
        volumes={"/results": volume},
        workdir="/workspace",
        env={"PYTHONPATH": "/workspace", "PYTHONUNBUFFERED": "1"},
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
def smoke(context_mode: str = "rewrite_context") -> None:
    """Two GRPO steps on two H100s over synthetic multi-file log incidents."""
    launch("ministral", "smoke", SMOKE_SECONDS, context_mode=context_mode)


@app.local_entrypoint()
def train(model: str, hours: int, context_mode: str = "rewrite_context") -> None:
    """Full Track 1 training allocation with real RCAEval + synthetic train and OOD ops-lite + LogDx-CI eval."""
    if not 1 <= hours <= 24:
        raise ValueError("Set hours between 1 and 24 for the training allocation")
    launch(model, "train", hours * 3600, context_mode=context_mode)
