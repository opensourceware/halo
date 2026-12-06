"""Modal entrypoints. Smoke is one bounded allocation. Full training must be selected explicitly."""

import sys
from pathlib import Path
from uuid import uuid4

import modal

app = modal.App("halo-openresearcher-clm")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REGISTRY = "public.ecr.aws/whitecircle/halo"
SMOKE_SECONDS = 1500


def launch(family, mode, seconds):
    if family not in ("ministral", "inkling"):
        raise ValueError("Select ministral or inkling")
    inkling = family == "inkling"
    training = "blackwell" if inkling else "hopper"
    serving = "0.1.dev25249" if inkling else "0.32.0"
    image = modal.Image.from_dockerfile(
        HERE / "Dockerfile.modal",
        context_dir=HERE,
        ignore=["**"],
        build_args={"SERVER_IMAGE": f"{REGISTRY}:vllm-{serving}-1.3.0", "TRAIN_IMAGE": f"{REGISTRY}:{training}-1.3.0"},
    )
    for directory in ("halo", "scripts", "examples/grpo/environmental", "tests"):
        image = image.add_local_dir(
            ROOT / directory, f"/workspace/{directory}", ignore=["**/__pycache__/**", "**/*.pyc"]
        )
    volume = modal.Volume.from_name("halo-openresearcher-runs", create_if_missing=True)
    run_id = f"{mode}-{family}-{uuid4().hex[:12]}"
    sys.stdout.write(f"Volume halo-openresearcher-runs, directory /{run_id}\n")
    sandbox = modal.Sandbox.create(
        "bash",
        "-o",
        "pipefail",
        "-c",
        'python -u -m examples.grpo.environmental.openresearcher.job "$1" "$2" "/results/$3" '
        '2>&1 | tee "/results/$3.log"',
        "halo",
        family,
        mode,
        run_id,
        app=app,
        image=image,
        gpu="B300:4" if inkling else "H100:2",
        cpu=(4, 16 if inkling else 8),
        memory=(65536, 384 * 1024 if inkling else 128 * 1024),
        volumes={"/results": volume},
        workdir="/workspace",
        env={"PYTHONPATH": "/workspace", "PYTHONUNBUFFERED": "1"},
        timeout=seconds,
        tags={"run": run_id, "mode": mode},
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
def smoke():
    """Two GRPO steps on two H100s, one allocation with a 25-minute lifetime."""
    launch("ministral", "smoke", SMOKE_SECONDS)


@app.local_entrypoint()
def train(model: str, hours: int):
    """Training beyond the smoke budget. Choose the model and a hard runtime limit."""
    if not 1 <= hours <= 24:
        raise ValueError("Set hours between 1 and 24 for the training allocation")
    launch(model, "train", hours * 3600)
