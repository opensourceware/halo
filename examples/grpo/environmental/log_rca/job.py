"""Run Track 1 (Logs + Code) editable-context GRPO inside one Modal allocation."""

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import torch
import yaml
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer

from examples.grpo.environmental.log_rca.datasets import build_pilot_split
from examples.grpo.environmental.openresearcher.job import (
    INKLING_RECIPE,
    MODELS,
    server_args,
    verify_engine_edit,
    verify_run,
)


def make_config(family: str, model: str, run: Path, smoke: bool, context_mode: str = "rewrite_context") -> dict:
    """Build Halo environmental GRPO recipe for Track 1 log/RCA CLM training."""
    if family == "inkling":
        config = yaml.safe_load(INKLING_RECIPE.read_text())
        config["rollout_adapter_dir"] = str(run / "adapters")
        config.pop("packed_microbatch_tokens", None)
        config["max_train_row_tokens"] = 4096
    else:
        config = {
            "use_liger_kernel": False,
            "use_peft": True,
            "lora_r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.0,
            "lora_target_modules": (
                r".*language_model\.layers\.\d+\."
                r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
            ),
            "gradient_checkpointing_kwargs": {"use_reentrant": False, "offload": True},
            "use_chunked_grpo_logprobs": True,
            "loss_forward_importance_weights": True,
            "max_train_row_tokens": 8192,
        }
    config.pop("test_size", None)
    config.update(
        model_name_or_path=model,
        dataset=[str(run / "data/train.jsonl")],
        prompt_field="question",
        answer_field="answer",
        context_fields=["case_id", "task_kind"],
        max_prompt_length=1024,
        environment_type="log_rca_clm",
        # OpenRCA rca_agent uses max_step=25 x max_turn=5 (up to 125 turns); OpenResearcher p95-p99 tail is 100+.
        max_turns=100,
        environment_kwargs={
            "cases_dir": str(run / "data/cases"),
            "context_mode": context_mode,
            "prompt_for_edit": smoke,
            "audit_dir": str(run / "edit-captures") if smoke else None,
            "tool_success_reward": 0.0,
            "tool_error_penalty": 0.0,
        },
        train_on_sampled_tokens=True,
        rollout_max_tokens=768,
        rollout_max_episode_tokens=28672 if family == "ministral" else 12288,
        rollout_temperature=0.7,
        rollout_top_p=0.95,
        rollout_actor_budget=4,
        max_concurrent_rollouts=4,
        enable_prefetch=False,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_generations=4,
        learning_rate=2e-5,
        beta=0.0,
        warmup_steps=0,
        loss_type="grpo",
        scale_rewards="group",
        max_steps=2 if smoke else -1,
        num_train_epochs=1,
        logging_steps=1,
        logging_first_step=True,
        output_dir=str(run / "training"),
        save_steps=2 if smoke else 10,
        save_total_limit=2,
        save_only_model=smoke,
        save_completions=True,
        report_to="none",
        seed=42,
        data_seed=42,
        eval_strategy="no",
    )
    return config


def main(family: str, mode: str, run: Path, context_mode: str = "rewrite_context") -> None:
    run.mkdir(parents=True, exist_ok=False)
    smoke = mode == "smoke"
    logging.info("Run directory %s (mode=%s, context_mode=%s)", run, mode, context_mode)

    split_manifest = build_pilot_split(run / "data", smoke=smoke)
    model_rev = HfApi().model_info(MODELS[family]).sha
    sources = {
        "model": MODELS[family],
        "model_revision": model_rev,
        "context_mode": context_mode,
        "split": split_manifest,
    }
    (run / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")

    model = snapshot_download(
        MODELS[family],
        revision=model_rev,
        ignore_patterns=["consolidated*.safetensors"] if family == "ministral" else None,
    )
    config = make_config(family, model, run, smoke, context_mode=context_mode)
    recipe = run / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    ntrain = 1 if family == "ministral" else 2
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(devices) != 2 * ntrain:
        devices = [str(i) for i in range(torch.cuda.device_count())]
    if len(devices) != 2 * ntrain:
        raise RuntimeError(f"Expected {2 * ntrain} visible GPUs, found {devices}")

    if smoke:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "tests/cpu/environments/test_log_rca_datasets.py",
                "tests/cpu/environments/test_log_rca_clm.py",
                "tests/cpu/grpo/test_log_rca_clm_rows.py",
            ],
            check=True,
        )

    shared = dict(os.environ, NCCL_IB_DISABLE="1", NCCL_NET="Socket", NCCL_DEBUG="WARN")
    server_env = dict(
        shared,
        CUDA_VISIBLE_DEVICES=",".join(devices[ntrain:]),
        PATH="/opt/rollout/bin:" + os.environ["PATH"],
        PYTHONPATH="/opt/vllm_patches:/opt/nccl_compat",
        VLLM_NCCL_SO_PATH="/opt/rollout/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2",
        VLLM_SERVER_DEV_MODE="1",
        VLLM_ENFORCE_STRICT_TOOL_CALLING="0",
    )
    if family == "inkling":
        server_env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
    else:
        server_env["VLLM_USE_V2_MODEL_RUNNER"] = "1"

    with (
        (run / "vllm.log").open("w") as log,
        subprocess.Popen(
            server_args(family, model, False), cwd="/tmp", env=server_env, stdout=log, stderr=subprocess.STDOUT
        ) as server,
    ):
        try:
            deadline = time.monotonic() + 780
            while True:
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Rollout server failed readiness. See vllm.log")
                try:
                    with urlopen("http://127.0.0.1:8000/health", timeout=3):
                        break
                except (URLError, TimeoutError):
                    time.sleep(2)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc-per-node={ntrain}",
                    "-m",
                    "examples.grpo.environmental.log_rca.train",
                    str(recipe),
                ],
                check=True,
                env=dict(
                    shared,
                    CUDA_VISIBLE_DEVICES=",".join(devices[:ntrain]),
                    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                ),
            )
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()

    verify_run(run, smoke)
    if smoke:
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        verify_engine_edit(run, tokenizer.decode)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    mode_arg = sys.argv[4] if len(sys.argv) > 4 else "rewrite_context"
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]), context_mode=mode_arg)
