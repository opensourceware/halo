"""Run inside one Modal allocation with local IPC, corpus, model cache and adapter exchange."""

import json
import logging
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pyarrow.parquet as pq
import torch
import yaml
from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer

from examples.grpo.environmental.openresearcher.corpus import DATASET, build_corpus

MODELS = {
    "ministral": "mistralai/Ministral-3-14B-Instruct-2512-BF16",
    "inkling": "thinkingmachines/Inkling-2-Small",
}
EXAMPLES = Path(__file__).resolve().parents[1]
INKLING_RECIPE = EXAMPLES / "inkling2/vllm/inkling2-small-exam-qa-attention-lora-ep2.yaml"


def make_config(family, model, run, smoke):
    if family == "inkling":
        config = yaml.safe_load(INKLING_RECIPE.read_text())
        config["rollout_adapter_dir"] = str(run / "adapters")
        # Up to six (or more) turns per trajectory cannot be assumed to fit in a two-turn packing plan.
        config.pop("packed_microbatch_tokens")
        config["max_train_row_tokens"] = 4096
    else:
        config = {
            "use_liger_kernel": False,
            "assistant_message_template": "[/INST]",
            "use_peft": True,
            "lora_r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.0,
            "lora_target_modules": r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "use_chunked_grpo_logprobs": True,
        }
    config.update(
        model_name_or_path=model,
        dataset=[str(run / "data/questions.jsonl")],
        prompt_field="question",
        answer_field="answer",
        test_size=0.05,
        max_prompt_length=768,
        environment_type="openresearcher_clm",
        max_turns=6 if smoke else 24,
        environment_kwargs={
            "corpus_path": str(run / "data/documents.sqlite"),
            "prompt_for_edit": smoke,
            "audit_dir": str(run / "edit-captures") if smoke else None,
            "tool_success_reward": 0.0,
            "tool_error_penalty": 0.0,
        },
        train_on_sampled_tokens=True,
        rollout_max_tokens=192 if smoke else 512,
        rollout_temperature=1.0,
        rollout_top_p=1.0,
        rollout_actor_budget=2,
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
        save_steps=2 if smoke else 50,
        save_total_limit=1,
        save_only_model=smoke,
        save_completions=True,
        report_to="none",
        seed=42,
        data_seed=42,
        eval_strategy="no",
    )
    return config


def server_args(family, model, smoke):
    args = [
        "/opt/rollout/bin/python",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--return-tokens-as-token-ids",
        "--enable-prefix-caching",
        "--logprobs-mode",
        "processed_logprobs",
        "--weight-transfer-config",
        '{"backend":"nccl"}',
        "--enable-auto-tool-choice",
        "--moe-backend",
        "triton",
        "--gpu-memory-utilization",
        "0.85",
        "--max-model-len",
        "8192" if smoke else "16384",
    ]
    if family == "inkling":
        return args + [
            "--tensor-parallel-size",
            "2",
            "--quantization",
            "inkling2",
            "--tool-call-parser",
            "inkling",
            "--reasoning-parser",
            "inkling",
            "--enable-lora",
            "--max-loras",
            "2",
            "--max-cpu-loras",
            "4",
            "--max-lora-rank",
            "16",
            "--lora-target-modules",
            "qkvr",
            "wo_ud",
        ]
    return args + [
        "--config-format",
        "hf",
        "--load-format",
        "hf",
        "--tokenizer-mode",
        "hf",
        "--tool-call-parser",
        "mistral",
    ]


def verify_engine_edit(run, decode, *, require_working_notes_header=True):
    def words(text):
        return " ".join(re.findall(r"\w+", text.casefold()))

    for path in sorted((run / "edit-captures").glob("*.json")):
        record = json.loads(path.read_text())
        before = words(decode(record["before_prompt_ids"]))
        after = words(decode(record["after_prompt_ids"]))
        notes = words(record["notes"])
        if require_working_notes_header and (not notes or "your working notes " + notes not in after):
            continue
        for passage in record["evidence"]:
            tokens = words(passage).split()
            for start in range(len(tokens) - 4):
                phrase = " ".join(tokens[start : start + 5])
                if phrase in before and phrase not in after:
                    proof = {"capture": path.name, "retained_notes": record["notes"], "removed_evidence": phrase}
                    (run / "verified-edit.json").write_text(json.dumps(proof, indent=2))
                    return
    raise RuntimeError(
        "Smoke inconclusive: captured engine prompts did not demonstrate both retained notes and dropped evidence"
    )


def verify_run(run, smoke):
    training = run / "training"
    states = sorted(training.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[-1]))
    if not states:
        raise RuntimeError("No complete trainer checkpoint")
    state = json.loads(states[-1].read_text())
    history = state["log_history"]
    if not history or state["global_step"] < (2 if smoke else 1):
        raise RuntimeError("Incomplete trainer history")
    # PEFT initializes the LoRA B matrices to zero in both recipes.
    changed = False
    for path in states[-1].parent.rglob("adapter_model*.safetensors"):
        with safe_open(path, framework="pt", device="cpu") as weights:
            tensor_names = weights.keys()
            for key in tensor_names:
                if ".lora_B." in key:
                    matrix = weights.get_tensor(key)
                    if not torch.isfinite(matrix).all():
                        raise RuntimeError(f"Nonfinite adapter weight {key}")
                    changed |= bool(torch.count_nonzero(matrix))
    trace_count = sum(pq.ParquetFile(p).metadata.num_rows for p in (training / "completions").rglob("*.parquet"))
    if not trace_count:
        raise RuntimeError("No rollout traces")
    for row in history:
        for name, value in row.items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise RuntimeError(f"Nonfinite metric {name} at step {row.get('step')}")
    grads = [row["grad_norm"] for row in history if "grad_norm" in row]
    reads = [value for row in history for name, value in row.items() if name.endswith("episode/post_edit_captures")]
    summary = {
        "step": state["global_step"],
        "peak_grad_norm": max(grads, default=0),
        "peak_mean_post_edit_captures": max(reads, default=0),
        "checkpoint": str(states[-1].parent),
        "trace_count": trace_count,
        "adapter_changed": changed,
    }
    (run / "metrics.json").write_text(json.dumps(summary, indent=2))
    logging.info("%s", summary)
    if not changed:
        raise RuntimeError("Checkpoint contains no updated LoRA B weights")
    if smoke and (not max(grads, default=0) > 0 or not max(reads, default=0) > 0):
        raise RuntimeError(
            "Smoke inconclusive: need a nonzero gradient and a sampled turn after a model-authored edit"
        )


def main(family, mode, run):
    run.mkdir(parents=True, exist_ok=False)
    smoke = mode == "smoke"
    logging.info("Run directory %s", run)
    data_rev = HfApi().dataset_info(DATASET).sha
    model_rev = HfApi().model_info(MODELS[family]).sha
    manifest = {"dataset": DATASET, "dataset_revision": data_rev, "model": MODELS[family], "model_revision": model_rev}
    (run / "sources.json").write_text(json.dumps(manifest, indent=2))
    rows = load_dataset(DATASET, revision=data_rev, split="train", streaming=True)
    build_corpus(rows, run / "data", 32 if smoke else 3200)  # 5% held out: 3,040 training seeds
    model = snapshot_download(
        MODELS[family],
        revision=model_rev,
        ignore_patterns=["consolidated*.safetensors"] if family == "ministral" else None,
    )
    config = make_config(family, model, run, smoke)
    recipe = run / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(config, sort_keys=False))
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
                "tests/cpu/environments/test_openresearcher_clm.py",
                "tests/cpu/grpo/test_openresearcher_clm_rows.py",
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
            server_args(family, model, smoke), cwd="/tmp", env=server_env, stdout=log, stderr=subprocess.STDOUT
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
                    "examples.grpo.environmental.openresearcher.train",
                    str(recipe),
                ],
                check=True,
                env=dict(shared, CUDA_VISIBLE_DEVICES=",".join(devices[:ntrain])),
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
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
