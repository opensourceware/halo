"""Run Track 1 (Logs + Code) editable-context GRPO (single-container Modal or prepare-only for AWS Docker)."""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import torch
import yaml
from datasets import Dataset, DatasetDict
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer

from examples.grpo.environmental.log_rca.datasets import build_pilot_split
from examples.grpo.environmental.log_rca.games import build_games_split
from examples.grpo.environmental.openresearcher.job import (
    INKLING_RECIPE,
    MODELS,
    verify_engine_edit,
    verify_run,
)

MAX_MODEL_LEN = {"ministral": 16384, "inkling": 32768}
ROLLOUT_MAX_TOKENS = {"ministral": 768, "inkling": 2048}
LORA_LEARNING_RATE = 2e-5
FULL_FINETUNE_LEARNING_RATE = 5e-7
DOMAINS = ("log_rca", "games")
# A game needs only its latest board, so the games domain serves and trains a smaller window.
GAMES_MAX_MODEL_LEN = 8192


def resolve_context_budget_kwargs(family: str, context_mode: str) -> dict[str, int]:
    """The clm arm's ``context_budget_tokens``: the served window less one turn's output; no other arm takes one."""
    if context_mode != "clm":
        return {}
    return {"context_budget_tokens": MAX_MODEL_LEN[family] - ROLLOUT_MAX_TOKENS[family]}


def _server_args(family: str, model: str, *, tp_size: int | None = None) -> list[str]:
    """Build vLLM serving arguments tuned for high-concurrency multi-turn rollouts."""
    inkling = family == "inkling"
    resolved_tp = tp_size if tp_size is not None else (2 if inkling else 1)
    max_model_len = str(MAX_MODEL_LEN[family])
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
        "--max-model-len",
        max_model_len,
    ]
    if resolved_tp > 1:
        args.extend(["--tensor-parallel-size", str(resolved_tp)])
    if inkling:
        return args + [
            "--gpu-memory-utilization",
            "0.92",
            "--max-num-batched-tokens",
            "32768",
            "--max-num-seqs",
            "64",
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
        "--gpu-memory-utilization",
        "0.90",
        "--max-num-batched-tokens",
        "16384",
        "--max-num-seqs",
        "64",
        "--config-format",
        "hf",
        "--load-format",
        "hf",
        "--tokenizer-mode",
        "hf",
        "--tool-call-parser",
        "mistral",
    ]


TRAIN_EVAL_DIR = "train_eval"


def save_train_eval_dataset(data_dir: Path) -> Path:
    """Save ``train.jsonl`` and ``eval.jsonl`` as one ``save_to_disk`` dataset, which Halo reads as its train/test
    splits; it takes held-out rows only from a source's own test split."""
    out = data_dir / TRAIN_EVAL_DIR
    splits = {"train": "train.jsonl", "test": "eval.jsonl"}
    DatasetDict({split: Dataset.from_json(str(data_dir / name)) for split, name in splits.items()}).save_to_disk(out)
    return out


def make_config(
    family: str,
    model: str,
    run: Path,
    smoke: bool,
    context_mode: str = "rewrite_context",
    domain: str = "log_rca",
    max_steps: int | None = None,
    max_turns: int | None = None,
    data_dir: Path | None = None,
    adapter_dir: Path | None = None,
    eval_steps: int | None = None,
    report_to: str | None = None,
    ntrain: int | None = None,
    total_episodes: int | None = None,
    num_generations: int | None = None,
    steps_per_round: int = 1,
    offload_checkpoints: bool = True,
    zero3: bool = True,
    lora: bool = True,
    save_steps: int | None = None,
    attn_implementation: str | None = None,
    rollout_server_urls: Sequence[str] | None = None,
    rollout_group_port: int = 51216,
    rollout_group_host: str | None = None,
    rollout_sync_topology: str | None = None,
) -> dict:
    """Build the Halo environmental GRPO recipe for Track 1 clm training on the log/RCA or games domain."""
    inkling = family == "inkling"
    if domain not in DOMAINS:
        raise ValueError(f"Unsupported domain {domain!r}; supported domains: {DOMAINS}")
    if domain == "games" and context_mode != "clm":
        raise ValueError(f"The games domain runs only the clm arm, got context_mode={context_mode!r}")
    if inkling and not lora:
        raise ValueError(
            "Inkling-2-Small trains LoRA adapters only: frozen_quantized_experts keeps its packed experts frozen, so no "
            "gradient reaches them. Drop --full-finetune."
        )
    resolved_ntrain = ntrain if ntrain is not None else (4 if inkling else (1 if smoke else 2))
    # Train batch: default 8 generations/prompt (or caller override); smoke: 4 generations/prompt.
    resolved_num_generations = num_generations if num_generations is not None else (4 if smoke else 8)
    if resolved_num_generations < 2:
        raise ValueError(f"num_generations must be >= 2 for GRPO advantage grouping, got {resolved_num_generations}")
    resolved_total_episodes = (
        total_episodes
        if total_episodes is not None
        else (
            max(8, resolved_ntrain * resolved_num_generations)
            if smoke
            else max(32, resolved_ntrain * resolved_num_generations)
        )
    )
    if resolved_total_episodes < resolved_ntrain * resolved_num_generations:
        raise ValueError(
            f"total_episodes ({resolved_total_episodes}) must be at least ntrain * num_generations "
            f"({resolved_ntrain * resolved_num_generations})"
        )
    if resolved_total_episodes % resolved_ntrain != 0:
        raise ValueError(f"total_episodes ({resolved_total_episodes}) must be divisible by ntrain ({resolved_ntrain})")
    grad_accum = resolved_total_episodes // resolved_ntrain
    if grad_accum % resolved_num_generations != 0:
        raise ValueError(
            f"Per-rank trajectories ({grad_accum}) must be divisible by num_generations ({resolved_num_generations}); "
            f"environmental GRPO groups advantages per rank."
        )
    if steps_per_round < 1:
        raise ValueError(f"steps_per_round must be >= 1, got {steps_per_round}")
    if max_turns is not None and max_turns < 1:
        raise ValueError(f"max_turns must be >= 1, got {max_turns}")
    resolved_max_turns = max_turns if max_turns is not None else ((25 if inkling else 45) if smoke else 50)
    # One rollout round feeds steps_per_round optimizer steps, each over a disjoint grad_accum slice of it.
    steps_per_generation = grad_accum * steps_per_round
    per_rank_concurrency = steps_per_generation
    resolved_data = data_dir or (run / "data")
    resolved_report_to = (
        report_to if report_to is not None else ("wandb" if os.environ.get("WANDB_API_KEY") else "tensorboard")
    )

    if inkling:
        if resolved_ntrain < 2:
            raise ValueError("Inkling-2-Small requires expert_parallel_size >= 2 (frozen_quantized_experts).")
        config = yaml.safe_load(INKLING_RECIPE.read_text())
        config["expert_parallel_size"] = resolved_ntrain
        config["rollout_adapter_dir"] = str(adapter_dir or (run / "adapters"))
        # Full 32k context per turn row: run dense per-row with host-offloaded reentrant GC so bins cannot spike >32k.
        config.pop("packed_microbatch_tokens", None)
        config["max_train_row_tokens"] = 32768
        config["gradient_checkpointing_kwargs"] = {"use_reentrant": True, "offload": True}
        config["loss_forward_importance_weights"] = steps_per_round == 1
    else:
        config = {
            "use_liger_kernel": False,
            "gradient_checkpointing_kwargs": {"use_reentrant": False, "offload": offload_checkpoints},
            "use_chunked_grpo_logprobs": True,
            # The loss forward only holds the round-start policy when the round feeds one optimizer step.
            "loss_forward_importance_weights": steps_per_round == 1,
            "max_train_row_tokens": 16384,
        }
        if lora:
            config.update(
                use_peft=True,
                lora_r=8,
                lora_alpha=16,
                lora_dropout=0.0,
                lora_target_modules=(
                    r".*language_model\.layers\.\d+\."
                    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
                ),
            )
        if resolved_ntrain > 1:
            config["fsdp_reshard_after_forward"] = zero3
        if attn_implementation:
            config["attn_implementation"] = attn_implementation

    resolved_max_steps = (2 if smoke else -1) if max_steps is None else max_steps
    config.pop("test_size", None)
    config.update(
        model_name_or_path=model,
        dataset=[str(resolved_data / "train.jsonl")],
        prompt_field="question",
        answer_field="answer",
        context_fields=["case_id", "task_kind"],
        max_prompt_length=1024,
        environment_type="log_rca_clm",
        # Empirically covers p95 of solved RCAEval+synthetic trajectories and matches OpenRCA 2.0's 50-turn target.
        max_turns=resolved_max_turns,
        environment_kwargs={
            "cases_dir": str(resolved_data / "cases"),
            "context_mode": context_mode,
            "prompt_for_edit": smoke,
            "audit_dir": str(run / "edit-captures") if smoke else None,
            "tool_success_reward": 0.0,
            "tool_error_penalty": 0.0,
            **resolve_context_budget_kwargs(family, context_mode),
        },
        train_on_sampled_tokens=True,
        rollout_max_tokens=ROLLOUT_MAX_TOKENS[family],
        rollout_max_episode_tokens=65536 if inkling else 32768,
        rollout_temperature=0.7,
        rollout_top_p=0.95,
        rollout_actor_budget=8 if smoke else 32,
        max_concurrent_rollouts=per_rank_concurrency,
        request_timeout=240.0,
        episode_timeout=1500.0,
        enable_prefetch=not smoke,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        steps_per_generation=steps_per_generation,
        num_generations=resolved_num_generations,
        learning_rate=LORA_LEARNING_RATE if lora else FULL_FINETUNE_LEARNING_RATE,
        beta=0.0,
        warmup_steps=0,
        loss_type="dapo",
        scale_rewards="batch",
        drop_degenerate_groups=True,
        max_steps=resolved_max_steps,
        num_train_epochs=1,
        logging_steps=1,
        logging_first_step=True,
        log_phase_times=True,
        output_dir=str(run / "training"),
        save_steps=save_steps or (2 if smoke else (resolved_max_steps if resolved_max_steps > 0 else 10)),
        save_only_model=smoke,
        save_completions=True,
        report_to=resolved_report_to,
        seed=42,
        data_seed=42,
        eval_strategy="no",
    )
    if domain == "games":
        environment_kwargs = config["environment_kwargs"]
        del environment_kwargs["cases_dir"]
        environment_kwargs["context_budget_tokens"] = GAMES_MAX_MODEL_LEN - ROLLOUT_MAX_TOKENS[family]
        config.update(
            max_train_row_tokens=GAMES_MAX_MODEL_LEN,
            answer_field=None,
            context_fields=["game_id", "seed", "board_sha", "task_kind"],
            max_prompt_length=2048,
            environment_type="textarena_games",
        )
    if rollout_server_urls:
        # Omit per-entry group_port so rollout_sync_topology='auto' can form a single broadcast NCCL group.
        server_configs = [
            {"url": url, **({"group_host": rollout_group_host} if rollout_group_host else {})}
            for url in rollout_server_urls
        ]
        config.pop("rollout_server_url", None)
        config["rollout_server_configs"] = server_configs
        config["rollout_group_port"] = rollout_group_port
        config["rollout_sync_topology"] = rollout_sync_topology or (
            "auto" if len(server_configs) >= 2 else "per_server"
        )
    if eval_steps is not None and eval_steps > 0 and not smoke:
        config.update(
            dataset=[str(resolved_data / TRAIN_EVAL_DIR)],
            eval_strategy="steps",
            eval_steps=eval_steps,
            eval_on_start=True,
            per_device_eval_batch_size=1,
            num_generations_eval=1,
            eval_rollout_batch_size=min(per_rank_concurrency, 16),
            dataloader_drop_last=False,
        )
    return config


def prepare_run(
    family: str,
    mode: str,
    run: Path,
    *,
    context_mode: str = "rewrite_context",
    domain: str = "log_rca",
    max_steps: int | None = None,
    max_turns: int | None = None,
    eval_steps: int | None = None,
    report_to: str | None = None,
    ntrain: int | None = None,
    total_episodes: int | None = None,
    num_generations: int | None = None,
    steps_per_round: int = 1,
    offload_checkpoints: bool = True,
    zero3: bool = True,
    lora: bool = True,
    save_steps: int | None = None,
    attn_implementation: str | None = None,
    data_dir: Path | None = None,
    adapter_dir: Path | None = None,
    dataset_cache_dir: Path | None = None,
    model_revision: str | None = None,
    rollout_server_urls: Sequence[str] | None = None,
    rollout_group_port: int = 51216,
    rollout_group_host: str | None = None,
    rollout_sync_topology: str | None = None,
) -> tuple[str, Path, dict]:
    """Stage dataset split, snapshot model weights, and write ``sources.json`` and ``recipe.yaml``."""
    run.mkdir(parents=True, exist_ok=False)
    smoke = mode == "smoke"
    local_data_dir = data_dir or (Path("/tmp/log_rca_data") / run.name)
    local_adapter_dir = adapter_dir or (Path("/tmp/log_rca_adapters") / run.name)
    shared_dataset_cache = dataset_cache_dir or (run.parent / "_dataset_cache" if run.parent.is_dir() else None)
    if domain == "games":
        split_manifest = build_games_split(local_data_dir)
    else:
        split_manifest = build_pilot_split(local_data_dir, smoke=smoke, hf_cache_dir=shared_dataset_cache)
    audit_data_dir = run / "data"
    audit_data_dir.mkdir(exist_ok=True)
    for meta_name in ("train.jsonl", "eval.jsonl", "split_manifest.json"):
        src_meta = local_data_dir / meta_name
        if src_meta.is_file():
            shutil.copy2(src_meta, audit_data_dir / meta_name)
    if eval_steps is not None and eval_steps > 0 and not smoke:
        save_train_eval_dataset(local_data_dir)
    resolved_rev = model_revision or HfApi().model_info(MODELS[family]).sha
    model = snapshot_download(
        MODELS[family],
        revision=resolved_rev,
        ignore_patterns=["consolidated*.safetensors"] if family == "ministral" else None,
    )
    sources = {
        "model": MODELS[family],
        "model_revision": resolved_rev,
        "model_path": model,
        "context_mode": context_mode,
        "domain": domain,
        "split": split_manifest,
    }
    (run / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    config = make_config(
        family,
        model,
        run,
        smoke,
        context_mode=context_mode,
        domain=domain,
        max_steps=max_steps,
        max_turns=max_turns,
        data_dir=local_data_dir,
        adapter_dir=local_adapter_dir,
        eval_steps=eval_steps,
        report_to=report_to,
        ntrain=ntrain,
        total_episodes=total_episodes,
        num_generations=num_generations,
        steps_per_round=steps_per_round,
        offload_checkpoints=offload_checkpoints,
        zero3=zero3,
        lora=lora,
        save_steps=save_steps,
        attn_implementation=attn_implementation,
        rollout_server_urls=rollout_server_urls,
        rollout_group_port=rollout_group_port,
        rollout_group_host=rollout_group_host,
        rollout_sync_topology=rollout_sync_topology,
    )
    recipe = run / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return model, recipe, sources


def main(
    family: str,
    mode: str,
    run: Path,
    context_mode: str = "rewrite_context",
    max_steps: int | None = None,
    eval_steps: int | None = None,
    train_gpus: int | None = None,
    serve_gpus: int | None = None,
    *,
    max_turns: int | None = None,
) -> None:
    smoke = mode == "smoke"
    inkling = family == "inkling"
    ntrain = train_gpus if train_gpus is not None else (4 if inkling else (1 if smoke else 2))
    nserve = serve_gpus if serve_gpus is not None else (2 if (inkling and smoke) else (4 if inkling else ntrain))
    logging.info(
        "Run directory %s (mode=%s, context_mode=%s, max_steps=%s, max_turns=%s, eval_steps=%s, ntrain=%d, nserve=%d)",
        run,
        mode,
        context_mode,
        max_steps,
        max_turns,
        eval_steps,
        ntrain,
        nserve,
    )
    # Stage case files and runtime LoRA adapters on local NVMe instead of network volume to avoid FUSE stalls.
    model, recipe, _ = prepare_run(
        family,
        mode,
        run,
        context_mode=context_mode,
        max_steps=max_steps,
        max_turns=max_turns,
        eval_steps=eval_steps,
        ntrain=ntrain,
    )

    expected_gpus = ntrain + nserve
    devices = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d]
    if len(devices) != expected_gpus:
        devices = [str(i) for i in range(torch.cuda.device_count())]
    if len(devices) < expected_gpus:
        raise RuntimeError(f"Expected {expected_gpus} visible GPUs (train={ntrain}, serve={nserve}), found {devices}")

    if smoke:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "tests/cpu/environments/test_log_rca_datasets.py",
                "tests/cpu/environments/test_log_rca_clm.py",
                "tests/cpu/environments/test_log_rca_eval.py",
                "tests/cpu/grpo/test_log_rca_clm_rows.py",
            ],
            check=True,
        )

    shared = dict(
        os.environ,
        NCCL_IB_DISABLE="1",
        NCCL_NET="Socket",
        NCCL_DEBUG="WARN",
        DIST_NCCL_TIMEOUT_MINUTES="35",
    )
    server_env = dict(
        shared,
        CUDA_VISIBLE_DEVICES=",".join(devices[ntrain : ntrain + nserve]),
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
        (run / "gpu_util.log").open("w") as gpu_log,
        subprocess.Popen(
            _server_args(family, model, tp_size=nserve),
            cwd="/tmp",
            env=server_env,
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as server,
        subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total",
                "--format=csv",
                "-l",
                "10",
            ],
            stdout=gpu_log,
            stderr=subprocess.DEVNULL,
        ) as gpu_monitor,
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
            gpu_monitor.terminate()
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()

    verify_run(run, smoke)
    if smoke:
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        verify_engine_edit(run, tokenizer.decode, require_working_notes_header=context_mode != "clm")


def _run_prepare_cli(argv: list[str]) -> None:
    """CLI entrypoint for ``--prepare-only`` used by multi-container AWS Docker launches."""
    parser = argparse.ArgumentParser(description="Stage Track 1 log/RCA dataset, model snapshot, and recipe.yaml.")
    parser.add_argument("--prepare-only", action="store_true", required=True)
    parser.add_argument("family", choices=("ministral", "inkling"))
    parser.add_argument("mode", choices=("smoke", "train"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--context-mode", default="rewrite_context")
    parser.add_argument("--domain", choices=DOMAINS, default="log_rca")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--eval-steps", type=int, default=None)
    parser.add_argument("--report-to", default=None)
    parser.add_argument("--ntrain", type=int, default=None)
    parser.add_argument("--total-episodes", type=int, default=None)
    parser.add_argument("--num-generations", type=int, default=None)
    parser.add_argument("--steps-per-round", type=int, default=1)
    parser.add_argument("--no-offload", dest="offload_checkpoints", action="store_false")
    parser.add_argument("--zero2", dest="zero3", action="store_false")
    parser.add_argument("--full-finetune", dest="lora", action="store_false")
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--dataset-cache-dir", type=Path, default=None)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--rollout-server-url", action="append", dest="rollout_server_urls", default=None)
    parser.add_argument("--rollout-group-port", type=int, default=51216)
    parser.add_argument("--rollout-group-host", default=None)
    parser.add_argument("--rollout-sync-topology", default=None)
    cli = parser.parse_args(argv)
    model, recipe, sources = prepare_run(
        cli.family,
        cli.mode,
        cli.run,
        context_mode=cli.context_mode,
        domain=cli.domain,
        max_steps=cli.max_steps,
        max_turns=cli.max_turns,
        eval_steps=cli.eval_steps,
        report_to=cli.report_to,
        ntrain=cli.ntrain,
        total_episodes=cli.total_episodes,
        num_generations=cli.num_generations,
        steps_per_round=cli.steps_per_round,
        offload_checkpoints=cli.offload_checkpoints,
        zero3=cli.zero3,
        lora=cli.lora,
        save_steps=cli.save_steps,
        attn_implementation=cli.attn_implementation,
        data_dir=cli.data_dir,
        adapter_dir=cli.adapter_dir,
        dataset_cache_dir=cli.dataset_cache_dir,
        model_revision=cli.model_revision,
        rollout_server_urls=cli.rollout_server_urls,
        rollout_group_port=cli.rollout_group_port,
        rollout_group_host=cli.rollout_group_host,
        rollout_sync_topology=cli.rollout_sync_topology,
    )
    logging.info("Prepared recipe %s (model=%s, rev=%s)", recipe, model, sources["model_revision"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if "--prepare-only" in sys.argv[1:]:
        _run_prepare_cli(sys.argv[1:])
    else:
        mode_arg = sys.argv[4] if len(sys.argv) > 4 else "rewrite_context"
        steps_arg = int(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] not in ("", "none", "None") else None
        eval_steps_arg = int(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6] not in ("", "none", "None") else None
        train_gpus_arg = int(sys.argv[7]) if len(sys.argv) > 7 and sys.argv[7] not in ("", "none", "None") else None
        serve_gpus_arg = int(sys.argv[8]) if len(sys.argv) > 8 and sys.argv[8] not in ("", "none", "None") else None
        main(
            sys.argv[1],
            sys.argv[2],
            Path(sys.argv[3]),
            context_mode=mode_arg,
            max_steps=steps_arg,
            eval_steps=eval_steps_arg,
            train_gpus=train_gpus_arg,
            serve_gpus=serve_gpus_arg,
        )
