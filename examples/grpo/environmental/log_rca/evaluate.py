"""Evaluate base or trained Track 1 (Logs + Code) checkpoints on the held-out OOD dev set (ops-lite + LogDx-CI)."""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

import torch
from huggingface_hub import HfApi, snapshot_download

from examples.grpo.environmental.log_rca.datasets import build_pilot_split
from examples.grpo.environmental.log_rca.environment import create_environment
from examples.grpo.environmental.log_rca.job import ROLLOUT_MAX_TOKENS, _server_args, resolve_context_budget_kwargs
from examples.grpo.environmental.openresearcher.job import MODELS
from halo.entrypoints.generic_env_eval import run_generic_env_eval
from halo.environments.registry import register_environment

EVAL_ADAPTER_NAME = "eval-adapter"


def build_eval_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate overall and per-source dev-set metrics from Halo's ``results.json`` payload."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        source = str(row.get("group") or "unknown")
        dataset_family = source.split(":", 1)[0]
        buckets["overall"].append(row)
        buckets[f"dataset:{dataset_family}"].append(row)
        buckets[source].append(row)

    summary: dict[str, Any] = {}
    for bucket, rows in sorted(buckets.items()):
        samples = [sample for row in rows for sample in row.get("samples", [])]
        valid = [s for s in samples if s.get("generation_error") is None and s.get("reward") is not None]
        rewards = [float(s["reward"]) for s in valid]
        successes = [bool(s.get("success")) for s in valid]
        generations = [float((s.get("stats") or {}).get("generations", 0)) for s in valid]
        tool_calls = [float((s.get("stats") or {}).get("tool_calls", 0)) for s in valid]
        completion_tokens = [float((s.get("stats") or {}).get("completion_tokens", 0)) for s in valid]
        length_capped = [bool((s.get("stats") or {}).get("length_capped", False)) for s in valid]
        n_valid = len(valid)
        summary[bucket] = {
            "examples": len(rows),
            "samples": len(samples),
            "valid_samples": n_valid,
            "generation_errors": len(samples) - n_valid,
            "mean_reward": round(sum(rewards) / n_valid, 4) if n_valid else 0.0,
            "success_rate": round(sum(successes) / n_valid, 4) if n_valid else 0.0,
            "mean_generations": round(sum(generations) / n_valid, 2) if n_valid else 0.0,
            "mean_tool_calls": round(sum(tool_calls) / n_valid, 2) if n_valid else 0.0,
            "mean_completion_tokens": round(sum(completion_tokens) / n_valid, 1) if n_valid else 0.0,
            "length_capped_rate": round(sum(length_capped) / n_valid, 4) if n_valid else 0.0,
        }
    return summary


def build_eval_namespace(
    *,
    dataset_path: Path,
    cases_dir: Path,
    served_model: str,
    family: str,
    output_path: Path,
    trajectories_path: Path,
    context_mode: str = "rewrite_context",
    num_examples: int = 0,
    num_samples: int = 1,
    max_workers: int = 32,
    max_turns: int = 50,
    base_url: str = "http://127.0.0.1:8000/v1",
) -> argparse.Namespace:
    """Build the ``argparse.Namespace`` consumed by ``halo.entrypoints.generic_env_eval.run_generic_env_eval``."""
    return argparse.Namespace(
        env_type="log_rca_clm",
        training_config=None,
        dataset=str(dataset_path),
        config=None,
        split="train",
        prompt_field="question",
        answer_field="answer",
        context_fields=["case_id", "task_kind"],
        group_by="source",
        id_field="qid",
        env_kwargs=json.dumps(
            {
                "cases_dir": str(cases_dir),
                "context_mode": context_mode,
                "prompt_for_edit": False,
                "tool_success_reward": 0.0,
                "tool_error_penalty": 0.0,
                **resolve_context_budget_kwargs(family, context_mode),
            }
        ),
        base_url=base_url,
        api_key="EMPTY",
        model=served_model,
        num_examples=num_examples,
        num_samples=num_samples,
        success_threshold=1.0,
        max_turns=max_turns,
        temperature=0.7,
        top_p=0.95,
        max_tokens=ROLLOUT_MAX_TOKENS[family],
        request_timeout=240.0,
        max_workers=max_workers,
        output_path=str(output_path),
        save_trajectories=str(trajectories_path),
        trajectory_dir=None,
    )


def _prepare_served_artifact(
    family: str, base_model: str, checkpoint: Path | None, work_dir: Path
) -> tuple[str, Path | None]:
    """Return ``(vllm_model_path, inkling_engine_adapter_dir)`` for serving base or trained checkpoints."""
    if checkpoint is None:
        return base_model, None
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint}")
    if family == "inkling":
        adapter_out = work_dir / "engine_adapter"
        if adapter_out.exists():
            shutil.rmtree(adapter_out)
        subprocess.run(
            [
                sys.executable,
                "scripts/after_training/export_engine_adapter.py",
                "--adapter_dir",
                str(checkpoint),
                "--output_dir",
                str(adapter_out),
            ],
            check=True,
        )
        return base_model, adapter_out

    if not (checkpoint / "adapter_config.json").is_file():
        if not (checkpoint / "config.json").is_file():
            raise FileNotFoundError(
                f"{checkpoint} holds neither a LoRA adapter (adapter_config.json) nor a full model (config.json); "
                "pass a complete checkpoint-<step> directory."
            )
        return str(checkpoint), None
    merged_out = work_dir / "merged_model"
    if merged_out.exists():
        shutil.rmtree(merged_out)
    subprocess.run(
        [
            sys.executable,
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(checkpoint),
            "--output_dir",
            str(merged_out),
            "--streaming",
        ],
        check=True,
    )
    return str(merged_out), None


def _load_vllm_adapter(
    adapter_dir: Path, lora_name: str = EVAL_ADAPTER_NAME, *, base_url: str = "http://127.0.0.1:8000/v1"
) -> None:
    root = base_url.rstrip("/")
    load_url = f"{root}/load_lora_adapter" if root.endswith("/v1") else f"{root}/v1/load_lora_adapter"
    payload = json.dumps({"lora_name": lora_name, "lora_path": str(adapter_dir)}).encode("utf-8")
    request = Request(
        load_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=120) as response:
        if response.status != 200:
            raise RuntimeError(f"Failed to load adapter {adapter_dir}: HTTP {response.status}")


def _wait_for_server_health(base_url: str, *, timeout_seconds: float = 780.0) -> None:
    root = base_url.rstrip("/")
    health_url = f"{root[:-3]}/health" if root.endswith("/v1") else f"{root}/health"
    deadline = time.monotonic() + timeout_seconds
    while True:
        if time.monotonic() > deadline:
            raise RuntimeError(f"Eval vLLM server at {health_url} failed readiness within {timeout_seconds:.0f}s")
        try:
            with urlopen(health_url, timeout=3):
                return
        except (URLError, TimeoutError):
            time.sleep(2)


def prepare_eval(
    family: str,
    run: Path,
    checkpoint: Path | None = None,
    *,
    context_mode: str = "rewrite_context",
    num_examples: int = 0,
    num_samples: int = 1,
    work_dir: Path | None = None,
    dataset_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Stage eval split, snapshot base model, prepare merged/adapter artifact, and write ``sources.json``."""
    run.mkdir(parents=True, exist_ok=False)
    resolved_work = work_dir or (Path("/tmp/log_rca_eval") / run.name)
    data_dir = resolved_work / "data"
    shared_dataset_cache = dataset_cache_dir or (run.parent / "_dataset_cache" if run.parent.is_dir() else None)
    split_manifest = build_pilot_split(data_dir, smoke=False, hf_cache_dir=shared_dataset_cache)
    model_rev = HfApi().model_info(MODELS[family]).sha
    base_model = snapshot_download(
        MODELS[family],
        revision=model_rev,
        ignore_patterns=["consolidated*.safetensors"] if family == "ministral" else None,
    )
    served_path, inkling_adapter = _prepare_served_artifact(family, base_model, checkpoint, resolved_work)
    served_model_name = EVAL_ADAPTER_NAME if inkling_adapter is not None else served_path
    metadata = {
        "family": family,
        "base_model": MODELS[family],
        "model_revision": model_rev,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "context_mode": context_mode,
        "num_examples": num_examples,
        "num_samples": num_samples,
        "data_dir": str(data_dir),
        "served_path": served_path,
        "served_model_name": served_model_name,
        "inkling_adapter": str(inkling_adapter) if inkling_adapter is not None else None,
        "split": split_manifest,
    }
    (run / "sources.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _finalize_eval_summary(results_path: Path, run: Path) -> None:
    raw_results = json.loads(results_path.read_text(encoding="utf-8"))
    rows = raw_results["results"] if isinstance(raw_results, dict) and "results" in raw_results else raw_results
    summary = build_eval_summary(rows)
    (run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Dev-set summary: %s", json.dumps(summary.get("overall", {})))


def main(
    family: str,
    run: Path,
    checkpoint: Path | None = None,
    *,
    context_mode: str = "rewrite_context",
    num_examples: int = 0,
    num_samples: int = 1,
    max_workers: int = 32,
    max_turns: int = 50,
    work_dir: Path | None = None,
    dataset_cache_dir: Path | None = None,
    base_url: str | None = None,
    served_model: str | None = None,
    prepare_only: bool = False,
) -> None:
    logging.info(
        "Eval directory %s (family=%s, checkpoint=%s, num_examples=%s, num_samples=%s, base_url=%s, prepare_only=%s)",
        run,
        family,
        checkpoint,
        num_examples,
        num_samples,
        base_url,
        prepare_only,
    )

    sources_path = run / "sources.json"
    if base_url is not None and sources_path.is_file():
        metadata = json.loads(sources_path.read_text(encoding="utf-8"))
    else:
        metadata = prepare_eval(
            family,
            run,
            checkpoint,
            context_mode=context_mode,
            num_examples=num_examples,
            num_samples=num_samples,
            work_dir=work_dir,
            dataset_cache_dir=dataset_cache_dir,
        )
    if prepare_only:
        logging.info("Prepared eval artifacts in %s (served_path=%s)", run, metadata["served_path"])
        return

    data_dir = Path(metadata["data_dir"])
    served_path = str(metadata["served_path"])
    inkling_adapter = Path(metadata["inkling_adapter"]) if metadata.get("inkling_adapter") else None
    served_model_name = served_model or str(metadata["served_model_name"])
    results_path = run / "results.json"
    trajectories_path = run / "trajectories.jsonl"
    register_environment("log_rca_clm", create_environment)

    if base_url is not None:
        _wait_for_server_health(base_url)
        if inkling_adapter is not None:
            _load_vllm_adapter(inkling_adapter, base_url=base_url)
        eval_args = build_eval_namespace(
            dataset_path=data_dir / "eval.jsonl",
            cases_dir=data_dir / "cases",
            served_model=served_model_name,
            family=family,
            output_path=results_path,
            trajectories_path=trajectories_path,
            context_mode=context_mode,
            num_examples=num_examples,
            num_samples=num_samples,
            max_workers=max_workers,
            max_turns=max_turns,
            base_url=base_url,
        )
        run_generic_env_eval(eval_args)
        _finalize_eval_summary(results_path, run)
        return

    nserve = 2 if family == "inkling" else 1
    devices = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d]
    if len(devices) < nserve:
        devices = [str(i) for i in range(torch.cuda.device_count())]
    if len(devices) < nserve:
        raise RuntimeError(f"Expected at least {nserve} visible GPUs for {family} eval, found {devices}")

    server_env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(devices[:nserve]),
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
            _server_args(family, served_path), cwd="/tmp", env=server_env, stdout=log, stderr=subprocess.STDOUT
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
                    raise RuntimeError("Eval vLLM server failed readiness. See vllm.log")
                try:
                    with urlopen("http://127.0.0.1:8000/health", timeout=3):
                        break
                except (URLError, TimeoutError):
                    time.sleep(2)
            if inkling_adapter is not None:
                _load_vllm_adapter(inkling_adapter)
            eval_args = build_eval_namespace(
                dataset_path=data_dir / "eval.jsonl",
                cases_dir=data_dir / "cases",
                served_model=served_model_name,
                family=family,
                output_path=results_path,
                trajectories_path=trajectories_path,
                context_mode=context_mode,
                num_examples=num_examples,
                num_samples=num_samples,
                max_workers=max_workers,
                max_turns=max_turns,
            )
            run_generic_env_eval(eval_args)
        finally:
            gpu_monitor.terminate()
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()

    _finalize_eval_summary(results_path, run)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Evaluate Track 1 log/RCA model on the held-out OOD dev set.")
    parser.add_argument("family", choices=("ministral", "inkling"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--context-mode", default="rewrite_context")
    parser.add_argument("--num-examples", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=32)
    parser.add_argument("--max-turns", type=int, default=50)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--dataset-cache-dir", type=Path, default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--served-model", default=None)
    parser.add_argument("--prepare-only", action="store_true")
    cli = parser.parse_args()
    main(
        cli.family,
        cli.run,
        cli.checkpoint,
        context_mode=cli.context_mode,
        num_examples=cli.num_examples,
        num_samples=cli.num_samples,
        max_workers=cli.max_workers,
        max_turns=cli.max_turns,
        work_dir=cli.work_dir,
        dataset_cache_dir=cli.dataset_cache_dir,
        base_url=cli.base_url,
        served_model=cli.served_model,
        prepare_only=cli.prepare_only,
    )
