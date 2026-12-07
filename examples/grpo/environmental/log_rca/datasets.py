"""Build Track 1 train/eval pilot splits with opaque, zero-leakage staged telemetry workspaces."""

import hashlib
import json
import os
import random
import shutil
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

RCAEVAL_DATASET = "phamquiluan/RCAEval"
OPSLITE_DATASET = "anon-ops/ops-lite"
LOGDX_CI_DATASET = "eyuansu71/logdx-ci"

# Input-only telemetry files exposed to the agent; ground-truth files are never staged.
RCAEVAL_INPUT_FILES = frozenset({"metrics.parquet", "logs.parquet", "traces.parquet"})
OPSLITE_INPUT_FILES = frozenset(
    {
        "normal_traces.parquet",
        "normal_metrics.parquet",
        "normal_metrics_histogram.parquet",
        "normal_metrics_sum.parquet",
        "normal_logs.parquet",
        "abnormal_traces.parquet",
        "abnormal_metrics.parquet",
        "abnormal_metrics_histogram.parquet",
        "abnormal_metrics_sum.parquet",
        "abnormal_logs.parquet",
    }
)
LOGDX_CI_INPUT_FILES = frozenset({"raw.log"})

_SYNTHETIC_SERVICES = (
    "api-gateway",
    "auth-service",
    "billing-worker",
    "cart-service",
    "checkout-service",
    "inventory-db",
    "order-service",
    "payment-router",
    "recommendation-engine",
    "search-indexer",
)
_SYNTHETIC_FAULTS = ("cpu", "mem", "delay", "loss", "disk")
_SYNTHETIC_CI_CATEGORIES = ("compile_error", "test_assertion", "dependency_missing", "permission_or_secret")
_SYNTHETIC_ENDPOINTS = ("/v1/orders", "/v1/checkout", "/v1/search", "/v1/payments", "/v1/inventory", "/v1/auth")


def opaque_case_id(source: str, raw_key: str) -> str:
    """Deterministic opaque directory name so ground truth never leaks through paths."""
    digest = hashlib.sha256(f"{source}:{raw_key}".encode()).hexdigest()[:12]
    return f"case_{digest}"


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def _describe_staged_files(case_dir: Path) -> str:
    entries = []
    for path in sorted(case_dir.iterdir()):
        if path.is_file():
            entries.append(f"- {path.name} ({_format_size(path.stat().st_size)})")
    return "\n".join(entries)


def stage_input_files(source_dir: Path, target_dir: Path, allowed_names: frozenset[str]) -> list[str]:
    """Copy or hardlink only ``allowed_names`` into ``target_dir``, refusing ground-truth leakage."""
    target_dir.mkdir(parents=True, exist_ok=True)
    staged: list[str] = []
    for name in sorted(allowed_names):
        src = source_dir / name
        if not src.is_file():
            continue
        dst = target_dir / name
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        staged.append(name)
    if not staged:
        raise ValueError(
            f"No allowed telemetry files found in {source_dir} (expected subset of {sorted(allowed_names)})"
        )
    return staged


def _rcaeval_question(case_dir: Path, system_name: str, suite: str) -> str:
    fault_hint = (
        "code-level fault id (f1, f2, f3, f4, or f5)"
        if suite.lower() == "re3"
        else "fault type (one of: cpu, mem, disk, delay, loss, socket)"
    )
    return (
        f"Investigate the microservice incident telemetry for system '{system_name}' in the incident directory.\n"
        f"Available files:\n{_describe_staged_files(case_dir)}\n\n"
        f"Identify the root-cause service and the {fault_hint}.\n"
        f"Use Python or file tools to inspect the files; do not dump whole files.\n"
        f'Respond with a single JSON object only: {{"service": "<service_name>", "fault": "<fault_type>"}}'
    )


def _opslite_question(case_dir: Path, system: str) -> str:
    return (
        f"Investigate the pre-failure (normal_*) and failure-window (abnormal_*) telemetry for system '{system}'.\n"
        f"Available files:\n{_describe_staged_files(case_dir)}\n\n"
        f"Identify all root-cause service(s) and injected chaos fault type(s).\n"
        f"Use Python to compare normal vs abnormal metrics, logs, and traces.\n"
        f'Respond with a single JSON object only: {{"services": ["<svc>"], "faults": ["<chaos_type>"]}}'
    )


def _logdx_ci_question(case_dir: Path, repo: str, workflow: str, job_name: str) -> str:
    return (
        f"Investigate the failing GitHub Actions CI build log for repo '{repo}' "
        f"(workflow: '{workflow}', job: '{job_name}').\n"
        f"Available files:\n{_describe_staged_files(case_dir)}\n\n"
        f"Locate the upstream root-cause failure category (e.g., compile_error, test_assertion, "
        f"dependency_missing, permission_or_secret, timeout, infra_error, config_error) and any relevant failing "
        f"source/test file path(s).\n"
        f'Respond with a single JSON object only: {{"category": "<failure_category>", "files": ["<path>"]}}'
    )


def build_rcaeval_rows_from_dir(
    rcaeval_root: Path,
    cases_out: Path,
    *,
    suites: Sequence[str] = ("RE2", "RE3"),
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Stage RCAEval telemetry under opaque IDs and build verifiable ``rca_single`` rows."""
    suite_set = {s.upper() for s in suites}
    table = pq.read_table(rcaeval_root / "cases.parquet")
    rows: list[dict[str, Any]] = []
    for record in table.to_pylist():
        suite = str(record["suite"]).upper()
        if suite not in suite_set:
            continue
        raw_case = str(record["case"])
        src_dir = rcaeval_root / raw_case
        if not src_dir.is_dir():
            continue
        cid = opaque_case_id("rcaeval", raw_case)
        dst_dir = cases_out / cid
        stage_input_files(src_dir, dst_dir, RCAEVAL_INPUT_FILES)
        answer_spec = {
            "task_kind": "rca_single",
            "service": str(record["root_cause_service"]),
            "fault": str(record["fault"]),
        }
        rows.append(
            {
                "qid": cid,
                "case_id": cid,
                "task_kind": "rca_single",
                "source": f"rcaeval:{suite}",
                "question": _rcaeval_question(dst_dir, str(record.get("system_name", record["system"])), suite),
                "answer": json.dumps(answer_spec, sort_keys=True),
            }
        )
        if limit is not None and len(rows) >= limit:
            break
    return rows


def build_opslite_rows_from_dir(
    opslite_root: Path,
    cases_out: Path,
    *,
    exclude_systems: Sequence[str] = ("ts",),
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Stage ops-lite (OpenRCA 2.0) input parquets for OOD eval, omitting all label/graph files."""
    excluded = {s.lower() for s in exclude_systems}
    manifest_lines = (opslite_root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    rows: list[dict[str, Any]] = []
    for line in manifest_lines:
        if not line.strip():
            continue
        record = json.loads(line)
        system = str(record["system"])
        if system.lower() in excluded:
            continue
        raw_name = str(record["name"])
        src_dir = opslite_root / "cases" / raw_name
        if not src_dir.is_dir():
            continue
        cid = opaque_case_id("ops-lite", raw_name)
        dst_dir = cases_out / cid
        stage_input_files(src_dir, dst_dir, OPSLITE_INPUT_FILES)
        answer_spec = {
            "task_kind": "rca_multi",
            "services": list(record["root_services"]),
            "optional_services": list(record.get("optional_services", [])),
            "faults": list(record.get("chaos_types", [])),
        }
        rows.append(
            {
                "qid": cid,
                "case_id": cid,
                "task_kind": "rca_multi",
                "source": f"ops-lite:{system}",
                "question": _opslite_question(dst_dir, system),
                "answer": json.dumps(answer_spec, sort_keys=True),
            }
        )
        if limit is not None and len(rows) >= limit:
            break
    return rows


def build_logdx_ci_rows_from_dir(
    logdx_root: Path,
    cases_out: Path,
    *,
    splits: Sequence[str] = ("v2_holdout", "holdout"),
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Stage LogDx-CI raw build logs while keeping ``ground_truth.json`` strictly in ``answer``."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for split in splits:
        meta_path = logdx_root / "metadata" / f"{split}.jsonl"
        if not meta_path.is_file():
            continue
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            raw_case_id = str(record["case_id"])
            if raw_case_id in seen:
                continue
            src_dir = logdx_root / str(record["case_dir"])
            if not (src_dir / "raw.log").is_file():
                continue
            gt_path = src_dir / "ground_truth.json"
            gt = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.is_file() else {}
            cid = opaque_case_id("logdx-ci", raw_case_id)
            dst_dir = cases_out / cid
            stage_input_files(src_dir, dst_dir, LOGDX_CI_INPUT_FILES)
            seen.add(raw_case_id)
            answer_spec = {
                "task_kind": "ci_log",
                "category": str(record.get("root_cause_category") or record["failure_category"]),
                "relevant_files": list(gt.get("relevant_files", [])),
            }
            rows.append(
                {
                    "qid": cid,
                    "case_id": cid,
                    "task_kind": "ci_log",
                    "source": f"logdx-ci:{split}",
                    "question": _logdx_ci_question(
                        dst_dir,
                        str(record.get("repo", "unknown")),
                        str(record.get("workflow_name", "CI")),
                        str(record.get("job_name", "build")),
                    ),
                    "answer": json.dumps(answer_spec, sort_keys=True),
                }
            )
            if limit is not None and len(rows) >= limit:
                return rows
    return rows


def _write_synthetic_rca_case(rng: random.Random, case_dir: Path, num_lines: int) -> tuple[str, dict[str, Any]]:
    case_dir.mkdir(parents=True, exist_ok=True)
    services = rng.sample(_SYNTHETIC_SERVICES, 6)
    root_svc = rng.choice(services)
    fault = rng.choice(_SYNTHETIC_FAULTS)
    downstream = [s for s in services if s != root_svc][:2]
    base_ts = 1_730_000_000 + rng.randint(0, 500_000)
    inject_idx = num_lines // 2

    fault_messages = {
        "cpu": "worker loop stalled: cpu_throttle_pct=99.4 runqueue_depth=48",
        "mem": "OutOfMemoryError: heap allocation failed rss_mb=7980 limit_mb=8192",
        "delay": "socket read deadline exceeded after 4820ms waiting on upstream",
        "loss": "tcp retransmit burst packet_drop_rate=0.42 peer_reset=true",
        "disk": "ENOSPC: write failed on /var/lib/data/wal.segment io_wait_ms=940",
    }

    log_lines: list[str] = []
    metric_lines = ["timestamp,service,cpu_pct,mem_mb,latency_ms,error_rate,disk_io_ms"]
    for i in range(num_lines):
        ts = base_ts + i
        svc = rng.choice(services)
        is_fault_window = i >= inject_idx
        if is_fault_window and svc == root_svc and rng.random() < 0.35:
            level, msg = "ERROR", fault_messages[fault]
        elif is_fault_window and svc in downstream and rng.random() < 0.12:
            level, msg = "WARN", f"upstream call to {root_svc} degraded status=503"
        else:
            level = "INFO"
            endpoint = rng.choice(_SYNTHETIC_ENDPOINTS)
            msg = f"handled {endpoint} status=200 duration_ms={rng.randint(4, 42)} req_id=r{i:06d}"
        log_lines.append(json.dumps({"ts": ts, "service": svc, "level": level, "msg": msg}))

        if i % 10 == 0:
            for msvc in services:
                cpu = round(rng.uniform(12.0, 34.0), 2)
                mem = round(rng.uniform(420.0, 900.0), 1)
                lat = round(rng.uniform(8.0, 35.0), 2)
                err = round(rng.uniform(0.0, 0.005), 4)
                dio = round(rng.uniform(1.0, 6.0), 2)
                if is_fault_window and msvc == root_svc:
                    if fault == "cpu":
                        cpu = round(rng.uniform(93.0, 99.8), 2)
                    elif fault == "mem":
                        mem = round(rng.uniform(7400.0, 8150.0), 1)
                    elif fault == "delay":
                        lat = round(rng.uniform(1800.0, 4900.0), 2)
                    elif fault == "loss":
                        err = round(rng.uniform(0.28, 0.55), 4)
                    elif fault == "disk":
                        dio = round(rng.uniform(450.0, 980.0), 2)
                metric_lines.append(f"{ts},{msvc},{cpu},{mem},{lat},{err},{dio}")

    (case_dir / "service_logs.jsonl").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    (case_dir / "metrics.csv").write_text("\n".join(metric_lines) + "\n", encoding="utf-8")
    question = (
        f"Investigate the incident logs and metrics in the incident directory.\n"
        f"Available files:\n{_describe_staged_files(case_dir)}\n\n"
        f"Identify the root-cause service and fault type (one of: cpu, mem, disk, delay, loss).\n"
        f"Use Python or search tools to analyze the files; do not dump entire files.\n"
        f'Respond with a single JSON object only: {{"service": "<service_name>", "fault": "<fault_type>"}}'
    )
    return question, {"task_kind": "rca_single", "service": root_svc, "fault": fault}


def _write_synthetic_ci_case(rng: random.Random, case_dir: Path, num_lines: int) -> tuple[str, dict[str, Any]]:
    case_dir.mkdir(parents=True, exist_ok=True)
    category = rng.choice(_SYNTHETIC_CI_CATEGORIES)
    target_file = f"src/{rng.choice(['core', 'net', 'parser', 'sched'])}/{rng.choice(['engine', 'loader', 'router', 'cache'])}.py"
    error_lines = {
        "compile_error": f"SyntaxError: invalid syntax in {target_file}, line {rng.randint(18, 240)}",
        "test_assertion": f"FAILED {target_file}::test_roundtrip - AssertionError: expected 42 != 41",
        "dependency_missing": f"ModuleNotFoundError: No module named 'fast_codec' imported from {target_file}",
        "permission_or_secret": f"PermissionError: [Errno 13] Permission denied accessing /work/{target_file}",
    }
    fail_pos = rng.randint(num_lines // 3, (num_lines * 3) // 4)
    lines: list[str] = []
    for i in range(num_lines):
        if i == fail_pos:
            lines.append(f"[STEP build] ERROR {error_lines[category]}")
        elif i % 25 == 0:
            lines.append(f"[STEP setup] Downloading cached wheel shard-{i:04d}.whl (100%)")
        else:
            lines.append(
                f"[STEP test] PASSED tests/unit/test_mod_{i % 60:02d}.py::test_case_{i} (0.{rng.randint(1, 9)}s)"
            )
    lines.append("[STEP summary] Process completed with exit code 1.")
    (case_dir / "raw.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    question = (
        f"Investigate the failing CI/CD build log in the incident directory.\n"
        f"Available files:\n{_describe_staged_files(case_dir)}\n\n"
        f"Find the root-cause failure category (one of: compile_error, test_assertion, dependency_missing, "
        f"permission_or_secret) and the failing file path.\n"
        f'Respond with a single JSON object only: {{"category": "<failure_category>", "files": ["<path>"]}}'
    )
    return question, {"task_kind": "ci_log", "category": category, "relevant_files": [target_file]}


def _write_synthetic_query_case(rng: random.Random, case_dir: Path, num_lines: int) -> tuple[str, dict[str, Any]]:
    case_dir.mkdir(parents=True, exist_ok=True)
    base_ts = 1_731_000_000 + rng.randint(0, 500_000)
    services = rng.sample(_SYNTHETIC_SERVICES, 5)
    noisy_service = rng.choice(services)
    target_status = rng.choice((500, 502, 503, 504))
    counts: dict[str, int] = dict.fromkeys(services, 0)
    first_ts: int | None = None
    lines: list[str] = []

    for i in range(num_lines):
        ts = base_ts + i
        svc = rng.choice(services)
        endpoint = rng.choice(_SYNTHETIC_ENDPOINTS)
        if svc == noisy_service and rng.random() < 0.22 or rng.random() < 0.03:
            status = target_status
        else:
            status = rng.choice((200, 200, 200, 201, 204, 404))
        if status == target_status:
            counts[svc] += 1
            if first_ts is None:
                first_ts = ts
        latency = rng.randint(5, 180)
        lines.append(f"ts={ts} service={svc} endpoint={endpoint} status={status} latency_ms={latency}")

    # Guarantee a unique strict maximum so the ground-truth answer is unambiguous.
    winner = max(counts, key=lambda s: (counts[s], s))
    second = max(v for k, v in counts.items() if k != winner)
    if counts[winner] <= second:
        extra_ts = base_ts + num_lines
        lines.append(f"ts={extra_ts} service={winner} endpoint=/v1/orders status={target_status} latency_ms=99")
        counts[winner] += 1
        if first_ts is None:
            first_ts = extra_ts

    (case_dir / "access.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    question = (
        f"Analyze the Splunk-style key=value log file in the incident directory.\n"
        f"Available files:\n{_describe_staged_files(case_dir)}\n\n"
        f"Compute (1) which service produced the most HTTP {target_status} responses, "
        f"(2) the exact total number of HTTP {target_status} responses from that service, and "
        f"(3) the earliest Unix timestamp (`ts`) of any HTTP {target_status} response across all services.\n"
        f'Respond with a single JSON object only: {{"top_service": "<name>", "error_count": <int>, "first_ts": <int>}}'
    )
    expected = {
        "task_kind": "log_query",
        "expected": {"top_service": winner, "error_count": counts[winner], "first_ts": first_ts},
    }
    return question, expected


def build_synthetic_log_cases(
    cases_out: Path,
    count: int,
    *,
    seed: int = 42,
    lines_per_case: int = 4000,
    split_tag: str = "synthetic",
) -> list[dict[str, Any]]:
    """Generate deterministic multi-file log investigation cases with exact programmatic ground truth."""
    rng = random.Random(seed)
    builders = (_write_synthetic_rca_case, _write_synthetic_ci_case, _write_synthetic_query_case)
    rows: list[dict[str, Any]] = []
    for index in range(count):
        builder = builders[index % len(builders)]
        cid = opaque_case_id(split_tag, f"{seed}:{index}")
        case_dir = cases_out / cid
        question, answer_spec = builder(rng, case_dir, lines_per_case)
        rows.append(
            {
                "qid": cid,
                "case_id": cid,
                "task_kind": answer_spec["task_kind"],
                "source": split_tag,
                "question": question,
                "answer": json.dumps(answer_spec, sort_keys=True),
            }
        )
    return rows


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    items = list(rows)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in items), encoding="utf-8")
    return len(items)


def _download_rcaeval(cache_dir: Path, suites: Sequence[str], revision: str) -> Path:
    patterns = ["cases.parquet"]
    for suite in suites:
        prefix = suite.lower()
        for name in RCAEVAL_INPUT_FILES:
            patterns.append(f"{prefix}*/{name}")
    return Path(
        snapshot_download(
            repo_id=RCAEVAL_DATASET,
            repo_type="dataset",
            revision=revision,
            local_dir=str(cache_dir / "rcaeval"),
            allow_patterns=patterns,
        )
    )


def _download_opslite(cache_dir: Path, revision: str, exclude_systems: Sequence[str], limit: int | None) -> Path:
    root = cache_dir / "ops-lite"
    root.mkdir(parents=True, exist_ok=True)
    hf_hub_download(
        repo_id=OPSLITE_DATASET,
        repo_type="dataset",
        revision=revision,
        filename="manifest.jsonl",
        local_dir=str(root),
    )
    excluded = {s.lower() for s in exclude_systems}
    selected: list[str] = []
    for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if str(record["system"]).lower() in excluded:
            continue
        selected.append(str(record["name"]))
        if limit is not None and len(selected) >= limit:
            break
    patterns = [f"cases/{name}/{fname}" for name in selected for fname in OPSLITE_INPUT_FILES]
    snapshot_download(
        repo_id=OPSLITE_DATASET,
        repo_type="dataset",
        revision=revision,
        local_dir=str(root),
        allow_patterns=patterns,
    )
    return root


def _download_logdx_ci(cache_dir: Path, revision: str, splits: Sequence[str]) -> Path:
    patterns = [f"metadata/{split}.jsonl" for split in splits]
    for split in splits:
        patterns.append(f"cases/{split}/*/raw.log")
        patterns.append(f"cases/{split}/*/ground_truth.json")
    return Path(
        snapshot_download(
            repo_id=LOGDX_CI_DATASET,
            repo_type="dataset",
            revision=revision,
            local_dir=str(cache_dir / "logdx-ci"),
            allow_patterns=patterns,
        )
    )


def build_pilot_split(
    output: Path,
    *,
    smoke: bool = False,
    rcaeval_suites: Sequence[str] = ("RE2", "RE3"),
    rcaeval_limit: int | None = None,
    synthetic_train_count: int = 360,
    synthetic_lines_per_case: int = 4000,
    opslite_eval_limit: int = 120,
    logdx_eval_limit: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    """Build Track 1 ``train.jsonl``, ``eval.jsonl``, staged input-only ``cases/``, and provenance manifest."""
    output.mkdir(parents=True, exist_ok=False)
    cases_out = output / "cases"
    cases_out.mkdir()

    if smoke:
        train_rows = build_synthetic_log_cases(
            cases_out, 24, seed=seed, lines_per_case=600, split_tag="synthetic_train_smoke"
        )
        eval_rows = build_synthetic_log_cases(
            cases_out, 8, seed=seed + 10_000, lines_per_case=600, split_tag="synthetic_eval_smoke"
        )
        revisions: dict[str, str] = {}
    else:
        api = HfApi()
        revisions = {
            RCAEVAL_DATASET: api.dataset_info(RCAEVAL_DATASET).sha,
            OPSLITE_DATASET: api.dataset_info(OPSLITE_DATASET).sha,
            LOGDX_CI_DATASET: api.dataset_info(LOGDX_CI_DATASET).sha,
        }
        cache_dir = output / "_hf_cache"
        rcaeval_dir = _download_rcaeval(cache_dir, rcaeval_suites, revisions[RCAEVAL_DATASET])
        opslite_dir = _download_opslite(cache_dir, revisions[OPSLITE_DATASET], ("ts",), opslite_eval_limit)
        logdx_dir = _download_logdx_ci(cache_dir, revisions[LOGDX_CI_DATASET], ("v2_holdout", "holdout"))

        train_rows = build_rcaeval_rows_from_dir(rcaeval_dir, cases_out, suites=rcaeval_suites, limit=rcaeval_limit)
        if synthetic_train_count > 0:
            train_rows.extend(
                build_synthetic_log_cases(
                    cases_out,
                    synthetic_train_count,
                    seed=seed,
                    lines_per_case=synthetic_lines_per_case,
                    split_tag="synthetic_train",
                )
            )
        random.Random(seed).shuffle(train_rows)

        eval_rows = build_opslite_rows_from_dir(
            opslite_dir, cases_out, exclude_systems=("ts",), limit=opslite_eval_limit
        )
        eval_rows.extend(
            build_logdx_ci_rows_from_dir(
                logdx_dir, cases_out, splits=("v2_holdout", "holdout"), limit=logdx_eval_limit
            )
        )

    train_ids = {row["case_id"] for row in train_rows}
    eval_ids = {row["case_id"] for row in eval_rows}
    overlap = train_ids & eval_ids
    if overlap:
        raise RuntimeError(f"Train/eval case_id overlap detected: {sorted(overlap)[:5]}")

    train_count = _write_jsonl(output / "train.jsonl", train_rows)
    eval_count = _write_jsonl(output / "eval.jsonl", eval_rows)
    manifest = {
        "smoke": smoke,
        "revisions": revisions,
        "train_count": train_count,
        "eval_count": eval_count,
        "train_sources": sorted({row["source"] for row in train_rows}),
        "eval_sources": sorted({row["source"] for row in eval_rows}),
    }
    (output / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
