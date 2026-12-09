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
    """Multi-hop cascading microservice incident with topology, traces, and a transient decoy blip."""
    case_dir.mkdir(parents=True, exist_ok=True)
    services = rng.sample(_SYNTHETIC_SERVICES, 8)
    entry_svc, mid_svc, root_svc, side_svc, decoy_caller, decoy_svc, bg_a, bg_b = services
    fault = rng.choice(_SYNTHETIC_FAULTS)
    decoy_fault = rng.choice([f for f in _SYNTHETIC_FAULTS if f != fault])
    edges = [
        [entry_svc, mid_svc],
        [mid_svc, root_svc],
        [side_svc, root_svc],
        [entry_svc, side_svc],
        [decoy_caller, decoy_svc],
        [bg_a, bg_b],
    ]
    topology = {
        "description": "Directed caller -> callee RPC dependency edges: [A, B] means caller A depends on backend callee B.",
        "services": services,
        "edges": edges,
    }
    (case_dir / "topology.json").write_text(json.dumps(topology, indent=2) + "\n", encoding="utf-8")

    base_ts = 1_730_000_000 + rng.randint(0, 500_000)
    decoy_start = max(10, int(num_lines * 0.15))
    decoy_end = max(decoy_start + 20, int(num_lines * 0.27))
    inject_idx = max(decoy_end + 30, int(num_lines * 0.52))
    cascade_idx = min(num_lines - 20, inject_idx + max(15, num_lines // 25))

    # Oblique operational logs — never leak the fault keyword or name the root service in callers.
    root_oblique = {
        "cpu": "scheduler dispatch latency rising; worker pool saturated",
        "mem": "allocator pressure elevated; repeated GC pause cycles observed",
        "delay": "request queue backlog growing; handler turnaround sluggish",
        "loss": "transport retries spiking; peer stream resets detected",
        "disk": "storage flush backlog elevated; journal sync stalling",
    }
    decoy_oblique = {
        "cpu": "background compaction burst; brief scheduler contention",
        "mem": "cache warm-up spike; temporary heap watermark high",
        "delay": "cold connection pool warmup; brief tail slowdown",
        "loss": "transient link flap during maintenance probe",
        "disk": "checkpoint snapshot write burst in progress",
    }

    log_lines: list[str] = []
    trace_lines: list[str] = []
    metric_lines = ["timestamp,service,cpu_pct,mem_mb,latency_ms,error_rate,disk_io_ms"]
    metric_step = max(4, num_lines // 100)
    trace_step = max(3, num_lines // 140)
    trace_seq = 0

    for i in range(num_lines):
        ts = base_ts + i
        svc = rng.choice(services)
        in_decoy = decoy_start <= i < decoy_end
        in_root = i >= inject_idx
        in_cascade = i >= cascade_idx

        if in_cascade and svc in (entry_svc, mid_svc, side_svc) and rng.random() < 0.45:
            level = "ERROR"
            msg = rng.choice(
                (
                    f"downstream dependency call failed status=503 req_id=r{i:06d}",
                    f"rpc deadline exceeded waiting on backend req_id=r{i:06d}",
                    f"circuit breaker half-open after upstream failures req_id=r{i:06d}",
                )
            )
        elif in_root and svc == root_svc and rng.random() < 0.14:
            level, msg = "WARN", f"{root_oblique[fault]} req_id=r{i:06d}"
        elif in_decoy and svc == decoy_caller and rng.random() < 0.42:
            level, msg = "ERROR", f"transient upstream error status=502 retry=true req_id=r{i:06d}"
        elif in_decoy and svc == decoy_svc and rng.random() < 0.25:
            level, msg = "WARN", f"{decoy_oblique[decoy_fault]} req_id=r{i:06d}"
        elif svc in (decoy_svc, bg_a) and rng.random() < 0.04:
            level, msg = "WARN", f"client payload validation warning status=400 req_id=r{i:06d}"
        else:
            level = "INFO"
            endpoint = rng.choice(_SYNTHETIC_ENDPOINTS)
            msg = f"handled {endpoint} status=200 duration_ms={rng.randint(4, 38)} req_id=r{i:06d}"
        log_lines.append(json.dumps({"ts": ts, "service": svc, "level": level, "msg": msg}))

        if i % trace_step == 0:
            trace_seq += 1
            tid = f"t{trace_seq:05d}"
            # Main 3-hop chain trace: entry_svc -> mid_svc -> root_svc.
            root_err = in_root
            mid_err = in_cascade
            entry_err = in_cascade
            root_dur = rng.randint(180, 520) if root_err else rng.randint(4, 22)
            mid_dur = root_dur + rng.randint(8, 35)
            entry_dur = mid_dur + rng.randint(6, 28)
            trace_lines.append(
                json.dumps(
                    {
                        "trace_id": tid,
                        "span_id": f"{tid}-s1",
                        "parent_span_id": None,
                        "service": entry_svc,
                        "start_ts": ts,
                        "duration_ms": entry_dur,
                        "status": "ERROR" if entry_err else "OK",
                    }
                )
            )
            trace_lines.append(
                json.dumps(
                    {
                        "trace_id": tid,
                        "span_id": f"{tid}-s2",
                        "parent_span_id": f"{tid}-s1",
                        "service": mid_svc,
                        "start_ts": ts,
                        "duration_ms": mid_dur,
                        "status": "ERROR" if mid_err else "OK",
                    }
                )
            )
            trace_lines.append(
                json.dumps(
                    {
                        "trace_id": tid,
                        "span_id": f"{tid}-s3",
                        "parent_span_id": f"{tid}-s2",
                        "service": root_svc,
                        "start_ts": ts,
                        "duration_ms": root_dur,
                        "status": "ERROR" if root_err else "OK",
                    }
                )
            )
            # Decoy chain trace (transient blip that recovers before active incident).
            trace_seq += 1
            dtid = f"t{trace_seq:05d}"
            decoy_dur = rng.randint(190, 410) if in_decoy else rng.randint(5, 20)
            trace_lines.append(
                json.dumps(
                    {
                        "trace_id": dtid,
                        "span_id": f"{dtid}-s1",
                        "parent_span_id": None,
                        "service": decoy_caller,
                        "start_ts": ts,
                        "duration_ms": decoy_dur + rng.randint(5, 18),
                        "status": "ERROR" if in_decoy else "OK",
                    }
                )
            )
            trace_lines.append(
                json.dumps(
                    {
                        "trace_id": dtid,
                        "span_id": f"{dtid}-s2",
                        "parent_span_id": f"{dtid}-s1",
                        "service": decoy_svc,
                        "start_ts": ts,
                        "duration_ms": decoy_dur,
                        "status": "ERROR" if in_decoy else "OK",
                    }
                )
            )

        if i % metric_step == 0:
            for msvc in services:
                cpu = round(rng.uniform(14.0, 34.0), 2)
                mem = round(rng.uniform(440.0, 880.0), 1)
                lat = round(rng.uniform(9.0, 34.0), 2)
                err = round(rng.uniform(0.0, 0.005), 4)
                dio = round(rng.uniform(1.2, 6.5), 2)

                if in_decoy and msvc == decoy_svc:
                    if decoy_fault == "cpu":
                        cpu = round(rng.uniform(86.0, 96.0), 2)
                    elif decoy_fault == "mem":
                        mem = round(rng.uniform(6200.0, 7400.0), 1)
                    elif decoy_fault == "delay":
                        lat = round(rng.uniform(1200.0, 2600.0), 2)
                    elif decoy_fault == "loss":
                        err = round(rng.uniform(0.22, 0.42), 4)
                    elif decoy_fault == "disk":
                        dio = round(rng.uniform(380.0, 720.0), 2)

                if in_root and msvc == root_svc:
                    if fault == "cpu":
                        cpu = round(rng.uniform(88.0, 98.5), 2)
                    elif fault == "mem":
                        mem = round(rng.uniform(6900.0, 8050.0), 1)
                    elif fault == "delay":
                        lat = round(rng.uniform(1600.0, 4400.0), 2)
                    elif fault == "loss":
                        err = round(rng.uniform(0.26, 0.52), 4)
                    elif fault == "disk":
                        dio = round(rng.uniform(420.0, 920.0), 2)

                # Cascaded symptom on callers after cascade_idx (noisy latency + error_rate).
                if in_cascade and msvc in (entry_svc, mid_svc, side_svc):
                    lat = round(rng.uniform(950.0, 3100.0), 2)
                    err = round(rng.uniform(0.18, 0.45), 4)

                metric_lines.append(f"{ts},{msvc},{cpu},{mem},{lat},{err},{dio}")

    (case_dir / "service_logs.jsonl").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    (case_dir / "traces.jsonl").write_text("\n".join(trace_lines) + "\n", encoding="utf-8")
    (case_dir / "metrics.csv").write_text("\n".join(metric_lines) + "\n", encoding="utf-8")
    question = (
        f"Investigate the ongoing microservice incident using the telemetry files in the incident directory.\n"
        f"Available files:\n{_describe_staged_files(case_dir)}\n\n"
        f"Note: earlier transient anomalies may have self-recovered, and callers may show cascaded "
        f"errors/latency after a backend dependency they call begins failing.\n"
        f"Identify the root-cause backend service of the active sustained incident and its primary fault type "
        f"(one of: cpu, mem, disk, delay, loss).\n"
        f"Use Python or file tools to cross-correlate topology, traces, metrics, and logs; do not dump entire files.\n"
        f'Respond with a single JSON object only: {{"service": "<service_name>", "fault": "<fault_type>"}}'
    )
    return question, {"task_kind": "rca_single", "service": root_svc, "fault": fault}


def _write_synthetic_ci_case(rng: random.Random, case_dir: Path, num_lines: int) -> tuple[str, dict[str, Any]]:
    """Interleaved multi-worker CI log with retried flakes, ignored optional steps, and downstream cascades."""
    case_dir.mkdir(parents=True, exist_ok=True)
    category = rng.choice(_SYNTHETIC_CI_CATEGORIES)
    dirs = ["core", "net", "parser", "sched", "store", "rpc"]
    mods = ["engine", "loader", "router", "cache", "codec", "pool"]
    picked_paths = rng.sample([f"src/{d}/{m}.py" for d in dirs for m in mods], 4)
    target_file, lint_decoy, flake_decoy, cascade_decoy = picked_paths

    error_lines = {
        "compile_error": f"SyntaxError: invalid syntax in {target_file}, line {rng.randint(18, 240)}",
        "test_assertion": f"FAILED {target_file}::test_roundtrip - AssertionError: expected 42 != 41",
        "dependency_missing": f"ModuleNotFoundError: No module named 'fast_codec' imported from {target_file}",
        "permission_or_secret": f"PermissionError: [Errno 13] Permission denied accessing /work/{target_file}",
    }

    lint_pos = max(15, int(num_lines * 0.14))
    flake_fail_1 = max(lint_pos + 15, int(num_lines * 0.25))
    flake_pass = max(flake_fail_1 + 15, int(num_lines * 0.34))
    fail_pos = rng.randint(int(num_lines * 0.46), int(num_lines * 0.68))
    cascade_pos = min(num_lines - 10, fail_pos + max(15, int(num_lines * 0.14)))
    fail_worker = rng.randint(1, 4)

    lines: list[str] = []
    for i in range(num_lines):
        worker = f"[worker-{(i % 4) + 1}]"
        if i == lint_pos:
            lines.append(
                f"{worker} [STEP lint-optional] (continue-on-error=true) ERROR: "
                f"ruff/mypy check failed on {lint_decoy} (exit code 1, ignored by workflow policy)"
            )
        elif i == flake_fail_1:
            lines.append(
                f"{worker} [STEP unit-test] FAILED {flake_decoy}::test_transient_socket "
                f"(attempt 1/3) - TimeoutError: transient flake; scheduling retry"
            )
        elif i == flake_pass:
            lines.append(
                f"{worker} [STEP unit-test] PASSED {flake_decoy}::test_transient_socket "
                f"(attempt 2/3, retry succeeded; flake cleared)"
            )
        elif i == fail_pos:
            lines.append(f"[worker-{fail_worker}] [STEP build-and-test] FATAL {error_lines[category]}")
            lines.append(f"[worker-{fail_worker}] [STEP build-and-test] Aborting primary build target (exit code 1).")
        elif i == cascade_pos:
            lines.append(
                f"{worker} [STEP package-artifacts] ERROR: upstream build output missing while bundling "
                f"{cascade_decoy}; skipping artifact upload due to earlier step failure"
            )
        elif i % 25 == 0:
            lines.append(f"{worker} [STEP setup] Restored cached wheel shard-{i:04d}.whl (100%)")
        else:
            lines.append(
                f"{worker} [STEP unit-test] PASSED tests/unit/test_mod_{i % 60:02d}.py::test_case_{i} "
                f"(0.{rng.randint(1, 9)}s)"
            )
    lines.append("[STEP summary] Workflow failed with exit code 1.")
    (case_dir / "raw.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    question = (
        f"Investigate the failing CI/CD build log in the incident directory.\n"
        f"Available files:\n{_describe_staged_files(case_dir)}\n\n"
        f"Ignore optional steps marked continue-on-error, retried flaky tests that subsequently passed, "
        f"and downstream artifact/packaging failures caused by an earlier fatal step.\n"
        f"Find the upstream root-cause failure category (one of: compile_error, test_assertion, dependency_missing, "
        f"permission_or_secret) and the failing file path.\n"
        f'Respond with a single JSON object only: {{"category": "<failure_category>", "files": ["<path>"]}}'
    )
    return question, {"task_kind": "ci_log", "category": category, "relevant_files": [target_file]}


def _write_synthetic_query_case(rng: random.Random, case_dir: Path, num_lines: int) -> tuple[str, dict[str, Any]]:
    """Multi-file filtered join query across access.log, deployments.jsonl, and service_map.csv."""
    case_dir.mkdir(parents=True, exist_ok=True)
    base_ts = 1_731_000_000 + rng.randint(0, 500_000)
    services = rng.sample(_SYNTHETIC_SERVICES, 6)
    prod_services = services[:4]
    staging_services = services[4:]
    noisy_prod = rng.choice(prod_services)
    predeploy_decoy = rng.choice([s for s in prod_services if s != noisy_prod])
    noisy_staging = staging_services[0]
    target_status = rng.choice((500, 502, 503, 504))
    excluded_endpoints = ("/health", "/metrics")

    # service_map.csv
    map_lines = ["service,team,tier,env"]
    for idx, svc in enumerate(services):
        env = "prod" if svc in prod_services else "staging"
        map_lines.append(f"{svc},team-{(idx % 3) + 1},tier-{(idx % 2) + 1},{env}")
    (case_dir / "service_map.csv").write_text("\n".join(map_lines) + "\n", encoding="utf-8")

    # deployments.jsonl — each service has an older deployment, a latest succeeded deployment,
    # and optionally a later rolled_back deployment that must NOT advance the cutoff.
    deploy_records: list[dict[str, Any]] = []
    latest_succeeded_ts: dict[str, int] = {}
    for svc in services:
        old_ts = base_ts + rng.randint(5, max(10, num_lines // 6))
        cut_ts = base_ts + rng.randint(int(num_lines * 0.25), int(num_lines * 0.45))
        latest_succeeded_ts[svc] = cut_ts
        deploy_records.append({"service": svc, "version": "v1.0.0", "deploy_ts": old_ts, "status": "succeeded"})
        deploy_records.append({"service": svc, "version": "v1.1.0", "deploy_ts": cut_ts, "status": "succeeded"})
        if rng.random() < 0.5:
            rb_ts = cut_ts + rng.randint(10, max(15, num_lines // 5))
            deploy_records.append(
                {"service": svc, "version": "v1.2.0-rc1", "deploy_ts": rb_ts, "status": "rolled_back"}
            )
    rng.shuffle(deploy_records)
    (case_dir / "deployments.jsonl").write_text(
        "\n".join(json.dumps(rec) for rec in deploy_records) + "\n", encoding="utf-8"
    )

    counts: dict[str, int] = dict.fromkeys(prod_services, 0)
    first_ts: int | None = None
    lines: list[str] = []

    for i in range(num_lines):
        ts = base_ts + i
        svc = rng.choice(services)
        canary = rng.random() < 0.18
        endpoint = rng.choice(excluded_endpoints) if rng.random() < 0.15 else rng.choice(_SYNTHETIC_ENDPOINTS)

        # Plant heavy trap errors on staging, pre-deploy prod decoy, canary, and health endpoints.
        if svc == noisy_staging or (svc == predeploy_decoy and ts < latest_succeeded_ts[svc]):
            err_prob = 0.55
        elif canary or endpoint in excluded_endpoints:
            err_prob = 0.45
        elif svc == noisy_prod and ts >= latest_succeeded_ts[svc]:
            err_prob = 0.28
        else:
            err_prob = 0.04
        status = target_status if rng.random() < err_prob else rng.choice((200, 200, 200, 201, 204, 404))

        latency = rng.randint(5, 220)
        lines.append(
            f"ts={ts} service={svc} endpoint={endpoint} status={status} "
            f"latency_ms={latency} canary={'true' if canary else 'false'}"
        )

        if (
            status == target_status
            and svc in prod_services
            and not canary
            and endpoint not in excluded_endpoints
            and ts >= latest_succeeded_ts[svc]
        ):
            counts[svc] += 1
            if first_ts is None:
                first_ts = ts

    # Guarantee a unique strict maximum among matching prod events.
    winner = max(counts, key=lambda s: (counts[s], s))
    second = max(v for k, v in counts.items() if k != winner)
    if counts[winner] <= second:
        extra_ts = max(base_ts + num_lines, latest_succeeded_ts[winner] + 1)
        lines.append(
            f"ts={extra_ts} service={winner} endpoint=/v1/orders status={target_status} latency_ms=99 canary=false"
        )
        counts[winner] += 1
        if first_ts is None:
            first_ts = extra_ts

    (case_dir / "access.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    question = (
        f"Analyze the multi-file request telemetry in the incident directory.\n"
        f"Available files:\n{_describe_staged_files(case_dir)}\n\n"
        f"Filter `access.log` to ONLY events that satisfy ALL of these conditions:\n"
        f"1. The service has `env=prod` in `service_map.csv`.\n"
        f"2. `status={target_status}`.\n"
        f"3. `canary=false` and `endpoint` is neither `/health` nor `/metrics`.\n"
        f"4. `ts` is greater than or equal to that service's latest `succeeded` deployment `deploy_ts` in "
        f"`deployments.jsonl` (ignore `rolled_back` deployments).\n\n"
        f"Among those filtered events, compute:\n"
        f"- `top_service`: the service with the most matching events,\n"
        f"- `error_count`: the exact number of matching events for `top_service`, and\n"
        f"- `first_ts`: the earliest `ts` across all matching events from any prod service.\n"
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
    hf_cache_dir: Path | None = None,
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
        cache_dir = hf_cache_dir if hf_cache_dir is not None else output / "_hf_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(cache_dir, 0o700)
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
    # Restrict ground-truth manifests and HF cache to owner-only so unprivileged child processes cannot read them.
    for secret_path in (output / "train.jsonl", output / "eval.jsonl", output / "split_manifest.json"):
        os.chmod(secret_path, 0o600)
    if (output / "_hf_cache").is_dir():
        os.chmod(output / "_hf_cache", 0o700)
    return manifest
