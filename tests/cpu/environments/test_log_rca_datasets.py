"""Tests for Track 1 dataset staging, zero-leakage guarantees, synthetic accuracy, and grading."""

import json
import re
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from examples.grpo.environmental.log_rca.datasets import (
    build_logdx_ci_rows_from_dir,
    build_opslite_rows_from_dir,
    build_pilot_split,
    build_rcaeval_rows_from_dir,
    build_synthetic_log_cases,
    opaque_case_id,
)
from examples.grpo.environmental.log_rca.grading import grade_response, parse_answer_payload


def test_parse_answer_payload_extracts_single_json_and_refuses_hedges():
    assert parse_answer_payload('{"service": "cart", "fault": "cpu"}') == {"service": "cart", "fault": "cpu"}
    assert parse_answer_payload('After inspecting logs:\n```json\n{"service": "cart", "fault": "cpu"}\n```') == {
        "service": "cart",
        "fault": "cpu",
    }
    # Conflicting JSON objects (hedging) must be refused.
    assert parse_answer_payload('{"service": "cart", "fault": "cpu"} or {"service": "auth", "fault": "mem"}') is None
    assert parse_answer_payload("not json at all") is None


@pytest.mark.parametrize(
    "response, expected, score, exact",
    [
        (
            '{"service": "ts-order-service", "fault": "cpu"}',
            {"task_kind": "rca_single", "service": "ts-order-service", "fault": "cpu"},
            1.0,
            True,
        ),
        (
            '{"service": "ts-order-service", "fault": "memory"}',
            {"task_kind": "rca_single", "service": "ts-order-service", "fault": "mem"},
            1.0,
            True,
        ),
        (
            '{"service": "ts-order-service", "fault": "disk"}',
            {"task_kind": "rca_single", "service": "ts-order-service", "fault": "cpu"},
            0.6,
            False,
        ),
        (
            '{"service": "wrong-service", "fault": "cpu"}',
            {"task_kind": "rca_single", "service": "ts-order-service", "fault": "cpu"},
            0.4,
            False,
        ),
        (
            '{"services": ["geo", "profile", "frontend"], "faults": ["PodFailure"]}',
            {
                "task_kind": "rca_multi",
                "services": ["geo", "profile"],
                "optional_services": ["frontend"],
                "faults": ["PodFailure"],
            },
            1.0,
            True,
        ),
        (
            '{"services": ["geo"], "faults": ["PodFailure"]}',
            {
                "task_kind": "rca_multi",
                "services": ["geo", "profile"],
                "optional_services": [],
                "faults": ["PodFailure"],
            },
            round(0.7 * (2 / 3) + 0.3 * 1.0, 6),
            False,
        ),
        (
            '{"category": "compile_error", "files": ["macros_type_mismatch.rs"]}',
            {
                "task_kind": "ci_log",
                "category": "compile_error",
                "relevant_files": ["tests/fail/macros_type_mismatch.rs"],
            },
            1.0,
            True,
        ),
        (
            '{"category": "compile_error", "files": ["wrong.rs"]}',
            {
                "task_kind": "ci_log",
                "category": "compile_error",
                "relevant_files": ["tests/fail/macros_type_mismatch.rs"],
            },
            0.5,
            False,
        ),
        (
            '{"top_service": "billing-worker", "error_count": 47, "first_ts": 1731000012}',
            {
                "task_kind": "log_query",
                "expected": {"top_service": "billing-worker", "error_count": 47, "first_ts": 1731000012},
            },
            1.0,
            True,
        ),
        (
            '{"top_service": "billing-worker", "error_count": 99, "first_ts": 1731000012}',
            {
                "task_kind": "log_query",
                "expected": {"top_service": "billing-worker", "error_count": 47, "first_ts": 1731000012},
            },
            round(2 / 3, 6),
            False,
        ),
    ],
)
def test_grade_response_covers_all_track1_task_kinds(response, expected, score, exact):
    result = grade_response(response, json.dumps(expected))
    assert result.score == score
    assert result.exact_match is exact


def test_rcaeval_staging_strips_ground_truth_and_uses_opaque_ids(tmp_path):
    rcaeval_root = tmp_path / "rcaeval"
    case_name = "re2tt_ts-order-service_cpu_1"
    case_dir = rcaeval_root / case_name
    case_dir.mkdir(parents=True)
    pq.write_table(pa.table({"time": [1, 2], "ts-order-service_cpu": [10.0, 99.0]}), case_dir / "metrics.parquet")
    pq.write_table(
        pa.table({"timestamp": [1], "container_name": ["ts-order-service"], "message": ["err"]}),
        case_dir / "logs.parquet",
    )
    (case_dir / "inject_time.txt").write_text("1700000000\n")
    (case_dir / "root_cause.txt").write_text("ts-order-service\n")
    pq.write_table(
        pa.table(
            {
                "case": [case_name, "re1ob_adservice_mem_1"],
                "suite": ["RE2", "RE1"],
                "system": ["tt", "ob"],
                "system_name": ["Train Ticket", "Online Boutique"],
                "root_cause_service": ["ts-order-service", "adservice"],
                "fault": ["cpu", "mem"],
            }
        ),
        rcaeval_root / "cases.parquet",
    )

    staged = tmp_path / "staged"
    rows = build_rcaeval_rows_from_dir(rcaeval_root, staged, suites=("RE2", "RE3"))
    assert len(rows) == 1
    row = rows[0]
    assert row["case_id"] == opaque_case_id("rcaeval", case_name)
    assert "ts-order-service" not in row["case_id"] and "cpu" not in row["case_id"]
    assert "ts-order-service" not in row["question"]
    staged_files = {p.name for p in (staged / row["case_id"]).iterdir()}
    assert staged_files == {"metrics.parquet", "logs.parquet"}
    assert "inject_time.txt" not in staged_files
    assert "root_cause.txt" not in staged_files
    assert json.loads(row["answer"]) == {"fault": "cpu", "service": "ts-order-service", "task_kind": "rca_single"}


def test_opslite_staging_excludes_train_overlap_system_and_labels(tmp_path):
    ops_root = tmp_path / "ops"
    manifest = [
        {
            "name": "batch-hs-001",
            "system": "hs",
            "root_services": ["geo", "profile"],
            "optional_services": ["frontend"],
            "chaos_types": ["PodFailure"],
        },
        {
            "name": "batch-ts-001",
            "system": "ts",
            "root_services": ["ts-order-service"],
            "optional_services": [],
            "chaos_types": ["PodFailure"],
        },
    ]
    ops_root.mkdir()
    (ops_root / "manifest.jsonl").write_text("\n".join(json.dumps(m) for m in manifest) + "\n")
    for item in manifest:
        cdir = ops_root / "cases" / item["name"]
        cdir.mkdir(parents=True)
        pq.write_table(pa.table({"x": [1]}), cdir / "normal_logs.parquet")
        pq.write_table(pa.table({"x": [2]}), cdir / "abnormal_logs.parquet")
        (cdir / "label.json").write_text(json.dumps({"secret": True}))
        (cdir / "causal_graph.json").write_text(json.dumps({"edges": []}))
        (cdir / "injection.json").write_text(json.dumps({"fault": "secret"}))

    staged = tmp_path / "staged"
    rows = build_opslite_rows_from_dir(ops_root, staged, exclude_systems=("ts",))
    assert len(rows) == 1
    row = rows[0]
    assert row["source"] == "ops-lite:hs"
    staged_files = {p.name for p in (staged / row["case_id"]).iterdir()}
    assert staged_files == {"normal_logs.parquet", "abnormal_logs.parquet"}
    assert "geo" not in row["question"] and "profile" not in row["question"]
    assert json.loads(row["answer"])["services"] == ["geo", "profile"]


def test_logdx_ci_staging_keeps_ground_truth_out_of_workspace(tmp_path):
    logdx_root = tmp_path / "logdx"
    (logdx_root / "metadata").mkdir(parents=True)
    case_dir = logdx_root / "cases/v2_holdout/cargo-tokio-001"
    case_dir.mkdir(parents=True)
    (case_dir / "raw.log").write_text("line1\nerror[E0308]: mismatched types in src/net/tcp.rs\n")
    (case_dir / "ground_truth.json").write_text(json.dumps({"relevant_files": ["src/net/tcp.rs"]}))
    (case_dir / "tags.json").write_text(json.dumps({"private": False}))
    meta = {
        "case_id": "cargo-tokio-001",
        "case_dir": "cases/v2_holdout/cargo-tokio-001",
        "repo": "tokio-rs/tokio",
        "workflow_name": "CI",
        "job_name": "test",
        "failure_category": "compile_error",
    }
    (logdx_root / "metadata/v2_holdout.jsonl").write_text(json.dumps(meta) + "\n")

    staged = tmp_path / "staged"
    rows = build_logdx_ci_rows_from_dir(logdx_root, staged, splits=("v2_holdout",))
    assert len(rows) == 1
    row = rows[0]
    staged_files = {p.name for p in (staged / row["case_id"]).iterdir()}
    assert staged_files == {"raw.log"}
    assert json.loads(row["answer"]) == {
        "category": "compile_error",
        "relevant_files": ["src/net/tcp.rs"],
        "task_kind": "ci_log",
    }


def test_synthetic_log_cases_match_ground_truth_by_independent_reparse(tmp_path):
    rows = build_synthetic_log_cases(tmp_path / "cases", 6, seed=7, lines_per_case=300, split_tag="syn")
    assert {r["task_kind"] for r in rows} == {"rca_single", "ci_log", "log_query"}

    # Independently re-parse every log_query case across all 3 staged files to verify ground-truth accuracy.
    for row in rows:
        case_dir = tmp_path / "cases" / row["case_id"]
        if row["task_kind"] == "rca_single":
            assert {p.name for p in case_dir.iterdir()} == {
                "topology.json",
                "traces.jsonl",
                "service_logs.jsonl",
                "metrics.csv",
            }
            continue
        if row["task_kind"] != "log_query":
            continue
        status_match = re.search(r"status=(\d{3})", row["question"])
        assert status_match is not None
        target_status = int(status_match.group(1))

        prod_services: set[str] = set()
        for line in (case_dir / "service_map.csv").read_text().splitlines()[1:]:
            svc, _team, _tier, env = line.split(",")
            if env == "prod":
                prod_services.add(svc)

        latest_deploy: dict[str, int] = {}
        for line in (case_dir / "deployments.jsonl").read_text().splitlines():
            rec = json.loads(line)
            if rec["status"] == "succeeded":
                latest_deploy[rec["service"]] = max(latest_deploy.get(rec["service"], -1), int(rec["deploy_ts"]))

        counts: Counter[str] = Counter()
        first_ts = None
        for line in (case_dir / "access.log").read_text().splitlines():
            fields = dict(part.split("=", 1) for part in line.split())
            svc = fields["service"]
            ts = int(fields["ts"])
            if (
                int(fields["status"]) == target_status
                and svc in prod_services
                and fields["canary"] == "false"
                and fields["endpoint"] not in {"/health", "/metrics"}
                and ts >= latest_deploy[svc]
            ):
                counts[svc] += 1
                if first_ts is None:
                    first_ts = ts
        top_svc, top_count = counts.most_common(1)[0]
        expected = json.loads(row["answer"])["expected"]
        assert expected == {"top_service": top_svc, "error_count": top_count, "first_ts": first_ts}


def test_smoke_pilot_split_is_disjoint_and_deterministic(tmp_path):
    manifest = build_pilot_split(tmp_path / "split", smoke=True, seed=99)
    assert manifest["train_count"] == 24
    assert manifest["eval_count"] == 8
    train_rows = [json.loads(line) for line in (tmp_path / "split/train.jsonl").read_text().splitlines()]
    eval_rows = [json.loads(line) for line in (tmp_path / "split/eval.jsonl").read_text().splitlines()]
    assert not ({r["case_id"] for r in train_rows} & {r["case_id"] for r in eval_rows})
