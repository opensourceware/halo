# Track 1: Editable-Context GRPO on Large-Scale Logs & Code-Assisted RCA

Halo runs editable-context GRPO (`rewrites_history_in_view = True`) over multi-file observability, microservice RCA, and CI/CD build-log incidents. Each episode mounts only the incident's read-only telemetry files under `./incident` (`$INCIDENT_DIR`) inside an opaque directory (`case_<hash>`) so ground-truth files and directory names never leak to the model.

## Pilot Train / Held-Out Eval Split

| Split | Sources | Task Kinds | Verification |
|---|---|---|---|
| **Train** (`data/train.jsonl`) | `phamquiluan/RCAEval` (RE2 + RE3, 360 multi-source cases: logs, metrics, traces) + 360 deterministic programmatic multi-file log/CI/Splunk-style query cases | `rca_single`, `ci_log`, `log_query` | Deterministic partial-credit + strict exact match (no LLM judge) |
| **Held-Out Eval** (`data/eval.jsonl`) | `anon-ops/ops-lite` (OpenRCA 2.0, excluding `ts` for zero system overlap with RCAEval) + `eyuansu71/logdx-ci` (`v2_holdout` / `holdout` GitHub Actions CI logs) | `rca_multi`, `ci_log` | Deterministic set F1 / exact match on root-cause services, faults, and failing files |

Ground-truth files (`inject_time.txt`, `root_cause.txt`, `env.json`, `injection.json`, `label.json`, `causal_graph.json`, `ground_truth.json`) are never staged into `data/cases/`.

## Tools & Context Editing

- `list_files`, `inspect_file`, `search_logs`, and `run_python` (bounded timeout, truncated stdout, sanitized environment) force the model to filter and aggregate megabyte-scale files programmatically instead of dumping raw logs.
- Pilot v1 uses `context_mode="rewrite_context"` (up to 2,400 chars) to isolate the dataset, sandbox, and reward signal before running the CLM v2 3-way ablation (`rewrite_context` vs surgical `context.md` tools vs unfettered Bash edits on `context.md`).

## Launch on Modal

```bash
# Pre-warm Inkling-2-Small weights on a cheap CPU container (no GPU cost)
modal run --env main examples/grpo/environmental/log_rca/modal_job.py::prefetch_model --model inkling

# Two-step smoke test (synthetic log cases + CPU pytest gate + edit capture check)
modal run --env main examples/grpo/environmental/log_rca/modal_job.py::smoke --model ministral
modal run --env main examples/grpo/environmental/log_rca/modal_job.py::smoke --model inkling

# Full Track 1 training (4x8=32 batch; optional --eval-steps and --wandb-secret)
modal run --env main examples/grpo/environmental/log_rca/modal_job.py::train \
  --model ministral --hours 12 --eval-steps 20 --wandb-secret wandb-secret
modal run --env main examples/grpo/environmental/log_rca/modal_job.py::train \
  --model inkling --hours 9 --eval-steps 20 --wandb-secret wandb-secret

# Standalone held-out dev-set eval (ops-lite + LogDx-CI, serving-only GPUs: H100:1 / B300:2)
modal run --env main examples/grpo/environmental/log_rca/modal_job.py::evaluate --model ministral
modal run --env main examples/grpo/environmental/log_rca/modal_job.py::evaluate \
  --model ministral --checkpoint /results/<run>/training/checkpoint-10
modal run --env main examples/grpo/environmental/log_rca/modal_job.py::evaluate \
  --model inkling --checkpoint /results/<run>/training/checkpoint-2
```

Run the CPU regression suite in the Halo image:

```bash
python -m pytest -q \
  tests/cpu/environments/test_log_rca_datasets.py \
  tests/cpu/environments/test_log_rca_clm.py \
  tests/cpu/environments/test_log_rca_eval.py \
  tests/cpu/grpo/test_log_rca_clm_rows.py
```
