"""CPU tests for Track 1 dev-set evaluation wiring, summary aggregation, and in-training eval config invariants."""

import json
from pathlib import Path

import pytest

from examples.grpo.environmental.log_rca import evaluate
from examples.grpo.environmental.log_rca.evaluate import (
    _prepare_served_artifact,
    build_eval_namespace,
    build_eval_summary,
)
from examples.grpo.environmental.log_rca.job import TRAIN_EVAL_DIR, _server_args, make_config, save_train_eval_dataset
from halo.data.sources.loading import load_dataset_from_source

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    ("family", "smoke", "ntrain", "expected_ctx", "expected_zero3"),
    [
        ("ministral", True, 1, 16384, False),
        ("ministral", False, 2, 16384, True),
        ("ministral", False, 4, 16384, True),
        ("inkling", True, 4, 32768, False),
        ("inkling", False, 4, 32768, False),
        ("inkling", False, 2, 32768, False),
    ],
)
def test_make_config_context_limits_and_parallelism(
    tmp_path: Path, family: str, smoke: bool, ntrain: int, expected_ctx: int, expected_zero3: bool
) -> None:
    cfg = make_config(family, "dummy/model", tmp_path / "run", smoke=smoke, ntrain=ntrain, report_to="none")
    assert cfg["max_train_row_tokens"] == expected_ctx
    assert cfg["gradient_checkpointing_kwargs"]["offload"] is True
    assert cfg["gradient_accumulation_steps"] % cfg["num_generations"] == 0
    assert bool(cfg.get("fsdp_reshard_after_forward", False)) is expected_zero3
    if family == "inkling":
        assert cfg["expert_parallel_size"] == ntrain
        assert "packed_microbatch_tokens" not in cfg
    srv = _server_args(family, "dummy/model", tp_size=2 if family == "ministral" else 4)
    assert srv[srv.index("--max-model-len") + 1] == str(expected_ctx)
    assert srv[srv.index("--tensor-parallel-size") + 1] == ("2" if family == "ministral" else "4")


@pytest.mark.parametrize("family", ["ministral", "inkling"])
def test_make_config_wires_in_training_dev_eval_invariants(tmp_path: Path, family: str) -> None:
    data_dir = tmp_path / "data"
    cfg = make_config(
        family,
        "dummy/model",
        tmp_path / "run",
        smoke=False,
        data_dir=data_dir,
        eval_steps=20,
        report_to="none",
    )
    assert cfg["eval_strategy"] == "steps"
    assert cfg["eval_steps"] == 20
    assert cfg["eval_on_start"] is True
    assert cfg["dataset"] == [str(data_dir / TRAIN_EVAL_DIR)]
    assert "eval_dataset" not in cfg
    # Required by Halo's packed_rules.reject_unpackable_options and environmental_rules.reject_straddling_eval_groups.
    assert cfg["per_device_eval_batch_size"] == 1
    assert cfg["num_generations_eval"] == 1
    assert cfg["dataloader_drop_last"] is False
    assert cfg["eval_rollout_batch_size"] % cfg["num_generations_eval"] == 0
    assert cfg["eval_rollout_batch_size"] <= cfg["max_concurrent_rollouts"]


def test_saved_train_eval_dataset_loads_with_the_eval_rows_as_its_test_split(tmp_path: Path) -> None:
    rows = {"train.jsonl": ["t1", "t2", "t3"], "eval.jsonl": ["e1", "e2"]}
    for name, ids in rows.items():
        lines = [json.dumps({"question": i, "answer": i, "case_id": i, "task_kind": "rca_multi"}) for i in ids]
        (tmp_path / name).write_text("\n".join(lines) + "\n")
    loaded = load_dataset_from_source(str(save_train_eval_dataset(tmp_path)))
    assert loaded["train"]["case_id"] == rows["train.jsonl"]
    assert loaded["test"]["case_id"] == rows["eval.jsonl"]


def test_make_config_feeds_several_optimizer_steps_from_one_round_without_offload_under_zero2(tmp_path: Path) -> None:
    cfg = make_config(
        "ministral",
        "dummy/model",
        tmp_path / "run",
        smoke=False,
        ntrain=8,
        total_episodes=64,
        steps_per_round=2,
        offload_checkpoints=False,
        zero3=False,
        save_steps=10,
        attn_implementation="flash_attention_3",
    )
    assert cfg["gradient_accumulation_steps"] == 8
    assert cfg["steps_per_generation"] == 16
    assert cfg["max_concurrent_rollouts"] == 16
    assert cfg["gradient_checkpointing_kwargs"]["offload"] is False
    assert cfg["fsdp_reshard_after_forward"] is False
    assert cfg["save_steps"] == 10
    assert cfg["attn_implementation"] == "flash_attention_3"
    assert cfg["loss_forward_importance_weights"] is False
    assert cfg["max_turns"] == 50

    override = make_config(
        "ministral", "dummy/model", tmp_path / "run_mt", smoke=False, ntrain=8, num_generations=4, max_turns=35
    )
    assert override["max_turns"] == 35
    assert override["num_generations"] == 4
    assert override["gradient_accumulation_steps"] == 4
    assert override["steps_per_generation"] == 4
    with pytest.raises(ValueError, match="max_turns"):
        make_config("ministral", "dummy/model", tmp_path / "run_bad", smoke=False, max_turns=0)
    with pytest.raises(ValueError, match="num_generations"):
        make_config("ministral", "dummy/model", tmp_path / "run_bad_g", smoke=False, num_generations=1)


def test_make_config_keeps_every_checkpoint(tmp_path: Path) -> None:
    cfg = make_config("ministral", "dummy/model", tmp_path / "run", smoke=False, ntrain=8, save_steps=10)
    assert cfg.get("save_total_limit") is None


def test_make_config_defaults_to_tensorboard_and_auto_enables_wandb_when_key_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    cfg_default = make_config("ministral", "dummy/model", tmp_path / "run_tb", smoke=False)
    assert cfg_default["report_to"] == "tensorboard"

    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    cfg_wandb = make_config("ministral", "dummy/model", tmp_path / "run_wb", smoke=False)
    assert cfg_wandb["report_to"] == "wandb"


def test_make_config_multi_server_rollout_configs_for_aws_efa(tmp_path: Path) -> None:
    urls = [f"http://10.0.1.20:{8000 + i}" for i in range(4)]
    cfg = make_config(
        "ministral",
        "dummy/model",
        tmp_path / "run_aws",
        smoke=False,
        ntrain=8,
        total_episodes=64,
        rollout_server_urls=urls,
        rollout_group_port=51216,
        rollout_group_host="10.0.1.10",
        report_to="tensorboard",
    )
    assert "rollout_server_url" not in cfg
    assert cfg["rollout_group_port"] == 51216
    assert cfg["rollout_sync_topology"] == "auto"
    assert cfg["rollout_server_configs"] == [{"url": u, "group_host": "10.0.1.10"} for u in urls]
    assert all("group_port" not in entry for entry in cfg["rollout_server_configs"])
    assert cfg["gradient_accumulation_steps"] == 8
    assert cfg["num_generations"] == 8
    assert cfg["max_train_row_tokens"] == 16384
    assert cfg["fsdp_reshard_after_forward"] is True
    assert cfg["gradient_checkpointing_kwargs"] == {"use_reentrant": False, "offload": True}


def test_build_eval_namespace_matches_log_rca_contract(tmp_path: Path) -> None:
    ns = build_eval_namespace(
        dataset_path=tmp_path / "eval.jsonl",
        cases_dir=tmp_path / "cases",
        served_model="eval-adapter",
        family="inkling",
        output_path=tmp_path / "results.json",
        trajectories_path=tmp_path / "trajectories.jsonl",
        num_examples=50,
        num_samples=2,
        max_workers=16,
    )
    assert ns.env_type == "log_rca_clm"
    assert ns.prompt_field == "question"
    assert ns.answer_field == "answer"
    assert ns.context_fields == ["case_id", "task_kind"]
    assert ns.group_by == "source"
    assert ns.id_field == "qid"
    assert ns.max_tokens == 2048
    assert ns.max_turns == 50
    assert ns.num_examples == 50
    assert ns.num_samples == 2


def test_only_the_clm_arm_gets_a_context_budget_of_the_window_less_one_turn(tmp_path: Path) -> None:
    clm = make_config("ministral", "dummy/model", tmp_path / "clm", smoke=False, context_mode="clm")
    assert clm["environment_kwargs"]["context_budget_tokens"] == 16384 - 768
    notes = make_config("ministral", "dummy/model", tmp_path / "notes", smoke=False, context_mode="rewrite_context")
    assert "context_budget_tokens" not in notes["environment_kwargs"]
    ns = build_eval_namespace(
        dataset_path=tmp_path / "eval.jsonl",
        cases_dir=tmp_path / "cases",
        served_model="eval-adapter",
        family="inkling",
        output_path=tmp_path / "results.json",
        trajectories_path=tmp_path / "trajectories.jsonl",
        context_mode="clm",
    )
    assert json.loads(ns.env_kwargs)["context_budget_tokens"] == 32768 - 2048


def test_build_eval_summary_aggregates_overall_and_dataset_buckets() -> None:
    rows = [
        {
            "group": "ops-lite:sock-shop",
            "id": "case_1",
            "samples": [
                {
                    "reward": 1.0,
                    "success": True,
                    "stats": {"generations": 12, "tool_calls": 10, "completion_tokens": 2400, "length_capped": False},
                }
            ],
        },
        {
            "group": "ops-lite:sock-shop",
            "id": "case_2",
            "samples": [
                {
                    "reward": 0.5,
                    "success": False,
                    "stats": {"generations": 20, "tool_calls": 18, "completion_tokens": 4200, "length_capped": True},
                }
            ],
        },
        {
            "group": "logdx-ci:v2_holdout",
            "id": "case_3",
            "samples": [
                {
                    "reward": None,
                    "success": None,
                    "generation_error": "HTTP 500",
                    "stats": {"generations": 1, "tool_calls": 0, "completion_tokens": 0, "length_capped": False},
                }
            ],
        },
    ]
    summary = build_eval_summary(rows)
    assert summary["overall"]["examples"] == 3
    assert summary["overall"]["valid_samples"] == 2
    assert summary["overall"]["generation_errors"] == 1
    assert summary["overall"]["mean_reward"] == 0.75
    assert summary["overall"]["success_rate"] == 0.5
    assert summary["overall"]["mean_generations"] == 16.0
    assert summary["overall"]["length_capped_rate"] == 0.5
    assert summary["dataset:ops-lite"]["examples"] == 2
    assert summary["dataset:logdx-ci"]["valid_samples"] == 0
    assert summary["dataset:logdx-ci"]["generation_errors"] == 1


def test_make_config_full_finetune_trains_every_weight_at_the_full_tuning_rate(tmp_path: Path) -> None:
    lora = make_config("ministral", "dummy/model", tmp_path / "lora", smoke=False)
    full = make_config("ministral", "dummy/model", tmp_path / "full", smoke=False, lora=False)
    assert lora["use_peft"] is True and lora["learning_rate"] == 2e-5
    assert not any(key == "use_peft" or key.startswith("lora_") for key in full)
    assert full["learning_rate"] == 5e-7
    assert full["max_train_row_tokens"] == lora["max_train_row_tokens"]
    with pytest.raises(ValueError, match="adapters only"):
        make_config("inkling", "dummy/model", tmp_path / "inkling", smoke=False, lora=False)


def test_a_full_checkpoint_serves_as_is_and_an_adapter_is_merged_first(tmp_path: Path, monkeypatch) -> None:
    full = tmp_path / "checkpoint-10"
    full.mkdir()
    with pytest.raises(FileNotFoundError, match="neither a LoRA adapter"):
        _prepare_served_artifact("ministral", "base/model", full, tmp_path / "work")
    (full / "config.json").write_text("{}")
    assert _prepare_served_artifact("ministral", "base/model", full, tmp_path / "work") == (str(full), None)
    adapter = tmp_path / "checkpoint-20"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    calls = []
    monkeypatch.setattr(evaluate.subprocess, "run", lambda argv, check: calls.append(argv))
    served, _ = _prepare_served_artifact("ministral", "base/model", adapter, tmp_path / "work")
    assert served == str(tmp_path / "work" / "merged_model")
    assert calls[0][1] == "scripts/after_training/merge_peft_adapters.py"
