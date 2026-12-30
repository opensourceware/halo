#!/usr/bin/env python
"""The on-policy GRPO KL reference under plain FSDP2, on two ranks: ``load_reference_model_for_on_policy_grpo`` shards
every parameter, and the trainer's reference pass scores it bitwise as a whole copy does."""

import math
import os
import types

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.configs.script_arguments import CommonScriptArguments, ModelArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.frozen_models import (
    load_frozen_reference_model,
    load_reference_model_for_on_policy_grpo,
    place_and_freeze,
)
from tests.common.distributed import shared_output_dir
from tests.common.harness import gpu_test_main, record_check
from tests.common.length_deal import ragged_round, scoring_host, stacked, world_accelerator
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.offline_grpo import OFFLINE_VOCAB, make_offline_tokenizer

SEED = 1234
BETA = 0.04
ATTN = "sdpa"


def _save_base(path: str) -> None:
    torch.manual_seed(SEED)
    config = Qwen3Config(
        **{**TINY_QWEN3_CONFIG, "vocab_size": len(OFFLINE_VOCAB)},
        pad_token_id=OFFLINE_VOCAB["<pad>"],
        eos_token_id=OFFLINE_VOCAB["<eos>"],
    )
    Qwen3ForCausalLM(config).to(torch.bfloat16).save_pretrained(path)
    make_offline_tokenizer().save_pretrained(path)


def _load(base: str, *, sharded: bool):
    args, tokenizer = CommonScriptArguments(), make_offline_tokenizer()
    model_config = ModelArguments(model_name_or_path=base, trust_remote_code=False, attn_implementation=ATTN)
    training_config = types.SimpleNamespace(beta=BETA, bf16=True, fp16=False)
    if sharded:
        return load_reference_model_for_on_policy_grpo(
            args,
            model_config,
            training_config,
            ParallelismConfig(),
            tokenizer,
            peft_config=None,
            reset_sinks=True,
            attn_default=ATTN,
        )
    return load_frozen_reference_model(
        args, model_config, training_config, tokenizer, base, is_vlm=False, reset_sinks=True, attn_default=ATTN
    )


def _reference_logps(policy, reference, batch) -> torch.Tensor:
    host = scoring_host(policy, reference, chunks=1, accelerator=world_accelerator())
    host.beta = BETA
    ids, mask, keep = stacked(batch)
    with torch.no_grad():
        return host._compute_ref_logps(ids, mask, keep)


def _local_bytes(model) -> int:
    return sum((p.to_local() if isinstance(p, DTensor) else p).numel() * p.element_size() for p in model.parameters())


def _largest_shard_bytes(model, world_size: int) -> int:
    """A rank's bytes when FSDP2 splits every parameter's first dimension into ``world_size`` chunks."""
    return sum(
        math.ceil(p.shape[0] / world_size) * (p.numel() // p.shape[0]) * p.element_size() for p in model.parameters()
    )


@gpu_test_main(exact_world_size=2, prefix="sharded_kl_reference")
def run(ctx) -> dict:
    base = os.path.join(shared_output_dir(ctx), "base")
    if ctx.rank == 0:
        _save_base(base)
    dist.barrier()

    whole = _load(base, sharded=False).to(ctx.device).eval().requires_grad_(False)
    policy = _load(base, sharded=False).to(ctx.device).eval().requires_grad_(False)
    with torch.no_grad():
        policy.lm_head.weight[OFFLINE_VOCAB["<eos>"]].add_(1.0)
    sharded = _load(base, sharded=True)
    place_and_freeze(sharded, policy)
    batch = ragged_round([5, 9, 3, 7], [6, 4, 8, 5], vocab=len(OFFLINE_VOCAB), seed=SEED + ctx.rank, device=ctx.device)
    checks, metrics = {}, {}

    def shards_over_both_ranks():
        loose = [name for name, p in sharded.named_parameters() if not isinstance(p, DTensor)]
        assert not loose, f"parameters left whole: {loose[:5]}"
        assert {p.device_mesh.size() for p in sharded.parameters()} == {ctx.world_size}
        held, bound = _local_bytes(sharded), _largest_shard_bytes(whole, ctx.world_size)
        metrics["shard_fraction"] = held / _local_bytes(whole)
        assert held <= bound, f"this rank holds {held} bytes, over the {bound} of a {ctx.world_size}-way split"

    record_check(checks, "shards_over_both_ranks", shards_over_both_ranks)

    expected = _reference_logps(policy, whole, batch)
    scored = _reference_logps(policy, sharded, batch)

    def scores_bitwise_as_the_whole_copy():
        diff = (scored - expected).abs().max().item()
        metrics["max_abs_diff"] = diff
        assert torch.equal(scored, expected), f"the sharded reference differs from the whole copy by up to {diff}"

    def stays_sharded_after_the_pass():
        loose = [name for name, p in sharded.named_parameters() if not isinstance(p, DTensor)]
        assert not loose, f"parameters left gathered after the pass: {loose[:5]}"

    record_check(checks, "scores_bitwise_as_the_whole_copy", scores_bitwise_as_the_whole_copy)
    record_check(checks, "stays_sharded_after_the_pass", stays_sharded_after_the_pass)

    policy_scored = _reference_logps(policy, policy, batch)

    def the_policy_scores_differently():
        assert not torch.equal(policy_scored, expected), (
            "the policy scored as the reference: the comparison is vacuous"
        )

    record_check(checks, "the_policy_scores_differently", the_policy_scores_differently)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
