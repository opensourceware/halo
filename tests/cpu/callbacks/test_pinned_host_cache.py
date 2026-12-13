#!/usr/bin/env python
"""The pinned host cache bound: released past the limit at a micro-step's end, and installed only under offload."""

from types import SimpleNamespace

import pytest
import torch

from halo.callbacks.factory import build_run_callbacks
from halo.callbacks.pinned_host_cache import PinnedHostCacheCallback
from tests.common.parallelism import make_parallelism_config

_GIB = 1 << 30


@pytest.fixture
def host_cache(monkeypatch):
    cache = SimpleNamespace(held=0, empty_calls=0)

    def empty_cache():
        cache.held = 0
        cache.empty_calls += 1

    monkeypatch.setattr(torch.cuda, "host_memory_stats", lambda: {"allocated_bytes.current": cache.held})
    monkeypatch.setattr(torch._C, "_host_emptyCache", empty_cache)
    return cache


def test_releases_the_cache_only_once_the_rank_holds_more_than_the_limit(host_cache) -> None:
    callback = PinnedHostCacheCallback(limit_bytes=48 * _GIB)

    host_cache.held = 48 * _GIB
    callback.on_substep_end(None, None, None)
    assert host_cache.empty_calls == 0 and host_cache.held == 48 * _GIB

    host_cache.held = 48 * _GIB + 1
    callback.on_substep_end(None, None, None)
    assert host_cache.empty_calls == 1 and host_cache.held == 0

    host_cache.held = 90 * _GIB
    callback.on_step_end(None, None, None)
    assert host_cache.empty_calls == 2

    host_cache.held = 12 * _GIB
    logs = {}
    callback.on_log(None, None, None, logs=logs)
    assert logs == {"memory/pinned_host_gib": 12.0, "memory/pinned_host_releases": 2}


def test_an_empty_host_allocator_reads_as_holding_nothing(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "host_memory_stats", dict)
    logs = {}
    PinnedHostCacheCallback().on_log(None, None, None, logs=logs)
    assert logs["memory/pinned_host_gib"] == 0.0


@pytest.mark.parametrize(
    ("gradient_checkpointing", "gc_kwargs", "installed"),
    [
        (True, {"use_reentrant": False, "offload": True}, True),
        (True, {"use_reentrant": False, "offload": False}, False),
        (True, None, False),
        (False, {"offload": True}, False),
    ],
)
def test_installed_only_when_checkpointing_offloads_activations(gradient_checkpointing, gc_kwargs, installed) -> None:
    args = SimpleNamespace(enable_efficiency_metrics=False, enable_moe_metrics=False, enable_torch_profiler=False)
    training_config = SimpleNamespace(
        logging_steps=1, gradient_checkpointing=gradient_checkpointing, gradient_checkpointing_kwargs=gc_kwargs
    )
    model = torch.nn.Linear(2, 2)
    model.config = SimpleNamespace()
    callbacks = build_run_callbacks(
        args,
        training_config,
        model,
        make_parallelism_config(world_size=1, gpus_per_node=1),
        balancing_mode="none",
    )
    assert any(isinstance(cb, PinnedHostCacheCallback) for cb in callbacks) is installed


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
