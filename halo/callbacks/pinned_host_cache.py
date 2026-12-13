"""The bound on the pinned host memory that activation offload leaves cached on each rank."""

import logging

import torch
from transformers import TrainerCallback

from halo.env import env_positive_int

logger = logging.getLogger(__name__)

PINNED_HOST_CACHE_LIMIT_BYTES = env_positive_int("HALO_PINNED_HOST_CACHE_LIMIT_GB", 48) << 30


def _held_bytes() -> int:
    return torch.cuda.host_memory_stats().get("allocated_bytes.current", 0)


class PinnedHostCacheCallback(TrainerCallback):
    """Releases this rank's cached pinned host memory at the end of a micro-step once it holds more than the limit.

    Activation offload copies saved activations into PyTorch's caching host allocator, which keeps every freed block
    and reuses one only for a request in its power-of-two size class, so rows of varying length grow the cache on every
    rank until host RAM runs out."""

    def __init__(self, limit_bytes: int = PINNED_HOST_CACHE_LIMIT_BYTES):
        self.limit_bytes = limit_bytes
        self.releases = 0

    def on_substep_end(self, args, state, control, **kwargs):
        self._release_over_limit()

    def on_step_end(self, args, state, control, **kwargs):
        self._release_over_limit()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            logs["memory/pinned_host_gib"] = _held_bytes() / 2**30
            logs["memory/pinned_host_releases"] = self.releases

    def _release_over_limit(self) -> None:
        held = _held_bytes()
        if held > self.limit_bytes:
            torch._C._host_emptyCache()
            self.releases += 1
            logger.debug(f"Released {held / 2**30:.1f} GiB of cached pinned host memory")
