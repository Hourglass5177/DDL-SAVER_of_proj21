"""Loading policies — load-vs-recompute decisions and chunk sizing.

LoadingPolicy is consulted when a block is accessed outside GPU.
It decides: load (pay I/O cost from CPU/NVMe into GPU) or recompute
(pay compute FLOP cost to regenerate KV on GPU).  It also controls
the loading granularity (chunk size in tokens).

Three strategies are provided:

- **FixedChunkLoading**: Always load, fixed chunk size (baseline).
- **AdaptiveChunkLoading**: Always load, chunk size adapts to bandwidth
  and GPU free space.
- **LoadOrRecompute**: Cost-based comparison — load when I/O is
  cheaper than recompute, otherwise recompute.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.simulator.policy.base import LoadingPolicy
from src.simulator.memory.hierarchy import GPU, CPU, NVME

if TYPE_CHECKING:
    from src.simulator.memory.hierarchy import MemoryHierarchy
    from src.simulator.model.config import ModelConfig


# ── helpers ──────────────────────────────────────────────────────────

def _estimate_load_cost_us(
    block_id: int,
    current_tier: int,
    hierarchy: "MemoryHierarchy",
    model_cfg: "ModelConfig",
) -> float:
    """Estimate I/O cost to load a block from *current_tier* into GPU.

    Returns:
        Migration time in microseconds: read from source + write to GPU.
    """
    return hierarchy.migration_cost_us(block_id, current_tier, GPU)


def _estimate_recompute_cost_us(
    block_id: int,
    hierarchy: "MemoryHierarchy",
    model_cfg: "ModelConfig",
) -> float:
    """Estimate compute cost to regenerate a block's KV cache on GPU.

    Returns:
        Recompute time in microseconds.
    """
    block = hierarchy.get_block(block_id)
    if block is None:
        return float("inf")
    return model_cfg.recompute_cost_us(block.token_count)


# ── FixedChunkLoading ─────────────────────────────────────────────────

class FixedChunkLoading(LoadingPolicy):
    """Always load blocks into GPU with a fixed chunk size.

    This is the baseline strategy: every block outside GPU is loaded
    (promoted) on access.  The chunk size is constant regardless of
    bandwidth or workload.

    Parameters:
        chunk_tokens: Number of tokens per load chunk (default 256,
                      matching LMCache's default chunk size).
    """

    def __init__(self, chunk_tokens: int = 256) -> None:
        self._chunk_tokens = chunk_tokens

    def should_load(
        self,
        block_id: int,
        current_tier: int,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
    ) -> bool:
        # Always load — baseline behavior
        return True

    def chunk_size(
        self,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
    ) -> int:
        return self._chunk_tokens


# ── AdaptiveChunkLoading ──────────────────────────────────────────────

class AdaptiveChunkLoading(LoadingPolicy):
    """Always load, but adapt chunk size to bandwidth and GPU pressure.

    The intuition: when GPU has plenty of free space and bandwidth is
    high, use larger chunks to amortize I/O overhead.  When GPU is
    tight, use smaller chunks so eviction doesn't waste large transfers.

    The chunk size is clamped between *min_chunk* and *max_chunk*
    tokens and scaled by:

    - **Bandwidth factor**: Higher read bandwidth from the source tier
      → larger chunks (better throughput per I/O op).
    - **Free space factor**: More free GPU slots → larger chunks (less
      risk of immediate eviction).

    Parameters:
        min_chunk: Minimum chunk size in tokens (default 64).
        max_chunk: Maximum chunk size in tokens (default 1024).
    """

    def __init__(self, min_chunk: int = 64, max_chunk: int = 1024) -> None:
        self.min_chunk = max(16, min_chunk)
        self.max_chunk = max(self.min_chunk, max_chunk)

    def should_load(
        self,
        block_id: int,
        current_tier: int,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
    ) -> bool:
        # Always load — chunk sizing is where adaptation happens
        return True

    def chunk_size(
        self,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
    ) -> int:
        gpu_tier = hierarchy.tiers[GPU]

        # Bandwidth factor: ratio of CPU read BW to baseline (16 GB/s)
        cpu_tier = hierarchy.tiers[CPU]
        bw_factor = cpu_tier.read_bw_gbps / 16.0
        bw_factor = max(0.5, min(bw_factor, 3.0))

        # Free-space factor: ratio of free GPU slots to capacity
        free_ratio = gpu_tier.free / max(1, gpu_tier.capacity_blocks)
        # Map [0, 1] → [0.3, 1.5]: tight GPU → shrink, spacious → grow
        space_factor = 0.3 + 1.2 * free_ratio

        # Base chunk size scaled by both factors
        base = 256  # default LMCache chunk
        adapted = int(base * bw_factor * space_factor)

        return max(self.min_chunk, min(self.max_chunk, adapted))


# ── LoadOrRecompute ───────────────────────────────────────────────────

class LoadOrRecompute(LoadingPolicy):
    """Cost-based load-vs-recompute decision.

    Compares the I/O cost of loading a block from its current tier
    into GPU against the compute cost of regenerating it on GPU.

    **Decision rule**::

        load_cost     = read_time(from_tier) + write_time(to_gpu)
        recompute_cost = flops_per_block / gpu_flops_per_us

        if load_cost < recompute_cost → LOAD
        else                          → RECOMPUTE

    A **safety margin** factor biases the decision toward loading
    (I/O) to avoid over-estimating GPU compute availability.  Values
    > 1.0 make recompute less likely.

    Parameters:
        chunk_tokens: Fixed chunk size for loads (default 256).
        safety_margin: Multiplier on recompute cost — higher values
                       favor loading (default 1.2).
    """

    def __init__(self, chunk_tokens: int = 256, safety_margin: float = 1.2) -> None:
        self._chunk_tokens = chunk_tokens
        self.safety_margin = safety_margin

    def should_load(
        self,
        block_id: int,
        current_tier: int,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
    ) -> bool:
        load_cost = _estimate_load_cost_us(block_id, current_tier, hierarchy, model_cfg)
        recompute_cost = _estimate_recompute_cost_us(block_id, hierarchy, model_cfg)

        # Apply safety margin: inflate recompute cost to bias toward loading
        return load_cost <= recompute_cost * self.safety_margin

    def chunk_size(
        self,
        hierarchy: "MemoryHierarchy",
        model_cfg: "ModelConfig",
    ) -> int:
        return self._chunk_tokens
