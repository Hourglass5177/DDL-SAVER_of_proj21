"""Step-based KV Cache simulation engine.

The engine models the lifecycle of LLM inference requests across a
three-tier memory hierarchy (GPU → CPU → NVMe).  Each simulation step
corresponds to one decode iteration for all active requests.

Emits proj21 unified KV events (BlockStored, BlockRemoved) during
simulation, which can be compared against real vLLM/LMCache traces.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

from src.events import BlockStored as BlockStoredEvent, BlockRemoved as BlockRemovedEvent
from src.events import KVEvent
from src.simulator.core.block import KVBlock
from src.simulator.core.request import Request, Phase
from src.simulator.memory.hierarchy import MemoryHierarchy, GPU, CPU, NVME
from src.simulator.metrics.collector import MetricsCollector

if TYPE_CHECKING:
    from src.simulator.model.config import ModelConfig
    from src.simulator.policy.base import (
        PlacementPolicy,
        EvictionPolicy,
        MigrationPolicy,
        PrefetchPolicy,
        LoadingPolicy,
        CompressionPolicy,
    )

# Tier name constants for events
_TIER_EVENT_MEDIUM = {GPU: "gpu", CPU: "cpu", NVME: "nvme"}


class SimulationEngine:
    """Step-based KV Cache simulation engine.

    Models the full lifecycle:
      1. Request arrival → prefill (allocate KV blocks for prompt tokens)
      2. Each decode step → read all historical blocks + write new block
      3. Request completion → mark blocks freeable (evicted naturally)

    Usage::

        engine = SimulationEngine(model_cfg, hierarchy, policies, block_size=16)
        engine.submit_requests(workload)
        while engine.step():
            pass  # runs until all requests complete
        engine.reporter.print_console()
    """

    def __init__(
        self,
        model_cfg: "ModelConfig",
        hierarchy: MemoryHierarchy,
        placement: "PlacementPolicy",
        eviction: "EvictionPolicy",
        migration: "MigrationPolicy",
        prefetch: "PrefetchPolicy",
        loading: "LoadingPolicy | None" = None,
        compression: "CompressionPolicy | None" = None,
        block_size: int = 16,
        chunk_size: int | None = None,
        seed: int = 42,
    ):
        self.model_cfg = model_cfg
        self.hierarchy = hierarchy
        self.placement = placement
        self.eviction = eviction
        self.migration = migration
        self.prefetch_policy = prefetch
        self.loading_policy = loading  # None → always load (default behavior)
        self.compression_policy = compression  # None → never compress (baseline)
        self.block_size = block_size
        self.chunk_size = chunk_size if chunk_size is not None else block_size

        # Cross-policy coordination: shared eviction pressure signal
        self._eviction_count_this_step: int = 0
        self._eviction_pressure_ema: float = 0.0
        self._load_count_this_step: int = 0
        self._load_pressure_ema: float = 0.0

        # State
        self._step: int = 0
        self._next_block_id: int = 0
        self._all_requests: List[Request] = []
        self._active_requests: List[Request] = []
        self._finished_requests: List[Request] = []
        self._pending_arrivals: Dict[int, List[Request]] = {}  # step → requests

        # chunk_hash → block_id mapping for prefix cache hit detection
        self._hash_to_block: Dict[str, int] = {}

        # Collected KV events (emitted during simulation)
        self._events: List[KVEvent] = []

        # Metrics
        self.metrics = MetricsCollector()
        self._saver_coordinator = None

        # Per-step recompute penalty: recompute consumes GPU compute cycles
        # that compete with decode.  This makes load-vs-recompute a real tradeoff.
        self._step_recompute_penalty_us: float = 0.0

        # Per-step I/O bandwidth budget (bytes).  Loading and prefetch share
        # the same PCIe bus.  When budget is exhausted, transfers queue up
        # and incur additional latency.  This makes chunk_size and prefetch
        # aggressiveness real decisions.
        self._step_io_budget_bytes: float = 0.0
        self._step_io_used_bytes: float = 0.0

        # Bind model to hierarchy for byte calculations
        self.hierarchy.set_model(model_cfg)

    # ---- public API ----

    def set_saver_coordinator(self, coordinator) -> None:
        """Register SAVER coordinator for joint policy optimization."""
        self._saver_coordinator = coordinator
        if hasattr(self.eviction, 'coordinator'):
            coordinator.register_eviction(self.eviction)
        if self.loading_policy and hasattr(self.loading_policy, 'coordinator'):
            coordinator.register_loading(self.loading_policy)
        if self.prefetch_policy and hasattr(self.prefetch_policy, 'coordinator'):
            coordinator.register_prefetch(self.prefetch_policy)
        if self.compression_policy and hasattr(self.compression_policy, 'coordinator'):
            coordinator.register_compression(self.compression_policy)

    def submit_requests(self, requests: List[Request]) -> None:
        """Register requests for simulation.

        Requests are queued by their arrival_step and processed
        when the simulation reaches that step.
        """
        for req in requests:
            step = req.arrival_step
            self._pending_arrivals.setdefault(step, []).append(req)

    def step(self) -> bool:
        """Advance the simulation by one decode step.

        Returns:
            True if there are still active requests or pending arrivals.
            False when all requests are finished and no arrivals remain.
        """
        self._step += 1

        # 0. SAVER coordinator pre-step (phase detection, signal sync)
        if hasattr(self, '_saver_coordinator') and self._saver_coordinator:
            finished_ids = frozenset(r.request_id for r in self._finished_requests)
            self._saver_coordinator.pre_step(
                self._step, list(self._active_requests), finished_ids)

        # 1. Handle new arrivals at this step
        self._process_arrivals()

        # 2. Run one decode iteration for each active request
        self._process_decode_step()

        # 3. Run prefetch (before accesses of the *next* step)
        self._run_prefetch()

        # 4. Check for GPU pressure and evict if needed
        self._evict_if_needed()

        # 5. SAVER coordinator post-step (regret aggregation, weight update)
        if hasattr(self, '_saver_coordinator') and self._saver_coordinator:
            coord = self._saver_coordinator
            coord.eviction_pressure = getattr(self, '_eviction_pressure_ema', 0.0)
            coord.loading_pressure = getattr(self, '_load_pressure_ema', 0.0)
            if self.prefetch_policy and hasattr(self.prefetch_policy, 'get_prefetch_pressure'):
                coord.prefetch_pressure = self.prefetch_policy.get_prefetch_pressure()
            coord.post_step(self._step)

        # 6. Finish step metrics
        self.metrics.end_step()
        self._start_step_metrics()

        # Continue while there are active requests or pending arrivals
        return (
            len(self._active_requests) > 0
            or any(
                step >= self._step
                for step in self._pending_arrivals
                if self._pending_arrivals[step]
            )
        )

    def run(self) -> None:
        """Run the simulation to completion."""
        self._start_step_metrics()
        while self.step():
            pass

    # ---- internal: step phases ----

    def _process_arrivals(self) -> None:
        """Handle new request arrivals at the current step."""
        arrivals = self._pending_arrivals.pop(self._step, [])
        for req in arrivals:
            self._do_prefill(req)

    def _process_decode_step(self) -> None:
        """One decode iteration for every active request."""
        for req in list(self._active_requests):
            if req.phase == Phase.FINISHED:
                continue

            # Skip stalled requests (e.g., waiting for tool call result)
            if req.stall_until_step > 0 and self._step < req.stall_until_step:
                continue

            # --- READ: access all allocated blocks (attention over history) ---
            for bid in req.allocated_blocks:
                self._access_block(bid, req.request_id)

            # --- WRITE: generate one token, maybe allocate a new block ---
            req.advance_decode()

            if req.total_tokens % self.block_size == 0:
                # Need a new block for the next set of tokens
                new_block = self._allocate_block(req)

                # Use chunk_hash from request if available (beam search decode)
                # token_start of the new block determines which chunk it covers
                hash_idx = new_block.token_start // self.block_size
                if hash_idx < len(req.chunk_hashes):
                    new_block.chunk_hash = req.chunk_hashes[hash_idx]
                    self._hash_to_block[req.chunk_hashes[hash_idx]] = new_block.block_id

                self._place_block(new_block)
                req.allocated_blocks.append(new_block.block_id)

            # --- Check completion ---
            if req.current_step >= req.max_output_len:
                self._finish_request(req)

    def _run_prefetch(self) -> None:
        """Schedule prefetch operations for blocks likely needed soon."""
        gpu_tier = self.hierarchy.tiers[GPU]
        gpu_free = gpu_tier.free

        if gpu_free <= 0:
            return

        finished_ids = frozenset(r.request_id for r in self._finished_requests)

        # Use formal coordination APIs (not private attributes)
        eviction_pressure = self.eviction.get_eviction_pressure()
        if eviction_pressure == 0.0:
            eviction_pressure = self._eviction_pressure_ema  # fallback: engine-computed
        loading_pressure = self._load_pressure_ema
        if self.loading_policy is not None:
            loading_pressure = max(loading_pressure, self.loading_policy.get_load_rate())

        prefetch_ids = self.prefetch_policy.schedule(
            self.hierarchy, self._active_requests, self._step, gpu_free,
            finished_request_ids=finished_ids,
            eviction_pressure=float(eviction_pressure),
            loading_pressure=float(loading_pressure),
        )

        self.metrics.record_prefetch_issued(prefetch_ids, self._step)

        # Notify prefetch policy of issued prefetches
        self.prefetch_policy.on_prefetch_issued(prefetch_ids, self._step)

        # ── Wire loading↔prefetch coordination ──
        prefetch_active = len(prefetch_ids) > 0
        if self.loading_policy is not None:
            # Notify loading policy of predicted blocks (SAVER bridge)
            if hasattr(self.loading_policy, 'set_predicted_blocks'):
                self.loading_policy.set_predicted_blocks(prefetch_ids)
            # Notify loading policy of prefetch activity (bidirectional)
            if hasattr(self.loading_policy, 'set_prefetch_state'):
                prefetch_hits = self.metrics.prefetch_used
                prefetch_total = self.metrics.prefetch_issued
                self.loading_policy.set_prefetch_state(
                    active=prefetch_active,
                    prefetched_count=prefetch_total,
                    prefetch_hits=prefetch_hits,
                )
            # Notify loading policy of eviction pressure
            if hasattr(self.loading_policy, 'set_eviction_pressure'):
                self.loading_policy.set_eviction_pressure(eviction_pressure)

        # ── Wire eviction↔prefetch coordination ──
        if prefetch_active and self.metrics.prefetch_issued > 0:
            hit_rate = self.metrics.prefetch_used / self.metrics.prefetch_issued
            waste_rate = 1.0 - hit_rate
            if hasattr(self.eviction, 'set_prefetch_feedback'):
                self.eviction.set_prefetch_feedback(hit_rate, waste_rate)
        # Also notify eviction of loading pressure
        if self.loading_policy is not None and hasattr(self.eviction, 'set_loading_pressure'):
            self.eviction.set_loading_pressure(loading_pressure)

        for bid in prefetch_ids:
            self._promote_block(bid)

    def _evict_if_needed(self) -> None:
        """Manage GPU tier: proactive demotion then reactive eviction.

        First, the migration policy proactively demotes cold/idle blocks
        to free GPU headroom before pressure forces eviction.  Then the
        eviction policy reactively evicts blocks if GPU is still full.
        """
        gpu_tier = self.hierarchy.tiers[GPU]

        active_ids = frozenset(r.request_id for r in self._active_requests)
        finished_ids = frozenset(r.request_id for r in self._finished_requests)

        # Phase 1: Proactive demotion (migration policy)
        # Only run periodically to avoid ping-pong: demoted blocks
        # get immediately re-promoted on next access if demotion is
        # too aggressive.  Every 5 steps with a small batch is
        # sufficient for cold-block detection.
        if self._step % 5 == 0:
            max_demote = max(1, gpu_tier.size // 16)
            demote_candidates = self.migration.select_for_demotion(
                gpu_tier, self.hierarchy, max_demote,
            )
            for bid in demote_candidates:
                if bid in gpu_tier.blocks:
                    self._evict_from_gpu(bid)

        # Phase 2: Reactive eviction (eviction policy)
        evicted_this_call = 0
        while gpu_tier.is_full:
            victim_id = self.eviction.select_victim(
                gpu_tier, self.hierarchy,
                active_request_ids=active_ids,
                finished_request_ids=finished_ids,
                current_step=self._step,
            )
            if victim_id is None:
                break
            self._evict_from_gpu(victim_id)
            evicted_this_call += 1

        # Update eviction pressure EMA (shared signal for cross-policy coordination)
        gpu_cap = max(1, gpu_tier.capacity_blocks)
        rate = evicted_this_call / gpu_cap
        alpha = 0.3
        self._eviction_pressure_ema = alpha * rate + (1 - alpha) * self._eviction_pressure_ema

        # Update loading pressure EMA (promotions from lower tiers to GPU)
        load_rate = self._load_count_this_step / gpu_cap
        self._load_pressure_ema = alpha * load_rate + (1 - alpha) * self._load_pressure_ema
        self._load_count_this_step = 0

        # Distribute recompute penalty: GPU time spent on recompute
        # adds to total access latency without increasing access count
        if self._step_recompute_penalty_us > 0:
            self.metrics.record_recompute_penalty(self._step_recompute_penalty_us)

        # Bandwidth congestion penalty: I/O exceeding the per-step budget
        # delays all accesses as transfers queue up on the PCIe bus
        if self._step_io_used_bytes > self._step_io_budget_bytes:
            excess_bytes = self._step_io_used_bytes - self._step_io_budget_bytes
            cpu_bw_bytes_per_us = self.hierarchy.tiers[CPU].read_bw_gbps * 1000.0
            penalty_us = excess_bytes / max(1.0, cpu_bw_bytes_per_us)
            if penalty_us > 0:
                self.metrics.record_recompute_penalty(penalty_us)

    # ---- internal: event emission ----

    def _emit_block_stored(self, block: KVBlock) -> None:
        """Emit a BlockStored event for a placed block."""
        ev = BlockStoredEvent(
            timestamp=float(self._step),
            request_id=block.request_id,
            origin="synthetic",
            block_hashes=[block.chunk_hash] if block.chunk_hash else [],
            parent_block_hash=block.parent_chunk_hash,
            token_ids=[],  # simulator doesn't track token IDs
            block_size=block.token_count,
            medium=block.medium,
            group_idx=block.group_idx,
            kv_cache_spec_kind=block.kv_cache_spec_kind,
            kv_cache_spec_sliding_window=block.kv_cache_spec_sliding_window,
            chunk_granularity=self.block_size,
        )
        self._events.append(ev)
        self.metrics.record_event("BlockStored")

    def _emit_block_removed(
        self, block: KVBlock, reason: str, destination_medium: str | None = None
    ) -> None:
        """Emit a BlockRemoved event for an evicted/demoted block."""
        ev = BlockRemovedEvent(
            timestamp=float(self._step),
            request_id=block.request_id,
            origin="synthetic",
            block_hashes=[block.chunk_hash] if block.chunk_hash else [],
            medium=block.medium,
            group_idx=block.group_idx,
            reason=reason,
            destination_medium=destination_medium,
        )
        self._events.append(ev)
        self.metrics.record_event("BlockRemoved")

    # ---- internal: block operations ----

    def _allocate_block(self, req: Request) -> KVBlock:
        """Create a new KV block for a request.

        Computes parent_chunk_hash from the chain-prefix relationship:
        the previous block's hash becomes this block's parent.
        """
        bid = self._next_block_id
        self._next_block_id += 1

        token_start = req.total_tokens - self.block_size
        token_count = min(self.block_size, req.total_output_tokens - token_start)

        # Compute parent hash from the chain-prefix relationship
        hash_idx = token_start // self.block_size
        parent_hash = None
        chunk_hash = None
        if hash_idx < len(req.chunk_hashes):
            chunk_hash = req.chunk_hashes[hash_idx]
            if hash_idx > 0:
                parent_hash = req.chunk_hashes[hash_idx - 1]

        return KVBlock(
            block_id=bid,
            request_id=req.request_id,
            token_start=token_start,
            token_count=token_count,
            last_access_step=self._step,
            access_count=1,
            chunk_hash=chunk_hash,
            parent_chunk_hash=parent_hash,
            group_idx=req.group_idx,
            insert_step=self._step,
        )

    def _place_block(self, block: KVBlock) -> None:
        """Place a new block into the hierarchy via the placement policy.

        Records the target tier as the block's medium and emits a
        BlockStored event.  If the placement causes a cascade eviction
        (lost block), emits a BlockRemoved for the lost block.

        If the block is placed into a non-GPU tier and a compression
        policy is active, the block may be compressed.
        """
        target_tier = self.placement.select_tier(
            block, self.hierarchy, self._active_requests
        )

        # ── Compress if placing directly to CPU/NVMe ──
        if target_tier != GPU and self.compression_policy is not None:
            original_size = block.size_bytes(self.model_cfg)
            if self.compression_policy.should_compress(block, target_tier, self._step):
                method, bits = self.compression_policy.compression_config(
                    block, target_tier, self._step,
                )
                compress_latency = self.compression_policy.compress_latency_us(
                    block, method, bits,
                )
                from src.simulator.policy.compression import CompressionConfig, QuantMethod, compute_theoretical_compression_ratio
                cfg = CompressionConfig(method=QuantMethod(method), bits=bits)
                block.original_size_bytes_cache = original_size
                block.compressed = True
                block.compression_method = method
                block.compression_bits = bits
                block.compression_ratio = compute_theoretical_compression_ratio(cfg)
                compressed_size = block.size_bytes(self.model_cfg)
                self.metrics.record_compression(
                    method=method, bits=bits,
                    original_bytes=original_size,
                    compressed_bytes=compressed_size,
                    latency_us=compress_latency,
                )
                self.compression_policy.on_compress(
                    block.block_id, method, bits, target_tier,
                )
                if compress_latency > 0:
                    self.metrics.total_latency_us += compress_latency

        lost = self.hierarchy.place(block, target_tier)

        # Record medium and emit BlockStored
        block.medium = _TIER_EVENT_MEDIUM.get(target_tier, "unknown")
        self._emit_block_stored(block)

        # Notify eviction policy of insertion (stateful policies track this)
        # Only notify for GPU tier since eviction policies manage GPU eviction
        if target_tier == GPU:
            self.eviction.on_insert(block.block_id, self.hierarchy.tiers[GPU], self._step)

        if lost is not None:
            self.metrics.record_final_eviction()
            self._emit_block_removed(lost, reason="eviction", destination_medium=None)
            # Clean up hash→block mapping for fully evicted blocks
            if lost.chunk_hash:
                self._hash_to_block.pop(lost.chunk_hash, None)

    def _access_block(self, block_id: int, request_id: str) -> None:
        """Handle a read access to a KV block.

        Records the hit/miss, updates LRU ordering, and decides
        whether to load (promote) the block to GPU or recompute it.
        """
        current_tier = self.hierarchy.locate(block_id)

        if current_tier is None:
            # Block is not in the hierarchy (was evicted from NVMe)
            self.metrics.record_miss()
            self.metrics.record_request_access(request_id, "uncached", 1000.0)
            return

        tier = self.hierarchy.tiers[current_tier]
        latency = tier.latency_us

        # Record the hit
        self.metrics.record_hit(tier.name, latency)
        self.metrics.record_request_access(request_id, tier.name, latency)

        # Check prefetch tracking — was this block prefetched?
        was_prefetched = block_id in self.metrics._prefetched_blocks
        self.metrics.record_access_to_prefetched(block_id)

        # Update block metadata
        block = self.hierarchy.get_block(block_id)
        if block is not None:
            block.record_access(self._step)

        # Update LRU order in the tier
        tier.touch(block_id)

        # Notify eviction policy of access (stateful policies track this)
        self.eviction.on_access(block_id, tier, self._step)

        # Notify loading policy of access (stateful policies track this)
        if self.loading_policy is not None:
            self.loading_policy.on_access(block_id, tier, self._step)

        # Notify compression policy of access (heat tracking)
        if self.compression_policy is not None:
            self.compression_policy.on_access(block_id, tier, self._step)

        # Notify prefetch policy of access (pattern learning)
        self.prefetch_policy.on_access(block_id, tier, self._step)

        # Notify prefetch policy of prefetch hit
        if was_prefetched:
            self.prefetch_policy.on_prefetch_hit(block_id, self._step)

        # Block already in GPU — nothing to do
        if current_tier == GPU:
            return

        # Block is outside GPU — consult loading policy
        if self.loading_policy is not None:
            active_ids = frozenset(r.request_id for r in self._active_requests)
            finished_ids = frozenset(r.request_id for r in self._finished_requests)
            should_load = self.loading_policy.should_load(
                block_id, current_tier, self.hierarchy, self.model_cfg,
                active_request_ids=active_ids,
                finished_request_ids=finished_ids,
                current_step=self._step,
            )
        else:
            should_load = True  # default: always load

        if should_load:
            self._promote_block(block_id)
        else:
            self._recompute_block(block_id)

    def _promote_block(self, block_id: int) -> None:
        """Promote a block up one or more tiers toward GPU.

        The block is removed from its current tier and placed into GPU.
        Emits BlockRemoved from the source tier and BlockStored at GPU.
        If GPU is full, a cascade eviction occurs.

        If the block is compressed, it is decompressed during promotion
        and the decompression latency is added to the migration cost.
        """
        self._load_count_this_step += 1
        current_tier = self.hierarchy.locate(block_id)
        if current_tier is None or current_tier == GPU:
            return  # already at top or not in hierarchy

        source_medium = _TIER_EVENT_MEDIUM.get(current_tier, "unknown")

        block = self.hierarchy.remove(block_id)
        if block is None:
            return

        # ── Decompress if the block was compressed ──
        decompress_latency = 0.0
        if block.compressed and self.compression_policy is not None:
            decompress_latency = self.compression_policy.decompress_latency_us(
                block, block.compression_method or "per_tensor",
                block.compression_bits or 8,
            )
            self.metrics.record_decompression(
                method=block.compression_method or "unknown",
                bits=block.compression_bits or 8,
                latency_us=decompress_latency,
            )
            # Notify policy
            self.compression_policy.on_decompress(
                block_id, block.compression_method or "unknown",
                block.compression_bits or 8,
            )
            # Restore block to uncompressed state
            block.compressed = False
            block.compression_method = None
            block.compression_bits = None
            block.compression_ratio = 1.0

        size_bytes = block.size_bytes(self.model_cfg)

        # Track I/O bandwidth consumption (loading and prefetch share PCIe bus)
        self._step_io_used_bytes += size_bytes

        # Place into GPU
        lost = self.hierarchy.place(block, GPU)
        self.metrics.record_migration(up=True, size_bytes=size_bytes)

        # Add decompression latency to recorded migration cost
        if decompress_latency > 0:
            self.metrics.total_latency_us += decompress_latency

        # Emit events
        self._emit_block_removed(block, reason="promotion", destination_medium="gpu")
        block.medium = "gpu"
        self._emit_block_stored(block)

        # Notify eviction policy of insertion into GPU
        self.eviction.on_insert(block_id, self.hierarchy.tiers[GPU], self._step)

        # Notify loading policy of successful load
        if self.loading_policy is not None:
            self.loading_policy.on_load(block_id, current_tier, size_bytes, self._step)

        if lost is not None:
            self.metrics.record_final_eviction()
            self._emit_block_removed(lost, reason="eviction", destination_medium=None)
            if lost.chunk_hash:
                self._hash_to_block.pop(lost.chunk_hash, None)

    def _recompute_block(self, block_id: int) -> None:
        """Recompute a block's KV cache on GPU instead of loading it.

        The block is removed from its current tier and placed into GPU,
        paying compute FLOP cost instead of I/O migration cost.  Emits
        events for the tier transition and records recompute metrics.
        """
        current_tier = self.hierarchy.locate(block_id)
        if current_tier is None or current_tier == GPU:
            return

        source_medium = _TIER_EVENT_MEDIUM.get(current_tier, "unknown")

        block = self.hierarchy.remove(block_id)
        if block is None:
            return

        # Compute recompute cost
        recompute_us = self.model_cfg.recompute_cost_us(block.token_count)
        size_bytes = block.size_bytes(self.model_cfg)

        # Recompute consumes GPU compute cycles — accumulate per-step penalty
        self._step_recompute_penalty_us += recompute_us

        # Place into GPU (may cascade-evict another block)
        lost = self.hierarchy.place(block, GPU)
        self.metrics.record_recompute(
            count=1,
            recompute_us=recompute_us,
            size_bytes=size_bytes,
            source_tier=source_medium,
        )

        # Emit events
        self._emit_block_removed(block, reason="recompute", destination_medium="gpu")
        block.medium = "gpu"
        self._emit_block_stored(block)

        # Notify eviction policy of (re)insertion into GPU
        self.eviction.on_insert(block_id, self.hierarchy.tiers[GPU], self._step)

        # Notify loading policy of recompute decision
        if self.loading_policy is not None:
            self.loading_policy.on_recompute(
                block_id, current_tier, size_bytes, recompute_us, self._step,
            )

        if lost is not None:
            self.metrics.record_final_eviction()
            self._emit_block_removed(lost, reason="eviction", destination_medium=None)
            if lost.chunk_hash:
                self._hash_to_block.pop(lost.chunk_hash, None)

    def _evict_from_gpu(self, block_id: int) -> None:
        """Evict a block from GPU, cascading it downward.

        Emits a BlockRemoved event for the source tier.  If the block
        lands in CPU, its medium is updated and a BlockStored is emitted
        for the new tier.  If a block is lost from NVMe entirely, emits
        a final BlockRemoved.

        If a compression policy is active, the block may be compressed
        before storing to CPU/NVMe.
        """
        block = self.hierarchy.tiers[GPU].remove(block_id)
        if block is None:
            return

        # Prefetch waste: block was prefetched but evicted before access
        if block_id in self.metrics._prefetched_blocks:
            del self.metrics._prefetched_blocks[block_id]
            self.prefetch_policy.on_prefetch_waste(block_id, self._step)
            waste_bytes = block.size_bytes(self.model_cfg)
            cpu_bw = self.hierarchy.tiers[CPU].read_bw_gbps * 1000.0
            self.metrics.record_recompute_penalty(waste_bytes / max(1.0, cpu_bw))

        # Notify eviction policy before the block cascades downward
        self.eviction.on_evict(block_id, self.hierarchy.tiers[GPU])

        # Notify compression policy of eviction
        if self.compression_policy is not None:
            self.compression_policy.on_evict(block_id, self.hierarchy.tiers[GPU])

        # Notify loading policy of eviction (stateful policies track this)
        if self.loading_policy is not None:
            self.loading_policy.on_evict(block_id, self.hierarchy.tiers[GPU])

        # Notify prefetch policy of eviction
        self.prefetch_policy.on_evict(block_id, self.hierarchy.tiers[GPU])

        # Notify prefetch policy if a prefetched block was wasted
        if block_id in self.metrics._prefetched_blocks:
            self.prefetch_policy.on_prefetch_waste(block_id, self._step)

        source_medium = block.medium
        original_size = block.size_bytes(self.model_cfg)
        self.hierarchy._block_location.pop(block_id, None)

        # ── Compress block if policy says so ──
        dest_tier = CPU
        compress_latency = 0.0
        if self.compression_policy is not None and self.compression_policy.should_compress(
            block, dest_tier, self._step,
        ):
            method, bits = self.compression_policy.compression_config(
                block, dest_tier, self._step,
            )
            compress_latency = self.compression_policy.compress_latency_us(block, method, bits)
            # Apply compression to block
            block.original_size_bytes_cache = original_size
            from src.simulator.policy.compression import CompressionConfig, QuantMethod, compute_theoretical_compression_ratio
            cfg = CompressionConfig(method=QuantMethod(method), bits=bits)
            block.compressed = True
            block.compression_method = method
            block.compression_bits = bits
            block.compression_ratio = compute_theoretical_compression_ratio(cfg)
            # Record metric
            compressed_size = block.size_bytes(self.model_cfg)
            self.metrics.record_compression(
                method=method, bits=bits,
                original_bytes=original_size,
                compressed_bytes=compressed_size,
                latency_us=compress_latency,
            )
            self.compression_policy.on_compress(block_id, method, bits, dest_tier)

        # Place into CPU (may cascade further to NVMe)
        size_bytes = block.size_bytes(self.model_cfg)
        lost = self.hierarchy.place(block, CPU)
        self.metrics.record_migration(up=False, size_bytes=size_bytes)

        # Add compression latency to total
        if compress_latency > 0:
            self.metrics.total_latency_us += compress_latency

        # Emit BlockRemoved from the source tier
        dest_medium = _TIER_EVENT_MEDIUM.get(CPU, "cpu")
        self._emit_block_removed(block, reason="eviction", destination_medium=dest_medium)

        # Update medium and emit BlockStored at destination
        block.medium = dest_medium
        self._emit_block_stored(block)

        if lost is not None:
            self.metrics.record_final_eviction()
            self._emit_block_removed(lost, reason="eviction", destination_medium=None)
            if lost.chunk_hash:
                self._hash_to_block.pop(lost.chunk_hash, None)

    # ---- internal: request lifecycle ----

    def _do_prefill(self, req: Request) -> None:
        """Execute the prefill phase for a newly arrived request.

        Uses chunk_hashes (if available) for prefix cache hit detection.
        A chunk_hash that matches an existing block still in the hierarchy
        is a *prefix hit* — the block is reused without allocation.
        Otherwise a new block is allocated and the hash→block mapping is stored.
        """
        req.phase = Phase.PREFILL

        num_blocks = (req.prompt_len + self.block_size - 1) // self.block_size
        has_hashes = bool(req.chunk_hashes)

        prefill_latency = 0.0
        prefix_hits = 0
        prefix_misses = 0

        for i in range(num_blocks):
            chunk_hash = req.chunk_hashes[i] if i < len(req.chunk_hashes) else None

            # ── prefix cache lookup ──
            if chunk_hash is not None and chunk_hash in self._hash_to_block:
                existing_bid = self._hash_to_block[chunk_hash]
                if self.hierarchy.locate(existing_bid) is not None:
                    # PREFIX HIT — reuse existing block
                    req.allocated_blocks.append(existing_bid)
                    prefix_hits += 1
                    # Touch the block and increment shared reference count
                    loc = self.hierarchy.locate(existing_bid)
                    if loc is not None:
                        self.hierarchy.tiers[loc].touch(existing_bid)
                        self.eviction.on_access(existing_bid, self.hierarchy.tiers[loc], self._step)
                    block = self.hierarchy.get_block(existing_bid)
                    if block is not None:
                        block.record_access(self._step)
                        block.ref_count += 1
                    continue
                else:
                    # Stale mapping — block was fully evicted
                    del self._hash_to_block[chunk_hash]

            # ── MISS — allocate a new block ──
            prefix_misses += 1
            bid = self._next_block_id
            self._next_block_id += 1

            token_start = i * self.block_size
            token_count = min(self.block_size, req.prompt_len - token_start)

            # Compute parent hash from chain-prefix relationship
            parent_hash = None
            if i > 0 and i - 1 < len(req.chunk_hashes):
                parent_hash = req.chunk_hashes[i - 1]

            block = KVBlock(
                block_id=bid,
                request_id=req.request_id,
                token_start=token_start,
                token_count=token_count,
                last_access_step=self._step,
                access_count=1,
                chunk_hash=chunk_hash,
                parent_chunk_hash=parent_hash,
                group_idx=req.group_idx,
                insert_step=self._step,
            )

            self._place_block(block)
            req.allocated_blocks.append(bid)

            # Store hash→block mapping for future prefix detection
            if chunk_hash is not None:
                self._hash_to_block[chunk_hash] = bid

            # Estimate prefill latency (writing to the placed tier)
            loc = self.hierarchy.locate(bid)
            if loc is not None:
                prefill_latency += self.hierarchy.tiers[loc].latency_us

        # Record prefix cache metrics
        if has_hashes:
            self.metrics.record_prefix_hits(prefix_hits)
            self.metrics.record_prefix_misses(prefix_misses)

        req.phase = Phase.DECODE
        req.current_step = 0
        self._active_requests.append(req)
        self._all_requests.append(req)

        self.metrics.record_prefill(
            req.request_id, num_blocks, req.prompt_len,
            req.max_output_len, req.arrival_step, prefill_latency,
        )

    def _finish_request(self, req: Request) -> None:
        """Mark a request as finished."""
        req.finish(self._step)
        self._active_requests.remove(req)
        self._finished_requests.append(req)
        self.metrics.record_request_finish(req.request_id, self._step)

    # ---- internal: metrics ----

    def _start_step_metrics(self) -> None:
        """Begin metrics collection for the current step."""
        self._step_recompute_penalty_us = 0.0
        # Per-step I/O budget: CPU read bandwidth × 1ms window (typical decode step)
        cpu_bw = self.hierarchy.tiers[CPU].read_bw_gbps
        self._step_io_budget_bytes = cpu_bw * 1e9 * 0.001  # GB/s → bytes/ms
        self._step_io_used_bytes = 0.0
        gpu = self.hierarchy.tiers[GPU]
        cpu = self.hierarchy.tiers[CPU]
        nvme = self.hierarchy.tiers[NVME]
        self.metrics.start_step(
            step=self._step,
            gpu_used=gpu.size,
            cpu_used=cpu.size,
            nvme_used=nvme.size,
            active_requests=len(self._active_requests),
        )

    # ---- accessors ----

    def get_events(self) -> List[KVEvent]:
        """Return collected KV events from this simulation run."""
        return list(self._events)

    @property
    def current_step(self) -> int:
        """The current simulation step number."""
        return self._step

    @property
    def active_count(self) -> int:
        return len(self._active_requests)

    @property
    def finished_count(self) -> int:
        return len(self._finished_requests)

    @property
    def total_requests(self) -> int:
        return len(self._all_requests)

    def summary(self) -> dict:
        """Return a combined summary of simulation state and metrics."""
        ms = self.metrics.summary()
        ms["simulation"] = {
            "total_steps": self._step,
            "active_requests": self.active_count,
            "finished_requests": self.finished_count,
            "total_requests": self.total_requests,
        }
        ms["hierarchy"] = self.hierarchy.snapshot()
        ms["model"] = {
            "name": self.model_cfg.name,
            "num_layers": self.model_cfg.num_layers,
            "num_kv_heads": self.model_cfg.num_kv_heads,
            "head_dim": self.model_cfg.head_dim,
            "bytes_per_block": self.model_cfg.bytes_per_block,
            "block_size": self.block_size,
            "chunk_size": self.chunk_size,
        }
        return ms
