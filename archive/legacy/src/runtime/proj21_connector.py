"""proj21 KV Connector — wraps LMCacheConnectorV1 with strategy hooks.

This is the Stage 3 Phase 1 upgrade: Proj21Connector now subclasses
``LMCacheConnectorV1Dynamic`` (LMCache's v1 connector) and inserts proj21
strategy decisions at key scheduler-side decision points:

* ``get_num_new_matched_tokens`` — applies ``proj21.min_retrieve_tokens``
  threshold + loading/prefetch policy decisions on top of LMCache lookup.
* ``build_connector_meta`` — populates MetadataRegistry for eviction
  policy tag access; future hook for skip_save / preemption overrides.

Worker-side methods (load/save/register/shutdown) are fully inherited
from ``LMCacheConnectorV1Dynamic``, reusing LMCache's data-movement path.

Strategy parameters are passed via ``kv_connector_extra_config`` with a
``proj21.*`` prefix, keeping them separate from ``lmcache.*`` overrides::

    kv_connector_extra_config = {
        "proj21.eviction_policy": "PROJ21-HYBRID",
        "proj21.load_policy": "cost-aware-load",
        "proj21.prefetch_policy": "adaptive",
        "proj21.save_policy": "always-save",
        "proj21.min_retrieve_tokens": 512,
        "proj21.force_skip_save": False,
        "lmcache.save_decode_cache": False,
    }

Full parameter reference
------------------------
* ``proj21.eviction_policy`` (str, default ``"lru"``):
  One of ``lru``, ``lfu``, ``fifo``, ``greedy``, ``clock``,
  ``shared-aware``, ``phase-aware``, ``prefix-chain``, ``sieve``,
  ``cost-aware``, ``hyperbolic``, ``hybrid``, ``adaptive-hybrid``,
  ``completion-aware``, ``freq-guard``, ``lru-2``, ``gdsf``.
  Maps to ``LMCACHE_CACHE_POLICY`` env var on scheduler init.

* ``proj21.load_policy`` (str, default ``"always-load"``):
  One of ``always-load``, ``threshold-load``, ``completion-aware-load``,
  ``cost-aware-load``, ``adaptive-load``.  Controls whether cache hits
  are accepted or recomputed.

* ``proj21.prefetch_policy`` (str, default ``"no-prefetch"``):
  One of ``no-prefetch``, ``sequential``, ``priority-aware``,
  ``adaptive``.  Controls proactive cache warming.

* ``proj21.save_policy`` (str, default ``"always-save"``):
  One of ``always-save``, ``skip-decode``, ``skip-all``.
  ``always-save`` delegates to LMCache; ``skip-decode`` sets
  ``lmcache.save_decode_cache=False``; ``skip-all`` sets
  ``LMCACHE_FORCE_SKIP_SAVE=1``.

* ``proj21.min_retrieve_tokens`` (int, default 0):
  If the LMCache hit yields fewer external tokens than this threshold,
  the connector returns 0 so vLLM recomputes from scratch.

* ``proj21.force_skip_save`` (bool, default False):
  Globally skip all KV store operations.

* ``proj21.skip_save_decode`` (bool, default False):
  Reserved per-request decode-phase store suppression.

Verified with: vLLM 0.23.0, LMCache 0.4.7, Python 3.12, WSL2.
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any, Optional

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.logger import init_logger

from lmcache.integration.vllm.lmcache_connector_v1 import LMCacheConnectorV1Dynamic

from src.runtime.proj21_policy import (
    COMPRESSION_POLICIES,
    LOAD_POLICIES,
    PREFETCH_POLICIES,
    Proj21CompressionPolicy,
    Proj21LoadingPolicy,
    Proj21PrefetchPolicy,
    AlwaysLoadPolicy,
    NoPrefetchPolicy,
    MetadataRegistry,
    get_compression_policy,
    register_proj21_policies,
    set_proj21_config,
    _ensure_saver_imports,
)
from src.runtime.proj21_serde import register_proj21_serde

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request
    from vllm.v1.core.block_pool import BlockPool

logger = init_logger(__name__)


class Proj21Metadata(KVConnectorMetadata):
    """Opaque metadata blob sent from scheduler connector to worker connector.

    Currently a pass-through — the parent ``LMCacheConnectorMetadata``
    carries all necessary data.  Future phases will extend this with
    proj21-specific annotations (e.g. per-block eviction hints, prefetch
    window, compression decisions).  The hook point is
    ``build_connector_meta()`` which currently delegates to LMCache;
    when we begin overriding it, the return type will switch to this
    class.
    """

    pass


class Proj21Connector(LMCacheConnectorV1Dynamic):
    """proj21 KV Connector wrapping LMCacheConnectorV1 with strategy hooks.

    **Scheduler side** — extends LMCache's prefix lookup with a proj21
    *min_retrieve_tokens* threshold and a reserved hook for skip_save
    overrides.

    **Worker side** — fully delegated to LMCache (no overrides).

    Strategy parameters are read from ``kv_connector_extra_config``
    (``proj21.*`` prefix):

    * ``proj21.min_retrieve_tokens`` (int, default 0):
      If the LMCache hit yields fewer external tokens than this threshold,
      the connector returns 0 so vLLM recomputes from scratch.  LMCache's
      internal LoadSpec is still recorded so already-cached chunks are not
      re-stored.

    * ``proj21.force_skip_save`` (bool, default False):
      Globally skip all KV store operations (sets ``LMCACHE_FORCE_SKIP_SAVE``
      before LMCache initialisation).

    * ``proj21.skip_save_decode`` (bool, default False):
      Reserved for future per-request decode-phase store suppression.
      Currently mapped through ``lmcache.save_decode_cache`` (which
      defaults to ``False`` — decode KV is not saved by LMCache).
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: Optional[Any] = None,
    ):
        # ── Read proj21 strategy config BEFORE super().__init__() ──────
        # LMCache reads env vars (e.g. LMCACHE_FORCE_SKIP_SAVE) inside its
        # own __init__, so we must extract proj21 params first.
        extra: dict[str, Any] = {}
        if (
            hasattr(vllm_config, "kv_transfer_config")
            and vllm_config.kv_transfer_config is not None
            and vllm_config.kv_transfer_config.kv_connector_extra_config
        ):
            extra = vllm_config.kv_transfer_config.kv_connector_extra_config

        self._proj21_min_retrieve = int(extra.get("proj21.min_retrieve_tokens", 0))
        self._proj21_skip_save_decode = bool(
            extra.get("proj21.skip_save_decode", False)
        )
        self._proj21_force_skip_save = bool(
            extra.get("proj21.force_skip_save", False)
        )
        self._proj21_load_policy_name = str(
            extra.get("proj21.load_policy", "always-load")
        )
        self._proj21_save_policy = str(
            extra.get("proj21.save_policy", "always-save")
        )
        self._proj21_prefetch_name = str(
            extra.get("proj21.prefetch_policy", "no-prefetch")
        )

        # ── Auto-detect model architecture for cost model ───────────
        # Reads from vllm_config.model_config.hf_config to compute
        # accurate BYTES_PER_TOKEN and recompute FLOPs. Falls back to
        # Qwen3-1.7B defaults if hf_config is unavailable.
        #
        # Correct formula: layers * kv_heads * head_dim * 2(K+V) * dtype_bytes
        # Qwen3-1.7B: 28 * 8 * 128 * 2 * 2 = 114,688 bytes/token
        # (Previous hardcoded 28*128*2*2=14,336 was 8x off: missing head_dim factor
        #  and confusing num_kv_heads=8 with head_dim=128)
        try:
            model_cfg = getattr(vllm_config, 'model_config', None)
            if model_cfg is not None:
                hf = getattr(model_cfg, 'hf_config', None)
                if hf is not None:
                    self._num_layers = getattr(hf, 'num_hidden_layers', 28)
                    self._num_kv_heads = getattr(hf, 'num_key_value_heads', 8)
                    # head_dim: may be explicit or derived from hidden_size/num_heads
                    if hasattr(hf, 'head_dim') and hf.head_dim:
                        self._head_dim = hf.head_dim
                    else:
                        n_heads = getattr(hf, 'num_attention_heads', 16)
                        hidden = getattr(hf, 'hidden_size', 2048)
                        self._head_dim = hidden // n_heads if n_heads > 0 else 128
                    self._dtype_bytes = 2  # bfloat16/float16
                    self._bytes_per_token = int(
                        self._num_layers * self._num_kv_heads
                        * self._head_dim * 2 * self._dtype_bytes
                    )
                    # Empirically calibrated recompute cost (benchmark data).
                    # Qwen3-1.7B: ~200ms prefill for 1500 tokens on RTX 4060
                    # => ~133 us/token.  Includes full model FLOPs, CUDA kernel
                    # overhead, and memory bandwidth limits (effective ~5 TFLOPS).
                    # For 0.6B: ~87ms for 512 tokens => ~170 us/token.
                    # Use model-size-scaled estimate:
                    hidden = getattr(hf, 'hidden_size', 2048)
                    n_layers = self._num_layers
                    # Prefill cost scales ~linearly with layers*hidden²
                    # Calibrated on Qwen3-1.7B (28L, hidden=2048, ~133µs/tok)
                    ref_layers = 28; ref_hidden = 2048; ref_us_per_token = 130
                    scale = (n_layers * hidden * hidden) / (ref_layers * ref_hidden * ref_hidden)
                    self._recompute_us_per_token = ref_us_per_token * scale
                    self._gpu_tflops = 5.0  # effective prefill TFLOPS (realistic)
                    # Inject into extra so policies can read via _proj21_config
                    if extra is None:
                        extra = {}
                    extra.setdefault("proj21.bytes_per_token",
                                    str(self._bytes_per_token))
                    extra.setdefault("proj21.recompute_us_per_token",
                                    str(self._recompute_us_per_token))
                    extra.setdefault("proj21.gpu_tflops", str(self._gpu_tflops))
        except Exception:
            # Fallback to Qwen3-1.7B defaults
            self._num_layers = 28; self._num_kv_heads = 8; self._head_dim = 128
            self._dtype_bytes = 2
            self._bytes_per_token = 28 * 8 * 128 * 2 * 2  # 114,688
            self._recompute_us_per_token = 130.0  # calibrated on Qwen3-1.7B benchmark
            self._gpu_tflops = 5.0

        logger.info(
            "Proj21Connector: model %dL/%dKVH/%dHD → %d bytes/token, %.2e FLOPs/token",
            self._num_layers, self._num_kv_heads, self._head_dim,
            self._bytes_per_token, self._recompute_us_per_token,
        )

        # ── Apply save_policy via existing LMCache mechanisms ──────────
        if self._proj21_save_policy == "skip-all":
            os.environ["LMCACHE_FORCE_SKIP_SAVE"] = "1"
        elif self._proj21_save_policy == "skip-decode":
            # Ensure lmcache.save_decode_cache is False
            extra.setdefault("lmcache.save_decode_cache", False)
        # else "always-save": no override (delegate to LMCache defaults)

        # Ensure SAVER lazy imports are resolved before instantiation
        _ensure_saver_imports()
        load_cls = LOAD_POLICIES.get(self._proj21_load_policy_name)
        if load_cls is None:
            load_cls = AlwaysLoadPolicy
        self._proj21_loading: Proj21LoadingPolicy = load_cls()
        prefetch_cls = PREFETCH_POLICIES.get(self._proj21_prefetch_name)
        if prefetch_cls is None:
            prefetch_cls = NoPrefetchPolicy
        self._proj21_prefetch: Proj21PrefetchPolicy = prefetch_cls()

        # ── Compression policy (sql) ─────────────────────────────────
        self._proj21_compression_name = str(
            extra.get("proj21.compression_policy", "none")
        )
        self._proj21_compression: Proj21CompressionPolicy = get_compression_policy(
            self._proj21_compression_name,
        )
        # Register proj21 serde so LMCache's RemoteBackend can use it.
        register_proj21_serde()
        # Push compression defaults to global config for serde
        try:
            cfg = self._proj21_compression.compression_config(None, target_tier=1)
            extra.setdefault("proj21.compress_method", cfg.get("method", "per_tensor"))
            extra.setdefault("proj21.compress_bits", str(cfg.get("bits", 8)))
            extra.setdefault("proj21.skip_compress",
                           "true" if self._proj21_compression_name == "none" else "false")
        except Exception:
            extra.setdefault("proj21.skip_compress", "true")

        # ── SAVER coordinator instantiation ────────────────────────────
        self._saver_coordinator = None
        ev_policy = extra.get("proj21.eviction_policy", "")
        if (self._proj21_load_policy_name.startswith("saver")
                or self._proj21_prefetch_name.startswith("saver")
                or "saver" in ev_policy):
            try:
                from src.policy.saver_coordinator import SAVERCoordinator
                self._saver_coordinator = SAVERCoordinator(num_layers=28)
                if hasattr(self._proj21_loading, 'coordinator'):
                    setattr(self._proj21_loading, 'coordinator', self._saver_coordinator)
                    self._saver_coordinator.register_loading(self._proj21_loading)
                if hasattr(self._proj21_prefetch, 'coordinator'):
                    setattr(self._proj21_prefetch, 'coordinator', self._saver_coordinator)
                    self._saver_coordinator.register_prefetch(self._proj21_prefetch)
                logger.info("Proj21Connector: SAVERCoordinator initialized")
            except Exception as e:
                logger.debug("Proj21Connector: SAVERCoordinator init failed: %s", e)

        # ── Push proj21.* config to policy layer BEFORE policy creation ─
        # LMCache creates policies via POLICY_MAPPING[name]() with NO args.
        # Our policies read parameters from the global _proj21_config singleton
        # (populated by set_proj21_config) during their __init__.
        # Note: extra has already been populated with auto-detected model params
        # (bytes_per_token, recompute_us_per_token, gpu_tflops) above.
        # Store coordinator reference so LMCache-created eviction policy can read it
        if self._saver_coordinator is not None:
            extra["_coordinator"] = self._saver_coordinator
        set_proj21_config(extra)

        # Register proj21 policies into LMCache (BOTH scheduler AND worker need them)
        # The worker's LMCacheEngine uses POLICY_MAPPING for actual eviction decisions
        register_proj21_policies()

        # Set LMCache cache policy from proj21 config
        eviction_policy = str(extra.get("proj21.eviction_policy", "lru"))
        policy_key = eviction_policy.upper()
        if not policy_key.startswith("PROJ21-"):
            policy_key = f"PROJ21-{policy_key}"
        os.environ["LMCACHE_CACHE_POLICY"] = policy_key

        if self._proj21_force_skip_save:
            os.environ["LMCACHE_FORCE_SKIP_SAVE"] = "1"

        super().__init__(vllm_config, role, kv_cache_config)

        # ── Per-connector state (post-init) ────────────────────────────
        self._active_request_ids: set[str] = set()
        self._finished_request_ids: set[str] = set()
        # GPU block pool (populated by bind_gpu_block_pool)
        self._gpu_block_pool: Any = None
        # Blocks held for SAVER protection: request_id → [(block_id, score), ...]
        self._held_gpu_blocks: dict[str, list[tuple[int, float]]] = {}
        # Accumulated eviction pressure for weight updates
        self._gpu_eviction_pressure: float = 0.0
        self._gpu_eviction_count: int = 0

        role_str = "SCHEDULER" if role == KVConnectorRole.SCHEDULER else "WORKER"
        logger.info(
            "Proj21Connector: role=%s eviction=%s load=%s prefetch=%s save=%s "
            "min_retrieve=%d",
            role_str,
            os.environ.get("LMCACHE_CACHE_POLICY", "lru"),
            self._proj21_load_policy_name,
            self._proj21_prefetch_name,
            self._proj21_save_policy,
            self._proj21_min_retrieve,
        )

    # ═══════════════════════════════════════════════════════════════════
    #  Scheduler-side — strategy decision points
    # ═══════════════════════════════════════════════════════════════════

    def on_new_request(self, request: "Request") -> None:
        """Track new requests and inject metadata tags for eviction policies.

        Tags are injected through TWO paths for maximum reliability:

        1. **sampling_params.extra_args["kv_transfer_params"]** —
           LMCache's ``extract_request_configs()`` reads ``lmcache.*`` keys
           from here when ``RequestTracker.from_new_request()`` is called.
           This is the PRIMARY path for prefill blocks.

        2. **Direct RequestTracker update** — if the RequestTracker
           already exists (e.g. after preemption restore), we update
           ``request_configs`` directly.  This is the BACKUP path.

        3. **MetadataRegistry** — stores per-request phase for eviction
           policy fallback when CacheEngineKey.tags is empty.
        """
        super().on_new_request(request)
        req_id = getattr(request, 'request_id', None)
        if req_id is not None:
            self._active_request_ids.add(req_id)
            MetadataRegistry.get().set_request_phase(req_id, "prefill")

        # ── Path 1: Inject metadata tags via sampling_params ─────────
        # These tags flow through: sampling_params.extra_args
        # → kv_transfer_params → extract_request_configs
        # → RequestTracker.request_configs → ReqMeta
        # → CacheEngineKey.tags → policy._parse_tag()
        try:
            sp = getattr(request, 'sampling_params', None)
            if sp is not None and hasattr(sp, 'extra_args') and sp.extra_args is not None:
                kvt = sp.extra_args.setdefault("kv_transfer_params", {})
                # ref_count: shared prefix blocks have higher counts
                # (LMCache increments this internally for cached lookups)
                # ref_count=2 for prefill blocks (most likely shared prefixes);
                # decode blocks get ref_count=0 (private). _read_metadata
                # refines per-block based on token_start position.
                kvt["lmcache.tag.ref_count"] = "2"
                kvt["lmcache.tag.request_phase"] = "prefill"
                # token_start: position in the prompt (0 for prefill prefix)
                prompt_len = getattr(request, 'prompt_len', 0)
                if prompt_len <= 0:
                    prompt_ids = getattr(request, 'prompt_token_ids', None)
                    if prompt_ids is not None and hasattr(prompt_ids, '__len__'):
                        prompt_len = len(prompt_ids)
                kvt["lmcache.tag.token_start"] = "0"
                # token_count: vLLM page size (16) for per-block granularity
                kvt["lmcache.tag.token_count"] = "16"
                # parent_chunk_hash: tracked internally by LMCache; seed as empty
                kvt.setdefault("lmcache.tag.parent_chunk_hash", "")
        except Exception:
            logger.debug("Proj21Connector: tag injection via sampling_params skipped",
                         exc_info=True)

        # ── Path 2: Also update RequestTracker directly if available ─
        # This covers edge cases where extract_request_configs runs
        # before on_new_request (e.g. preemption restore).
        try:
            if req_id is not None:
                req_id_str = str(req_id)
                lmcache_impl = getattr(self, '_lmcache_engine', None)
                if lmcache_impl is not None:
                    trackers = getattr(lmcache_impl, '_request_trackers', None)
                    if trackers is not None and req_id_str in trackers:
                        tracker = trackers[req_id_str]
                        if tracker.request_configs is None:
                            tracker.request_configs = {}
                        tracker.request_configs.setdefault(
                            "lmcache.tag.ref_count", "2")
                        tracker.request_configs.setdefault(
                            "lmcache.tag.request_phase", "prefill")
                        tracker.request_configs.setdefault(
                            "lmcache.tag.token_start", "0")
                        tracker.request_configs.setdefault(
                            "lmcache.tag.token_count", "16")
        except Exception:
            logger.debug("Proj21Connector: RequestTracker tag update skipped",
                         exc_info=True)

    def bind_gpu_block_pool(self, gpu_block_pool: Any) -> None:
        """Store BlockPool reference for SAVER GPU eviction scoring."""
        self._gpu_block_pool = gpu_block_pool
        super().bind_gpu_block_pool(gpu_block_pool)

    def request_finished(self, request: "Request", block_ids: list[int]) -> tuple[bool, Any]:
        """Mark request finished — SAVER GPU block protection via touch().

        Uses BlockPool.touch() to bump ref_cnt on high-value prefix blocks,
        preventing them from being freed when the scheduler calls free_blocks().
        Low-value decode blocks are released normally.

        Held blocks are eventually released in build_connector_meta()
        after a configurable hold timeout.
        """
        result = super().request_finished(request, block_ids)
        req_id = getattr(request, 'request_id', None)
        if req_id is not None:
            self._active_request_ids.discard(req_id)
            self._finished_request_ids.add(req_id)
            MetadataRegistry.get().set_request_phase(req_id, "finished")

        # GPU block scoring: protect high-value prefix blocks via touch()
        if self._gpu_block_pool is not None and block_ids:
            try:
                protected_bids, evictable_bids = self._classify_gpu_blocks(block_ids)
                if protected_bids:
                    # touch() bumps ref_cnt → blocks survive free_blocks()
                    for bid, _score in protected_bids:
                        try:
                            block = self._gpu_block_pool.blocks[bid]
                            if block is not None:
                                self._gpu_block_pool.touch([block])
                        except Exception:
                            pass
                    self._held_gpu_blocks[str(req_id)] = protected_bids

                # Track eviction pressure
                self._gpu_eviction_count += len(evictable_bids)
                self._gpu_eviction_pressure = (
                    0.9 * self._gpu_eviction_pressure
                    + 0.1 * min(1.0, len(evictable_bids) / max(1, len(block_ids)))
                )
            except Exception:
                pass

        return result

    def _classify_gpu_blocks(self, block_ids: list[int]) -> tuple:
        """Score GPU blocks with SAVER heuristics. Returns (protected, evictable)."""
        scored = self._score_gpu_blocks(block_ids)
        if not scored:
            return [], []
        # Fixed threshold: score < 0.4 → protect; >= 0.4 → evict
        protected = [(bid, s) for bid, s in scored if s < 0.4]
        evictable = [(bid, s) for bid, s in scored if s >= 0.4]
        # Limit held blocks to avoid GPU exhaustion
        max_held = min(64, max(8, len(self._held_gpu_blocks) * 8))
        if len(self._held_gpu_blocks) > max_held:
            # Release oldest held blocks
            oldest = next(iter(self._held_gpu_blocks))
            self._release_one_request(oldest)
        return protected, evictable

    def _score_gpu_blocks(self, block_ids: list[int]) -> list[tuple[int, float]]:
        """SAVER 8-dim inspired GPU block scoring (simplified for BlockPool API).

        Uses available GPU block metadata:
        - block position (early → prefix → protect; late → decode → evict)
        - ref_cnt from BlockPool (high → shared → protect)
        - block_hash existence (has hash → cached → protect)
        """
        pool = self._gpu_block_pool
        if pool is None or not block_ids:
            return []

        n = len(block_ids)
        scored = []
        for i, bid in enumerate(block_ids):
            try:
                block = pool.blocks[bid] if bid < len(pool.blocks) else None
            except (IndexError, AttributeError):
                block = None

            ref_cnt = getattr(block, 'ref_cnt', 0) if block else 0
            has_hash = (getattr(block, '_block_hash', None) is not None
                       ) if block else False

            # Position-based scoring (SAVER 8-dim adaptation for GPU blocks).
            # Higher score = more evictable. Low score = protect.
            # pos_ratio: 0=first block(prefix), 1=last block(decode)
            pos_ratio = i / max(1, n - 1)

            # shared: high ref_cnt → low score → protect shared prefix ✓
            shared = 1.0 / (1.0 + ref_cnt)
            # chain: early prefix blocks → low chain → protected ✓
            chain = pos_ratio  # early=0(low,protect), late=1(high,evict)
            # recency: position-heuristic — early blocks "touched recently"
            # via prefix reuse → low recency score → protected ✓
            recency = pos_ratio  # early=0(protect), late=1(evict)
            # phase: prefix (= early, pos < 0.3) → low score → protected ✓
            phase = 0.0 if pos_ratio < 0.3 else min(1.0, pos_ratio)
            # frequency: cached blocks have hash → lower score → protected ✓
            frequency = 0.5 if has_hash else 0.8
            # cost/size: uniform for GPU blocks (16 tokens per block)
            cost = 0.2
            size = 0.25

            # Weighted sum: shared(0.30) + phase(0.25) + chain(0.20)
            # Lower score = better retention candidate (prefix blocks)
            score = (
                0.30 * shared + 0.25 * phase + 0.20 * chain
                + 0.10 * recency + 0.05 * frequency
                + 0.05 * cost + 0.05 * size
            )
            scored.append((bid, score))

        return scored

    def _release_one_request(self, req_id: str) -> None:
        """Decrement manually bumped ref_cnts and return blocks to free queue.

        Reverse of touch() in request_finished: decrement ref_cnt by 1 for
        each held block. Protected blocks go to tail (last reused).
        """
        held = self._held_gpu_blocks.pop(req_id, [])
        if not held or self._gpu_block_pool is None:
            return
        pool = self._gpu_block_pool

        protected: list = []
        evictable: list = []
        for bid, score in held:
            try:
                block = pool.blocks[bid] if bid < len(pool.blocks) else None
            except (IndexError, AttributeError):
                continue
            if block is None or block.ref_cnt <= 0:
                continue
            # Undo the touch() — release our hold
            block.ref_cnt = max(0, block.ref_cnt - 1)
            if block.ref_cnt == 0 and not getattr(block, 'is_null', False):
                if score < 0.4:
                    protected.append(block)
                else:
                    evictable.append(block)

        try:
            if evictable:
                pool.free_block_queue.prepend_n(evictable)
            if protected:
                pool.free_block_queue.append_n(protected)
        except Exception:
            pass

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """Prefix lookup with proj21 loading policy + prefetch warming."""
        external, is_async = super().get_num_new_matched_tokens(
            request, num_computed_tokens
        )

        # ── Determine total tokens (robust fallback chain) ─────────
        # vLLM v1 Request has prompt_token_ids; fall back to prompt_len;
        # fall back to num_computed_tokens + external as last resort.
        prompt_ids = getattr(request, 'prompt_token_ids', None)
        if prompt_ids is not None and hasattr(prompt_ids, '__len__'):
            total_tokens = len(prompt_ids)
        else:
            total_tokens = getattr(request, 'prompt_len', 0)
        if total_tokens <= 0:
            total_tokens = num_computed_tokens + (external or 0)

        is_decode_phase = num_computed_tokens >= total_tokens if total_tokens > 0 else False

        # ── Update metadata tags for decode phase ─────────────────
        # During decode, new KV blocks are generated and stored by LMCache.
        # Without tag updates, decode blocks inherit prefill-phase tags
        # (request_phase="prefill", token_start=0), causing Hybrid's
        # phase/size/shared dimensions to be uniform → 8D scoring degrades
        # to recency-only → equivalent to LRU with 7× overhead.
        #
        # We update BOTH the LMCache RequestTracker (so new CacheEngineKey
        # objects get correct tags) AND the MetadataRegistry (as fallback
        # for blocks already stored).
        if is_decode_phase:
            try:
                req_id = getattr(request, 'request_id', None)
                if req_id is not None:
                    req_id_str = str(req_id)
                    registry = MetadataRegistry.get()
                    registry.set_request_phase(req_id_str, "decode")

                    # ── Update LMCache RequestTracker request_configs ──
                    lmcache_impl = getattr(self, '_lmcache_engine', None)
                    if lmcache_impl is not None:
                        trackers = getattr(lmcache_impl, '_request_trackers', None)
                        if trackers is not None and req_id_str in trackers:
                            tracker = trackers[req_id_str]
                            if tracker.request_configs is None:
                                tracker.request_configs = {}
                            tracker.request_configs["lmcache.tag.request_phase"] = "decode"
                            tracker.request_configs["lmcache.tag.ref_count"] = "0"
                            # token_start for decode: position past the prompt
                            token_start = num_computed_tokens
                            tracker.request_configs["lmcache.tag.token_start"] = str(token_start)
                            # chunk_size from LMCache config (default 64)
                            chunk_size = getattr(
                                getattr(lmcache_impl, '_manager', None),
                                'lmcache_engine_config', None,
                            )
                            cs = 64
                            if chunk_size is not None:
                                cs = getattr(chunk_size, 'chunk_size', 64)
                            tracker.request_configs["lmcache.tag.token_count"] = str(cs)
                            # Skip saving decode blocks — they are per-request,
                            # rarely reused, and would waste CPU cache space
                            tracker.request_configs["lmcache.skip_save"] = True
                            tracker.is_decode_phase = True
            except Exception:
                logger.debug("Proj21Connector: decode tag update skipped",
                             exc_info=True)

        # ── Emit ConnectorLookup event ────────────────────────────
        try:
            from src.events import ConnectorLookup, write_events
            req_id = getattr(request, 'request_id', None)
            event = ConnectorLookup(
                timestamp=time.time(),
                request_id=str(req_id) if req_id else None,
                origin="vllm",
                num_computed_tokens=num_computed_tokens,
                num_external_tokens=external,
                matched_hashes=[],  # populated below if available
            )
            MetadataRegistry.get().record_event(event)
        except Exception:
            pass  # event system is best-effort; never break lookup

        if external is None or external <= 0:
            return external, is_async

        # ── Proactive prefetch: warm related chunks ────────────────
        if self._proj21_prefetch_name != "no-prefetch":
            try:
                # Use chunk_hashes (strings) only; token_ids are wrong type
                hashes = getattr(request, 'chunk_hashes', None)
                if hashes is not None and len(hashes) > 0:
                    if isinstance(hashes[0], str):
                        lookup_fn = getattr(getattr(self, '_manager', None), 'lookup', None)
                        if lookup_fn is not None:
                            self._proj21_prefetch.prefetch_candidates(
                                list(hashes), lookup_fn,
                            )
            except Exception:
                logger.warning(
                    "Proj21Connector: prefetch attempt failed for request %s",
                    getattr(request, 'request_id', '?'),
                    exc_info=True,
                )

        # ── Estimate load vs recompute costs ──────────────────────
        # Uses auto-detected model params (layers, KV heads, head_dim) from HF config
        load_cost_us, recompute_cost_us = self._estimate_costs(
            hit_tokens=external,
            is_decode_phase=is_decode_phase,
        )

        # ── Eviction pressure: expose to loading policy ─────────────
        # High eviction pressure → newly loaded blocks risk immediate
        # eviction → loading policy should be more conservative.
        registry = MetadataRegistry.get()
        eviction_pressure = registry.get_eviction_pressure()
        if eviction_pressure < 0.01:
            registry.decay_eviction_pressure()  # no recent evictions → decay

        if hasattr(self._proj21_loading, 'set_eviction_pressure'):
            try:
                self._proj21_loading.set_eviction_pressure(eviction_pressure)
            except Exception:
                pass

        # ── Loading policy: should we accept this cache hit? ──────
        should_load = self._proj21_loading.should_load(
            hit_tokens=external,
            total_tokens=total_tokens,
            load_cost_us=load_cost_us,
            recompute_cost_us=recompute_cost_us,
            is_finished=False,  # scheduler-side: request is never finished here
            is_decode_phase=is_decode_phase,
        )

        # ── AdaptiveLoad feedback: symmetric regret accumulation ──
        # was_worth_it = loading would have been cheaper than recompute
        was_worth_it = load_cost_us <= recompute_cost_us
        if hasattr(self._proj21_loading, 'on_load_result'):
            req_id = getattr(request, 'request_id', None)
            if req_id:
                rid = str(req_id)
                try:
                    if should_load:
                        # Decision: LOAD.  Was it correct?
                        self._proj21_loading.on_load_result(
                            rid, latency_us=load_cost_us,
                            was_worth_it=was_worth_it,
                        )
                    elif hasattr(self._proj21_loading, 'on_recompute_result'):
                        # Decision: RECOMPUTE.  Would loading have been better?
                        self._proj21_loading.on_recompute_result(
                            rid, latency_us=recompute_cost_us,
                            was_worth_it=was_worth_it,
                        )
                except Exception:
                    pass

        if not should_load:
            return 0, is_async

        return external, is_async

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> KVConnectorMetadata:
        """Build connector metadata and populate MetadataRegistry.

        Extracts per-request metadata from the scheduler output so that
        eviction policies can access it via ``CacheEngineKey.tags``
        fallback.  Also emits ``ConnectorLoad`` / ``ConnectorStore``
        events when corresponding scheduler decisions are observable.
        """
        meta = super().build_connector_meta(scheduler_output)

        # ── Populate MetadataRegistry from scheduler output ────────
        try:
            _populate_registry_from_output(
                scheduler_output,
                self._active_request_ids,
                self._finished_request_ids,
            )
        except Exception:
            logger.warning(
                "Proj21Connector: metadata registry population failed",
                exc_info=True,
            )

        # ── Periodic GPU block release ─────────────────────────────
        # Release held blocks older than 16 scheduler steps to prevent
        # GPU memory exhaustion. Each touch() increment is undone here.
        self._gpu_held_steps = getattr(self, '_gpu_held_steps', 0) + 1
        if (self._gpu_held_steps % 16 == 0
                and self._gpu_block_pool is not None
                and self._held_gpu_blocks):
            # Release oldest batch (FIFO)
            oldest = next(iter(self._held_gpu_blocks))
            self._release_one_request(oldest)

        # ── SAVER coordinator lifecycle ────────────────────────────
        if self._saver_coordinator is not None:
            try:
                self._saver_coordinator.detect_phase(
                    len(self._active_request_ids))
                self._saver_coordinator.sync_signals()
                self._saver_coordinator.step()
            except Exception:
                pass

        return meta

    # ═══════════════════════════════════════════════════════════════════
    #  Cost model — auto-detected from HF config at init time
    # ═══════════════════════════════════════════════════════════════════

    _PCIE_EFFECTIVE_GBPS: float = 6.0  # PCIe Gen3 x8 effective bandwidth

    def _get_pcie_gbps(self) -> float:
        """Effective PCIe bandwidth, configurable via proj21.pcie_gbps."""
        return float(_get_proj21_config("pcie_gbps", self._PCIE_EFFECTIVE_GBPS))

    def _estimate_costs(self, hit_tokens: int,
                       is_decode_phase: bool = False) -> tuple[float, float]:
        """Estimate I/O load cost and recompute cost in microseconds.

        Uses auto-detected model parameters (bytes_per_token, FLOPs/token)
        from HF config, computed during ``__init__``.

        Returns (load_cost_us, recompute_cost_us).  Both are non-negative.
        """
        load_bytes = hit_tokens * self._bytes_per_token
        pcie_gbps = self._get_pcie_gbps()
        load_cost_us = (load_bytes / (pcie_gbps * 1e9)) * 1e6

        if is_decode_phase:
            recompute_cost_us = self._recompute_cost_us(1)
        else:
            recompute_cost_us = self._recompute_cost_us(hit_tokens)
        return load_cost_us, recompute_cost_us

    def _recompute_cost_us(self, num_tokens: int) -> float:
        """Microseconds to recompute *num_tokens* via full prefill.

        Uses empirically calibrated per-token cost scaled by model size.
        Calibrated on Qwen3-1.7B benchmark data (~130µs/token prefill).
        """
        return num_tokens * self._recompute_us_per_token

    # ═══════════════════════════════════════════════════════════════════
    #  Worker-side — fully inherited from LMCacheConnectorV1Dynamic
    # ═══════════════════════════════════════════════════════════════════
    #
    #  start_load_kv           → inherited
    #  wait_for_layer_load     → inherited
    #  save_kv_layer           → inherited
    #  wait_for_save           → inherited
    #  register_kv_caches      → inherited
    #  get_finished            → inherited
    #  get_block_ids_with_load_errors → inherited
    #  shutdown                → inherited
    #  request_finished        → inherited (with override above)


# ═══════════════════════════════════════════════════════════════════════
#  Module-level helpers
# ═══════════════════════════════════════════════════════════════════════


# (No module-level _estimate_costs — replaced by Proj21Connector._estimate_costs instance method)


def _populate_registry_from_output(
    scheduler_output: "SchedulerOutput",
    active_request_ids: set[str],
    finished_request_ids: set[str],
) -> None:
    """Extract per-request metadata and populate MetadataRegistry.

    Best-effort: never raises.  Tries multiple access patterns because
    ``SchedulerOutput`` internals vary across vLLM minor versions.
    """
    registry = MetadataRegistry.get()

    # Update request phases from our tracking sets
    for req_id in active_request_ids:
        registry.set_request_phase(req_id, "prefill")
    for req_id in finished_request_ids:
        registry.set_request_phase(req_id, "finished")

    # ── Extract from scheduled requests if accessible ──────────────
    scheduled_reqs: list[Any] = []
    for attr in ("scheduled_new_reqs", "scheduled_cached_reqs",
                 "scheduled_requests"):
        val = getattr(scheduler_output, attr, None)
        if val is None:
            continue
        if isinstance(val, (list, tuple)):
            scheduled_reqs.extend(list(val))

    if not scheduled_reqs:
        return

    for req in scheduled_reqs:
        try:
            req_id = getattr(req, 'request_id', None)
            if req_id is None:
                continue
            req_id = str(req_id)

            # Determine phase: if request is in finished set, mark it
            if req_id in finished_request_ids:
                registry.set_request_phase(req_id, "finished")
            elif req_id in active_request_ids:
                registry.set_request_phase(req_id, "prefill")

            # Extract block_ids and num_computed_tokens
            block_ids = getattr(req, 'block_ids', None)
            if block_ids is None:
                block_ids = getattr(req, 'blocks', None)
            num_computed = getattr(req, 'num_computed_tokens', 0)

            # Register each block's token_start estimate
            if block_ids and num_computed is not None:
                for i, blk_id in enumerate(block_ids):
                    # Estimate token_start: first block starts at
                    # num_computed_tokens, each subsequent at +16
                    token_start = num_computed + i * 16
                    registry.set_block_meta(
                        req_id, blk_id,
                        token_start=token_start,
                        token_count=16,  # vLLM default page size
                    )
        except Exception:
            # Best-effort: skip any request that raises
            continue
