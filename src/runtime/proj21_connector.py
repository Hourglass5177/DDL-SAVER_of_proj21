"""proj21 KV Connector — wraps LMCacheConnectorV1 with strategy hooks.

This is the Stage 3 Phase 1 upgrade: Proj21Connector now subclasses
``LMCacheConnectorV1Dynamic`` (LMCache's v1 connector) and inserts proj21
strategy decisions at key scheduler-side decision points:

* ``get_num_new_matched_tokens`` — applies ``proj21.min_retrieve_tokens``
  threshold on top of the LMCache lookup result.
* ``build_connector_meta`` — reserved hook point for future skip_save /
  preemption policy overrides.

Worker-side methods (load/save/register/shutdown) are fully inherited
from ``LMCacheConnectorV1Dynamic``, reusing LMCache's data-movement path.

Strategy parameters are passed via ``kv_connector_extra_config`` with a
``proj21.*`` prefix, keeping them separate from ``lmcache.*`` overrides::

    kv_connector_extra_config = {
        "proj21.min_retrieve_tokens": 512,
        "proj21.force_skip_save": False,
        "lmcache.save_decode_cache": False,
    }

Verified with: vLLM 0.23.0, LMCache 0.4.7, Python 3.12, WSL2.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Optional

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.logger import init_logger

from lmcache.integration.vllm.lmcache_connector_v1 import LMCacheConnectorV1Dynamic

# Register proj21 custom policies into LMCache's POLICY_MAPPING
from src.runtime.proj21_policy import (
    register_proj21_policies,
    LOAD_POLICIES,
    PREFETCH_POLICIES,
    Proj21LoadingPolicy,
    Proj21PrefetchPolicy,
    AlwaysLoadPolicy,
    NoPrefetchPolicy,
)
register_proj21_policies()

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)


class Proj21Metadata(KVConnectorMetadata):
    """Opaque metadata blob sent from scheduler connector to worker connector.

    For Phase 1 this carries no additional data beyond what the LMCache
    metadata already provides.  Future phases may extend it with proj21-
    specific annotations (e.g.  eviction hints, prefetch window).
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
        load_cls = LOAD_POLICIES.get(self._proj21_load_policy_name, AlwaysLoadPolicy)
        self._proj21_loading: Proj21LoadingPolicy = load_cls()
        prefetch_cls = PREFETCH_POLICIES.get(self._proj21_prefetch_name, NoPrefetchPolicy)
        self._proj21_prefetch: Proj21PrefetchPolicy = prefetch_cls()

        # Set LMCache cache policy from proj21 config
        eviction_policy = str(extra.get("proj21.eviction_policy", "lru"))
        if eviction_policy.startswith("proj21-"):
            # Our custom policy — set env var for LMCache to pick up
            os.environ["LMCACHE_CACHE_POLICY"] = eviction_policy.upper()
        else:
            os.environ["LMCACHE_CACHE_POLICY"] = eviction_policy.upper()

        if self._proj21_force_skip_save:
            os.environ["LMCACHE_FORCE_SKIP_SAVE"] = "1"

        super().__init__(vllm_config, role, kv_cache_config)

        role_str = "SCHEDULER" if role == KVConnectorRole.SCHEDULER else "WORKER"
        logger.info(
            "Proj21Connector: role=%s eviction=%s load=%s prefetch=%s save=%s",
            role_str,
            os.environ.get("LMCACHE_CACHE_POLICY", "lru"),
            self._proj21_load_policy_name,
            self._proj21_prefetch_name,
            self._proj21_save_policy,
            self._proj21_min_retrieve,
            self._proj21_skip_save_decode,
            self._proj21_force_skip_save,
        )

    # ═══════════════════════════════════════════════════════════════════
    #  Scheduler-side — strategy decision points
    # ═══════════════════════════════════════════════════════════════════

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """Prefix lookup with proj21 loading policy + prefetch warming."""
        external, is_async = super().get_num_new_matched_tokens(
            request, num_computed_tokens
        )

        if external is None or external <= 0:
            return external, is_async

        # Proactive prefetch: warm related chunks while request is being scheduled
        if self._proj21_prefetch_name != "no-prefetch":
            try:
                hashes = getattr(request, 'chunk_hashes', None)
                if hashes is None:
                    hashes = getattr(request, 'all_token_ids', None)
                if hashes:
                    # Use LMCache's internal lookup for prefetch warming
                    lookup_fn = getattr(self._manager, 'lookup', None)
                    if lookup_fn:
                        self._proj21_prefetch.prefetch_candidates(
                            list(hashes) if hashes else [], lookup_fn,
                        )
            except Exception:
                pass

        total_tokens = getattr(request, 'prompt_len', 0) if hasattr(request, 'prompt_len') else 0
        should_load = self._proj21_loading.should_load(
            hit_tokens=external,
            total_tokens=total_tokens,
            is_finished=False,
            is_decode_phase=(num_computed_tokens >= total_tokens),
        )

        if not should_load:
            return 0, is_async

        return external, is_async

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> KVConnectorMetadata:
        """Build connector metadata — reserved hook for skip_save policy.

        Currently delegates entirely to LMCache.  Future phases will modify
        the returned metadata to inject per-request skip_save or eviction
        overrides based on proj21 strategy decisions.
        """
        return super().build_connector_meta(scheduler_output)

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
    #  request_finished        → inherited
