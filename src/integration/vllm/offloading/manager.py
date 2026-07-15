"""SAVER scheduler-side primary manager."""

from __future__ import annotations

import time
from collections.abc import Collection

from vllm.v1.kv_offload.base import OffloadKey, PrepareStoreOutput, ReqContext
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)

from .policy import SAVERAdvisoryCachePolicy, SAVERPolicyCoordinator
from .metrics import OffloadMetrics


class SAVERPrimaryTierOffloadingManager(CPUPrimaryTierOffloadingManager):
    """Uses SAVER ranking while preserving vLLM allocation/refcount invariants."""

    def __init__(
        self,
        *args,
        hash_block_size: int,
        policy_mode: str,
        admission_enabled: bool,
        metrics_dir: str,
        metrics_run_id: str,
        coordinator: SAVERPolicyCoordinator,
        **kwargs,
    ) -> None:
        super().__init__(*args, cache_policy="lru", **kwargs)
        self._hash_block_size = int(hash_block_size)
        self._policy_mode = policy_mode
        self._admission_enabled = admission_enabled
        self._coordinator = coordinator
        self._metrics = OffloadMetrics(metrics_dir, metrics_run_id, "scheduler")
        if policy_mode == "saver":
            self._policy = SAVERAdvisoryCachePolicy(
                cache_capacity=self._num_blocks,
                coordinator=coordinator,
            )
        elif policy_mode not in {"lru", "arc"}:
            raise ValueError("policy_mode must be saver, lru, or arc")
        elif policy_mode == "arc":
            from vllm.v1.kv_offload.cpu.policies.arc import ARCCachePolicy

            self._policy = ARCCachePolicy(cache_capacity=self._num_blocks)

    def prepare_store(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> PrepareStoreOutput | None:
        key_list = list(keys)
        self._coordinator.observe_request(
            key_list,
            req_context.req_id,
            self._hash_block_size,
        )
        cpu_pressure = 1.0 - self._get_num_free_blocks() / max(1, self._num_blocks)
        self._coordinator.update_cpu_pressure(cpu_pressure)
        if self._admission_enabled:
            filtered: list[OffloadKey] = []
            for key in key_list:
                if self._policy.get(key) is not None:
                    filtered.append(key)
                    continue
                decision = self._coordinator.decide_store(key)
                self._metrics.record(
                    "admission",
                    accepted=decision.admit,
                    reason=decision.reason,
                    target_tier=(
                        decision.target_tier.name if decision.target_tier else "none"
                    ),
                    backing_tier=(
                        decision.backing_tier.name if decision.backing_tier else "none"
                    ),
                )
                if decision.admit:
                    filtered.append(key)
            key_list = filtered
        return super().prepare_store(key_list, req_context)

    def touch(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        super().touch(keys, req_context)
        ready_keys = []
        for key in keys:
            block = self._policy.get(key)
            if block is not None and block.is_ready:
                ready_keys.append(key)
        self._coordinator.touch(ready_keys, req_context.req_id)

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._coordinator.finish_request(req_context.req_id)
        super().on_request_finished(req_context)

    def reset_cache(self) -> None:
        super().reset_cache()
        if not isinstance(self._policy, SAVERAdvisoryCachePolicy):
            self._coordinator.reset()


class SAVERTieringOffloadingManager(TieringOffloadingManager):
    """Adds run-scoped lookup evidence without changing tiering semantics."""

    def __init__(
        self,
        *args,
        metrics_dir: str,
        metrics_run_id: str,
        hash_block_size: int,
        promotion_stall_timeout_s: float,
        coordinator: SAVERPolicyCoordinator,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._saver_metrics = OffloadMetrics(metrics_dir, metrics_run_id, "scheduler")
        self._saver_hash_block_size = int(hash_block_size)
        self._coordinator = coordinator
        self._promotion_stall_timeout_ns = max(
            1, int(float(promotion_stall_timeout_s) * 1_000_000_000)
        )
        self._promotion_owner: str | None = None
        self._promotion_started_ns = 0
        self._promotion_last_progress_ns = 0
        self._promotion_max_ready = 0
        self._promotion_ready_this_step = 0
        self._promotion_bypass: set[str] = set()
        self._contention_reported: set[str] = set()

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        self._coordinator.observe_lookup(key, req_context.req_id)
        req_id = req_context.req_id
        now_ns = time.monotonic_ns()
        if req_id in self._promotion_bypass:
            result: bool | None = False
        elif self._promotion_owner not in {None, req_id}:
            # vLLM requires every block in a matched prefix to be resident in
            # the CPU primary tier at the same time. Concurrent SSD promotions
            # can otherwise evict one another forever when their combined
            # working set exceeds that tier. Preserve any existing CPU hit,
            # but fail open to recomputation before starting another promotion.
            self._maybe_process_finished_jobs()
            result = self.primary_tier.lookup(key, req_context)
            if result is not True:
                result = False
                if req_id not in self._contention_reported:
                    self._contention_reported.add(req_id)
                    self._saver_metrics.record(
                        "promotion_contention_fallback",
                        success=True,
                        reason="promotion_owner_active",
                    )
        else:
            result = super().lookup(key, req_context)
            if result is None:
                if self._promotion_owner is None:
                    self._promotion_owner = req_id
                    self._promotion_started_ns = now_ns
                    self._promotion_last_progress_ns = now_ns
                    self._promotion_max_ready = 0
                    self._promotion_ready_this_step = 0
                    self._saver_metrics.record(
                        "promotion_owner_acquired",
                        success=True,
                    )
                elif (
                    now_ns - self._promotion_last_progress_ns
                    >= self._promotion_stall_timeout_ns
                ):
                    self._promotion_bypass.add(req_id)
                    result = False
                    self._saver_metrics.record(
                        "promotion_stall_fallback",
                        success=True,
                        elapsed_s=(now_ns - self._promotion_started_ns) / 1e9,
                        max_ready_blocks=self._promotion_max_ready,
                    )
            elif result is True and self._promotion_owner == req_id:
                self._promotion_ready_this_step += 1
        self._saver_metrics.record(
            "external_lookup",
            ready=result is True,
            pending=result is None,
            tokens=self._saver_hash_block_size if result is True else 0,
            blocks=1 if result is True else 0,
        )
        return result

    def on_schedule_end(self) -> None:
        super().on_schedule_end()
        if self._promotion_owner is not None:
            if self._promotion_ready_this_step > self._promotion_max_ready:
                self._promotion_max_ready = self._promotion_ready_this_step
                self._promotion_last_progress_ns = time.monotonic_ns()
            self._promotion_ready_this_step = 0
        self._coordinator.advance_step()

    def on_request_finished(self, req_context: ReqContext) -> None:
        req_id = req_context.req_id
        super().on_request_finished(req_context)
        self._promotion_bypass.discard(req_id)
        self._contention_reported.discard(req_id)
        if self._promotion_owner == req_id:
            self._promotion_owner = None
            self._promotion_started_ns = 0
            self._promotion_last_progress_ns = 0
            self._promotion_max_ready = 0
            self._promotion_ready_this_step = 0

    def shutdown(self) -> None:
        self._coordinator.emit_feature_summary()
        super().shutdown()
