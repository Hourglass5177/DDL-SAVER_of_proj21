"""SAVER scheduler-side primary manager."""

from __future__ import annotations

import math
import time
from collections.abc import Collection

import numpy as np

from vllm.v1.kv_offload.base import (
    LoadStoreSpec,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
)
from vllm.v1.kv_offload.tiering.base import JobMetadata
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
        metrics_mode: str,
        coordinator: SAVERPolicyCoordinator,
        **kwargs,
    ) -> None:
        super().__init__(*args, cache_policy="lru", **kwargs)
        self._hash_block_size = int(hash_block_size)
        self._policy_mode = policy_mode
        self._admission_enabled = admission_enabled
        self._coordinator = coordinator
        self._metrics = OffloadMetrics(
            metrics_dir,
            metrics_run_id,
            "scheduler",
            mode=metrics_mode,
        )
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
        self._recent_store_blocks = 0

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
        new_blocks = sum(self._policy.get(key) is None for key in key_list)
        if new_blocks:
            self._recent_store_blocks = new_blocks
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

    def cpu_pressure(self) -> float:
        return 1.0 - self._get_num_free_blocks() / max(1, self._num_blocks)

    def backing_reserve_target(self, ratio: float) -> int:
        proportional = max(1, math.ceil(self._num_blocks * ratio))
        return max(proportional, self._recent_store_blocks)

    def deferred_backing_candidates(
        self,
        *,
        max_blocks: int,
        urgent: Collection[OffloadKey],
    ) -> list[OffloadKey]:
        if not isinstance(self._policy, SAVERAdvisoryCachePolicy):
            return []
        ordered = [*urgent, *self._policy.blocks]
        selected: list[OffloadKey] = []
        seen: set[OffloadKey] = set()
        for key in ordered:
            if key in seen:
                continue
            seen.add(key)
            block = self._policy.get(key)
            if (
                block is None
                or not block.is_ready
                or block.ref_cnt != 0
                or not self._coordinator.should_schedule_backing(key)
            ):
                continue
            selected.append(key)
            if len(selected) >= max_blocks:
                break
        return selected


class SAVERTieringOffloadingManager(TieringOffloadingManager):
    """Adds run-scoped lookup evidence without changing tiering semantics."""

    def __init__(
        self,
        *args,
        metrics_dir: str,
        metrics_run_id: str,
        metrics_mode: str,
        hash_block_size: int,
        promotion_stall_timeout_s: float,
        backing_mode: str,
        backing_high_watermark: float,
        backing_low_watermark: float,
        backing_reserve_ratio: float,
        backing_step_bytes: int,
        backing_block_bytes: int,
        coordinator: SAVERPolicyCoordinator,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._saver_metrics = OffloadMetrics(
            metrics_dir,
            metrics_run_id,
            "scheduler",
            mode=metrics_mode,
        )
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
        self._promotion_pending_this_step = False
        self._promotion_pins: dict[str, set[OffloadKey]] = {}
        self._promotion_pin_contexts: dict[str, ReqContext] = {}
        self._promotion_contender_count = 0
        self._promotion_backoff_until_ns = 0
        self._promotion_bypass: set[str] = set()
        self._contention_reported: set[str] = set()
        self._backing_mode = str(backing_mode).lower()
        self._backing_high_watermark = float(backing_high_watermark)
        self._backing_low_watermark = float(backing_low_watermark)
        self._backing_reserve_ratio = float(backing_reserve_ratio)
        self._backing_step_bytes = max(1, int(backing_step_bytes))
        self._backing_block_bytes = max(1, int(backing_block_bytes))
        self._backing_pressure_active = False
        self._backing_context = ReqContext("__saver_deferred_backing__")

    def _release_promotion_owner(self, reason: str, *, now_ns: int | None = None) -> None:
        if self._promotion_owner is None:
            return
        finished_ns = time.monotonic_ns() if now_ns is None else now_ns
        elapsed_ns = (
            max(0, finished_ns - self._promotion_started_ns)
            if self._promotion_started_ns
            else 0
        )
        self._saver_metrics.record(
            "promotion_owner_released",
            success=True,
            reason=reason,
            elapsed_s=elapsed_ns / 1e9,
            max_ready_blocks=self._promotion_max_ready,
        )
        pinned = self._promotion_pins.pop(self._promotion_owner, set())
        context = self._promotion_pin_contexts.pop(self._promotion_owner, None)
        if pinned and context is not None:
            self.primary_tier.complete_read(pinned, context)
            self._saver_metrics.record(
                "promotion_assembly_unpinned",
                success=True,
                reason=reason,
                blocks=len(pinned),
            )
        if (
            self._promotion_contender_count > 0
            and reason
            in {
                "gpu_load_prepared",
                "stall_fallback",
                "concurrency_preempted",
            }
        ):
            backoff_ns = min(
                self._promotion_stall_timeout_ns,
                elapsed_ns * min(4, self._promotion_contender_count),
            )
            self._promotion_backoff_until_ns = max(
                self._promotion_backoff_until_ns,
                finished_ns + backoff_ns,
            )
            self._saver_metrics.record(
                "promotion_backoff_armed",
                success=True,
                contender_count=self._promotion_contender_count,
                backoff_s=backoff_ns / 1e9,
            )
        self._promotion_owner = None
        self._promotion_started_ns = 0
        self._promotion_last_progress_ns = 0
        self._promotion_max_ready = 0
        self._promotion_ready_this_step = 0
        self._promotion_pending_this_step = False
        self._promotion_contender_count = 0

    def _pin_promotion_key(
        self,
        key: OffloadKey,
        req_context: ReqContext,
    ) -> None:
        pins = self._promotion_pins.setdefault(req_context.req_id, set())
        if key in pins:
            return
        self.primary_tier.prepare_read([key], req_context)
        pins.add(key)
        self._promotion_pin_contexts[req_context.req_id] = req_context

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        self._coordinator.observe_lookup(key, req_context.req_id)
        req_id = req_context.req_id
        now_ns = time.monotonic_ns()
        if req_id in self._promotion_bypass:
            result: bool | None = False
        elif (
            self._promotion_owner is None
            and (
                now_ns < self._promotion_backoff_until_ns
                or self._coordinator.active_request_count() > 1
            )
        ):
            self._maybe_process_finished_jobs()
            result = self.primary_tier.lookup(key, req_context)
            if result is not True:
                self._promotion_bypass.add(req_id)
                result = False
                reason = (
                    "contention_backoff"
                    if now_ns < self._promotion_backoff_until_ns
                    else "concurrent_requests"
                )
                self._saver_metrics.record(
                    "promotion_backpressure_fallback",
                    success=True,
                    reason=reason,
                    active_requests=self._coordinator.active_request_count(),
                    remaining_s=max(
                        0.0,
                        (self._promotion_backoff_until_ns - now_ns) / 1e9,
                    ),
                )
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
                    self._promotion_contender_count += 1
                    self._saver_metrics.record(
                        "promotion_contention_fallback",
                        success=True,
                        reason="promotion_owner_active",
                    )
                    owner = self._promotion_owner
                    if owner is not None:
                        self._promotion_bypass.add(owner)
                        self._saver_metrics.record(
                            "promotion_owner_preempted",
                            success=True,
                            reason="concurrent_ssd_miss",
                        )
                        self._release_promotion_owner(
                            "concurrency_preempted",
                            now_ns=now_ns,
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
                    self._promotion_pending_this_step = True
                    self._promotion_contender_count = 0
                    self._saver_metrics.record(
                        "promotion_owner_acquired",
                        success=True,
                    )
                else:
                    self._promotion_pending_this_step = True
                if (
                    self._promotion_owner == req_id
                    and now_ns - self._promotion_last_progress_ns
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
                    self._release_promotion_owner("stall_fallback", now_ns=now_ns)
            elif result is True and self._promotion_owner == req_id:
                self._pin_promotion_key(key, req_context)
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
            self._promotion_pending_this_step = False
        self._submit_deferred_backing()
        self._coordinator.advance_step()

    def prepare_load(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        try:
            spec = super().prepare_load(keys, req_context)
        except Exception:
            if self._promotion_owner == req_context.req_id:
                self._release_promotion_owner("gpu_load_prepare_failed")
            raise
        if self._promotion_owner == req_context.req_id:
            # prepare_load has acquired the normal GPU-transfer references, so
            # the temporary prefix-assembly pins can now be released safely.
            self._release_promotion_owner("gpu_load_prepared")
        return spec

    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ) -> None:
        if self._backing_mode == "eager" or not self.secondary_tiers:
            super().complete_store(keys, req_context, success)
            return
        self.primary_tier.complete_store(keys, req_context, success)

    def _submit_deferred_backing(self) -> None:
        if self._backing_mode != "deferred" or not self.secondary_tiers:
            return
        if not isinstance(self.primary_tier, SAVERPrimaryTierOffloadingManager):
            return
        pressure = self.primary_tier.cpu_pressure()
        if pressure >= self._backing_high_watermark:
            self._backing_pressure_active = True
        elif pressure <= self._backing_low_watermark:
            self._backing_pressure_active = False
        urgent = self._coordinator.urgent_backing_keys()
        resident, inflight = self._coordinator.backing_reserve_counts()
        target = self.primary_tier.backing_reserve_target(
            self._backing_reserve_ratio
        )
        reserve_needed = max(0, target - resident - inflight)
        if not urgent and (
            not self._backing_pressure_active or reserve_needed == 0
        ):
            return
        step_limit = max(1, self._backing_step_bytes // self._backing_block_bytes)
        max_blocks = min(step_limit, max(len(urgent), reserve_needed))
        keys = self.primary_tier.deferred_backing_candidates(
            max_blocks=max_blocks,
            urgent=urgent,
        )
        if not keys:
            return
        submitted: list[OffloadKey] = []
        for tier in self.secondary_tiers:
            primary_spec = self.primary_tier.prepare_read(
                keys,
                self._backing_context,
            )
            job_id = self._next_job_id()
            metadata = JobMetadata(
                job_id=job_id,
                keys=keys,
                block_ids=np.asarray(primary_spec.block_ids, dtype=np.int64),
                is_promotion=False,
                req_context=self._backing_context,
            )
            self._transfer_jobs[job_id] = metadata
            tier.submit_store(metadata)
            submitted.extend(keys)
        self._coordinator.consume_urgent_backing(submitted)
        self._saver_metrics.record(
            "ssd_backing_submitted",
            success=True,
            blocks=len(submitted),
            bytes=len(submitted) * self._backing_block_bytes,
            reason="urgent" if urgent else "high_watermark",
            cpu_pressure=pressure,
            reserve_resident_blocks=resident,
            reserve_inflight_blocks=inflight,
            reserve_target_blocks=target,
        )

    def on_request_finished(self, req_context: ReqContext) -> None:
        req_id = req_context.req_id
        super().on_request_finished(req_context)
        self._promotion_bypass.discard(req_id)
        self._contention_reported.discard(req_id)
        if self._promotion_owner == req_id:
            self._release_promotion_owner("request_finished")

    def shutdown(self) -> None:
        if self._promotion_owner is not None:
            self._release_promotion_owner("shutdown")
        self._coordinator.emit_feature_summary()
        super().shutdown()
