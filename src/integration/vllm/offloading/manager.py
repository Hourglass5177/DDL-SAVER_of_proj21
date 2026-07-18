"""SAVER scheduler-side primary manager."""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vllm.v1.kv_offload.base import (
    LoadStoreSpec,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.tiering.base import JobMetadata
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)

from .policy import SAVERAdvisoryCachePolicy, SAVERPolicyCoordinator
from .metrics import OffloadMetrics


@dataclass
class _PromotionScan:
    req_context: ReqContext
    keys: list[OffloadKey] = field(default_factory=list)
    ready_keys: set[OffloadKey] = field(default_factory=set)
    missing_by_tier: dict[Any, list[OffloadKey]] = field(default_factory=dict)
    waiting: bool = False


@dataclass
class _PromotionPlan:
    req_context: ReqContext
    prefix_keys: set[OffloadKey]
    pinned_keys: set[OffloadKey]
    pending_keys: set[OffloadKey]
    started_ns: int
    last_progress_ns: int
    max_ready_blocks: int = 0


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
        decisions = self._coordinator.decide_store_prefix(
            key_list,
            req_id=req_context.req_id,
        )
        original_blocks = len(key_list)
        logical_content_blocks = len({bytes(key[:-4]) for key in key_list})
        existing_cpu_blocks: int | None = None
        admission_batches: dict[tuple[bool, str, str, str], int] = {}
        if self._admission_enabled:
            filtered: list[OffloadKey] = []
            existing_cpu_blocks = 0
            for key in key_list:
                if self._policy.get(key) is not None:
                    existing_cpu_blocks += 1
                    filtered.append(key)
                    continue
                decision = decisions[key]
                target_tier = (
                    decision.target_tier.name if decision.target_tier else "none"
                )
                backing_tier = (
                    decision.backing_tier.name if decision.backing_tier else "none"
                )
                batch_key = (
                    decision.admit,
                    decision.reason,
                    target_tier,
                    backing_tier,
                )
                admission_batches[batch_key] = admission_batches.get(batch_key, 0) + 1
                if decision.admit:
                    filtered.append(key)
            key_list = filtered
        for (accepted, reason, target_tier, backing_tier), count in (
            admission_batches.items()
        ):
            self._metrics.record(
                "admission",
                request_id=req_context.req_id,
                accepted=accepted,
                reason=reason,
                target_tier=target_tier,
                backing_tier=backing_tier,
                decision_count=count,
                blocks=count,
                batched=count > 1,
            )
        requested_backing_blocks = sum(
            decisions[key].backing_tier is not None for key in key_list
        )
        self._metrics.record(
            "store_prefix_admission",
            success=True,
            request_id=req_context.req_id,
            admission_enabled=self._admission_enabled,
            logical_content_blocks=logical_content_blocks,
            physical_blocks=original_blocks,
            existing_cpu_blocks=existing_cpu_blocks,
            admitted_blocks=len(key_list),
            rejected_blocks=original_blocks - len(key_list),
            requested_backing_blocks=requested_backing_blocks,
            cpu_pressure=cpu_pressure,
        )
        self._recent_store_blocks = sum(
            self._policy.get(key) is None
            and decisions.get(key) is not None
            and decisions[key].backing_tier is not None
            for key in key_list
        )
        return super().prepare_store(key_list, req_context)

    def touch(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        super().touch(keys, req_context)
        ready_keys = []
        for key in keys:
            block = self._policy.get(key)
            if block is not None and block.is_ready:
                ready_keys.append(key)
        self._coordinator.touch(ready_keys, req_context.req_id)
        self._coordinator.upgrade_backing_for_reuse(
            ready_keys,
            req_context.req_id,
        )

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

    @property
    def capacity_blocks(self) -> int:
        return self._num_blocks

    def reserve_promotion(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> PrepareStoreOutput | None:
        """Atomically allocate a complete promotion working set.

        Promotion is a restore operation, not a new-cache admission decision.
        Calling the upstream primary implementation directly preserves its
        all-or-nothing eviction/allocation contract without re-running SAVER's
        store-admission policy on data already accepted into SSD.
        """
        cpu_pressure = 1.0 - self._get_num_free_blocks() / max(1, self._num_blocks)
        self._coordinator.update_cpu_pressure(cpu_pressure)
        return CPUPrimaryTierOffloadingManager.prepare_store(
            self,
            keys,
            req_context,
        )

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
    """Request-level prefix assembly over vLLM's supported tiering boundary."""

    def __init__(
        self,
        *args,
        metrics_dir: str,
        metrics_run_id: str,
        metrics_mode: str,
        hash_block_size: int,
        promotion_stall_timeout_s: float,
        promotion_max_owners: int,
        promotion_reserve_ratio: float,
        backing_mode: str,
        backing_high_watermark: float,
        backing_low_watermark: float,
        backing_reserve_ratio: float,
        backing_step_bytes: int,
        backing_block_bytes: int,
        backing_max_active_requests: int,
        backing_max_inflight_jobs: int,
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
        self._promotion_max_owners = max(1, int(promotion_max_owners))
        self._promotion_reserve_ratio = float(promotion_reserve_ratio)
        if not 0.0 < self._promotion_reserve_ratio <= 1.0:
            raise ValueError("promotion_reserve_ratio must satisfy 0 < ratio <= 1")
        self._promotion_plans: dict[str, _PromotionPlan] = {}
        self._promotion_scans: dict[str, _PromotionScan] = {}
        self._promotion_queue: OrderedDict[str, None] = OrderedDict()
        self._promotion_wait_started_ns: dict[str, int] = {}
        self._promotion_wait_reasons: dict[str, str] = {}
        self._promotion_bypass: set[str] = set()
        self._backing_mode = str(backing_mode).lower()
        self._backing_high_watermark = float(backing_high_watermark)
        self._backing_low_watermark = float(backing_low_watermark)
        self._backing_reserve_ratio = float(backing_reserve_ratio)
        self._backing_step_bytes = max(1, int(backing_step_bytes))
        self._backing_block_bytes = max(1, int(backing_block_bytes))
        self._backing_max_active_requests = max(
            0, int(backing_max_active_requests)
        )
        self._backing_max_inflight_jobs = max(1, int(backing_max_inflight_jobs))
        self._backing_pressure_active = False
        self._backing_context = ReqContext("__saver_deferred_backing__")
        self._backing_defer_reason: str | None = None

    def _release_promotion_plan(
        self,
        req_id: str,
        reason: str,
        *,
        now_ns: int | None = None,
    ) -> None:
        plan = self._promotion_plans.pop(req_id, None)
        if plan is None:
            return
        finished_ns = time.monotonic_ns() if now_ns is None else now_ns
        elapsed_ns = max(0, finished_ns - plan.started_ns)
        self._saver_metrics.record(
            "promotion_plan_released",
            success=True,
            request_id=req_id,
            reason=reason,
            elapsed_s=elapsed_ns / 1e9,
            plan_elapsed_us=elapsed_ns / 1_000.0,
            max_ready_blocks=plan.max_ready_blocks,
            prefix_blocks=len(plan.prefix_keys),
            active_owners=len(self._promotion_plans),
        )
        if plan.pinned_keys:
            self.primary_tier.complete_read(plan.pinned_keys, plan.req_context)
            self._saver_metrics.record(
                "promotion_assembly_unpinned",
                success=True,
                reason=reason,
                blocks=len(plan.pinned_keys),
            )

    def _promotion_queue_wait_us(self, req_id: str, now_ns: int | None = None) -> float:
        started_ns = self._promotion_wait_started_ns.get(req_id)
        if started_ns is None:
            return 0.0
        current_ns = time.monotonic_ns() if now_ns is None else now_ns
        return max(0.0, (current_ns - started_ns) / 1_000.0)

    def _record_promotion_wait(
        self,
        req_id: str,
        reason: str,
        *,
        prefix_blocks: int,
        missing_blocks: int,
        reserve_limit_blocks: int,
        reserved_union_blocks: int,
        now_ns: int,
    ) -> None:
        """Record each queueing cause once per request until it changes."""
        reasons = getattr(self, "_promotion_wait_reasons", None)
        if reasons is None:
            reasons = self._promotion_wait_reasons = {}
        if reasons.get(req_id) == reason:
            return
        reasons[req_id] = reason
        self._saver_metrics.record(
            "promotion_reservation_wait",
            success=True,
            request_id=req_id,
            reason=reason,
            queue_wait_us=self._promotion_queue_wait_us(req_id, now_ns),
            prefix_blocks=prefix_blocks,
            missing_blocks=missing_blocks,
            active_owners=len(self._promotion_plans),
            owner_limit=self._promotion_max_owners,
            reserve_limit_blocks=reserve_limit_blocks,
            reserved_union_blocks=reserved_union_blocks,
        )

    def _mark_promotion_bypass(self, req_id: str, reason: str) -> None:
        queue_wait_us = self._promotion_queue_wait_us(req_id)
        self._promotion_bypass.add(req_id)
        self._promotion_queue.pop(req_id, None)
        self._promotion_wait_started_ns.pop(req_id, None)
        getattr(self, "_promotion_wait_reasons", {}).pop(req_id, None)
        self._promotion_scans.pop(req_id, None)
        self._saver_metrics.record(
            "promotion_fallback",
            success=True,
            request_id=req_id,
            reason=reason,
            queue_wait_us=queue_wait_us,
            active_owners=len(self._promotion_plans),
        )

    def _scan_for(self, req_context: ReqContext) -> _PromotionScan:
        req_id = req_context.req_id
        scan = self._promotion_scans.get(req_id)
        if scan is None:
            scan = _PromotionScan(req_context=req_context)
            self._promotion_scans[req_id] = scan
        return scan

    def _queue_scan(self, req_context: ReqContext) -> _PromotionScan:
        req_id = req_context.req_id
        scan = self._scan_for(req_context)
        if req_id not in self._promotion_queue:
            self._promotion_queue[req_id] = None
            self._promotion_wait_started_ns[req_id] = time.monotonic_ns()
            self._saver_metrics.record(
                "promotion_queue_entered",
                success=True,
                request_id=req_id,
                active_owners=len(self._promotion_plans),
                owner_limit=self._promotion_max_owners,
                queue_depth=len(self._promotion_queue),
            )
        return scan

    @staticmethod
    def _append_scan_key(scan: _PromotionScan, key: OffloadKey) -> None:
        if key not in scan.keys:
            scan.keys.append(key)

    def _process_finished_jobs(self) -> None:
        """Finalize promotions and pin restored blocks before they can evict."""
        for tier_index, tier in enumerate(self.secondary_tiers):
            for completed_job in tier.get_finished_jobs():
                job_id = completed_job.job_id
                metadata = self._transfer_jobs.pop(job_id, None)
                assert metadata is not None, (
                    f"Finished job_id {job_id} from tier #{tier_index} "
                    f"({tier.tier_type}) not in _transfer_jobs"
                )
                if not metadata.is_promotion:
                    self.primary_tier.complete_read(
                        metadata.keys,
                        metadata.req_context,
                    )
                    continue
                self.primary_tier.complete_write(
                    metadata.keys,
                    metadata.req_context,
                    completed_job.success,
                )
                req_id = metadata.req_context.req_id
                plan = self._promotion_plans.get(req_id)
                if plan is None:
                    continue
                if not completed_job.success:
                    self._release_promotion_plan(req_id, "ssd_load_failed")
                    self._mark_promotion_bypass(req_id, "ssd_load_failed")
                    continue
                ready = [
                    key
                    for key in metadata.keys
                    if self.primary_tier.lookup(key, metadata.req_context) is True
                ]
                if len(ready) != len(metadata.keys):
                    self._release_promotion_plan(req_id, "incomplete_ssd_load")
                    self._mark_promotion_bypass(req_id, "incomplete_ssd_load")
                    continue
                new_pins = [key for key in ready if key not in plan.pinned_keys]
                if new_pins:
                    self.primary_tier.prepare_read(new_pins, metadata.req_context)
                    plan.pinned_keys.update(new_pins)
                plan.pending_keys.difference_update(ready)
                plan.last_progress_ns = time.monotonic_ns()
                plan.max_ready_blocks = max(
                    plan.max_ready_blocks,
                    len(plan.pinned_keys),
                )
                self._saver_metrics.record(
                    "promotion_job_completed",
                    success=True,
                    request_id=req_id,
                    blocks=len(ready),
                    pending_blocks=len(plan.pending_keys),
                )

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        self._coordinator.observe_lookup(key, req_context.req_id)
        req_id = req_context.req_id
        now_ns = time.monotonic_ns()
        self._maybe_process_finished_jobs()
        if req_id in self._promotion_bypass:
            result: bool | None = False
        else:
            plan = self._promotion_plans.get(req_id)
            result = self.primary_tier.lookup(key, req_context)
            if plan is not None and key in plan.prefix_keys:
                if (
                    result is not True
                    and now_ns - plan.last_progress_ns
                    >= self._promotion_stall_timeout_ns
                ):
                    self._release_promotion_plan(req_id, "stall_fallback", now_ns=now_ns)
                    self._mark_promotion_bypass(req_id, "stall_fallback")
                    result = False
                elif result is False:
                    self._release_promotion_plan(req_id, "reserved_block_lost")
                    self._mark_promotion_bypass(req_id, "reserved_block_lost")
            elif result is True:
                scan = self._scan_for(req_context)
                self._append_scan_key(scan, key)
                scan.ready_keys.add(key)
            elif result is None:
                scan = self._queue_scan(req_context)
                self._append_scan_key(scan, key)
                scan.waiting = True
            else:
                any_none = False
                found_tier = None
                for tier in self.secondary_tiers:
                    lookup_for_plan = getattr(tier, "lookup_for_plan", tier.lookup)
                    tier_result = lookup_for_plan(key, req_context)
                    if tier_result is True:
                        found_tier = tier
                        break
                    if tier_result is None:
                        any_none = True
                if found_tier is not None:
                    scan = self._queue_scan(req_context)
                    self._append_scan_key(scan, key)
                    scan.missing_by_tier.setdefault(found_tier, []).append(key)
                    result = None
                elif any_none:
                    scan = self._queue_scan(req_context)
                    self._append_scan_key(scan, key)
                    scan.waiting = True
                    result = None
                else:
                    result = False
        self._saver_metrics.record(
            "external_lookup",
            ready=result is True,
            pending=result is None,
            tokens=self._saver_hash_block_size if result is True else 0,
            blocks=1 if result is True else 0,
        )
        return result

    def _reserved_prefix_keys(self) -> set[OffloadKey]:
        return {
            key
            for plan in self._promotion_plans.values()
            for key in plan.prefix_keys
        }

    def _tier_read_slot_available(self, tier: Any) -> bool:
        stats = tier.stats() if hasattr(tier, "stats") else {}
        pending = int(stats.get("pending_read_jobs", 0) or 0)
        maximum = int(stats.get("max_pending_read_jobs", self._promotion_max_owners))
        return pending < max(1, maximum)

    def _reserve_scan(self, scan: _PromotionScan, now_ns: int) -> bool:
        req_id = scan.req_context.req_id
        existing = self._promotion_plans.get(req_id)
        prefix_keys = set(scan.keys)
        missing_by_tier = {
            tier: list(dict.fromkeys(keys))
            for tier, keys in scan.missing_by_tier.items()
            if keys
        }
        missing_keys = list(
            dict.fromkeys(
                key for keys in missing_by_tier.values() for key in keys
            )
        )
        if not missing_keys or scan.waiting:
            if scan.waiting:
                self._record_promotion_wait(
                    req_id,
                    "source_pending",
                    prefix_blocks=len(prefix_keys),
                    missing_blocks=0,
                    reserve_limit_blocks=max(
                        1,
                        int(
                            getattr(self.primary_tier, "capacity_blocks", 0)
                            * self._promotion_reserve_ratio
                        ),
                    ),
                    reserved_union_blocks=len(self._reserved_prefix_keys()),
                    now_ns=now_ns,
                )
            return False

        capacity = getattr(self.primary_tier, "capacity_blocks", 0)
        reserve_limit = max(1, int(capacity * self._promotion_reserve_ratio))
        combined = self._reserved_prefix_keys() | prefix_keys
        if existing is not None:
            combined |= existing.prefix_keys
        if len(prefix_keys | (existing.prefix_keys if existing else set())) > reserve_limit:
            self._mark_promotion_bypass(req_id, "prefix_exceeds_cpu_reserve")
            return True
        if existing is None and len(self._promotion_plans) >= self._promotion_max_owners:
            self._record_promotion_wait(
                req_id,
                "owner_limit",
                prefix_blocks=len(prefix_keys),
                missing_blocks=len(missing_keys),
                reserve_limit_blocks=reserve_limit,
                reserved_union_blocks=len(combined),
                now_ns=now_ns,
            )
            return False
        if len(combined) > reserve_limit:
            self._record_promotion_wait(
                req_id,
                "cpu_reserve_limit",
                prefix_blocks=len(prefix_keys),
                missing_blocks=len(missing_keys),
                reserve_limit_blocks=reserve_limit,
                reserved_union_blocks=len(combined),
                now_ns=now_ns,
            )
            return False
        if any(not self._tier_read_slot_available(tier) for tier in missing_by_tier):
            self._record_promotion_wait(
                req_id,
                "ssd_read_slot",
                prefix_blocks=len(prefix_keys),
                missing_blocks=len(missing_keys),
                reserve_limit_blocks=reserve_limit,
                reserved_union_blocks=len(combined),
                now_ns=now_ns,
            )
            return False

        saved_tokens = (
            len({bytes(key[:-4]) for key in missing_keys})
            * self._saver_hash_block_size
        )
        decision = self._coordinator.decide_load(
            missing_keys[0],
            saved_tokens=saved_tokens,
            req_id=req_id,
            physical_blocks=len(missing_keys),
        )
        if not decision.admit:
            self._mark_promotion_bypass(req_id, f"policy_{decision.reason}")
            return True

        already_pinned = existing.pinned_keys if existing is not None else set()
        ready_keys = [
            key
            for key in scan.ready_keys
            if key not in already_pinned
            and self.primary_tier.lookup(key, scan.req_context) is True
        ]
        if ready_keys:
            self.primary_tier.prepare_read(ready_keys, scan.req_context)
        reserve = (
            self.primary_tier.reserve_promotion(missing_keys, scan.req_context)
            if isinstance(self.primary_tier, SAVERPrimaryTierOffloadingManager)
            else self.primary_tier.prepare_write(missing_keys, scan.req_context)
        )
        if reserve is None:
            if ready_keys:
                self.primary_tier.complete_read(ready_keys, scan.req_context)
            self._record_promotion_wait(
                req_id,
                "cpu_allocation_unavailable",
                prefix_blocks=len(prefix_keys),
                missing_blocks=len(missing_keys),
                reserve_limit_blocks=reserve_limit,
                reserved_union_blocks=len(combined),
                now_ns=now_ns,
            )
            return False

        allocated = list(reserve.keys_to_store)
        if set(allocated) != set(missing_keys):
            if allocated:
                self.primary_tier.complete_write(
                    allocated,
                    scan.req_context,
                    False,
                )
            if ready_keys:
                self.primary_tier.complete_read(ready_keys, scan.req_context)
            self._mark_promotion_bypass(req_id, "reservation_contract_mismatch")
            return True
        assert isinstance(reserve.store_spec, CPULoadStoreSpec)
        block_ids = dict(zip(allocated, reserve.store_spec.block_ids))

        if existing is None:
            plan = _PromotionPlan(
                req_context=scan.req_context,
                prefix_keys=set(prefix_keys),
                pinned_keys=set(ready_keys),
                pending_keys=set(missing_keys),
                started_ns=now_ns,
                last_progress_ns=now_ns,
                max_ready_blocks=len(ready_keys),
            )
            self._promotion_plans[req_id] = plan
        else:
            plan = existing
            plan.prefix_keys.update(prefix_keys)
            plan.pinned_keys.update(ready_keys)
            plan.pending_keys.update(missing_keys)

        for tier, tier_keys in missing_by_tier.items():
            job_id = self._next_job_id()
            metadata = JobMetadata(
                job_id=job_id,
                keys=tier_keys,
                block_ids=np.asarray(
                    [block_ids[key] for key in tier_keys],
                    dtype=np.int64,
                ),
                is_promotion=True,
                req_context=scan.req_context,
            )
            self._transfer_jobs[job_id] = metadata
            tier.submit_load(metadata)

        self._promotion_queue.pop(req_id, None)
        queue_wait_us = self._promotion_queue_wait_us(req_id, now_ns)
        self._promotion_wait_started_ns.pop(req_id, None)
        getattr(self, "_promotion_wait_reasons", {}).pop(req_id, None)
        self._saver_metrics.record(
            "promotion_plan_reserved",
            success=True,
            request_id=req_id,
            prefix_blocks=len(plan.prefix_keys),
            missing_blocks=len(missing_keys),
            pinned_blocks=len(plan.pinned_keys),
            active_owners=len(self._promotion_plans),
            owner_limit=self._promotion_max_owners,
            reserve_limit_blocks=reserve_limit,
            reserved_union_blocks=len(combined),
            cpu_capacity_blocks=capacity,
            queue_wait_us=queue_wait_us,
            recompute_cost_us=self._coordinator.estimate_recompute_cost_us(
                req_id, saved_tokens
            ),
            load_cost_us=self._coordinator.estimate_load_cost_us(len(missing_keys)),
        )
        return True

    def _finalize_promotion_scans(self) -> None:
        now_ns = time.monotonic_ns()
        for req_id, plan in list(self._promotion_plans.items()):
            if now_ns - plan.last_progress_ns >= self._promotion_stall_timeout_ns:
                self._release_promotion_plan(
                    req_id,
                    "owner_stall_fallback",
                    now_ns=now_ns,
                )
                self._mark_promotion_bypass(req_id, "owner_stall_fallback")
        for req_id in list(self._promotion_queue):
            scan = self._promotion_scans.get(req_id)
            if scan is None:
                continue
            started_ns = self._promotion_wait_started_ns.get(req_id, now_ns)
            if now_ns - started_ns >= self._promotion_stall_timeout_ns:
                if req_id in self._promotion_plans:
                    self._release_promotion_plan(req_id, "queue_stall_fallback")
                self._mark_promotion_bypass(req_id, "queue_stall_fallback")
                continue
            if self._reserve_scan(scan, now_ns):
                self._promotion_scans.pop(req_id, None)
        self._promotion_scans.clear()

    def on_schedule_end(self) -> None:
        self._maybe_process_finished_jobs()
        self._finalize_promotion_scans()
        self._processed_jobs_this_step = False
        self._flush_pending_promotions()
        for tier in self.secondary_tiers:
            tier.on_schedule_end()
        self._submit_deferred_backing()
        self._coordinator.advance_step()

    def on_new_request(self, req_context: ReqContext):
        self._coordinator.observe_recompute_profile(
            req_context.req_id,
            req_context.kv_transfer_params,
        )
        return super().on_new_request(req_context)

    def prepare_load(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        try:
            spec = super().prepare_load(keys, req_context)
        except Exception:
            if req_context.req_id in self._promotion_plans:
                self._release_promotion_plan(
                    req_context.req_id,
                    "gpu_load_prepare_failed",
                )
            raise
        if req_context.req_id in self._promotion_plans:
            # prepare_load has acquired the normal GPU-transfer references, so
            # the temporary prefix-assembly pins can now be released safely.
            self._release_promotion_plan(req_context.req_id, "gpu_load_prepared")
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
        tier_stats = [
            tier.stats() if hasattr(tier, "stats") else {}
            for tier in self.secondary_tiers
        ]
        for stats in tier_stats:
            self._coordinator.update_ssd_stats(stats)
        pending_reads = sum(
            int(stats.get("pending_read_jobs", 0) or 0) for stats in tier_stats
        )
        pending_writes = sum(
            int(stats.get("pending_write_jobs", 0) or 0) for stats in tier_stats
        )
        if self._promotion_plans or pending_reads:
            self._record_backing_deferred(
                "foreground_read_priority",
                pending_reads=pending_reads,
                active_promotions=len(self._promotion_plans),
            )
            return
        if pending_writes >= self._backing_max_inflight_jobs:
            self._record_backing_deferred(
                "write_job_budget",
                pending_writes=pending_writes,
                limit=self._backing_max_inflight_jobs,
            )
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
        active_requests = self._coordinator.active_request_count()
        if not urgent and active_requests > self._backing_max_active_requests:
            self._record_backing_deferred(
                "foreground_request_budget",
                active_requests=active_requests,
                limit=self._backing_max_active_requests,
            )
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
        self._backing_defer_reason = None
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
            active_requests=active_requests,
            pending_write_jobs=pending_writes,
        )

    def _record_backing_deferred(self, reason: str, **fields: Any) -> None:
        if self._backing_defer_reason == reason:
            return
        self._backing_defer_reason = reason
        self._saver_metrics.record(
            "ssd_backing_deferred",
            success=True,
            reason=reason,
            **fields,
        )

    def on_request_finished(self, req_context: ReqContext) -> None:
        req_id = req_context.req_id
        super().on_request_finished(req_context)
        self._promotion_bypass.discard(req_id)
        self._promotion_queue.pop(req_id, None)
        self._promotion_wait_started_ns.pop(req_id, None)
        getattr(self, "_promotion_wait_reasons", {}).pop(req_id, None)
        self._promotion_scans.pop(req_id, None)
        if req_id in self._promotion_plans:
            self._release_promotion_plan(req_id, "request_finished")

    def shutdown(self) -> None:
        for req_id in list(self._promotion_plans):
            self._release_promotion_plan(req_id, "shutdown")
        self._coordinator.emit_feature_summary()
        super().shutdown()
