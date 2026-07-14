"""SAVER scheduler-side primary manager."""

from __future__ import annotations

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
        coordinator: SAVERPolicyCoordinator,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._saver_metrics = OffloadMetrics(metrics_dir, metrics_run_id, "scheduler")
        self._saver_hash_block_size = int(hash_block_size)
        self._coordinator = coordinator

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        self._coordinator.observe_lookup(key, req_context.req_id)
        result = super().lookup(key, req_context)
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
        self._coordinator.advance_step()

    def shutdown(self) -> None:
        self._coordinator.emit_feature_summary()
        super().shutdown()
