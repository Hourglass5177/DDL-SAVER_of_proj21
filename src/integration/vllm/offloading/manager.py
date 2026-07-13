"""SAVER scheduler-side primary manager."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Collection

from vllm.v1.kv_offload.base import OffloadKey, PrepareStoreOutput, ReqContext
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)

from .policy import SAVERAdvisoryCachePolicy
from .metrics import OffloadMetrics
from src.saver.runtime.admission import SAVERAdmissionPolicy
from src.saver.runtime.policy_engine import PolicySignals, SAVERPolicyEngine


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
        **kwargs,
    ) -> None:
        super().__init__(*args, cache_policy="lru", **kwargs)
        self._hash_block_size = int(hash_block_size)
        self._policy_mode = policy_mode
        self._admission_enabled = admission_enabled
        self._admission = SAVERAdmissionPolicy(
            min_store_tokens=self._hash_block_size,
            min_ssd_saved_tokens=self._hash_block_size,
        )
        self._policy_engine = SAVERPolicyEngine(self._admission)
        self._sticky_admission: OrderedDict[OffloadKey, bool] = OrderedDict()
        self._max_sticky_entries = 64_000
        self._metrics = OffloadMetrics(metrics_dir, metrics_run_id, "scheduler")
        if policy_mode == "saver":
            self._policy = SAVERAdvisoryCachePolicy(cache_capacity=self._num_blocks)
        elif policy_mode not in {"lru", "arc"}:
            raise ValueError("policy_mode must be saver, lru, or arc")
        elif policy_mode == "arc":
            from vllm.v1.kv_offload.cpu.policies.arc import ARCCachePolicy

            self._policy = ARCCachePolicy(cache_capacity=self._num_blocks)

    def prepare_store(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> PrepareStoreOutput | None:
        key_list = list(keys)
        if self._admission_enabled:
            cpu_pressure = 1.0 - self._get_num_free_blocks() / max(1, self._num_blocks)
            filtered: list[OffloadKey] = []
            for key in key_list:
                if self._policy.get(key) is not None:
                    filtered.append(key)
                    continue
                accepted = self._sticky_admission.get(key)
                if accepted is None:
                    signals = PolicySignals(
                        key=key.hex(),
                        token_count=self._hash_block_size,
                        cpu_pressure=cpu_pressure,
                        ssd_pressure=0.0,
                    )
                    decision = self._policy_engine.decide_store(signals)
                    accepted = decision.admit
                    self._sticky_admission[key] = accepted
                    if len(self._sticky_admission) > self._max_sticky_entries:
                        self._sticky_admission.popitem(last=False)
                    self._metrics.record(
                        "admission",
                        accepted=accepted,
                        reason=decision.reason,
                        target_tier=(
                            decision.target_tier.name if decision.target_tier else "none"
                        ),
                    )
                if accepted:
                    filtered.append(key)
            key_list = filtered
        if isinstance(self._policy, SAVERAdvisoryCachePolicy):
            self._policy.observe_request(key_list, self._hash_block_size)
        return super().prepare_store(key_list, req_context)

    def touch(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        super().touch(keys, req_context)
        for key in keys:
            self._policy_engine.record_feedback(key.hex(), reused=True)

    def reset_cache(self) -> None:
        super().reset_cache()
        self._sticky_admission.clear()


class SAVERTieringOffloadingManager(TieringOffloadingManager):
    """Adds run-scoped lookup evidence without changing tiering semantics."""

    def __init__(
        self,
        *args,
        metrics_dir: str,
        metrics_run_id: str,
        hash_block_size: int,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._saver_metrics = OffloadMetrics(metrics_dir, metrics_run_id, "scheduler")
        self._saver_hash_block_size = int(hash_block_size)

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        result = super().lookup(key, req_context)
        self._saver_metrics.record(
            "external_lookup",
            ready=result is True,
            pending=result is None,
            tokens=self._saver_hash_block_size if result is True else 0,
            blocks=1 if result is True else 0,
        )
        return result
