"""Composable SAVER-native v2 runtime facade."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

from src.saver.storage.base import Tier

from .catalog import SAVERCatalog, SAVERObjectState
from .movement import MovementJob, MovementScheduler
from .policy_engine import PolicySignals, SAVERDecision, SAVERPolicyEngine


@dataclass(frozen=True)
class RuntimeLookup:
    complete_blocks: int
    complete_tokens: int
    keys: tuple[str, ...]


class SAVERRuntime:
    """SAVER control-plane facade used by connectors and tests."""

    def __init__(
        self,
        *,
        block_size: int = 16,
        catalog: SAVERCatalog | None = None,
        movement: MovementScheduler | None = None,
        policy: SAVERPolicyEngine | None = None,
    ) -> None:
        self.block_size = block_size
        self.catalog = catalog or SAVERCatalog()
        self.movement = movement or MovementScheduler()
        self.policy = policy or SAVERPolicyEngine()

    def set_known_layers(self, layers: Iterable[str]) -> None:
        self.catalog.set_known_layers(layers)

    def record_layer_saved(
        self,
        key: str,
        layer_name: str,
        *,
        block_id: int = 0,
        byte_size: int = 0,
        tier: Tier = Tier.CPU,
    ) -> None:
        self.catalog.ensure(
            key,
            token_start=block_id * self.block_size,
            token_count=self.block_size,
            chunk_index=block_id,
            byte_size=byte_size,
        )
        self.catalog.mark_layer_ready(key, layer_name, tier=tier, byte_size=byte_size)

    def lookup_prefix(self, keys: Iterable[str], *, max_tokens: int | None = None) -> RuntimeLookup:
        key_tuple = tuple(keys)
        complete = self.catalog.count_complete_prefix(key_tuple)
        tokens = complete * self.block_size
        if max_tokens is not None:
            tokens = min(tokens, max_tokens)
            complete = tokens // self.block_size
        return RuntimeLookup(complete, tokens, key_tuple[:complete])

    def plan_load(
        self,
        keys: Iterable[str],
        *,
        apc_tokens: int = 0,
        recompute_cost_us: float = 0.0,
        load_cost_us: float = 0.0,
    ) -> RuntimeLookup:
        lookup, _decision = self.evaluate_load(
            keys,
            apc_tokens=apc_tokens,
            recompute_cost_us=recompute_cost_us,
            load_cost_us=load_cost_us,
        )
        return lookup

    def evaluate_load(
        self,
        keys: Iterable[str],
        *,
        apc_tokens: int = 0,
        recompute_cost_us: float = 0.0,
        load_cost_us: float = 0.0,
    ) -> tuple[RuntimeLookup, SAVERDecision | None]:
        """Return both the load plan and its admission decision.

        A ``None`` decision means there was no complete catalog prefix to
        evaluate. Callers may then try a compatibility key lookup. An explicit
        rejected decision must not be converted into a load by a fallback.
        """
        lookup = self.lookup_prefix(keys)
        if lookup.complete_tokens <= 0:
            return lookup, None
        signals = PolicySignals(
            token_count=lookup.complete_tokens,
            recompute_cost_us=recompute_cost_us,
            load_cost_us=load_cost_us,
            apc_tokens=apc_tokens,
            pending_ssd_jobs=self.movement.pending_count,
        )
        decision = self.policy.decide_load(signals, saved_tokens=lookup.complete_tokens)
        if not decision.admit:
            return RuntimeLookup(0, 0, ()), decision
        for key in lookup.keys:
            self.catalog.pin(key)
        # V2: also pin the data-plane payload so LRU eviction cannot
        # independently evict payloads while the catalog considers them pinned.
        try:
            from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore
            for key in lookup.keys:
                CpuTensorPayloadStore.pin(key)
        except Exception:
            pass
        return lookup, decision

    def enqueue_transition(
        self,
        key: str,
        *,
        source_tier: Tier,
        target_tier: Tier,
        state: SAVERObjectState,
        priority: float = 0.0,
        deadline_ms: int | None = None,
        reason: str = "",
        metadata: dict | None = None,
    ) -> int | None:
        generation = self.catalog.begin_transition(key, state)
        deadline_ns = None
        if deadline_ms is not None:
            deadline_ns = time.monotonic_ns() + deadline_ms * 1_000_000
        record = self.catalog.ensure(key)
        job_id = self.movement.submit(
            MovementJob(
                key=key,
                source_tier=source_tier,
                target_tier=target_tier,
                generation=generation,
                priority=priority,
                deadline_ns=deadline_ns,
                byte_size=record.byte_size,
                reason=reason,
                metadata=dict(metadata or {}),
            )
        )
        if job_id is None:
            self.catalog.fail_transition(key, generation, "movement queue full")
        return job_id

    def reconcile_expired_transitions(self) -> int:
        """Restore ready catalog state for jobs discarded at their deadline."""
        reconciled = 0
        for job in self.movement.take_expired():
            catalog_key = str(job.metadata.get("catalog_key", job.key))
            if self.catalog.fail_transition(
                catalog_key,
                job.generation,
                "movement deadline expired",
            ):
                reconciled += 1
        return reconciled

    def complete_transition(self, job_id: int) -> bool:
        job = self.movement.complete(job_id)
        if job is None:
            return False
        catalog_key = str(job.metadata.get("catalog_key", job.key))
        return self.catalog.finish_transition(catalog_key, job.generation, job.target_tier)

    def fail_transition(self, job_id: int, error: str) -> bool:
        job = self.movement.fail(job_id)
        if job is None:
            return False
        catalog_key = str(job.metadata.get("catalog_key", job.key))
        return self.catalog.fail_transition(catalog_key, job.generation, error)

    def stats(self) -> dict:
        return {
            "catalog": self.catalog.snapshot(),
            "movement": self.movement.stats(),
            "policy_weights": self.policy.weights(),
        }
