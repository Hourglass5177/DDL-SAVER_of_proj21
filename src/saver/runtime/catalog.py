"""Content-addressed KV object catalog for SAVER-native v2.

The catalog is deliberately independent of vLLM and tensor payload formats. It
tracks whether a logical KV object is complete, where it resides, which async
generation is authoritative, and whether it is pinned by an in-flight request.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import threading
from typing import Iterable

from src.saver.storage.base import Tier


class SAVERObjectState(str, Enum):
    """SAVER-native KV object lifecycle state."""

    GPU_READY = "gpu_ready"
    CPU_READY = "cpu_ready"
    SSD_READY = "ssd_ready"
    STORING_TO_CPU = "storing_to_cpu"
    DEMOTING_TO_SSD = "demoting_to_ssd"
    STAGING_TO_CPU = "staging_to_cpu"
    LOADING_TO_GPU = "loading_to_gpu"
    EVICTED = "evicted"

    @property
    def is_ready(self) -> bool:
        return self in {
            SAVERObjectState.GPU_READY,
            SAVERObjectState.CPU_READY,
            SAVERObjectState.SSD_READY,
        }


_READY_BY_TIER = {
    Tier.GPU: SAVERObjectState.GPU_READY,
    Tier.CPU: SAVERObjectState.CPU_READY,
    Tier.SSD: SAVERObjectState.SSD_READY,
}


@dataclass
class CatalogRecord:
    """Catalog metadata for one content-addressed KV object."""

    key: str
    expected_layers: frozenset[str] = field(default_factory=frozenset)
    complete_layers: set[str] = field(default_factory=set)
    state: SAVERObjectState = SAVERObjectState.EVICTED
    tier: Tier | None = None
    byte_size: int = 0
    token_start: int = 0
    token_count: int = 0
    chunk_index: int = 0
    generation: int = 0
    pin_count: int = 0
    last_error: str | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def is_complete(self) -> bool:
        return bool(self.expected_layers) and self.expected_layers.issubset(self.complete_layers)

    @property
    def is_loadable(self) -> bool:
        return self.is_complete and self.state.is_ready


class SAVERCatalog:
    """Authoritative in-memory catalog for SAVER KV objects.

    Uses class-level state so scheduler and worker instances (created
    by vLLM V1 in the same process) share the same records.
    Thread-safe via class-level RLock.
    """

    _records: dict[str, CatalogRecord] = {}
    _known_layers: frozenset[str] = frozenset()
    _lock = threading.RLock()

    def __init__(self) -> None:
        pass

    @classmethod
    def clear_global_state(cls) -> None:
        """Clear process-wide catalog state for tests and fresh benchmark runs."""
        with cls._lock:
            cls._records.clear()
            cls._known_layers = frozenset()

    def set_known_layers(self, layers: Iterable[str]) -> None:
        """Set the full layer set required for a complete KV object."""
        with SAVERCatalog._lock:
            SAVERCatalog._known_layers = frozenset(str(layer) for layer in layers)
            for record in SAVERCatalog._records.values():
                # Scheduler/worker instances share this process-wide catalog.
                # A record first observed through a partial registration must
                # adopt a later, strictly richer layer set; otherwise layer 0
                # can incorrectly make a multi-layer KV block loadable.
                if (not record.expected_layers
                        or record.expected_layers.issubset(SAVERCatalog._known_layers)):
                    record.expected_layers = SAVERCatalog._known_layers

    def ensure(
        self,
        key: str,
        *,
        expected_layers: Iterable[str] | None = None,
        token_start: int = 0,
        token_count: int = 0,
        chunk_index: int = 0,
        byte_size: int = 0,
        metadata: dict | None = None,
    ) -> CatalogRecord:
        with SAVERCatalog._lock:
            return self._ensure_unlocked(
                key,
                expected_layers=expected_layers,
                token_start=token_start,
                token_count=token_count,
                chunk_index=chunk_index,
                byte_size=byte_size,
                metadata=metadata,
            )

    def get(self, key: str) -> CatalogRecord | None:
        with SAVERCatalog._lock:
            return SAVERCatalog._records.get(key)

    def mark_layer_ready(
        self,
        key: str,
        layer_name: str,
        *,
        tier: Tier = Tier.CPU,
        byte_size: int = 0,
    ) -> CatalogRecord:
        with SAVERCatalog._lock:
            record = self._ensure_unlocked(key, byte_size=byte_size)
            if not record.expected_layers:
                record.expected_layers = frozenset({layer_name})
            record.complete_layers.add(layer_name)
            record.tier = tier
            if byte_size:
                record.byte_size = max(record.byte_size, byte_size)
            record.state = (
                _READY_BY_TIER[tier]
                if record.is_complete
                else SAVERObjectState.STORING_TO_CPU
            )
            record.last_error = None
            return record

    def mark_ready(self, key: str, tier: Tier) -> CatalogRecord:
        with SAVERCatalog._lock:
            record = self._ensure_unlocked(key)
            record.tier = tier
            record.state = _READY_BY_TIER[tier]
            record.last_error = None
            return record

    def begin_transition(self, key: str, state: SAVERObjectState) -> int:
        with SAVERCatalog._lock:
            record = self._ensure_unlocked(key)
            record.generation += 1
            record.state = state
            record.last_error = None
            return record.generation

    def finish_transition(self, key: str, generation: int, tier: Tier) -> bool:
        with SAVERCatalog._lock:
            record = SAVERCatalog._records.get(key)
            if record is None or record.generation != generation:
                return False
            record.tier = tier
            record.state = _READY_BY_TIER[tier]
            record.last_error = None
            return True

    def fail_transition(self, key: str, generation: int, error: str) -> bool:
        with SAVERCatalog._lock:
            record = SAVERCatalog._records.get(key)
            if record is None or record.generation != generation:
                return False
            record.state = (
                _READY_BY_TIER[record.tier]
                if record.tier is not None
                else SAVERObjectState.EVICTED
            )
            record.last_error = error
            return True

    def pin(self, key: str) -> bool:
        with SAVERCatalog._lock:
            record = SAVERCatalog._records.get(key)
            if record is None or not record.is_loadable:
                return False
            record.pin_count += 1
            return True

    def unpin(self, key: str) -> None:
        with SAVERCatalog._lock:
            record = SAVERCatalog._records.get(key)
            if record is not None:
                record.pin_count = max(0, record.pin_count - 1)

    def mark_evicted(self, key: str) -> None:
        with SAVERCatalog._lock:
            record = self._ensure_unlocked(key)
            record.tier = None
            record.state = SAVERObjectState.EVICTED
            record.pin_count = 0

    def count_complete_prefix(self, keys: Iterable[str]) -> int:
        """Count consecutive loadable blocks from the start of `keys`.

        A block must be ``is_loadable`` (all expected layers saved AND
        state is ``*_READY``).  Partially-saved blocks (``STORING_TO_CPU``)
        are NOT counted — the caller should use the payload-store fallback
        (``_count_complete_prefix_blocks``) for those.
        """
        with SAVERCatalog._lock:
            count = 0
            for key in keys:
                record = SAVERCatalog._records.get(key)
                if record is None or not record.is_loadable:
                    break
                count += 1
            return count

    @classmethod
    def list_blocks_by_tier(cls, tier: Tier) -> list[tuple[str, CatalogRecord]]:
        """Return all blocks currently in the given tier.

        Used by the coordinator to find eviction candidates.

        Only requires the block to be assigned to the tier (not fully
        complete).  This allows the coordinator to evict partially-saved
        blocks, which is essential for the Ghost+FTRL feedback loop to
        operate before all 36 layers are persisted.
        """
        with cls._lock:
            return [
                (key, record)
                for key, record in cls._records.items()
                if record.tier == tier
            ]

    @classmethod
    def force_evict(cls, block_key: str) -> bool:
        """Force-evict a block from the catalog.

        Returns True if the block was found and evicted.
        """
        with cls._lock:
            record = cls._records.get(block_key)
            if record is None or record.pin_count > 0:
                return False
            record.state = SAVERObjectState.EVICTED
            record.tier = None
            return True

    def snapshot(self) -> dict[str, dict]:
        with SAVERCatalog._lock:
            return {
                key: {
                    "state": record.state.value,
                    "tier": record.tier.name if record.tier is not None else None,
                    "complete_layers": sorted(record.complete_layers),
                    "expected_layers": sorted(record.expected_layers),
                    "generation": record.generation,
                    "pin_count": record.pin_count,
                    "byte_size": record.byte_size,
                    "token_start": record.token_start,
                    "token_count": record.token_count,
                    "chunk_index": record.chunk_index,
                    "last_error": record.last_error,
                }
                for key, record in sorted(SAVERCatalog._records.items())
            }

    def _ensure_unlocked(
        self,
        key: str,
        *,
        expected_layers: Iterable[str] | None = None,
        token_start: int = 0,
        token_count: int = 0,
        chunk_index: int = 0,
        byte_size: int = 0,
        metadata: dict | None = None,
    ) -> CatalogRecord:
        record = SAVERCatalog._records.get(key)
        layers = frozenset(expected_layers or SAVERCatalog._known_layers)
        if record is None:
            record = CatalogRecord(
                key=key,
                expected_layers=layers,
                token_start=token_start,
                token_count=token_count,
                chunk_index=chunk_index,
                byte_size=byte_size,
                metadata=dict(metadata or {}),
            )
            SAVERCatalog._records[key] = record
            return record
        if layers and not record.expected_layers:
            record.expected_layers = layers
        if token_count:
            record.token_count = token_count
        if byte_size:
            record.byte_size = byte_size
        if metadata:
            record.metadata.update(metadata)
        return record
