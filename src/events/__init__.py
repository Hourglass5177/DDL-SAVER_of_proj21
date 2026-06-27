"""proj21 unified KV Cache Event schema.

Compatible with vLLM ``KVCacheEvent`` types (BlockStored, BlockRemoved,
AllBlocksCleared) and extended with connector-level decision events.

All events are JSON-serializable and use ``type`` as the discriminator
field for JSONL trace files.  The schema supports three use cases:

1. **Synthetic trace generation** — the simulator's workload generators
   produce ``RequestEnqueued`` events with chain-prefix chunk hashes.
2. **Real event ingestion** — events collected from vLLM+LMCache
   (BlockStored / BlockRemoved) can be imported and replayed.
3. **Simulator emission** — during simulation the engine emits events
   that can be compared against real traces for validation.

Usage::

    from src.events import BlockStored, BlockRemoved, KVEvent, read_events

    # Read a JSONL trace file
    events = read_events("trace.jsonl")

    # Create a synthetic event
    ev = BlockStored(
        block_hashes=["0xabc123..."],
        parent_block_hash=None,
        token_ids=list(range(256)),
        block_size=256,
        medium="cpu",
    )

    # Serialize
    print(ev.to_dict())
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional, Union
from pathlib import Path


# ═══════════════════════════════════════════════════════════════
#  Event type constants
# ═══════════════════════════════════════════════════════════════

# vLLM-compatible event types
BLOCK_STORED = "BlockStored"
BLOCK_REMOVED = "BlockRemoved"
ALL_BLOCKS_CLEARED = "AllBlocksCleared"

# proj21 extension — request lifecycle
REQUEST_ENQUEUED = "RequestEnqueued"
REQUEST_FINISHED = "RequestFinished"

# proj21 extension — connector decision events
CONNECTOR_LOOKUP = "ConnectorLookup"
CONNECTOR_LOAD = "ConnectorLoad"
CONNECTOR_STORE = "ConnectorStore"

# All discriminator values
EVENT_TYPES = frozenset({
    BLOCK_STORED, BLOCK_REMOVED, ALL_BLOCKS_CLEARED,
    REQUEST_ENQUEUED, REQUEST_FINISHED,
    CONNECTOR_LOOKUP, CONNECTOR_LOAD, CONNECTOR_STORE,
})


# ═══════════════════════════════════════════════════════════════
#  Base event
# ═══════════════════════════════════════════════════════════════

@dataclass
class KVEvent:
    """Base class for all KV cache events.

    Every event has a ``type`` discriminator and a ``timestamp``.  The
    ``request_id`` is optional because some events (e.g. AllBlocksCleared)
    are not associated with a specific request.
    """

    timestamp: float = 0.0
    type: str = ""
    request_id: Optional[str] = None
    origin: str = "synthetic"  # "vllm", "lmcache", or "synthetic"
    _extensions: Dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict:
        """Serialize to a JSON-compatible dict (``_extensions`` merged in)."""
        d: Dict[str, Any] = {"type": self.type, "timestamp": self.timestamp}
        if self.request_id is not None:
            d["request_id"] = self.request_id
        d["origin"] = self.origin
        # Merge per-field data (subclass fields)
        base_fields = {"type", "timestamp", "request_id", "origin", "_extensions"}
        for k, v in asdict(self).items():
            if k not in base_fields:
                if v is not None:
                    d[k] = v
        if self._extensions:
            d["extensions"] = dict(self._extensions)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "KVEvent":
        """Deserialize from a dict.  Dispatches to the correct subclass.

        Legacy LMCache-like records (no ``type`` field, but with
        ``model_name`` / ``chunk_hashes``) are treated as
        ``RequestEnqueued`` for backward compatibility.
        """
        etype = d.get("type")
        if etype is None:
            # Legacy backward compat: no type field → treat as RequestEnqueued
            # if the record has the characteristic fields
            if "model_name" in d or "chunk_hashes" in d:
                return RequestEnqueued._from_dict(d)
            raise ValueError(
                "Record has no 'type' field and doesn't look like a legacy "
                f"trace record: {sorted(d.keys())}"
            )
        if etype == BLOCK_STORED:
            return BlockStored._from_dict(d)
        elif etype == BLOCK_REMOVED:
            return BlockRemoved._from_dict(d)
        elif etype == ALL_BLOCKS_CLEARED:
            return AllBlocksCleared._from_dict(d)
        elif etype == REQUEST_ENQUEUED:
            return RequestEnqueued._from_dict(d)
        elif etype == REQUEST_FINISHED:
            return RequestFinished._from_dict(d)
        elif etype == CONNECTOR_LOOKUP:
            return ConnectorLookup._from_dict(d)
        elif etype == CONNECTOR_LOAD:
            return ConnectorLoad._from_dict(d)
        elif etype == CONNECTOR_STORE:
            return ConnectorStore._from_dict(d)
        raise ValueError(f"Unknown event type: {etype!r}")


# ═══════════════════════════════════════════════════════════════
#  vLLM-compatible events
# ═══════════════════════════════════════════════════════════════

@dataclass
class BlockStored(KVEvent):
    """A KV block (or chunk) was stored to a cache tier.

    Compatible with vLLM ``BlockStored``.  All vLLM fields are preserved
    so that real collected events can be imported losslessly.
    """

    type: str = BLOCK_STORED
    block_hashes: List[str] = field(default_factory=list)
    parent_block_hash: Optional[str] = None
    token_ids: List[int] = field(default_factory=list)
    block_size: int = 16
    medium: Optional[str] = None          # "gpu" / "cpu" / "nvme"
    lora_name: Optional[str] = None
    extra_keys: Optional[List[Optional[tuple]]] = None
    group_idx: Optional[int] = None
    kv_cache_spec_kind: Optional[str] = None
    kv_cache_spec_sliding_window: Optional[int] = None

    # proj21 extensions
    chunk_granularity: int = 16          # chunk size used (vLLM page=16, LMCache=256)
    token_ids_sample_len: int = 10       # first/last N token_ids; 0 = all stored

    @classmethod
    def _from_dict(cls, d: dict) -> "BlockStored":
        ext = d.pop("extensions", {}) if "extensions" in d else {}
        return cls(
            timestamp=d.get("timestamp", 0.0),
            request_id=d.get("request_id"),
            origin=d.get("origin", "synthetic"),
            block_hashes=d.get("block_hashes", []),
            parent_block_hash=d.get("parent_block_hash"),
            token_ids=d.get("token_ids", []),
            block_size=d.get("block_size", 16),
            medium=d.get("medium"),
            lora_name=d.get("lora_name"),
            extra_keys=d.get("extra_keys"),
            group_idx=d.get("group_idx"),
            kv_cache_spec_kind=d.get("kv_cache_spec_kind"),
            kv_cache_spec_sliding_window=d.get("kv_cache_spec_sliding_window"),
            chunk_granularity=d.get("chunk_granularity", d.get("block_size", 16)),
            token_ids_sample_len=d.get("token_ids_sample_len", 10),
            _extensions=ext,
        )

    # Convenience aliases to match real event file format
    @property
    def token_count(self) -> int:
        """Alias for block_size (used in LMCache CacheStoreEvent)."""
        return self.block_size

    @property
    def token_ids_first_10(self) -> List[int]:
        """First 10 token IDs (for display / compact trace export)."""
        return self.token_ids[:10]

    @property
    def token_ids_last_10(self) -> List[int]:
        """Last 10 token IDs (for display / compact trace export)."""
        return self.token_ids[-10:] if len(self.token_ids) >= 10 else self.token_ids


@dataclass
class BlockRemoved(KVEvent):
    """A KV block was evicted / removed from a cache tier.

    Compatible with vLLM ``BlockRemoved``.
    """

    type: str = BLOCK_REMOVED
    block_hashes: List[str] = field(default_factory=list)
    medium: Optional[str] = None
    group_idx: Optional[int] = None

    # proj21 extensions
    reason: str = "eviction"  # "eviction" | "request_finished" | "preemption" | "cache_clear"
    destination_medium: Optional[str] = None  # where the block went (for cascading)

    @classmethod
    def _from_dict(cls, d: dict) -> "BlockRemoved":
        ext = d.pop("extensions", {}) if "extensions" in d else {}
        return cls(
            timestamp=d.get("timestamp", 0.0),
            request_id=d.get("request_id"),
            origin=d.get("origin", "synthetic"),
            block_hashes=d.get("block_hashes", []),
            medium=d.get("medium"),
            group_idx=d.get("group_idx"),
            reason=d.get("reason", "eviction"),
            destination_medium=d.get("destination_medium"),
            _extensions=ext,
        )


@dataclass
class AllBlocksCleared(KVEvent):
    """All KV cache blocks were cleared at once.

    Compatible with vLLM ``AllBlocksCleared``.
    """

    type: str = ALL_BLOCKS_CLEARED

    @classmethod
    def _from_dict(cls, d: dict) -> "AllBlocksCleared":
        ext = d.pop("extensions", {}) if "extensions" in d else {}
        return cls(
            timestamp=d.get("timestamp", 0.0),
            request_id=d.get("request_id"),
            origin=d.get("origin", "synthetic"),
            _extensions=ext,
        )


# ═══════════════════════════════════════════════════════════════
#  proj21 extension — request lifecycle
# ═══════════════════════════════════════════════════════════════

@dataclass
class RequestEnqueued(KVEvent):
    """A new inference request was submitted.

    Carries the LMCache-compatible chunk hashes for prefix-cache simulation.
    Replaces the previous standalone trace record format.
    """

    type: str = REQUEST_ENQUEUED
    model_name: str = "qwen2.5-1.5b"
    chunk_size: int = 16
    seq_len: int = 0
    prompt_tokens: int = 0
    output_len: int = 0
    dtypes: List[str] = field(default_factory=lambda: ["fp16"])
    shapes: List[List[int]] = field(default_factory=lambda: [[28, 16, 128]])
    chunk_hashes: List[str] = field(default_factory=list)
    group_idx: Optional[int] = None
    stall_until_step: int = 0

    @classmethod
    def _from_dict(cls, d: dict) -> "RequestEnqueued":
        ext = d.pop("extensions", {}) if "extensions" in d else {}
        return cls(
            timestamp=d.get("timestamp", 0.0),
            request_id=d.get("request_id", ""),
            origin=d.get("origin", "synthetic"),
            model_name=d.get("model_name", "qwen2.5-1.5b"),
            chunk_size=d.get("chunk_size", 16),
            seq_len=d.get("seq_len", 0),
            prompt_tokens=d.get("prompt_tokens", 0),
            output_len=d.get("output_len", 0),
            dtypes=d.get("dtypes", ["fp16"]),
            shapes=d.get("shapes", [[28, 16, 128]]),
            chunk_hashes=d.get("chunk_hashes", []),
            group_idx=d.get("group_idx"),
            stall_until_step=d.get("stall_until_step", 0),
            _extensions=ext,
        )

    def to_legacy_record(self) -> dict:
        """Convert to the legacy LMCache trace record format (for backward compat)."""
        return {
            "timestamp": self.timestamp,
            "request_id": self.request_id,
            "model_name": self.model_name,
            "chunk_size": self.chunk_size,
            "seq_len": self.seq_len,
            "prompt_tokens": self.prompt_tokens,
            "output_len": self.output_len,
            "dtypes": self.dtypes,
            "shapes": self.shapes,
            "chunk_hashes": self.chunk_hashes,
        }


@dataclass
class RequestFinished(KVEvent):
    """An inference request completed."""

    type: str = REQUEST_FINISHED
    finished_step: int = -1
    block_ids: List[int] = field(default_factory=list)

    @classmethod
    def _from_dict(cls, d: dict) -> "RequestFinished":
        ext = d.pop("extensions", {}) if "extensions" in d else {}
        return cls(
            timestamp=d.get("timestamp", 0.0),
            request_id=d.get("request_id", ""),
            origin=d.get("origin", "synthetic"),
            finished_step=d.get("finished_step", -1),
            block_ids=d.get("block_ids", []),
            _extensions=ext,
        )


# ═══════════════════════════════════════════════════════════════
#  proj21 extension — connector decision events
# ═══════════════════════════════════════════════════════════════

@dataclass
class ConnectorLookup(KVEvent):
    """Connector performed a prefix-cache lookup for a request.

    Maps to ``get_num_new_matched_tokens()`` in the scheduler.
    """

    type: str = CONNECTOR_LOOKUP
    num_computed_tokens: int = 0         # tokens already computed locally
    num_external_tokens: Optional[int] = None  # tokens found in external cache (None = need retry)
    matched_hashes: List[str] = field(default_factory=list)

    @classmethod
    def _from_dict(cls, d: dict) -> "ConnectorLookup":
        ext = d.pop("extensions", {}) if "extensions" in d else {}
        return cls(
            timestamp=d.get("timestamp", 0.0),
            request_id=d.get("request_id", ""),
            origin=d.get("origin", "synthetic"),
            num_computed_tokens=d.get("num_computed_tokens", 0),
            num_external_tokens=d.get("num_external_tokens"),
            matched_hashes=d.get("matched_hashes", []),
            _extensions=ext,
        )


@dataclass
class ConnectorLoad(KVEvent):
    """Connector loaded KV data from external cache into GPU.

    Maps to ``start_load_kv()`` + ``wait_for_layer_load()`` in the worker.
    """

    type: str = CONNECTOR_LOAD
    loaded_tokens: int = 0
    loaded_hashes: List[str] = field(default_factory=list)
    source_medium: Optional[str] = None
    load_latency_us: float = 0.0
    has_errors: bool = False

    @classmethod
    def _from_dict(cls, d: dict) -> "ConnectorLoad":
        ext = d.pop("extensions", {}) if "extensions" in d else {}
        return cls(
            timestamp=d.get("timestamp", 0.0),
            request_id=d.get("request_id", ""),
            origin=d.get("origin", "synthetic"),
            loaded_tokens=d.get("loaded_tokens", 0),
            loaded_hashes=d.get("loaded_hashes", []),
            source_medium=d.get("source_medium"),
            load_latency_us=d.get("load_latency_us", 0.0),
            has_errors=d.get("has_errors", False),
            _extensions=ext,
        )


@dataclass
class ConnectorStore(KVEvent):
    """Connector stored KV data from GPU to external cache.

    Maps to ``save_kv_layer()`` + ``wait_for_save()`` in the worker.
    """

    type: str = CONNECTOR_STORE
    stored_tokens: int = 0
    stored_hashes: List[str] = field(default_factory=list)
    target_medium: Optional[str] = None
    store_latency_us: float = 0.0

    @classmethod
    def _from_dict(cls, d: dict) -> "ConnectorStore":
        ext = d.pop("extensions", {}) if "extensions" in d else {}
        return cls(
            timestamp=d.get("timestamp", 0.0),
            request_id=d.get("request_id", ""),
            origin=d.get("origin", "synthetic"),
            stored_tokens=d.get("stored_tokens", 0),
            stored_hashes=d.get("stored_hashes", []),
            target_medium=d.get("target_medium"),
            store_latency_us=d.get("store_latency_us", 0.0),
            _extensions=ext,
        )


# ═══════════════════════════════════════════════════════════════
#  Event factory (type → class)
# ═══════════════════════════════════════════════════════════════

_EVENT_CLASSES: Dict[str, type] = {
    BLOCK_STORED: BlockStored,
    BLOCK_REMOVED: BlockRemoved,
    ALL_BLOCKS_CLEARED: AllBlocksCleared,
    REQUEST_ENQUEUED: RequestEnqueued,
    REQUEST_FINISHED: RequestFinished,
    CONNECTOR_LOOKUP: ConnectorLookup,
    CONNECTOR_LOAD: ConnectorLoad,
    CONNECTOR_STORE: ConnectorStore,
}


def event_from_dict(d: dict) -> KVEvent:
    """Deserialize any event from a dict (with type dispatch)."""
    return KVEvent.from_dict(d)


def event_class_for(etype: str) -> type:
    """Return the dataclass for a given event type string."""
    if etype not in _EVENT_CLASSES:
        raise KeyError(f"Unknown event type {etype!r}. Known: {sorted(_EVENT_CLASSES)}")
    return _EVENT_CLASSES[etype]


# ═══════════════════════════════════════════════════════════════
#  I/O utilities
# ═══════════════════════════════════════════════════════════════

def write_events(events: List[KVEvent], path: str) -> None:
    """Write events to a JSONL file."""
    with open(path, "w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n")


def read_events(path: str) -> List[KVEvent]:
    """Read events from a JSONL file."""
    events: List[KVEvent] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            events.append(KVEvent.from_dict(d))
    return events


def iter_events(path: str) -> Iterator[KVEvent]:
    """Lazily iterate over events in a JSONL file."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            yield KVEvent.from_dict(d)


# ═══════════════════════════════════════════════════════════════
#  Conversion from LMCache CacheStoreEvent
# ═══════════════════════════════════════════════════════════════

def from_lmcache_cache_store_event(
    ev: Any,
    request_id: Optional[str] = None,
    collected_at: Optional[float] = None,
) -> BlockStored:
    """Convert an LMCache ``CacheStoreEvent`` (dataclass instance) to our BlockStored.

    Args:
        ev: An LMCache ``CacheStoreEvent`` object.
        request_id: Optional request ID to attach.
        collected_at: Optional timestamp (default: current time as epoch).

    Returns:
        A ``BlockStored`` with vLLM-compatible fields populated from LMCache.
    """
    import time
    ts = collected_at if collected_at is not None else time.time()

    # LMCache CacheStoreEvent fields: block_hashes, parent_block_hash,
    # token_ids, block_size, lora_id (deprecated), medium, lora_name
    block_hashes_raw = getattr(ev, "block_hashes", [])
    block_hashes = [
        f"0x{h:x}" if isinstance(h, int) else str(h)
        for h in block_hashes_raw
    ]
    parent_raw = getattr(ev, "parent_block_hash", None)
    parent_hash = (
        f"0x{parent_raw:x}" if isinstance(parent_raw, int)
        else str(parent_raw) if parent_raw is not None
        else None
    )

    return BlockStored(
        timestamp=ts,
        request_id=request_id,
        origin="lmcache",
        block_hashes=block_hashes,
        parent_block_hash=parent_hash,
        token_ids=list(getattr(ev, "token_ids", [])),
        block_size=getattr(ev, "block_size", 256),
        medium=getattr(ev, "medium", None),
        lora_name=getattr(ev, "lora_name", None),
        chunk_granularity=getattr(ev, "block_size", 256),
        # Fields not in LMCache CacheStoreEvent:
        extra_keys=None,
        group_idx=None,
        kv_cache_spec_kind=None,
        kv_cache_spec_sliding_window=None,
    )
