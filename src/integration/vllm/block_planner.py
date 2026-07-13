"""Torch-free block planning helpers for SAVERConnector.

The helpers keep vLLM scheduler metadata serializable and avoid passing
Tensor objects between scheduler and worker processes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BlockGeometry:
    model_id: str
    tokenizer_hash: str
    kv_group: str = "default"
    block_size: int = 16
    dtype: str = "unknown"


@dataclass(frozen=True)
class BlockKey:
    model_id: str
    tokenizer_hash: str
    block_hash: str
    kv_group: str
    block_size: int
    dtype: str

    def storage_key(self) -> str:
        return "|".join(
            (
                self.model_id,
                self.tokenizer_hash,
                self.kv_group,
                self.dtype,
                str(self.block_size),
                self.block_hash,
            )
        )


@dataclass(frozen=True)
class LoadPlanEntry:
    block_id: int
    block_key: BlockKey
    loaded_tokens: int


@dataclass(frozen=True)
class StorePlanEntry:
    block_id: int
    block_key: BlockKey
    block_index: int


@dataclass
class StoreCursor:
    last_stored_block_index: int = 0


def block_keys_for_request(request: Any, geometry: BlockGeometry) -> tuple[BlockKey, ...]:
    """Return stable content-addressed keys for a vLLM-style request."""
    direct = _direct_block_keys(request)
    if direct is not None:
        return direct
    # Token-content hashing is the canonical cross-role representation:
    # scheduler requests may expose native hashes while worker metadata only
    # carries tokens. Raw-hash priority would create two keys for one block.
    token_ids = getattr(request, "prompt_token_ids", None) or getattr(request, "token_ids", None)
    if token_ids is not None:
        return tuple(
            _make_key(hash_token_block(token_ids[i : i + geometry.block_size]), geometry)
            for i in range(0, len(token_ids), geometry.block_size)
        )
    raw_hashes = _raw_block_hashes(request)
    if raw_hashes:
        return tuple(_make_key(stable_hash_text(raw), geometry) for raw in raw_hashes)
    return ()


def block_ids_to_block_keys(
    block_ids: Sequence[int] | Sequence[Sequence[int]],
    block_keys: Sequence[BlockKey],
) -> dict[int, BlockKey]:
    flat = flatten_block_ids(block_ids)
    upto = min(len(flat), len(block_keys))
    return {flat[i]: block_keys[i] for i in range(upto)}


def pending_store_plan(
    *,
    block_id_to_key: dict[int, BlockKey],
    block_ids: Sequence[int] | Sequence[Sequence[int]],
    cursor: StoreCursor,
) -> tuple[StorePlanEntry, ...]:
    """Return newly sealed full blocks; the last block is treated as open tail."""
    flat = flatten_block_ids(block_ids)
    if not flat:
        return ()
    end_index = len(flat) - 1
    if end_index <= cursor.last_stored_block_index:
        return ()
    entries: list[StorePlanEntry] = []
    for index in range(cursor.last_stored_block_index, end_index):
        block_id = flat[index]
        key = block_id_to_key.get(block_id)
        if key is None:
            break
        entries.append(StorePlanEntry(
            block_id=block_id,
            block_key=key,
            block_index=index,
        ))
    cursor.last_stored_block_index = end_index
    return tuple(entries)


def pending_load_plan(
    *,
    block_id_to_key: dict[int, BlockKey],
    block_ids: Sequence[int] | Sequence[Sequence[int]],
    num_external_tokens: int,
    block_size: int,
    num_computed_tokens: int,
) -> tuple[LoadPlanEntry, ...]:
    if num_external_tokens <= 0 or block_size <= 0:
        return ()
    flat = flatten_block_ids(block_ids)
    span_start = max(num_computed_tokens, 0)
    span_end = span_start + num_external_tokens
    start_block = span_start // block_size
    end_block = (span_end + block_size - 1) // block_size
    entries: list[LoadPlanEntry] = []
    for block_index in range(start_block, min(end_block, len(flat))):
        block_id = flat[block_index]
        key = block_id_to_key.get(block_id)
        if key is None:
            break
        block_start = block_index * block_size
        block_end = block_start + block_size
        loaded_tokens = max(0, min(span_end, block_end) - max(span_start, block_start))
        entries.append(LoadPlanEntry(block_id, key, loaded_tokens))
    return tuple(entries)


def flatten_block_ids(block_ids: Sequence[int] | Sequence[Sequence[int]] | None) -> tuple[int, ...]:
    if block_ids is None:
        return ()
    if not block_ids:
        return ()
    first = block_ids[0]  # type: ignore[index]
    if isinstance(first, (list, tuple)):
        flat: list[int] = []
        for group in block_ids:  # type: ignore[assignment]
            flat.extend(int(item) for item in group)
        return tuple(flat)
    return tuple(int(item) for item in block_ids)  # type: ignore[arg-type]


def hash_token_block(token_ids: Sequence[int]) -> str:
    digest = hashlib.sha256()
    for token_id in token_ids:
        digest.update(int(token_id).to_bytes(8, "big", signed=True))
    return digest.hexdigest()[:32]


def stable_hash_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, bytearray):
        return bytes(value).hex()
    if isinstance(value, memoryview):
        return value.tobytes().hex()
    return str(value)


def _make_key(block_hash: str, geometry: BlockGeometry) -> BlockKey:
    return BlockKey(
        model_id=geometry.model_id,
        tokenizer_hash=geometry.tokenizer_hash,
        block_hash=block_hash,
        kv_group=geometry.kv_group,
        block_size=geometry.block_size,
        dtype=geometry.dtype,
    )


def _direct_block_keys(request: Any) -> tuple[BlockKey, ...] | None:
    for attr in ("candidate_block_keys", "prefix_block_keys"):
        value = getattr(request, attr, None)
        if value and all(isinstance(item, BlockKey) for item in value):
            return tuple(value)
    return None


def _raw_block_hashes(request: Any) -> tuple[object, ...]:
    for attr in ("block_hashes", "prefix_hashes", "computed_block_hashes"):
        value = getattr(request, attr, None)
        if value:
            return tuple(value)
    return ()
