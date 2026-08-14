"""Execution-time identities for native workload evidence.

The workload manifest describes intent.  This module binds that intent to the
exact tokenizer mode, prompt token IDs, cache domain, and window membership
used by a native run.  Capacity accounting follows vLLM APC's cumulative,
complete-block semantics and never trusts generator-supplied block counts.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
import struct
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

IDENTITY_SCHEMA_VERSION = "saver.native-workload-identity.v2"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")

NON_DATA_PLANE_FIELDS = frozenset({"analysis_metadata"})


class TokenizerLike(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...

    def get_vocab(self) -> Mapping[str, int]: ...


@dataclass(frozen=True)
class WindowFootprint:
    request_count: int
    complete_block_occurrences: int
    distinct_complete_blocks: int
    reusable_working_set_blocks: int
    cold_pollution_blocks: int


@dataclass(frozen=True)
class ResolvedModelCacheDomain:
    """Actual physical engine and optional LoRA identity for one route."""

    engine_id: str
    lora_name: str | None = None

    def validate(self) -> None:
        if not isinstance(self.engine_id, str) or not self.engine_id:
            raise ValueError("model cache domain needs a physical engine ID")
        if self.lora_name is not None and (
            not isinstance(self.lora_name, str) or not self.lora_name
        ):
            raise ValueError("LoRA cache identity must be null or non-empty")

    def as_dict(self) -> dict[str, str | None]:
        self.validate()
        return {
            "engine_id": self.engine_id,
            "lora_name": self.lora_name,
        }


@dataclass(frozen=True)
class TokenizedTraceIdentity:
    tokenizer_digest: str
    execution_token_ids_digest: str
    data_plane_digest: str
    scoring_contract_digest: str
    block_chain_digest: str
    block_tokens: int
    add_special_tokens: bool
    scored_request_count: int
    reusable_working_set_blocks: int
    reusable_working_set_tokens: int
    cold_pollution_blocks: int
    distinct_complete_blocks: int
    complete_block_occurrences: int
    windows: Mapping[str, WindowFootprint]
    complete_blocks_by_request: Mapping[str, int]
    schema_version: str = IDENTITY_SCHEMA_VERSION

    def validate(self) -> None:
        if self.schema_version != IDENTITY_SCHEMA_VERSION:
            raise ValueError("tokenized trace identity schema is invalid")
        for field in (
            "tokenizer_digest",
            "execution_token_ids_digest",
            "data_plane_digest",
            "scoring_contract_digest",
            "block_chain_digest",
        ):
            if not _SHA256.fullmatch(getattr(self, field)):
                raise ValueError(f"tokenized trace identity has invalid {field}")
        if not isinstance(self.add_special_tokens, bool):
            raise TypeError("tokenized trace special-token mode must be boolean")
        integer_fields = (
            "block_tokens",
            "scored_request_count",
            "reusable_working_set_blocks",
            "reusable_working_set_tokens",
            "cold_pollution_blocks",
            "distinct_complete_blocks",
            "complete_block_occurrences",
        )
        if (
            any(
                isinstance(getattr(self, field), bool)
                or not isinstance(getattr(self, field), int)
                or getattr(self, field) < 0
                for field in integer_fields
            )
            or self.block_tokens <= 0
        ):
            raise ValueError("tokenized trace identity counts are invalid")
        if (
            self.scored_request_count <= 0
            or self.reusable_working_set_tokens
            != self.reusable_working_set_blocks * self.block_tokens
            or self.distinct_complete_blocks
            != self.reusable_working_set_blocks + self.cold_pollution_blocks
            or len(self.complete_blocks_by_request) != self.scored_request_count
            or any(
                not request_id
                or not isinstance(request_id, str)
                or isinstance(count, bool)
                or not isinstance(count, int)
                or count < 0
                for request_id, count in self.complete_blocks_by_request.items()
            )
            or sum(self.complete_blocks_by_request.values())
            != self.complete_block_occurrences
        ):
            raise ValueError("tokenized trace identity aggregate counts disagree")
        if not self.windows or any(
            not isinstance(window, str) or not window for window in self.windows
        ):
            raise ValueError("tokenized trace identity needs scored windows")
        for footprint in self.windows.values():
            values = (
                footprint.request_count,
                footprint.complete_block_occurrences,
                footprint.distinct_complete_blocks,
                footprint.reusable_working_set_blocks,
                footprint.cold_pollution_blocks,
            )
            if (
                any(
                    isinstance(value, bool) or not isinstance(value, int) or value < 0
                    for value in values
                )
                or footprint.request_count <= 0
                or footprint.complete_block_occurrences
                < footprint.distinct_complete_blocks
                or footprint.distinct_complete_blocks
                != footprint.reusable_working_set_blocks
                + footprint.cold_pollution_blocks
            ):
                raise ValueError("tokenized window footprint counts disagree")
        if (
            sum(item.request_count for item in self.windows.values())
            != self.scored_request_count
            or sum(item.complete_block_occurrences for item in self.windows.values())
            != self.complete_block_occurrences
        ):
            raise ValueError("tokenized window totals disagree with the trace")

    def as_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "tokenizer_digest": self.tokenizer_digest,
            "execution_token_ids_digest": self.execution_token_ids_digest,
            "data_plane_digest": self.data_plane_digest,
            "scoring_contract_digest": self.scoring_contract_digest,
            "block_chain_digest": self.block_chain_digest,
            "block_tokens": self.block_tokens,
            "add_special_tokens": self.add_special_tokens,
            "scored_request_count": self.scored_request_count,
            "reusable_working_set_blocks": self.reusable_working_set_blocks,
            "reusable_working_set_tokens": self.reusable_working_set_tokens,
            "cold_pollution_blocks": self.cold_pollution_blocks,
            "distinct_complete_blocks": self.distinct_complete_blocks,
            "complete_block_occurrences": self.complete_block_occurrences,
            "windows": {
                window: {
                    "request_count": footprint.request_count,
                    "complete_block_occurrences": (
                        footprint.complete_block_occurrences
                    ),
                    "distinct_complete_blocks": footprint.distinct_complete_blocks,
                    "reusable_working_set_blocks": (
                        footprint.reusable_working_set_blocks
                    ),
                    "cold_pollution_blocks": footprint.cold_pollution_blocks,
                }
                for window, footprint in sorted(self.windows.items())
            },
            "complete_blocks_by_request": dict(
                sorted(self.complete_blocks_by_request.items())
            ),
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.as_dict())


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def canonical_digest(value: Any) -> str:
    """Return a stable SHA-256 digest, rejecting NaN and unserializable data."""

    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def data_plane_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    """Bind every canonical trace field except the declared analysis sidecar."""

    return canonical_digest(
        [
            {
                key: value
                for key, value in sorted(row.items())
                if key not in NON_DATA_PLANE_FIELDS
            }
            for row in rows
        ]
    )


def _validated_token_ids(values: Iterable[Any]) -> list[int]:
    result = list(values)
    if any(
        isinstance(token_id, bool)
        or not isinstance(token_id, int)
        or token_id < 0
        or token_id >= 2**63
        for token_id in result
    ):
        raise ValueError("tokenizer returned an invalid token ID")
    return result


def tokenizer_digest(
    tokenizer: TokenizerLike,
    *,
    add_special_tokens: bool,
) -> str:
    """Bind the full vocabulary, special metadata, and selected execution mode."""

    if not isinstance(add_special_tokens, bool):
        raise TypeError("add_special_tokens must be boolean")
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if not callable(get_vocab):
        raise TypeError("native workload identity requires tokenizer.get_vocab()")
    vocabulary = get_vocab()
    if not isinstance(vocabulary, Mapping) or not vocabulary:
        raise ValueError("tokenizer vocabulary must be a non-empty mapping")

    vocab_hash = hashlib.sha256()
    seen_ids: set[int] = set()
    for token, token_id in sorted(vocabulary.items(), key=lambda item: item[0]):
        if (
            not isinstance(token, str)
            or isinstance(token_id, bool)
            or not isinstance(token_id, int)
            or token_id < 0
        ):
            raise ValueError("tokenizer vocabulary contains an invalid token ID")
        seen_ids.add(token_id)
        _update_frame(vocab_hash, _canonical_bytes((token, token_id)))
    if not seen_ids:
        raise ValueError("tokenizer vocabulary contains no token IDs")

    probes = (
        "DDL-SAVER tokenizer identity.",
        "0123456789 abcdefghijklmnopqrstuvwxyz",
        "prefix\n工具调用 | repository/path.py",
    )
    payload = {
        "class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
        "vocab_size": len(vocabulary),
        "vocab_sha256": vocab_hash.hexdigest(),
        "special_tokens_map": getattr(tokenizer, "special_tokens_map", None),
        "all_special_ids": list(getattr(tokenizer, "all_special_ids", ()) or ()),
        "model_max_length": getattr(tokenizer, "model_max_length", None),
        "add_special_tokens": add_special_tokens,
        "probe_token_ids": [
            _validated_token_ids(
                tokenizer.encode(
                    probe,
                    add_special_tokens=add_special_tokens,
                )
            )
            for probe in probes
        ],
    }
    return canonical_digest(payload)


def _update_frame(digest: Any, value: bytes) -> None:
    digest.update(struct.pack(">Q", len(value)))
    digest.update(value)


def _cache_domain(
    row: Mapping[str, Any],
    model_cache_domains: Mapping[str, ResolvedModelCacheDomain],
) -> tuple[ResolvedModelCacheDomain, str]:
    route = row.get("model_route")
    if not isinstance(route, str) or not route:
        raise ValueError("native workload row needs a model route")
    try:
        domain = model_cache_domains[route]
    except KeyError as exc:
        raise ValueError(f"unresolved model cache route: {route}") from exc
    if not isinstance(domain, ResolvedModelCacheDomain):
        raise TypeError("model route must resolve to ResolvedModelCacheDomain")
    domain.validate()
    salt = row.get("cache_salt", "")
    if not isinstance(salt, str):
        raise TypeError("native workload cache salt must be a string")
    return domain, salt


def build_apc_block_chain(
    token_ids: Sequence[int],
    *,
    block_tokens: int,
    cache_domain: ResolvedModelCacheDomain,
    cache_salt: str,
) -> tuple[bytes, ...]:
    """Build equality-compatible cumulative identities for vLLM APC blocks.

    ``cache_domain`` represents the resolved engine/LoRA identity.  Request
    salt affects the first block and propagates through the parent chain, as in
    vLLM.  Text-only benchmark rows deliberately reject multimodal and prompt-
    embedding inputs before reaching this helper.
    """

    if (
        isinstance(block_tokens, bool)
        or not isinstance(block_tokens, int)
        or block_tokens <= 0
    ):
        raise TypeError("block_tokens must be a positive integer")
    if not isinstance(cache_domain, ResolvedModelCacheDomain):
        raise TypeError("cache domain must be resolved from the serving registry")
    cache_domain.validate()
    if not isinstance(cache_salt, str):
        raise TypeError("cache salt must be a string")
    validated = _validated_token_ids(token_ids)
    parent = b""
    result: list[bytes] = []
    complete_tokens = len(validated) // block_tokens * block_tokens
    engine = cache_domain.engine_id.encode("utf-8")
    for offset in range(0, complete_tokens, block_tokens):
        extras: list[str] = []
        if cache_domain.lora_name is not None:
            extras.append(cache_domain.lora_name)
        if offset == 0 and cache_salt:
            extras.append(cache_salt)
        digest = hashlib.sha256()
        _update_frame(digest, IDENTITY_SCHEMA_VERSION.encode("ascii"))
        _update_frame(digest, parent)
        _update_frame(digest, engine)
        _update_frame(
            digest,
            _canonical_bytes(tuple(extras)) if extras else b"",
        )
        digest.update(struct.pack(">Q", block_tokens))
        for token_id in validated[offset : offset + block_tokens]:
            digest.update(struct.pack(">Q", token_id))
        parent = digest.digest()
        result.append(parent)
    return tuple(result)


def _validate_window_binding(
    rows: Sequence[Mapping[str, Any]],
    *,
    request_ids_by_window: Mapping[str, Sequence[str]],
    window_roles: Mapping[str, str],
) -> tuple[tuple[str, ...], dict[str, str]]:
    if not request_ids_by_window:
        raise ValueError("window binding must cover the trace")
    windows = tuple(request_ids_by_window)
    if any(not isinstance(window, str) or not window for window in windows):
        raise ValueError("window IDs must be non-empty strings")
    if tuple(window_roles) != windows:
        raise ValueError("window roles must exactly match the window registry")
    if any(
        role not in {"warmup", "score", "cooldown"} for role in window_roles.values()
    ):
        raise ValueError("window role is invalid")
    scores = tuple(window for window, role in window_roles.items() if role == "score")
    if not scores or tuple(window_roles.values()) != tuple(
        sorted(
            window_roles.values(),
            key={"warmup": 0, "score": 1, "cooldown": 2}.get,
        )
    ):
        raise ValueError("score-window registry binding is invalid")

    row_ids: list[str] = []
    row_window_by_id: dict[str, str] = {}
    observed_by_window: dict[str, list[str]] = {window: [] for window in windows}
    for row in rows:
        request_id = row.get("request_id")
        window = row.get("score_window")
        phase = row.get("phase")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("native workload row needs a request ID")
        if request_id in row_window_by_id:
            raise ValueError("native workload request IDs must be unique")
        if not isinstance(window, str) or window not in observed_by_window:
            raise ValueError("row window is absent from the registry binding")
        if phase != window:
            raise ValueError("row phase and score window must match the registry")
        row_ids.append(request_id)
        row_window_by_id[request_id] = window
        observed_by_window[window].append(request_id)

    declared: list[str] = []
    for window, request_ids in request_ids_by_window.items():
        if (
            isinstance(request_ids, (str, bytes))
            or not isinstance(request_ids, Sequence)
            or not request_ids
            or any(
                not isinstance(request_id, str) or not request_id
                for request_id in request_ids
            )
        ):
            raise ValueError("window request-ID binding is invalid")
        ids = list(request_ids)
        if ids != observed_by_window[window]:
            raise ValueError(f"window request-ID binding mismatch: {window}")
        declared.extend(ids)
    if len(set(declared)) != len(declared) or declared != row_ids:
        raise ValueError("window binding must cover every request exactly once")
    return scores, row_window_by_id


class _BlockFrequencyAggregator:
    """Exact capped block frequencies with bounded-memory SQLite spill."""

    _FLUSH_SIZE = 8192

    def __init__(
        self,
        window_count: int,
        *,
        max_in_memory_blocks: int,
        scratch_dir: Path | None,
        max_spill_bytes: int,
        scratch_reserve_bytes: int,
    ) -> None:
        if window_count <= 0:
            raise ValueError("frequency aggregation needs scored windows")
        if max_in_memory_blocks <= 0:
            raise ValueError("in-memory block threshold must be positive")
        if scratch_dir is not None and not scratch_dir.is_dir():
            raise ValueError("identity scratch directory does not exist")
        if (
            isinstance(max_spill_bytes, bool)
            or not isinstance(max_spill_bytes, int)
            or max_spill_bytes <= 0
            or isinstance(scratch_reserve_bytes, bool)
            or not isinstance(scratch_reserve_bytes, int)
            or scratch_reserve_bytes < 0
        ):
            raise ValueError("identity spill budget is invalid")
        if 2 * (window_count + 1) >= 63:
            raise ValueError("too many score windows for exact packed counts")
        self.window_count = window_count
        self.max_in_memory_blocks = max_in_memory_blocks
        self.scratch_dir = scratch_dir
        self.max_spill_bytes = max_spill_bytes
        self.scratch_reserve_bytes = scratch_reserve_bytes
        self._memory: dict[bytes, int] = {}
        self._temporary: tempfile.TemporaryDirectory[str] | None = None
        self._connection: sqlite3.Connection | None = None
        self._pending: list[tuple[bytes, int, int, int]] = []

    @staticmethod
    def _increment_state(state: int, window_index: int) -> int:
        shift = 2 * (window_index + 1)
        if (state & 0b11) < 2:
            state += 1
        if ((state >> shift) & 0b11) < 2:
            state += 1 << shift
        return state

    def _spill(self) -> None:
        if self._connection is not None:
            return
        scratch_root = self.scratch_dir or Path(tempfile.gettempdir())
        free_bytes = shutil.disk_usage(scratch_root).free
        required_bytes = self.max_spill_bytes + self.scratch_reserve_bytes
        if free_bytes < required_bytes:
            raise OSError(
                "insufficient scratch space for exact workload identity: "
                f"need {required_bytes} bytes, have {free_bytes}; "
                "expand the disk or select a larger scratch filesystem"
            )
        self._temporary = tempfile.TemporaryDirectory(
            prefix="saver-block-frequency-",
            dir=self.scratch_dir,
        )
        database = Path(self._temporary.name) / "counts.sqlite3"
        connection = sqlite3.connect(database)
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute("PRAGMA cache_size=-32768")
        page_size = int(connection.execute("PRAGMA page_size").fetchone()[0])
        max_page_count = max(1, self.max_spill_bytes // page_size)
        connection.execute(f"PRAGMA max_page_count={max_page_count}")
        connection.execute(
            "CREATE TABLE counts (block BLOB PRIMARY KEY, state INTEGER NOT NULL) "
            "WITHOUT ROWID"
        )
        connection.executemany(
            "INSERT INTO counts(block, state) VALUES(?, ?)",
            self._memory.items(),
        )
        connection.commit()
        self._memory.clear()
        self._connection = connection

    def _flush(self) -> None:
        if not self._pending:
            return
        assert self._connection is not None
        self._connection.executemany(
            "INSERT INTO counts(block, state) VALUES(?, ?) "
            "ON CONFLICT(block) DO UPDATE SET state = counts.state "
            "+ CASE WHEN (counts.state & 3) < 2 THEN 1 ELSE 0 END "
            "+ CASE WHEN ((counts.state >> ?) & 3) < 2 "
            "THEN (1 << ?) ELSE 0 END",
            self._pending,
        )
        self._pending.clear()

    def increment(self, block_id: bytes, window_index: int) -> None:
        if not 0 <= window_index < self.window_count:
            raise ValueError("frequency window index is invalid")
        if self._connection is None:
            self._memory[block_id] = self._increment_state(
                self._memory.get(block_id, 0),
                window_index,
            )
            if len(self._memory) > self.max_in_memory_blocks:
                self._spill()
            return
        shift = 2 * (window_index + 1)
        self._pending.append((block_id, 1 | 1 << shift, shift, shift))
        if len(self._pending) >= self._FLUSH_SIZE:
            self._flush()

    @staticmethod
    def _summary_from_states(
        states: Iterable[int],
        window_count: int,
    ) -> tuple[tuple[int, int, int], tuple[tuple[int, int, int], ...]]:
        global_distinct = global_reusable = global_cold = 0
        windows = [[0, 0, 0] for _ in range(window_count)]
        for state in states:
            global_distinct += 1
            if state & 0b11 >= 2:
                global_reusable += 1
            else:
                global_cold += 1
            for index in range(window_count):
                count = state >> (2 * (index + 1)) & 0b11
                if count:
                    windows[index][0] += 1
                    windows[index][1 if count >= 2 else 2] += 1
        return (
            (global_distinct, global_reusable, global_cold),
            tuple(tuple(values) for values in windows),
        )

    def summary(
        self,
    ) -> tuple[tuple[int, int, int], tuple[tuple[int, int, int], ...]]:
        if self._connection is None:
            return self._summary_from_states(
                self._memory.values(),
                self.window_count,
            )
        self._flush()
        self._connection.commit()
        expressions = [
            "COUNT(*)",
            "COALESCE(SUM(CASE WHEN (state & 3) >= 2 THEN 1 ELSE 0 END), 0)",
            "COALESCE(SUM(CASE WHEN (state & 3) = 1 THEN 1 ELSE 0 END), 0)",
        ]
        for index in range(self.window_count):
            shift = 2 * (index + 1)
            count = f"((state >> {shift}) & 3)"
            expressions.extend(
                (
                    f"COALESCE(SUM(CASE WHEN {count} > 0 THEN 1 ELSE 0 END), 0)",
                    f"COALESCE(SUM(CASE WHEN {count} >= 2 THEN 1 ELSE 0 END), 0)",
                    f"COALESCE(SUM(CASE WHEN {count} = 1 THEN 1 ELSE 0 END), 0)",
                )
            )
        row = self._connection.execute(
            "SELECT " + ", ".join(expressions) + " FROM counts"
        ).fetchone()
        assert row is not None
        values = tuple(int(value) for value in row)
        return values[:3], tuple(
            values[offset : offset + 3] for offset in range(3, len(values), 3)
        )

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None


def build_tokenized_trace_identity(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: TokenizerLike,
    *,
    block_tokens: int,
    add_special_tokens: bool,
    request_ids_by_window: Mapping[str, Sequence[str]],
    window_roles: Mapping[str, str],
    model_cache_domains: Mapping[str, ResolvedModelCacheDomain],
    max_in_memory_blocks: int = 100_000,
    scratch_dir: Path | None = None,
    max_spill_bytes: int | None = None,
    scratch_reserve_bytes: int = 256 * 1024**2,
) -> TokenizedTraceIdentity:
    """Measure the real APC-compatible working set of registered score rows."""

    if (
        isinstance(block_tokens, bool)
        or not isinstance(block_tokens, int)
        or block_tokens <= 0
    ):
        raise TypeError("block_tokens must be a positive integer")
    if not isinstance(add_special_tokens, bool):
        raise TypeError("add_special_tokens must be boolean")
    if not rows:
        raise ValueError("native workload identity needs prompt rows")
    if not model_cache_domains:
        raise ValueError("native workload needs resolved model cache domains")
    scores, window_by_request = _validate_window_binding(
        rows,
        request_ids_by_window=request_ids_by_window,
        window_roles=window_roles,
    )
    score_set = set(scores)
    complete_block_upper_bound = 0
    for row in rows:
        declared_prompt_tokens = row.get("prompt_tokens")
        if (
            isinstance(declared_prompt_tokens, bool)
            or not isinstance(declared_prompt_tokens, int)
            or declared_prompt_tokens < 0
        ):
            raise ValueError("declared prompt length must be a nonnegative integer")
        if window_by_request[str(row["request_id"])] in score_set:
            complete_block_upper_bound += declared_prompt_tokens // block_tokens
    estimated_spill_bytes = 64 * 1024**2 + complete_block_upper_bound * 128
    spill_budget = estimated_spill_bytes if max_spill_bytes is None else max_spill_bytes
    if (
        isinstance(spill_budget, bool)
        or not isinstance(spill_budget, int)
        or spill_budget < estimated_spill_bytes
    ):
        raise ValueError(
            "identity spill budget is below the exact trace estimate: "
            f"need at least {estimated_spill_bytes} bytes"
        )

    scoring_contract_digest = canonical_digest(
        {
            "request_ids_by_window": {
                window: list(request_ids)
                for window, request_ids in request_ids_by_window.items()
            },
            "window_roles": dict(window_roles),
        }
    )
    token_stream = hashlib.sha256()
    chain_stream = hashlib.sha256()
    frequencies = _BlockFrequencyAggregator(
        len(scores),
        max_in_memory_blocks=max_in_memory_blocks,
        scratch_dir=scratch_dir,
        max_spill_bytes=spill_budget,
        scratch_reserve_bytes=scratch_reserve_bytes,
    )
    score_index = {window: index for index, window in enumerate(scores)}
    window_requests = {window: 0 for window in scores}
    window_occurrences = {window: 0 for window in scores}
    complete_blocks_by_request: dict[str, int] = {}

    try:
        for row in rows:
            request_id = str(row["request_id"])
            row_block_tokens = row.get("block_tokens")
            if (
                isinstance(row_block_tokens, bool)
                or not isinstance(row_block_tokens, int)
                or row_block_tokens != block_tokens
            ):
                raise ValueError("row block geometry differs from the native run")
            if "multi_modal_data" in row or "prompt_embeds" in row:
                raise ValueError("business benchmark supports text token inputs only")
            prompt = row.get("prompt")
            if not isinstance(prompt, str):
                raise TypeError("native workload row needs prompt text")
            token_ids = _validated_token_ids(
                tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
            )
            declared_prompt_tokens = row.get("prompt_tokens")
            if (
                isinstance(declared_prompt_tokens, bool)
                or not isinstance(declared_prompt_tokens, int)
                or declared_prompt_tokens != len(token_ids)
            ):
                raise ValueError(
                    "declared prompt length differs from executed tokenizer"
                )
            domain, salt = _cache_domain(row, model_cache_domains)

            _update_frame(token_stream, request_id.encode("utf-8"))
            _update_frame(token_stream, _canonical_bytes(domain.as_dict()))
            _update_frame(token_stream, salt.encode("utf-8"))
            token_stream.update(struct.pack(">Q", len(token_ids)))
            for token_id in token_ids:
                token_stream.update(struct.pack(">Q", token_id))

            window = window_by_request[request_id]
            if window not in score_set:
                continue
            chain = build_apc_block_chain(
                token_ids,
                block_tokens=block_tokens,
                cache_domain=domain,
                cache_salt=salt,
            )
            complete_blocks_by_request[request_id] = len(chain)
            window_requests[window] += 1
            window_occurrences[window] += len(chain)
            _update_frame(chain_stream, request_id.encode("utf-8"))
            _update_frame(chain_stream, window.encode("utf-8"))
            for block_id in chain:
                _update_frame(chain_stream, block_id)
                frequencies.increment(block_id, score_index[window])

        global_frequency, window_frequencies = frequencies.summary()
    finally:
        frequencies.close()

    per_window: dict[str, WindowFootprint] = {}
    for index, window in enumerate(scores):
        distinct, reusable, cold = window_frequencies[index]
        per_window[window] = WindowFootprint(
            request_count=window_requests[window],
            complete_block_occurrences=window_occurrences[window],
            distinct_complete_blocks=distinct,
            reusable_working_set_blocks=reusable,
            cold_pollution_blocks=cold,
        )

    distinct, reusable, cold = global_frequency
    identity = TokenizedTraceIdentity(
        tokenizer_digest=tokenizer_digest(
            tokenizer,
            add_special_tokens=add_special_tokens,
        ),
        execution_token_ids_digest=token_stream.hexdigest(),
        data_plane_digest=data_plane_digest(rows),
        scoring_contract_digest=scoring_contract_digest,
        block_chain_digest=chain_stream.hexdigest(),
        block_tokens=block_tokens,
        add_special_tokens=add_special_tokens,
        scored_request_count=len(complete_blocks_by_request),
        reusable_working_set_blocks=reusable,
        reusable_working_set_tokens=reusable * block_tokens,
        cold_pollution_blocks=cold,
        distinct_complete_blocks=distinct,
        complete_block_occurrences=sum(complete_blocks_by_request.values()),
        windows=per_window,
        complete_blocks_by_request=complete_blocks_by_request,
    )
    identity.validate()
    return identity


__all__ = [
    "IDENTITY_SCHEMA_VERSION",
    "NON_DATA_PLANE_FIELDS",
    "ResolvedModelCacheDomain",
    "TokenizedTraceIdentity",
    "WindowFootprint",
    "build_apc_block_chain",
    "build_tokenized_trace_identity",
    "canonical_digest",
    "data_plane_digest",
    "tokenizer_digest",
]
