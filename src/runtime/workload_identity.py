"""Tokenizer-derived workload measurements for native benchmark inputs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

MEASUREMENT_SCHEMA_VERSION = "saver.native-workload-measurement.v1"


class TokenizerLike(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...


@dataclass(frozen=True)
class WindowFootprint:
    request_count: int
    complete_block_occurrences: int
    distinct_complete_blocks: int
    reusable_working_set_blocks: int
    cold_pollution_blocks: int


@dataclass(frozen=True)
class ResolvedModelCacheDomain:
    """Actual physical engine and optional LoRA route for one request."""

    engine_id: str
    lora_name: str | None = None

    def validate(self) -> None:
        if not isinstance(self.engine_id, str) or not self.engine_id:
            raise ValueError("model cache domain needs a physical engine ID")
        if self.lora_name is not None and (
            not isinstance(self.lora_name, str) or not self.lora_name
        ):
            raise ValueError("LoRA cache route must be null or non-empty")

    def as_dict(self) -> dict[str, str | None]:
        self.validate()
        return asdict(self)


@dataclass(frozen=True)
class TokenizedTraceMeasurement:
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
    schema_version: str = MEASUREMENT_SCHEMA_VERSION

    def validate(self) -> None:
        if self.schema_version != MEASUREMENT_SCHEMA_VERSION:
            raise ValueError("tokenized trace measurement schema is invalid")
        if not isinstance(self.add_special_tokens, bool):
            raise TypeError("special-token mode must be boolean")
        counts = (
            self.block_tokens,
            self.scored_request_count,
            self.reusable_working_set_blocks,
            self.reusable_working_set_tokens,
            self.cold_pollution_blocks,
            self.distinct_complete_blocks,
            self.complete_block_occurrences,
        )
        if any(type(value) is not int or value < 0 for value in counts):
            raise ValueError("tokenized trace measurement counts are invalid")
        if (
            self.block_tokens <= 0
            or self.scored_request_count <= 0
            or self.reusable_working_set_tokens
            != self.reusable_working_set_blocks * self.block_tokens
            or self.distinct_complete_blocks
            != self.reusable_working_set_blocks + self.cold_pollution_blocks
            or len(self.complete_blocks_by_request) != self.scored_request_count
            or sum(self.complete_blocks_by_request.values())
            != self.complete_block_occurrences
        ):
            raise ValueError("tokenized trace measurement totals disagree")
        if not self.windows:
            raise ValueError("tokenized trace measurement needs scored windows")
        for footprint in self.windows.values():
            values = tuple(asdict(footprint).values())
            if any(type(value) is not int or value < 0 for value in values):
                raise ValueError("tokenized window measurement is invalid")
            if (
                footprint.request_count <= 0
                or footprint.complete_block_occurrences
                < footprint.distinct_complete_blocks
                or footprint.distinct_complete_blocks
                != footprint.reusable_working_set_blocks
                + footprint.cold_pollution_blocks
            ):
                raise ValueError("tokenized window measurement totals disagree")

    def as_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "block_tokens": self.block_tokens,
            "add_special_tokens": self.add_special_tokens,
            "scored_request_count": self.scored_request_count,
            "reusable_working_set_blocks": self.reusable_working_set_blocks,
            "reusable_working_set_tokens": self.reusable_working_set_tokens,
            "cold_pollution_blocks": self.cold_pollution_blocks,
            "distinct_complete_blocks": self.distinct_complete_blocks,
            "complete_block_occurrences": self.complete_block_occurrences,
            "windows": {
                window: asdict(footprint)
                for window, footprint in sorted(self.windows.items())
            },
            "complete_blocks_by_request": dict(
                sorted(self.complete_blocks_by_request.items())
            ),
        }


def _validated_token_ids(values: Iterable[Any]) -> list[int]:
    result = list(values)
    if any(type(token_id) is not int or token_id < 0 for token_id in result):
        raise ValueError("tokenizer returned an invalid token ID")
    return result


def build_apc_prefixes(
    token_ids: Sequence[int],
    *,
    block_tokens: int,
    cache_domain: ResolvedModelCacheDomain,
    cache_salt: str,
) -> tuple[tuple[str, str | None, str, tuple[int, ...]], ...]:
    """Return complete cumulative prefixes as their original structured fields."""

    if type(block_tokens) is not int or block_tokens <= 0:
        raise TypeError("block_tokens must be a positive integer")
    cache_domain.validate()
    if not isinstance(cache_salt, str):
        raise TypeError("cache salt must be a string")
    values = _validated_token_ids(token_ids)
    complete = len(values) // block_tokens * block_tokens
    return tuple(
        (
            cache_domain.engine_id,
            cache_domain.lora_name,
            cache_salt,
            tuple(values[:end]),
        )
        for end in range(block_tokens, complete + 1, block_tokens)
    )


class _CompletePrefixIndex:
    def __init__(self) -> None:
        self._roots: dict[tuple[str, str | None, str], int] = {}
        self._children: list[dict[tuple[int, ...], int]] = []

    def path(
        self,
        token_ids: list[int],
        *,
        block_tokens: int,
        domain: ResolvedModelCacheDomain,
        cache_salt: str,
    ) -> tuple[int, ...]:
        root = (domain.engine_id, domain.lora_name, cache_salt)
        node = self._roots.get(root)
        if node is None:
            node = len(self._children)
            self._roots[root] = node
            self._children.append({})
        complete = len(token_ids) // block_tokens * block_tokens
        result: list[int] = []
        for offset in range(0, complete, block_tokens):
            block = tuple(token_ids[offset : offset + block_tokens])
            child = self._children[node].get(block)
            if child is None:
                child = len(self._children)
                self._children[node][block] = child
                self._children.append({})
            node = child
            result.append(node)
        return tuple(result)


def _window_binding(
    rows: Sequence[Mapping[str, Any]],
    *,
    request_ids_by_window: Mapping[str, Sequence[str]],
    window_roles: Mapping[str, str],
) -> tuple[tuple[str, ...], dict[str, str]]:
    if tuple(window_roles) != tuple(request_ids_by_window):
        raise ValueError("window roles must match the request registry")
    score_windows = tuple(
        window for window, role in window_roles.items() if role == "score"
    )
    if not score_windows:
        raise ValueError("workload needs a scored window")
    expected = [
        request_id
        for request_ids in request_ids_by_window.values()
        for request_id in request_ids
    ]
    observed = [str(row.get("request_id") or "") for row in rows]
    if observed != expected or len(observed) != len(set(observed)):
        raise ValueError("window request order differs from the loaded rows")
    window_by_request = {
        request_id: window
        for window, request_ids in request_ids_by_window.items()
        for request_id in request_ids
    }
    if any(
        row.get("score_window") != window_by_request[str(row["request_id"])]
        or row.get("phase") != row.get("score_window")
        for row in rows
    ):
        raise ValueError("row window fields differ from the registry")
    return score_windows, window_by_request


def measure_tokenized_trace(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: TokenizerLike,
    *,
    block_tokens: int,
    add_special_tokens: bool,
    request_ids_by_window: Mapping[str, Sequence[str]],
    window_roles: Mapping[str, str],
    model_cache_domains: Mapping[str, ResolvedModelCacheDomain],
) -> TokenizedTraceMeasurement:
    """Measure reusable complete prefixes from the exact loaded prompt rows."""

    if type(block_tokens) is not int or block_tokens <= 0:
        raise TypeError("block_tokens must be a positive integer")
    scores, window_by_request = _window_binding(
        rows,
        request_ids_by_window=request_ids_by_window,
        window_roles=window_roles,
    )
    score_set = set(scores)
    index = _CompletePrefixIndex()
    all_counts: Counter[int] = Counter()
    window_counts = {window: Counter() for window in scores}
    complete_blocks_by_request: dict[str, int] = {}

    for row in rows:
        request_id = str(row["request_id"])
        prompt = row.get("prompt")
        route = row.get("model_route")
        if not isinstance(prompt, str) or not isinstance(route, str):
            raise TypeError("native workload row needs prompt text and a model route")
        domain = model_cache_domains.get(route)
        if domain is None:
            raise ValueError(f"unresolved model cache route: {route}")
        token_ids = _validated_token_ids(
            tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
        )
        if row.get("prompt_tokens") != len(token_ids):
            raise ValueError("declared prompt length differs from the tokenizer")
        if row.get("block_tokens") != block_tokens:
            raise ValueError("row block geometry differs from the native run")
        cache_salt = row.get("cache_salt", "")
        if not isinstance(cache_salt, str):
            raise TypeError("native workload cache salt must be a string")
        path = index.path(
            token_ids,
            block_tokens=block_tokens,
            domain=domain,
            cache_salt=cache_salt,
        )
        window = window_by_request[request_id]
        if window in score_set:
            complete_blocks_by_request[request_id] = len(path)
            all_counts.update(path)
            window_counts[window].update(path)

    windows: dict[str, WindowFootprint] = {}
    for window in scores:
        counts = window_counts[window]
        reusable = sum(count >= 2 for count in counts.values())
        distinct = len(counts)
        windows[window] = WindowFootprint(
            request_count=sum(
                window_by_request[request_id] == window
                for request_id in complete_blocks_by_request
            ),
            complete_block_occurrences=sum(counts.values()),
            distinct_complete_blocks=distinct,
            reusable_working_set_blocks=reusable,
            cold_pollution_blocks=distinct - reusable,
        )
    reusable = sum(count >= 2 for count in all_counts.values())
    measurement = TokenizedTraceMeasurement(
        block_tokens=block_tokens,
        add_special_tokens=add_special_tokens,
        scored_request_count=len(complete_blocks_by_request),
        reusable_working_set_blocks=reusable,
        reusable_working_set_tokens=reusable * block_tokens,
        cold_pollution_blocks=len(all_counts) - reusable,
        distinct_complete_blocks=len(all_counts),
        complete_block_occurrences=sum(all_counts.values()),
        windows=windows,
        complete_blocks_by_request=complete_blocks_by_request,
    )
    measurement.validate()
    return measurement


__all__ = [
    "MEASUREMENT_SCHEMA_VERSION",
    "ResolvedModelCacheDomain",
    "TokenizedTraceMeasurement",
    "TokenizerLike",
    "WindowFootprint",
    "build_apc_prefixes",
    "measure_tokenized_trace",
]
