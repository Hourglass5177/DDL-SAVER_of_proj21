"""Canonical workload text fitting and loading."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


POLICY_WORKLOAD_CANONICAL_SCHEMA_VERSION = "saver.policy-workload-canonical.v2"
POLICY_WORKLOAD_EVENT_SCHEMA_VERSION = "saver.policy-workload-event.v1"


class TokenizerLike(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...


def _token_ids(tokenizer: TokenizerLike, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def _fit_text(
    tokenizer: TokenizerLike,
    seed_text: str,
    target_tokens: int,
) -> tuple[str, int]:
    if target_tokens <= 0:
        return "", 0
    seed_tokens = _token_ids(tokenizer, seed_text)
    if not seed_tokens:
        raise ValueError("tokenizer returned no tokens for workload text")
    source = seed_text * (math.ceil(target_tokens / len(seed_tokens)) + 2)
    while len(_token_ids(tokenizer, source)) < target_tokens:
        source += seed_text
    return _fit_boundary(tokenizer, "", source, target_tokens)


def _fit_suffix_to_prompt(
    tokenizer: TokenizerLike,
    prefix: str,
    suffix_seed: str,
    target_prompt_tokens: int,
) -> tuple[str, int]:
    prefix_tokens = len(_token_ids(tokenizer, prefix))
    if prefix_tokens >= target_prompt_tokens:
        raise ValueError("prefix leaves no suffix token budget")
    seed_tokens = _token_ids(tokenizer, suffix_seed)
    if not seed_tokens:
        raise ValueError("tokenizer returned no tokens for workload suffix")
    source = suffix_seed * (
        math.ceil((target_prompt_tokens - prefix_tokens) / len(seed_tokens)) + 2
    )
    while len(_token_ids(tokenizer, prefix + source)) < target_prompt_tokens:
        source += suffix_seed
    return _fit_boundary(tokenizer, prefix, source, target_prompt_tokens)


def _fit_boundary(
    tokenizer: TokenizerLike,
    prefix: str,
    source: str,
    target_tokens: int,
) -> tuple[str, int]:
    lower, upper = 1, len(source)
    best_text, best_count = "", len(_token_ids(tokenizer, prefix))
    while lower <= upper:
        middle = (lower + upper) // 2
        candidate = source[:middle]
        count = len(_token_ids(tokenizer, prefix + candidate))
        if count <= target_tokens:
            if count >= best_count:
                best_text, best_count = candidate, count
            lower = middle + 1
        else:
            upper = middle - 1
    for position in range(max(1, upper - 128), min(len(source), lower + 128) + 1):
        candidate = source[:position]
        count = len(_token_ids(tokenizer, prefix + candidate))
        if count == target_tokens:
            return candidate, count
        if count <= target_tokens and count > best_count:
            best_text, best_count = candidate, count
    if not best_text:
        raise ValueError("unable to fit workload text")
    return best_text, best_count


def load_trace(
    path: Path,
    manifest_path: Path | None = None,
) -> tuple[list[dict], dict]:
    """Load the one supported native workload format."""
    requests = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest_file = manifest_path or path.with_name("manifest.json")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != POLICY_WORKLOAD_CANONICAL_SCHEMA_VERSION:
        raise ValueError("only canonical workloads are supported")
    if len(requests) != int(manifest.get("request_count", -1)):
        raise ValueError("workload request count disagrees with manifest")
    request_ids = [row.get("request_id") for row in requests]
    if request_ids != manifest.get("request_order") or len(set(request_ids)) != len(request_ids):
        raise ValueError("workload request order is invalid")
    rate = float(manifest.get("arrival_process", {}).get("request_rate", 0))
    if rate <= 0:
        raise ValueError("workload request rate must be positive")
    required = {
        "request_id",
        "arrival_offset_ms",
        "prompt",
        "prompt_tokens",
        "output_tokens",
        "block_tokens",
        "eligible_reuse_tokens",
        "phase",
    }
    for row in requests:
        if not required.issubset(row):
            raise ValueError("canonical request is incomplete")
        if (
            not isinstance(row["prompt"], str)
            or not row["prompt"]
            or int(row["prompt_tokens"]) <= 0
            or int(row["output_tokens"]) <= 0
            or int(row["block_tokens"]) <= 0
            or int(row["eligible_reuse_tokens"]) < 0
            or float(row["arrival_offset_ms"]) < 0
        ):
            raise ValueError("canonical request geometry is invalid")
    seen: set[str] = set()
    for row in requests:
        request_id = str(row["request_id"])
        dependency_id = str(
            row.get("depends_on_request_id")
            or row.get("parent_request_id")
            or ""
        )
        if dependency_id and dependency_id not in seen:
            raise ValueError(f"request dependency does not precede {request_id}")
        seen.add(request_id)
    if [float(row["arrival_offset_ms"]) for row in requests] != sorted(
        float(row["arrival_offset_ms"]) for row in requests
    ):
        raise ValueError("canonical arrivals must be monotonic")
    arrival = manifest.get("arrival_process", {})
    if arrival.get("phase_barriers") is not True:
        raise ValueError("canonical workload must require phase barriers")
    observed_phases: list[str] = []
    for row in requests:
        phase = str(row["phase"])
        if not observed_phases or observed_phases[-1] != phase:
            if phase in observed_phases:
                raise ValueError("canonical workload phases must be contiguous")
            observed_phases.append(phase)
    if observed_phases != arrival.get("phase_order"):
        raise ValueError("workload phase order disagrees with manifest")
    return requests, manifest


def verify_canonical_token_lcp(
    requests: list[dict],
    tokenizer: TokenizerLike,
) -> dict[str, int | bool]:
    """Check materialized lengths and recorded parent-prefix LCPs."""
    tokens_by_id: dict[str, list[int]] = {}
    shared = 0
    for request in requests:
        request_id = str(request["request_id"])
        token_ids = _token_ids(tokenizer, str(request["prompt"]))
        if len(token_ids) != int(request["prompt_tokens"]):
            raise ValueError(f"token length mismatch for {request_id}")
        source_id = str(request.get("reuse_source_request_id") or "")
        if source_id:
            source = tokens_by_id.get(source_id)
            if source is None:
                raise ValueError(f"reuse source does not precede {request_id}")
            lcp = 0
            for left, right in zip(source, token_ids):
                if left != right:
                    break
                lcp += 1
            block_tokens = int(request["block_tokens"])
            eligible_lcp = lcp // block_tokens * block_tokens
            if eligible_lcp != int(request.get("eligible_reuse_tokens", -1)):
                raise ValueError(f"prefix LCP mismatch for {request_id}")
            if eligible_lcp < block_tokens:
                raise ValueError(f"recorded reuse is smaller than one block: {request_id}")
            shared += 1
        tokens_by_id[request_id] = token_ids
    return {
        "verified": True,
        "request_count": len(requests),
        "shared_prefix_request_count": shared,
    }


@dataclass(frozen=True)
class TraceEvent:
    """One complete logical block access in canonical request order."""

    event_seq: int
    event_time_us: int
    request_id: str
    request_index: int
    phase: str
    epoch: int | None
    session_id: str
    logical_content_id: str
    token_start: int
    token_count: int
    expected_group_indices: tuple[int, ...]
    logical_bytes: int
    reuse_distance_events: int | None
    reuse_distance_requests: int | None
    window_id: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": POLICY_WORKLOAD_EVENT_SCHEMA_VERSION,
            "event_seq": self.event_seq,
            "event_time_us": self.event_time_us,
            "arrival_offset_us": self.event_time_us,
            "request_id": self.request_id,
            "request_index": self.request_index,
            "phase": self.phase,
            "epoch": self.epoch,
            "session_id": self.session_id,
            "logical_content_id": self.logical_content_id,
            "token_start": self.token_start,
            "token_count": self.token_count,
            "expected_group_indices": list(self.expected_group_indices),
            "logical_bytes": self.logical_bytes,
            "reuse_distance_events": self.reuse_distance_events,
            "reuse_distance_requests": self.reuse_distance_requests,
            "window_id": self.window_id,
            "access_kind": "request_logical_block",
        }


def _row_token_ids(
    row: Mapping[str, Any], tokenizer: TokenizerLike | None
) -> tuple[list[int], str]:
    recorded = row.get("token_ids") or row.get("prompt_token_ids")
    if isinstance(recorded, list):
        return [int(value) for value in recorded], "recorded"
    if tokenizer is not None:
        return _token_ids(tokenizer, str(row.get("prompt") or "")), "tokenizer"
    prompt_tokens = int(row.get("prompt_tokens", 0) or 0)
    if prompt_tokens <= 0:
        raise ValueError("event stream needs prompt tokens or a tokenizer")
    return list(range(prompt_tokens)), "length_fixture"


def _row_epoch(row: Mapping[str, Any]) -> int | None:
    value = row.get("epoch")
    if value is not None:
        return int(value)
    phase = str(row.get("phase") or "")
    if "-" in phase:
        suffix = phase.rsplit("-", 1)[-1]
        if suffix.isdigit():
            return int(suffix)
    return None


def build_event_stream(
    requests: Sequence[Mapping[str, Any]],
    *,
    tokenizer: TokenizerLike | None = None,
    block_tokens: int | None = None,
    logical_bytes: int = 1,
    kv_group_count: int = 1,
) -> list[dict[str, Any]]:
    """Expand requests into complete-block events using actual token IDs.

    The canonical materializer supplies a tokenizer.  The length-only mode is
    reserved for small external fixtures that do not contain prompt text.
    Logical IDs are assigned from the first observed exact token prefix path;
    no content summary or manifest identity is involved.
    """
    if not requests:
        return []
    if block_tokens is None:
        block_tokens = int(requests[0].get("block_tokens", 0) or 0)
    if block_tokens <= 0 or logical_bytes <= 0 or kv_group_count <= 0:
        raise ValueError("event stream geometry must be positive")
    block_ids: dict[
        tuple[str, str, tuple[tuple[int, ...], ...]], str
    ] = {}
    last_event_by_block: dict[str, int] = {}
    last_request_by_block: dict[str, int] = {}
    events: list[dict[str, Any]] = []
    event_seq = 0
    for request_index, row in enumerate(requests):
        token_ids, source_kind = _row_token_ids(row, tokenizer)
        request_id = str(row.get("request_id") or f"request-{request_index}")
        phase = str(row.get("phase") or "phase-0")
        session_id = str(row.get("session_id") or row.get("tenant_id") or "shared")
        route = str(row.get("model_route") or row.get("namespace") or "model-a")
        namespace = str(row.get("namespace") or "model-a")
        arrival_ms = float(row.get("arrival_offset_ms", 0.0) or 0.0)
        event_time_us = int(
            row.get("event_time_us", round(arrival_ms * 1000.0))
        )
        request_window = str(row.get("score_window") or phase)
        complete_tokens = len(token_ids) // block_tokens * block_tokens
        blocks = tuple(
            tuple(token_ids[token_start : token_start + block_tokens])
            for token_start in range(0, complete_tokens, block_tokens)
        )
        for block_index, block in enumerate(blocks):
            token_start = block_index * block_tokens
            key = (namespace, route, blocks[: block_index + 1])
            logical_id = block_ids.get(key)
            if logical_id is None:
                logical_id = f"logical-block-{len(block_ids):06d}"
                block_ids[key] = logical_id
            previous_event = last_event_by_block.get(logical_id)
            previous_request = last_request_by_block.get(logical_id)
            event = TraceEvent(
                event_seq=event_seq,
                event_time_us=event_time_us,
                request_id=request_id,
                request_index=request_index,
                phase=phase,
                epoch=_row_epoch(row),
                session_id=session_id,
                logical_content_id=logical_id,
                token_start=token_start,
                token_count=block_tokens,
                expected_group_indices=tuple(range(kv_group_count)),
                logical_bytes=int(row.get("logical_bytes", logical_bytes) or logical_bytes),
                reuse_distance_events=(
                    event_seq - previous_event if previous_event is not None else None
                ),
                reuse_distance_requests=(
                    request_index - previous_request
                    if previous_request is not None
                    else None
                ),
                window_id=request_window,
            )
            event_row = event.as_dict()
            event_row["token_source"] = source_kind
            events.append(event_row)
            last_event_by_block[logical_id] = event_seq
            last_request_by_block[logical_id] = request_index
            event_seq += 1
    return events


def build_scored_windows(
    rows: Sequence[Mapping[str, Any]],
    *,
    scored_phases: Sequence[str] | None = None,
    window_field: str = "window_id",
) -> list[dict[str, Any]]:
    """Describe analysis windows without changing request phase order.

    Windows are contiguous groups in the supplied event/request stream.  A
    window only selects rows for scoring; replay still consumes every row.
    """
    selected = set(str(value) for value in scored_phases or ())
    if not rows:
        return []
    event_rows = "event_seq" in rows[0]
    groups: list[dict[str, Any]] = []
    current_key: str | None = None
    for index, row in enumerate(rows):
        key = str(row.get(window_field) or row.get("phase") or "window-0")
        if key != current_key:
            groups.append({"window_id": key, "row_indices": []})
            current_key = key
        groups[-1]["row_indices"].append(index)
    result: list[dict[str, Any]] = []
    for group in groups:
        indices = group["row_indices"]
        first = rows[indices[0]]
        last = rows[indices[-1]]
        window_id = group["window_id"]
        request_ids = list(
            dict.fromkeys(str(rows[index].get("request_id") or "") for index in indices)
        )
        result.append(
            {
                "window_id": window_id,
                "phase": str(first.get("phase") or window_id),
                "score": not selected or window_id in selected,
                "start_event_seq": int(first.get("event_seq", indices[0]))
                if event_rows
                else None,
                "end_event_seq": int(last.get("event_seq", indices[-1]))
                if event_rows
                else None,
                "start_request_index": int(first.get("request_index", indices[0])),
                "end_request_index": int(last.get("request_index", indices[-1])),
                "request_ids": request_ids,
            }
        )
    return result


def summarize_event_stream(
    events: Sequence[Mapping[str, Any]],
    *,
    scored_phases: Sequence[str] | None = None,
) -> dict[str, Any]:
    windows = build_scored_windows(events, scored_phases=scored_phases)
    phase_order = list(dict.fromkeys(str(row.get("phase") or "") for row in events))
    return {
        "schema_version": POLICY_WORKLOAD_EVENT_SCHEMA_VERSION,
        "event_count": len(events),
        "request_count": len({str(row.get("request_id") or "") for row in events}),
        "phase_order": phase_order,
        "event_time_start_us": int(events[0]["event_time_us"]) if events else None,
        "event_time_end_us": int(events[-1]["event_time_us"]) if events else None,
        "scored_windows": windows,
    }


def load_event_stream(
    path: Path | None = None,
    *,
    trace_path: Path | None = None,
    manifest: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Load the optional local event stream emitted beside a canonical trace."""
    if path is None and manifest is not None:
        event_contract = manifest.get("event_stream")
        if isinstance(event_contract, Mapping) and event_contract.get("path"):
            path = Path(str(event_contract["path"]))
    if path is None and trace_path is not None:
        path = trace_path.with_name("events.jsonl")
    elif path is not None and trace_path is not None and not path.is_absolute():
        path = trace_path.parent / path
    if path is None or not path.exists():
        return []
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for expected, row in enumerate(rows):
        if int(row.get("event_seq", -1)) != expected:
            raise ValueError("event stream sequence is not contiguous")
        if expected and int(row.get("event_time_us", 0)) < int(rows[expected - 1].get("event_time_us", 0)):
            raise ValueError("event stream time is not monotonic")
    return rows


def _fixture_prompt(row: Mapping[str, Any], adapter_name: str, request_id: str) -> str:
    for field in ("prompt", "text", "input", "query"):
        value = row.get(field)
        if isinstance(value, str) and value:
            return value
    messages = row.get("messages") or row.get("conversations")
    if isinstance(messages, list):
        parts = []
        for item in messages:
            if isinstance(item, Mapping):
                value = item.get("content") or item.get("value") or item.get("text")
                if value:
                    parts.append(str(value))
            elif item:
                parts.append(str(item))
        if parts:
            return "\n".join(parts)
    length = int(row.get("input_length", row.get("prompt_tokens", 1)) or 1)
    return " ".join(f"{adapter_name}-{request_id}-{index}" for index in range(length))


class _FixtureAdapter:
    name = "fixture"

    def adapt(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        previous_by_session: dict[str, str] = {}
        for index, raw in enumerate(records):
            row = dict(raw)
            request_id = str(
                row.get("request_id") or row.get("id") or f"{self.name}-{index:04d}"
            )
            session_id = str(
                row.get("session_id")
                or row.get("conversation_id")
                or row.get("conversation")
                or row.get("tenant_id")
                or "shared"
            )
            prompt = _fixture_prompt(row, self.name, request_id)
            arrival = row.get("arrival_offset_ms")
            if arrival is None:
                arrival = row.get("timestamp_ms", row.get("timestamp", index))
            output_tokens = int(
                row.get("output_tokens", row.get("output_length", row.get("completion_tokens", 32)))
                or 32
            )
            phase = str(row.get("phase") or row.get("stage") or "fixture")
            prompt_tokens = int(
                row.get("prompt_tokens", row.get("input_length", 0)) or 0
            )
            if prompt_tokens <= 0:
                prompt_tokens = len(prompt)
            parent_id = row.get("parent_request_id") or row.get("parent_id")
            if parent_id is None and session_id in previous_by_session and row.get("turn") is not None:
                parent_id = previous_by_session[session_id]
            normalized = {
                "request_id": request_id,
                "arrival_offset_ms": float(arrival),
                "prompt": prompt,
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "phase": phase,
                "scenario": self.name,
                "tenant_id": str(row.get("tenant_id") or session_id),
                "session_id": session_id,
                "parent_request_id": str(parent_id or ""),
                "depends_on_request_id": str(row.get("depends_on_request_id") or parent_id or ""),
                "adapter": self.name,
                "fixture_only": True,
            }
            result.append(normalized)
            previous_by_session[session_id] = request_id
        return result


class TraceLabAdapter(_FixtureAdapter):
    name = "tracelab"


class MooncakeAdapter(_FixtureAdapter):
    name = "mooncake"


class ShareGPTAdapter(_FixtureAdapter):
    name = "sharegpt"


def adapter_for(name: str) -> _FixtureAdapter:
    adapters = {
        "tracelab": TraceLabAdapter,
        "trace-lab": TraceLabAdapter,
        "mooncake": MooncakeAdapter,
        "sharegpt": ShareGPTAdapter,
        "share-gpt": ShareGPTAdapter,
    }
    try:
        return adapters[str(name).lower()]()
    except KeyError as exc:
        raise ValueError(f"unknown local trace adapter: {name}") from exc


def load_trace_fixture(path: Path, *, adapter: str) -> list[dict[str, Any]]:
    """Load a caller-provided fixture; adapters never fetch source datasets."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, Mapping):
        records = payload.get("requests") or payload.get("data")
        if records is None:
            conversations = payload.get("conversations")
            if isinstance(conversations, list) and conversations and all(
                isinstance(item, Mapping)
                and (
                    "content" in item
                    or "value" in item
                    or "text" in item
                )
                for item in conversations
            ):
                records = [payload]
            else:
                records = conversations or []
    else:
        records = payload
    if not isinstance(records, list):
        raise ValueError("trace fixture must contain a list of records")
    return adapter_for(adapter).adapt(records)


def adapt_trace_fixture(
    records: Sequence[Mapping[str, Any]], *, adapter: str
) -> list[dict[str, Any]]:
    return adapter_for(adapter).adapt(records)


__all__ = [
    "POLICY_WORKLOAD_CANONICAL_SCHEMA_VERSION",
    "POLICY_WORKLOAD_EVENT_SCHEMA_VERSION",
    "ShareGPTAdapter",
    "MooncakeAdapter",
    "TraceEvent",
    "TraceLabAdapter",
    "adapt_trace_fixture",
    "adapter_for",
    "build_event_stream",
    "build_scored_windows",
    "_fit_suffix_to_prompt",
    "_fit_text",
    "load_event_stream",
    "load_trace_fixture",
    "load_trace",
    "summarize_event_stream",
    "verify_canonical_token_lcp",
]
