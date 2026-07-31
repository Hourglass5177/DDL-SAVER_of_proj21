"""Materialize a policy-independent logical access stream from a formal v3 trace."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .contracts import (
    ACCESS_STREAM_SCHEMA_VERSION,
    ORACLE_LABELS_SCHEMA_VERSION,
    POLICY_HELDOUT_MODEL_ID,
    POLICY_HELDOUT_MODEL_REVISION,
    ContractError,
    canonical_json_bytes,
    jsonl_bytes,
    load_json,
    sha256_bytes,
    sha256_json,
    validate_access_stream,
    validate_oracle_sidecar,
    write_json,
    write_jsonl,
)


_TRACE_V3_SCHEMA = "saver.adaptive-trace.v3"
_TRACE_V3_MANIFEST_SCHEMA = "saver.adaptive-trace-manifest.v3"
_CONTENT_CHAIN_ALGORITHM = "saver.policy-content-chain-sha256.v1"
_CONTENT_CHAIN_DOMAIN = b"DDL-SAVER:policy-logical-content-chain:v1\x00"
_POLICY_CALIBRATION_GENERATION = {
    "request_count": 480,
    "context_len": 4096,
    "suffix_len": 128,
    "output_len": 32,
    "arrival_profile": "high_burst",
    "request_rate": 2.0,
    "seed": 42,
}


@dataclass(frozen=True)
class MaterializedArtifacts:
    """Paths and deterministic identities of one materialized input pair."""

    access_path: Path
    access_manifest_path: Path
    oracle_path: Path
    oracle_manifest_path: Path
    access_stream_sha256: str
    oracle_sha256: str


def _runtime_tokenizer_identity(tokenizer: Any) -> dict[str, Any]:
    return {
        "name_or_path": str(getattr(tokenizer, "name_or_path", "unknown")),
        "class": type(tokenizer).__name__,
        "vocab_size": getattr(tokenizer, "vocab_size", None),
    }


def _load_verified_v3_trace(trace_path: Path, manifest_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Use the existing trace validator instead of duplicating its v3 contract."""
    try:
        from src.runtime.adaptive_trace import load_trace
    except ImportError as exc:  # pragma: no cover - only an invalid invocation path
        raise ContractError("policy replay must run from the repository root") from exc
    try:
        requests, manifest = load_trace(trace_path, manifest_path)
    except (OSError, ValueError) as exc:
        raise ContractError(f"formal v3 trace validation failed: {exc}") from exc
    if (
        manifest.get("schema_version") != _TRACE_V3_MANIFEST_SCHEMA
        or manifest.get("trace_schema_version") != _TRACE_V3_SCHEMA
    ):
        raise ContractError("policy access materialization only accepts formal v3 traces")
    return requests, manifest


def _load_matching_tokenizer(model_path: Path, expected: Mapping[str, Any]) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - dependency is project-managed
        raise ContractError("transformers is required to materialize logical block IDs") from exc
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True
        )
    except Exception as exc:  # pragma: no cover - depends on local model files
        raise ContractError(f"unable to load local tokenizer from {model_path}: {exc}") from exc
    actual = _runtime_tokenizer_identity(tokenizer)
    if dict(expected) != actual:
        raise ContractError(
            "runtime tokenizer identity differs from frozen trace manifest: "
            f"expected={dict(expected)}, actual={actual}"
        )
    return tokenizer


def _chain_initial_value() -> bytes:
    return hashlib.sha256(_CONTENT_CHAIN_DOMAIN + b"root").digest()


def _next_logical_content_id(parent_chain: bytes, token_ids: Sequence[int]) -> tuple[str, bytes]:
    """Hash one token block *and its complete logical parent chain*.

    Reusing a locally identical token chunk after a different prefix would be a
    false canonical merge.  Chaining the prior complete block identity keeps
    exact same-prefix reuse while separating divergent lineages.  This is
    deliberately not the native vLLM ``OffloadKey`` representation.
    """
    encoded_tokens = ("[" + ",".join(str(int(token)) for token in token_ids) + "]").encode("ascii")
    digest = hashlib.sha256(_CONTENT_CHAIN_DOMAIN + parent_chain + encoded_tokens).digest()
    return f"chain-sha256-v1:{digest.hex()}", digest


def _validate_geometry_identity(
    geometry_identity: Mapping[str, Any], *, trace_tokenizer: Mapping[str, Any]
) -> dict[str, Any]:
    required = {
        "model",
        "revision",
        "tokenizer",
        "logical_content_id_algorithm",
        "native_hash_algorithm",
        "namespace_identity",
        "block_tokens",
        "kv_group_count",
        "row_bytes",
        "logical_block_bytes",
        "source",
    }
    geometry = dict(geometry_identity)
    if set(geometry) != required:
        raise ContractError(
            "geometry identity must contain exactly model, revision, tokenizer, "
            "logical_content_id_algorithm, native_hash_algorithm, namespace_identity, "
            "block_tokens, kv_group_count, row_bytes, logical_block_bytes, and source"
        )
    for field in (
        "model",
        "revision",
        "logical_content_id_algorithm",
        "native_hash_algorithm",
        "namespace_identity",
        "source",
    ):
        if not isinstance(geometry[field], str) or not geometry[field]:
            raise ContractError(f"geometry identity {field} must be non-empty")
    if geometry["logical_content_id_algorithm"] != _CONTENT_CHAIN_ALGORITHM:
        raise ContractError(
            "geometry identity logical_content_id_algorithm must be "
            f"{_CONTENT_CHAIN_ALGORITHM}"
        )
    if geometry["tokenizer"] != dict(trace_tokenizer):
        raise ContractError("geometry identity tokenizer differs from frozen trace tokenizer")
    for field in ("block_tokens", "kv_group_count", "row_bytes", "logical_block_bytes"):
        if isinstance(geometry[field], bool) or not isinstance(geometry[field], int) or geometry[field] <= 0:
            raise ContractError(f"geometry identity {field} must be a positive integer")
    if geometry["logical_block_bytes"] != geometry["row_bytes"] * geometry["kv_group_count"]:
        raise ContractError("geometry logical_block_bytes must equal row_bytes * kv_group_count")
    return geometry


def _trace_metadata(request: Mapping[str, Any], request_index: int) -> dict[str, Any]:
    """Copy analysis-only labels, excluding reuse/oracle and physical outcomes."""
    optional_fields = (
        "scenario",
        "phase",
        "tenant_id",
        "session_id",
        "turn_index",
        "prefix_group",
        "prefix_family",
        "parent_prefix_group",
        "state_id",
        "pressure_epoch",
        "sharing_scope",
        "interference_class",
        "pressure_class",
        "workload_role",
        "mechanism_role",
    )
    return {
        "trace_request_index": request_index,
        **{field: request.get(field) for field in optional_fields if request.get(field) is not None},
    }


def build_access_stream(
    requests: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    *,
    tokenizer: Any,
    geometry_identity: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build only logical demand rows; resident/victim/source data is absent."""
    trace_tokenizer = manifest.get("tokenizer")
    if not isinstance(trace_tokenizer, Mapping):
        raise ContractError("formal v3 trace manifest lacks tokenizer identity")
    geometry = _validate_geometry_identity(
        geometry_identity, trace_tokenizer=trace_tokenizer
    )
    block_tokens = int(geometry["block_tokens"])
    logical_block_bytes = int(geometry["logical_block_bytes"])
    expected_group_count = int(geometry["kv_group_count"])
    rows: list[dict[str, Any]] = []
    dropped_partial_tail_tokens = 0
    for request_index, request in enumerate(requests):
        request_id = request.get("request_id")
        prompt = request.get("prompt")
        if not isinstance(request_id, str) or not request_id or not isinstance(prompt, str) or not prompt:
            raise ContractError(f"trace request {request_index} lacks request_id or prompt")
        try:
            token_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
        except Exception as exc:  # pragma: no cover - tokenizer dependent
            raise ContractError(f"tokenizer failed for {request_id}: {exc}") from exc
        reported_tokens = request.get("prompt_tokens")
        if isinstance(reported_tokens, bool) or not isinstance(reported_tokens, int):
            raise ContractError(f"trace request {request_id} lacks integer prompt_tokens")
        if len(token_ids) != reported_tokens:
            raise ContractError(
                f"trace request {request_id} token count differs from frozen trace: "
                f"expected={reported_tokens}, actual={len(token_ids)}"
            )
        complete_tokens = len(token_ids) - (len(token_ids) % block_tokens)
        dropped_partial_tail_tokens += len(token_ids) - complete_tokens
        try:
            arrival_us = round(float(request["arrival_offset_ms"]) * 1_000.0)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ContractError(f"trace request {request_id} has invalid arrival_offset_ms") from exc
        if arrival_us < 0:
            raise ContractError(f"trace request {request_id} has negative arrival offset")
        metadata = _trace_metadata(request, request_index)
        parent_chain = _chain_initial_value()
        for token_start in range(0, complete_tokens, block_tokens):
            block = token_ids[token_start : token_start + block_tokens]
            logical_content_id, parent_chain = _next_logical_content_id(parent_chain, block)
            rows.append(
                {
                    "schema_version": ACCESS_STREAM_SCHEMA_VERSION,
                    "event_seq": len(rows),
                    "request_id": request_id,
                    "arrival_offset_us": arrival_us,
                    "logical_content_id": logical_content_id,
                    "token_start": token_start,
                    "token_count": block_tokens,
                    "expected_group_indices": list(range(expected_group_count)),
                    "logical_bytes": logical_block_bytes,
                    "access_kind": "request_logical_block",
                    "metadata": metadata,
                }
            )
    payload = jsonl_bytes(rows)
    request_order = [str(request["request_id"]) for request in requests]
    arrival_identity = [
        {
            "request_id": str(request["request_id"]),
            "arrival_offset_us": round(
                float(request["arrival_offset_ms"]) * 1_000.0
            ),
        }
        for request in requests
    ]
    access_manifest: dict[str, Any] = {
        "schema_version": ACCESS_STREAM_SCHEMA_VERSION,
        "trace_identity": {
            "trace_sha256": manifest["trace_sha256"],
            "trace_schema_version": manifest["trace_schema_version"],
            "tokenizer": manifest["tokenizer"],
            "request_count": len(requests),
            "request_order_sha256": sha256_json(request_order),
            "arrival_identity_sha256": sha256_json(arrival_identity),
            "layout_variant": manifest.get("layout_variant", "canonical"),
            "layout_contract_sha256": (
                sha256_json(manifest["layout_contract"])
                if "layout_contract" in manifest
                else None
            ),
            "content_salt": (
                manifest.get("content", {}).get("content_salt")
                if isinstance(manifest.get("content"), Mapping)
                else None
            ),
        },
        "geometry": geometry,
        "event_count": len(rows),
        "access_stream_sha256": sha256_bytes(payload),
        "generator": {
            "materializer": "experiments.policy_replay.materialize",
            "dropped_partial_tail_tokens": dropped_partial_tail_tokens,
            "logical_content_id": "parent-chain SHA256 over complete token blocks; not native OffloadKey",
        },
    }
    validate_access_stream(rows, access_manifest)
    return rows, access_manifest


def build_oracle_sidecar(access_rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build future labels in a physically separate artifact.

    The result intentionally has no import path from a normal replay policy.
    Belady receives it only through an explicit oracle-policy constructor.
    """
    next_use: dict[str, int] = {}
    future_counts: dict[str, int] = {}
    reverse_rows: list[dict[str, Any]] = []
    for access in reversed(access_rows):
        content_id = str(access["logical_content_id"])
        event_seq = int(access["event_seq"])
        next_event = next_use.get(content_id)
        reverse_rows.append(
            {
                "schema_version": ORACLE_LABELS_SCHEMA_VERSION,
                "event_seq": event_seq,
                "logical_content_id": content_id,
                "next_use_event_seq": next_event,
                "next_use_distance": (next_event - event_seq) if next_event is not None else None,
                "future_use_count": future_counts.get(content_id, 0),
            }
        )
        next_use[content_id] = event_seq
        future_counts[content_id] = future_counts.get(content_id, 0) + 1
    rows = list(reversed(reverse_rows))
    payload = jsonl_bytes(rows)
    manifest = {
        "schema_version": ORACLE_LABELS_SCHEMA_VERSION,
        "access_stream_sha256": sha256_bytes(jsonl_bytes(access_rows)),
        "label_count": len(rows),
        "oracle_sha256": sha256_bytes(payload),
    }
    validate_oracle_sidecar(rows, manifest, access_rows=access_rows)
    return rows, manifest


def materialize_v3_trace(
    *,
    trace_path: Path,
    trace_manifest_path: Path,
    model_path: Path,
    output_dir: Path,
    geometry_identity: Mapping[str, Any],
) -> MaterializedArtifacts:
    """Verify a v3 bundle and write a deterministic access/oracle pair."""
    requests, trace_manifest = _load_verified_v3_trace(trace_path, trace_manifest_path)
    expected_tokenizer = trace_manifest.get("tokenizer")
    if not isinstance(expected_tokenizer, Mapping):
        raise ContractError("formal v3 trace manifest lacks tokenizer identity")
    tokenizer = _load_matching_tokenizer(model_path, expected_tokenizer)
    rows, access_manifest = build_access_stream(
        requests,
        trace_manifest,
        tokenizer=tokenizer,
        geometry_identity=geometry_identity,
    )
    # The raw manifest identity is included separately so users can establish
    # provenance without treating the upstream manifest as a replay input.
    access_manifest["input_manifest_sha256"] = sha256_bytes(trace_manifest_path.read_bytes())
    validate_access_stream(rows, access_manifest)
    oracle_rows, oracle_manifest = build_oracle_sidecar(rows)
    access_path = output_dir / "access-stream.jsonl"
    access_manifest_path = output_dir / "access-stream.manifest.json"
    oracle_path = output_dir / "oracle-labels.jsonl"
    oracle_manifest_path = output_dir / "oracle-labels.manifest.json"
    access_sha = write_jsonl(access_path, rows)
    manifest_sha = write_json(access_manifest_path, access_manifest)
    del manifest_sha  # manifest SHA is discoverable from the emitted file, not a circular field.
    oracle_sha = write_jsonl(oracle_path, oracle_rows)
    write_json(oracle_manifest_path, oracle_manifest)
    if access_sha != access_manifest["access_stream_sha256"]:
        raise AssertionError("canonical access stream changed while writing")
    if oracle_sha != oracle_manifest["oracle_sha256"]:
        raise AssertionError("canonical oracle sidecar changed while writing")
    return MaterializedArtifacts(
        access_path=access_path,
        access_manifest_path=access_manifest_path,
        oracle_path=oracle_path,
        oracle_manifest_path=oracle_manifest_path,
        access_stream_sha256=access_sha,
        oracle_sha256=oracle_sha,
    )


def load_access_artifact(access_path: Path, manifest_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load a trusted access stream after full local contract validation."""
    from .contracts import canonical_json_bytes, jsonl_bytes, load_jsonl

    rows = load_jsonl(access_path)
    manifest = load_json(manifest_path)
    if access_path.read_bytes() != jsonl_bytes(rows):
        raise ContractError("access stream artifact must use canonical JSONL encoding")
    if manifest_path.read_bytes() != canonical_json_bytes(manifest):
        raise ContractError("access manifest artifact must use canonical JSON encoding")
    validate_access_stream(rows, manifest)
    return rows, manifest


def validate_policy_heldout_access_authority(
    *,
    access_rows: Sequence[Mapping[str, Any]],
    access_manifest: Mapping[str, Any],
    trace_requests: Sequence[Mapping[str, Any]],
    trace_manifest: Mapping[str, Any],
    trace_manifest_sha256: str,
    model_path: Path,
) -> None:
    """Re-materialize and exactly match the frozen held-out access authority."""
    try:
        from src.runtime.adaptive_trace import (
            LAYOUT_VARIANT_POLICY_HELDOUT_V1,
            POLICY_HELDOUT_CONTENT_SALT,
            POLICY_HELDOUT_GENERATION,
            SyntheticEngineeringContentAdapter,
            TraceRequest,
            generate_trace,
            trace_jsonl_bytes,
            validate_v3_layout_variant_manifest,
        )
    except ImportError as exc:  # pragma: no cover - invalid invocation path
        raise ContractError("policy replay must run from the repository root") from exc

    if (
        trace_manifest.get("schema_version") != _TRACE_V3_MANIFEST_SCHEMA
        or trace_manifest.get("trace_schema_version") != _TRACE_V3_SCHEMA
    ):
        raise ContractError("policy held-out authority must be a formal v3 trace")
    try:
        typed_requests = [TraceRequest(**dict(request)) for request in trace_requests]
        validate_v3_layout_variant_manifest(
            dict(trace_manifest),
            typed_requests,
        )
        trace_payload_sha256 = sha256_bytes(trace_jsonl_bytes(typed_requests))
    except (TypeError, ValueError) as exc:
        raise ContractError(f"policy held-out trace authority is invalid: {exc}") from exc
    if (
        trace_manifest.get("trace_sha256") != trace_payload_sha256
        or access_manifest["trace_identity"]["trace_sha256"]
        != trace_payload_sha256
        or access_manifest.get("input_manifest_sha256")
        != trace_manifest_sha256
    ):
        raise ContractError(
            "policy held-out access does not bind the upstream trace/manifest authority"
        )
    if any(
        request.prompt_tokens != 4096
        or request.prefix_tokens != 4096 - 128
        or request.suffix_tokens != 128
        or request.output_tokens != 32
        for request in typed_requests
    ):
        raise ContractError(
            "policy held-out requests differ from frozen context/suffix/output"
        )
    expected_tokenizer = trace_manifest.get("tokenizer")
    if not isinstance(expected_tokenizer, Mapping):
        raise ContractError("policy held-out trace lacks tokenizer authority")
    tokenizer = _load_matching_tokenizer(model_path, expected_tokenizer)
    base_content = SyntheticEngineeringContentAdapter()
    expected_content = {
        **base_content.identity(),
        "content_salt": POLICY_HELDOUT_CONTENT_SALT,
    }
    if trace_manifest.get("content") != expected_content:
        raise ContractError(
            "policy held-out content identity differs from the frozen adapter"
        )
    generation = POLICY_HELDOUT_GENERATION
    expected_requests = generate_trace(
        tokenizer,
        scenario="mixed",
        request_count=int(generation["request_count"]),
        context_len=int(generation["context_len"]),
        suffix_len=int(generation["suffix_len"]),
        output_len=int(generation["output_len"]),
        request_rate=float(generation["request_rate"]),
        seed=int(generation["seed"]),
        trace_version="v3",
        arrival_profile=str(generation["arrival_profile"]),
        content_adapter=base_content,
        layout_variant=LAYOUT_VARIANT_POLICY_HELDOUT_V1,
    )
    if trace_jsonl_bytes(expected_requests) != trace_jsonl_bytes(
        typed_requests
    ):
        raise ContractError(
            "policy held-out trace differs from frozen content regeneration"
        )
    rebuilt_rows, rebuilt_manifest = build_access_stream(
        trace_requests,
        trace_manifest,
        tokenizer=tokenizer,
        geometry_identity=access_manifest["geometry"],
    )
    rebuilt_manifest["input_manifest_sha256"] = trace_manifest_sha256
    validate_access_stream(rebuilt_rows, rebuilt_manifest)
    if jsonl_bytes(rebuilt_rows) != jsonl_bytes(access_rows):
        raise ContractError(
            "policy held-out access differs from trace/tokenizer re-materialization"
        )
    if canonical_json_bytes(rebuilt_manifest) != canonical_json_bytes(
        access_manifest
    ):
        raise ContractError(
            "policy held-out manifest differs from trace/tokenizer re-materialization"
        )


def validate_policy_calibration_access_authority(
    *,
    access_rows: Sequence[Mapping[str, Any]],
    access_manifest: Mapping[str, Any],
    trace_requests: Sequence[Mapping[str, Any]],
    trace_manifest: Mapping[str, Any],
    trace_manifest_sha256: str,
    model_path: Path,
) -> None:
    """Regenerate the frozen canonical calibration source and exact-match it."""
    try:
        from src.runtime.adaptive_trace import (
            SyntheticEngineeringContentAdapter,
            TraceRequest,
            generate_trace,
            trace_jsonl_bytes,
            validate_v3_layout_variant_manifest,
        )
    except ImportError as exc:  # pragma: no cover - invalid invocation path
        raise ContractError("policy replay must run from the repository root") from exc
    if (
        trace_manifest.get("schema_version") != _TRACE_V3_MANIFEST_SCHEMA
        or trace_manifest.get("trace_schema_version") != _TRACE_V3_SCHEMA
        or trace_manifest.get("layout_variant", "canonical") != "canonical"
        or access_manifest.get("geometry", {}).get("model")
        != POLICY_HELDOUT_MODEL_ID
        or access_manifest.get("geometry", {}).get("revision")
        != POLICY_HELDOUT_MODEL_REVISION
    ):
        raise ContractError(
            "policy calibration authority must be the frozen Qwen3-4B "
            "canonical formal v3 trace"
        )
    try:
        typed_requests = [
            TraceRequest(**dict(request)) for request in trace_requests
        ]
        validate_v3_layout_variant_manifest(
            dict(trace_manifest),
            typed_requests,
        )
        trace_payload_sha256 = sha256_bytes(
            trace_jsonl_bytes(typed_requests)
        )
    except (TypeError, ValueError) as exc:
        raise ContractError(
            f"policy calibration trace authority is invalid: {exc}"
        ) from exc
    if (
        trace_manifest.get("trace_sha256") != trace_payload_sha256
        or access_manifest["trace_identity"]["trace_sha256"]
        != trace_payload_sha256
        or access_manifest.get("input_manifest_sha256")
        != trace_manifest_sha256
    ):
        raise ContractError(
            "policy calibration access does not bind the upstream authority"
        )
    frozen = _POLICY_CALIBRATION_GENERATION
    if (
        trace_manifest.get("seed") != frozen["seed"]
        or trace_manifest.get("request_count") != frozen["request_count"]
        or trace_manifest.get("content")
        != SyntheticEngineeringContentAdapter().identity()
        or any(
            request.prompt_tokens != frozen["context_len"]
            or request.prefix_tokens
            != frozen["context_len"] - frozen["suffix_len"]
            or request.suffix_tokens != frozen["suffix_len"]
            or request.output_tokens != frozen["output_len"]
            for request in typed_requests
        )
    ):
        raise ContractError(
            "policy calibration trace differs from frozen identity"
        )
    arrival_profile = trace_manifest.get("arrival_profile")
    if (
        not isinstance(arrival_profile, Mapping)
        or arrival_profile.get("id") != frozen["arrival_profile"]
        or float(arrival_profile.get("request_rate", -1.0))
        != frozen["request_rate"]
    ):
        raise ContractError(
            "policy calibration arrival profile differs from frozen identity"
        )
    expected_tokenizer = trace_manifest.get("tokenizer")
    if not isinstance(expected_tokenizer, Mapping):
        raise ContractError("policy calibration trace lacks tokenizer authority")
    tokenizer = _load_matching_tokenizer(model_path, expected_tokenizer)
    expected_requests = generate_trace(
        tokenizer,
        scenario="mixed",
        request_count=int(frozen["request_count"]),
        context_len=int(frozen["context_len"]),
        suffix_len=int(frozen["suffix_len"]),
        output_len=int(frozen["output_len"]),
        request_rate=float(frozen["request_rate"]),
        seed=int(frozen["seed"]),
        trace_version="v3",
        arrival_profile=str(frozen["arrival_profile"]),
        content_adapter=SyntheticEngineeringContentAdapter(),
        layout_variant="canonical",
    )
    if trace_jsonl_bytes(expected_requests) != trace_jsonl_bytes(
        typed_requests
    ):
        raise ContractError(
            "policy calibration trace differs from frozen content regeneration"
        )
    rebuilt_rows, rebuilt_manifest = build_access_stream(
        trace_requests,
        trace_manifest,
        tokenizer=tokenizer,
        geometry_identity=access_manifest["geometry"],
    )
    rebuilt_manifest["input_manifest_sha256"] = trace_manifest_sha256
    validate_access_stream(rebuilt_rows, rebuilt_manifest)
    if (
        jsonl_bytes(rebuilt_rows) != jsonl_bytes(access_rows)
        or canonical_json_bytes(rebuilt_manifest)
        != canonical_json_bytes(access_manifest)
    ):
        raise ContractError(
            "policy calibration access differs from trace/tokenizer re-materialization"
        )


def load_oracle_artifact(
    oracle_path: Path,
    manifest_path: Path,
    *,
    access_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load labels only for explicit oracle workflows such as Belady."""
    from .contracts import load_jsonl

    rows = load_jsonl(oracle_path)
    manifest = load_json(manifest_path)
    validate_oracle_sidecar(rows, manifest, access_rows=access_rows)
    return rows, manifest
