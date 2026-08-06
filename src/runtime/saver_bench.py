"""DDL-SAVER offloading and baseline benchmark.

Runs a single connector configuration for focused correctness and
diagnostic validation of external KV cache recovery after GPU eviction.

Borrowed techniques:
  - Budget-based GPU pressure, short-answer amplification and output
    correctness validation
  - Phase-based workloads, warmup→pressure→recovery pattern

Usage::

    # Quick smoke (1 config, low context)
    python src/runtime/saver_bench.py --smoke

    # Single config test
    python src/runtime/saver_bench.py --model Qwen/Qwen3-0.6B \\
        --context-len 2048 --gpu 0.25 --output-len 16

    # Formal multi-connector metrics (when the development gate is open)
    python experiments/run_competition_metrics.py --help
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import signal
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import aiohttp

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.runtime.artifacts import (
    load_jsonl_objects,
    sha256_file,
    write_sha256_manifest as _write_sha256_manifest,
)

_OWNED_SERVER_REGISTRY = _REPO_ROOT / "tmp" / "saver_owned_servers.json"
_SHM_ROOT = Path("/dev/shm")
_OFFLOAD_MMAP_PREFIX = "vllm_offload_"
_SAVER_SAME_BOUNDARY_MAX_PHASE_DELAY_S = 5.0
_SAVER_SAME_BOUNDARY_CONNECTOR_NAME = "SaverSameBoundaryOffloadingConnector"
_SAVER_SAME_BOUNDARY_CONNECTOR_MODULE = (
    "src.integration.vllm.offloading.diagnostic_connector"
)
_SAVER_SAME_BOUNDARY_GATE_SCHEMA = "saver.same-boundary-preload.v1"
_SAVER_CAPACITY_BOUNDARY_SCHEMA = "saver.capacity-boundary.v1"
_SAVER_CAPACITY_CONNECTOR_NAME = "SaverCapacityBoundaryOffloadingConnector"
_SAVER_CAPACITY_CONNECTOR_MODULE = (
    "src.integration.vllm.offloading.diagnostic_connector"
)
_SAVER_SAME_BOUNDARY_GATE_EVENT_STAGES = (
    ("diagnostic_adapter_attested",),
    ("diagnostic_ssd_receipt_acquired",),
    ("diagnostic_preload_gate_passed",),
    (
        "diagnostic_ssd_receipt_transferred",
        "diagnostic_ssd_receipt_enqueued",
    ),
    ("ssd_load_complete",),
    ("promotion_gpu_load_completed",),
)

_ABLATION_MODES = (
    "no_ghost_ftrl",
    "no_admission",
    "no_force_eviction",
    "no_mlt",
)

from src.integration.vllm.saver_workload import (
    SAVERWorkload,
    build_prefix_reuse_workload,
    set_model_params,
    set_tokenizer_model,
    build_tier_stress_workload as _build_tier_stress_workload,
    build_load_cancel_recovery_workload as _build_load_cancel_recovery_workload,
    build_shared_flight_workload as _build_shared_flight_workload,
    build_partial_prefix_workload as _build_partial_prefix_workload,
    build_prefix_bomb_workload as _build_prefix_bomb_workload,
    build_anchor_loop_workload as _build_anchor_loop_workload,
    build_multi_round_workload as _build_multi_round_workload,
    build_prefix_fork_workload as _build_prefix_fork_workload,
    build_recency_trap_workload as _build_recency_trap_workload,
    build_hot_prefix_then_noise_workload as _build_hot_prefix_then_noise_workload,
)
from src.integration.vllm.metrics import SAVERMetricsCollector
from src.runtime.adaptive_metrics import _trace_request_match
from src.runtime.adaptive_trace import load_trace, verify_formal_v2_token_lcp


def _effective_policy_mode(
    connector_mode: str | None,
    ablation: str | None,
    requested_policy_mode: str | None = None,
) -> str | None:
    """Return the policy mode owned by the primary SAVER offload path.

    Other connectors do not implement this public SAVER policy contract, so
    their result artifacts must not imply a SAVER, PACE, chain, or LRU policy mode.
    """
    if connector_mode != "saver-offload":
        if requested_policy_mode not in {None, ""}:
            raise ValueError(
                "saver_policy_mode requires connector_mode=saver-offload"
            )
        return None
    requested = (
        None
        if requested_policy_mode in {None, ""}
        else str(requested_policy_mode).lower()
    )
    if requested == "ghost-pace":
        requested = "pace"
    if requested not in {None, "saver", "pace", "chain", "lru"}:
        raise ValueError(
            "saver_policy_mode must be saver, pace, chain, or lru"
        )
    inferred = "lru" if ablation == "no_ghost_ftrl" else "saver"
    if requested is not None and ablation == "no_ghost_ftrl" and requested != "lru":
        raise ValueError(
            "no_ghost_ftrl ablation requires saver_policy_mode=lru"
        )
    if requested in {"pace", "chain"} and ablation not in {None, ""}:
        raise ValueError(
            f"saver_policy_mode={requested} does not accept ablation selectors"
        )
    return requested or inferred


def _saver_ghost_clock_config(
    *,
    connector_mode: str | None,
    ablation: str | None,
    metrics_mode: str,
    saver_ghost_clock_mode: str = "scheduler",
    saver_ghost_clock_ab: bool = False,
    saver_policy_mode: str | None = None,
) -> dict[str, str | bool]:
    """Validate and serialize the diagnostic-only ghost-clock selector."""
    mode = str(saver_ghost_clock_mode).lower()
    if mode not in {"scheduler", "local_access"}:
        raise ValueError(
            "saver_ghost_clock_mode must be scheduler or local_access"
        )
    if not isinstance(saver_ghost_clock_ab, bool):
        raise ValueError("saver_ghost_clock_ab must be boolean")
    if saver_ghost_clock_ab and not (
        _effective_policy_mode(
            connector_mode, ablation, saver_policy_mode
        ) == "saver"
        and str(metrics_mode).lower() == "diagnostic"
    ):
        raise ValueError(
            "--saver-ghost-clock-ab requires policy_mode=saver and "
            "metrics_mode=diagnostic"
        )
    if mode == "local_access" and not saver_ghost_clock_ab:
        raise ValueError(
            "saver_ghost_clock_mode=local_access requires "
            "--saver-ghost-clock-ab"
        )
    return {
        "ghost_clock_mode": mode,
        "ghost_clock_ab": saver_ghost_clock_ab,
    }


def _store_frontier_mode(
    store_admission_mode: str,
    growth_factor: int,
) -> str:
    """Describe the configured store frontier without changing all-mode."""
    if int(growth_factor) <= 0:
        raise ValueError("saver_store_frontier_growth_factor must be positive")
    mode = str(store_admission_mode).lower()
    if mode == "all":
        return "all"
    if mode != "adaptive":
        raise ValueError("store_admission_mode must be adaptive or all")
    return "linear" if int(growth_factor) == 1 else "geometric"


def _effective_store_frontier_growth_factor(
    requested_growth_factor: int | None,
    *,
    persistence_mode: str,
    store_admission_mode: str,
    backing_mode: str,
) -> int:
    """Keep legacy admission outside the run/adaptive performance path."""
    if requested_growth_factor is not None:
        if int(requested_growth_factor) <= 0:
            raise ValueError("saver_store_frontier_growth_factor must be positive")
        return int(requested_growth_factor)
    return (
        4
        if (
            persistence_mode == "run"
            and store_admission_mode == "adaptive"
            and backing_mode == "deferred"
        )
        else 1
    )


def _effective_store_probation_config(
    requested_tokens: int | None,
    *,
    persistence_mode: str,
    store_admission_mode: str,
    backing_mode: str,
    block_tokens: int,
) -> dict[str, int | None | bool | str]:
    """Resolve probation without confusing an omitted value with its default."""
    block_tokens = int(block_tokens)
    if block_tokens <= 0:
        raise ValueError("saver store probation needs a positive block size")
    performance_default = (
        persistence_mode == "run"
        and store_admission_mode == "adaptive"
        and backing_mode == "deferred"
    )
    default_blocks = 64 if performance_default else 16
    default_tokens = default_blocks * block_tokens
    if requested_tokens is None:
        effective_tokens = default_tokens
        requested_blocks: int | None = None
    else:
        if isinstance(requested_tokens, bool) or int(requested_tokens) <= 0:
            raise ValueError("saver_store_probation_tokens must be positive")
        effective_tokens = int(requested_tokens)
        requested_blocks = (
            effective_tokens + block_tokens - 1
        ) // block_tokens
    effective_tokens = max(block_tokens, effective_tokens)
    return {
        "requested_tokens": requested_tokens,
        "requested_blocks": requested_blocks,
        "effective_tokens": effective_tokens,
        "effective_blocks": (
            effective_tokens + block_tokens - 1
        ) // block_tokens,
        "default_tokens": default_tokens,
        "default_blocks": default_blocks,
        "block_tokens": block_tokens,
        "default_mode": "performance" if performance_default else "legacy",
        "default_applied": requested_tokens is None,
    }


def _single_result_store_probation_config(
    args: argparse.Namespace,
) -> dict[str, int | None | bool | str]:
    """Persist requested and resolved probation values independently."""
    admission_mode = str(
        getattr(args, "_saver_store_admission_mode", None)
        or getattr(args, "saver_store_admission_mode", None)
        or "adaptive"
    ).lower()
    backing_mode = str(
        getattr(args, "saver_backing_mode", None)
        or (
            "eager"
            if getattr(args, "saver_ssd_root", None)
            else "deferred"
        )
    ).lower()
    persistence_mode = (
        "restart"
        if (
            getattr(args, "saver_ssd_root", None)
            or getattr(args, "saver_persistence_mode", "run") == "restart"
        )
        else "run"
    )
    block_tokens = int(
        getattr(args, "_saver_store_probation_block_tokens", None)
        or 16
    )
    resolved = _effective_store_probation_config(
        getattr(args, "saver_store_probation_tokens", None),
        persistence_mode=persistence_mode,
        store_admission_mode=admission_mode,
        backing_mode=backing_mode,
        block_tokens=block_tokens,
    )
    return {
        "saver_store_probation_tokens": resolved["effective_tokens"],
        "saver_store_probation_requested_tokens": resolved["requested_tokens"],
        "saver_store_probation_requested_blocks": resolved["requested_blocks"],
        "saver_store_probation_effective_tokens": resolved["effective_tokens"],
        "saver_store_probation_effective_blocks": resolved["effective_blocks"],
        "saver_store_probation_default_tokens": resolved["default_tokens"],
        "saver_store_probation_default_blocks": resolved["default_blocks"],
        "saver_store_probation_block_tokens": resolved["block_tokens"],
        "saver_store_probation_default_mode": resolved["default_mode"],
        "saver_store_probation_default_applied": resolved["default_applied"],
    }


def _single_result_store_frontier_config(args: argparse.Namespace) -> dict[str, Any]:
    """Persist the static counterpart of dynamic batch store limits."""
    admission_mode = str(
        getattr(args, "_saver_store_admission_mode", None)
        or getattr(args, "saver_store_admission_mode", None)
        or "adaptive"
    ).lower()
    backing_mode = str(
        getattr(args, "saver_backing_mode", None)
        or (
            "eager"
            if getattr(args, "saver_ssd_root", None)
            else "deferred"
        )
    ).lower()
    persistence_mode = (
        "restart"
        if (
            getattr(args, "saver_ssd_root", None)
            or getattr(args, "saver_persistence_mode", "run") == "restart"
        )
        else "run"
    )
    growth_factor = getattr(
        args, "_saver_store_frontier_growth_factor", None
    )
    if growth_factor is None:
        growth_factor = _effective_store_frontier_growth_factor(
            getattr(args, "saver_store_frontier_growth_factor", None),
            persistence_mode=persistence_mode,
            store_admission_mode=admission_mode,
            backing_mode=backing_mode,
        )
    growth_factor = int(growth_factor)
    frontier_mode = _store_frontier_mode(admission_mode, growth_factor)
    return {
        "saver_store_frontier_mode": frontier_mode,
        "saver_store_frontier_growth_factor": growth_factor,
        "saver_store_frontier_store_limit_formula": (
            "all"
            if frontier_mode == "all"
            else (
                "store_probation_tokens * canonical_owner_count"
                if frontier_mode == "linear"
                else "store_probation_tokens * "
                "store_frontier_growth_factor ** "
                "(canonical_owner_count - 1)"
            )
        ),
    }


def _single_result_policy_config(args: argparse.Namespace) -> dict[str, Any]:
    """Build the policy fields persisted in ``single_result.config``."""
    ablation = getattr(args, "ablation", None)
    ghost_clock = _saver_ghost_clock_config(
        connector_mode=getattr(args, "connector_mode", None),
        ablation=ablation,
        metrics_mode=str(
            getattr(args, "metrics_mode", None)
            or (
                "diagnostic"
                if getattr(args, "saver_ssd_root", None)
                else "summary"
            )
        ),
        saver_ghost_clock_mode=getattr(
            args, "saver_ghost_clock_mode", "scheduler"
        ),
        saver_ghost_clock_ab=getattr(args, "saver_ghost_clock_ab", False),
        saver_policy_mode=getattr(args, "saver_policy_mode", None),
    )
    return {
        "ablation": ablation,
        "effective_policy_mode": _effective_policy_mode(
            getattr(args, "connector_mode", None),
            ablation,
            getattr(args, "saver_policy_mode", None),
        ),
        **ghost_clock,
    }


def _configure_partial_prefix_cpu_pool(
    args: argparse.Namespace, model_params: dict[str, Any]
) -> dict[str, Any] | None:
    """Reserve CPU capacity for the exact partial-prefix service-gate source.

    The gate first has to publish every complete block of its full reference
    prompt.  Its ``context_len`` is therefore an input to a capacity contract,
    not merely a pressure hint.  This adjustment is deliberately limited to
    the diagnostic partial-prefix gate; normal, shared-flight, and performance
    runs retain their requested CPU budget unchanged.
    """
    if not (
        bool(getattr(args, "service_gate_evidence", False))
        and getattr(args, "workload", None) == "partial_prefix"
    ):
        return None

    geometry_source = model_params.get("geometry_source")
    if geometry_source != "local_huggingface_config":
        raise ValueError(
            "partial-prefix service gate requires KV geometry parsed from "
            "the served local HuggingFace config"
        )
    bytes_per_token = int(model_params.get("bytes_per_token", 0) or 0)
    geometry_dtype = str(model_params.get("geometry_dtype", "") or "")
    if bytes_per_token <= 0 or geometry_dtype not in {
        "float16",
        "bfloat16",
        "float32",
    }:
        raise ValueError("partial-prefix service gate has invalid KV geometry")

    block_tokens = int(getattr(args, "service_gate_block_tokens", 16) or 16)
    if block_tokens <= 0:
        raise ValueError("partial-prefix service gate needs a positive block size")
    reference_tokens = max(
        int(getattr(args, "context_len", 0) or 0), block_tokens * 3 + 1
    )
    # Keep the workload builder's non-empty tail rule exactly aligned here.
    if reference_tokens % block_tokens == 0:
        reference_tokens -= 1
    reference_blocks = reference_tokens // block_tokens
    if reference_blocks < 2:
        raise ValueError("partial-prefix service gate needs two complete blocks")
    reserved_blocks = max(
        reference_blocks + 8, math.ceil(reference_blocks * 1.10)
    )
    minimum_gib = (
        reserved_blocks
        * block_tokens
        * bytes_per_token
        / 1024**3
    )
    previous_budget = getattr(args, "_partial_prefix_cpu_pool", None)
    requested_gib = float(
        previous_budget.get("requested_gib")
        if isinstance(previous_budget, dict)
        and previous_budget.get("requested_gib") is not None
        else getattr(args, "lmcache_cpu_gb", 0.0) or 0.0
    )
    if not math.isfinite(requested_gib) or requested_gib < 0:
        raise ValueError("partial-prefix service gate has invalid CPU budget")
    effective_gib = max(requested_gib, minimum_gib)
    args.lmcache_cpu_gb = effective_gib
    budget = {
        "requested_gib": requested_gib,
        "effective_gib": effective_gib,
        "minimum_gib": minimum_gib,
        "reference_blocks": reference_blocks,
        "reserved_blocks": reserved_blocks,
        "geometry_source": geometry_source,
        "geometry_dtype": geometry_dtype,
        "geometry_bytes_per_token": bytes_per_token,
        "geometry_block_tokens": block_tokens,
    }
    args._partial_prefix_cpu_pool = budget
    return budget


def _single_result_partial_prefix_cpu_config(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Expose partial-prefix gate CPU budgeting without labeling other runs."""
    budget = getattr(args, "_partial_prefix_cpu_pool", None)
    if not isinstance(budget, dict):
        budget = {}
    return {
        "service_gate_cpu_pool_requested_gib": budget.get("requested_gib"),
        "service_gate_cpu_pool_effective_gib": budget.get("effective_gib"),
        "service_gate_cpu_pool_minimum_gib": budget.get("minimum_gib"),
        "service_gate_cpu_pool_reference_blocks": budget.get("reference_blocks"),
        "service_gate_cpu_pool_reserved_blocks": budget.get("reserved_blocks"),
        "service_gate_cpu_pool_geometry_source": budget.get("geometry_source"),
        "service_gate_cpu_pool_geometry_dtype": budget.get("geometry_dtype"),
        "service_gate_cpu_pool_geometry_bytes_per_token": budget.get(
            "geometry_bytes_per_token"
        ),
        "service_gate_cpu_pool_geometry_block_tokens": budget.get(
            "geometry_block_tokens"
        ),
    }


def _configure_capacity_boundary_cpu_pool(
    args: argparse.Namespace, model_params: dict[str, Any]
) -> dict[str, Any] | None:
    """Reserve exactly one complete materialization prefix for the probe.

    A capacity-boundary run drains every materialized prefix to SSD before it
    can issue its reference replay or the next prefix.  Its CPU pool therefore
    needs one complete request geometry, including the final non-APC token;
    cacheable APC geometry plus speculative headroom can under-size the pool
    and make the diagnostic's physical backing nondeterministic.  This does
    not alter normal capacity, throughput, restart, or service-gate budgets.
    """
    if not bool(getattr(args, "capacity_boundary_diagnostic", False)):
        return None

    geometry_source = model_params.get("geometry_source")
    if geometry_source != "local_huggingface_config":
        raise ValueError(
            "capacity-boundary diagnostic requires KV geometry parsed from "
            "the served local HuggingFace config"
        )
    bytes_per_token = int(model_params.get("bytes_per_token", 0) or 0)
    geometry_dtype = str(model_params.get("geometry_dtype", "") or "")
    if bytes_per_token <= 0 or geometry_dtype not in {
        "float16",
        "bfloat16",
        "float32",
    }:
        raise ValueError("capacity-boundary diagnostic has invalid KV geometry")

    block_tokens = int(getattr(args, "service_gate_block_tokens", 16) or 16)
    reference_tokens = int(getattr(args, "context_len", 0) or 0)
    if block_tokens <= 0 or reference_tokens <= 0:
        raise ValueError("capacity-boundary diagnostic needs positive geometry")
    materialization_blocks = math.ceil(reference_tokens / block_tokens)
    if materialization_blocks <= 0:
        raise ValueError("capacity-boundary diagnostic has no materialization blocks")
    # The per-prefix SSD-store barrier below removes the need to reserve a
    # second request or an inferred scheduler batch.  Keep the declared pool
    # geometry explicit: it is one complete materialization prefix, not an
    # APC reference prefix plus an unbounded safety margin.
    pool_blocks = materialization_blocks
    minimum_gib = (
        pool_blocks * block_tokens * bytes_per_token / 1024**3
    )
    previous_budget = getattr(args, "_capacity_boundary_cpu_pool", None)
    requested_gib = float(
        previous_budget.get("requested_gib")
        if isinstance(previous_budget, dict)
        and previous_budget.get("requested_gib") is not None
        else getattr(args, "lmcache_cpu_gb", 0.0) or 0.0
    )
    if not math.isfinite(requested_gib) or requested_gib < 0:
        raise ValueError("capacity-boundary diagnostic has invalid CPU budget")
    effective_gib = max(requested_gib, minimum_gib)
    args.lmcache_cpu_gb = effective_gib
    budget = {
        "requested_gib": requested_gib,
        "effective_gib": effective_gib,
        "minimum_gib": minimum_gib,
        "materialization_blocks": materialization_blocks,
        "pool_blocks": pool_blocks,
        "drain_strategy": "per-prefix-ssd-store-manifest-v1",
        "geometry_source": geometry_source,
        "geometry_dtype": geometry_dtype,
        "geometry_bytes_per_token": bytes_per_token,
        "geometry_block_tokens": block_tokens,
    }
    args._capacity_boundary_cpu_pool = budget
    return budget


def _single_result_capacity_boundary_cpu_config(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Expose capacity-probe CPU geometry without relabeling formal runs."""
    budget = getattr(args, "_capacity_boundary_cpu_pool", None)
    if not isinstance(budget, dict):
        budget = {}
    return {
        "capacity_boundary_cpu_pool_requested_gib": budget.get("requested_gib"),
        "capacity_boundary_cpu_pool_effective_gib": budget.get("effective_gib"),
        "capacity_boundary_cpu_pool_minimum_gib": budget.get("minimum_gib"),
        "capacity_boundary_cpu_pool_materialization_blocks": budget.get(
            "materialization_blocks"
        ),
        "capacity_boundary_cpu_pool_blocks": budget.get(
            "pool_blocks"
        ),
        "capacity_boundary_cpu_pool_drain_strategy": budget.get(
            "drain_strategy"
        ),
        "capacity_boundary_cpu_pool_geometry_source": budget.get(
            "geometry_source"
        ),
        "capacity_boundary_cpu_pool_geometry_dtype": budget.get("geometry_dtype"),
        "capacity_boundary_cpu_pool_geometry_bytes_per_token": budget.get(
            "geometry_bytes_per_token"
        ),
        "capacity_boundary_cpu_pool_geometry_block_tokens": budget.get(
            "geometry_block_tokens"
        ),
    }


# ═══════════════════════════════════════════════════════════════════
# GPU / model parameter table (replaces hardcoded constants)
# ═══════════════════════════════════════════════════════════════════

_MODEL_BYTES_PER_TOKEN: dict[str, dict[str, Any]] = {
    "Qwen/Qwen3-0.6B": {
        "model_mib": 1229,
        "num_layers": 28,
        "num_kv_heads": 8,
        "head_dim": 64,      # hidden_size=1024, attn_heads=16
        "bytes_per_token": 28 * 8 * 64 * 2 * 2,   # 56 KB/tok
    },
    "Qwen/Qwen3-1.7B": {
        "model_mib": 3482,
        "num_layers": 28,
        "num_kv_heads": 8,   # GQA: 8 KV heads for 16 attn heads
        "head_dim": 128,     # hidden_size=2048
        "bytes_per_token": 28 * 8 * 128 * 2 * 2,  # 112 KB/tok
    },
    "Qwen/Qwen3-4B": {
        "model_mib": 8192,
        "num_layers": 36,
        "num_kv_heads": 8,   # GQA: 8 KV heads for 32 attn heads
        "head_dim": 128,      # Explicit Qwen3 attention head dimension
        "bytes_per_token": 36 * 8 * 128 * 2 * 2,
    },
}

def _model_key_candidates(model_id: str, model_path: str | None = None) -> list[str]:
    """Return comparable keys for HF ids, local dirs and HF cache snapshots."""
    candidates: list[str] = []
    for raw in (model_id, model_path or ""):
        if not raw:
            continue
        s = str(raw).strip()
        if not s:
            continue
        candidates.append(s)
        candidates.append(s.replace("--", "/"))
        parts = Path(s).parts
        for part in parts:
            if part.startswith("models--"):
                candidates.append(part.removeprefix("models--").replace("--", "/"))
        if len(parts) >= 2:
            candidates.append("/".join(parts[-2:]))
        candidates.append(Path(s).name)
    out: list[str] = []
    seen: set[str] = set()
    for c in candidates:
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _model_key_matches(key: str, candidates: list[str]) -> bool:
    return any(key in c or c in key for c in candidates)


def _sum_local_weight_mib(model_ref: str) -> int:
    """Best-effort local model weight size in MiB for capacity estimates."""
    p = Path(model_ref).expanduser()
    if not p.exists() or not p.is_dir():
        return 0
    patterns = ("*.safetensors", "pytorch_model*.bin", "model*.bin")
    files: list[Path] = []
    for pattern in patterns:
        files.extend(p.glob(pattern))
    total = sum(f.stat().st_size for f in files if f.is_file())
    return int(total / (1024 * 1024)) if total > 0 else 0


def _infer_model_params_from_config(model_ref: str) -> dict[str, Any] | None:
    """Infer generic KV geometry from a local HuggingFace config.

    This keeps non-Qwen models usable without adding a Python-side download
    path.  ``model_mib`` is exact for local directories with weight shards and
    otherwise left as 0, because the benchmark should not guess remote weight
    size.
    """
    try:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(
            model_ref,
            trust_remote_code=True,
            local_files_only=True,
        )
        num_layers = int(getattr(cfg, "num_hidden_layers"))
        num_heads = int(getattr(cfg, "num_attention_heads"))
        num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
        head_dim = getattr(cfg, "head_dim", None)
        if head_dim is None:
            head_dim = int(getattr(cfg, "hidden_size")) // max(1, num_heads)
        head_dim = int(head_dim)
        raw_dtype = str(getattr(cfg, "torch_dtype", "") or "")
        kv_dtype = raw_dtype.removeprefix("torch.").lower()
        kv_element_bytes = {
            "float16": 2,
            "bfloat16": 2,
            "float32": 4,
        }.get(kv_dtype, 2)
        model_mib = _sum_local_weight_mib(model_ref)
        return {
            "model_mib": model_mib,
            "num_layers": num_layers,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "bytes_per_token": (
                num_layers * num_kv_heads * head_dim * 2 * kv_element_bytes
            ),
            "kv_dtype": kv_dtype,
            "kv_element_bytes": kv_element_bytes,
            "geometry_source": "local_huggingface_config",
            "geometry_dtype": kv_dtype,
            "model_size_source": (
                "local_weight_files" if model_mib > 0 else "unknown"
            ),
        }
    except Exception:
        return None


def _partial_prefix_service_kv_geometry(model_path: str) -> dict[str, Any]:
    """Resolve the service-gate KV geometry from the actual served model.

    A partial-prefix CPU-capacity gate cannot borrow a benchmark YAML estimate:
    a stale head dimension would under-provision the primary tier and make a
    later SSD failure look like a data-path result.  Only the local model
    configuration supplied to vLLM is accepted here.
    """
    geometry = _infer_model_params_from_config(model_path)
    if geometry is None:
        raise ValueError(
            "partial-prefix service gate cannot parse reliable KV geometry "
            f"from served local model config: {model_path!r}"
        )
    try:
        num_layers = int(geometry["num_layers"])
        num_kv_heads = int(geometry["num_kv_heads"])
        head_dim = int(geometry["head_dim"])
        bytes_per_token = int(geometry["bytes_per_token"])
        kv_dtype = str(geometry["kv_dtype"])
        kv_element_bytes = int(geometry["kv_element_bytes"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "partial-prefix service gate received incomplete KV geometry "
            "from the served local model config"
        ) from exc
    expected_bytes_per_token = (
        num_layers * num_kv_heads * head_dim * 2 * kv_element_bytes
    )
    if min(num_layers, num_kv_heads, head_dim, bytes_per_token) <= 0 or (
        bytes_per_token != expected_bytes_per_token
    ) or (
        (kv_dtype, kv_element_bytes)
        not in {("float16", 2), ("bfloat16", 2), ("float32", 4)}
    ):
        raise ValueError(
            "partial-prefix service gate received inconsistent KV geometry "
            "from the served local model config"
        )
    return {
        **geometry,
        "geometry_source": "local_huggingface_config",
        "geometry_dtype": kv_dtype,
    }


def _model_params(
    model_id: str,
    yaml_model_params: dict | None = None,
    model_path: str | None = None,
) -> dict:
    """Resolve model geometry, preferring the model actually served by vLLM.

    Canonicalises model_id to handle HF-format names ('Qwen/Qwen3-4B'),
    local paths, and HF cache snapshots ('...models--Qwen--Qwen3-4B/...').
    YAML/static entries are fallback estimates only and must not override a
    local model revision's explicit attention geometry.
    """
    candidates = _model_key_candidates(model_id, model_path)
    configured: dict[str, Any] | None = None
    configured_source = ""
    if yaml_model_params:
        for key, params in yaml_model_params.items():
            if _model_key_matches(str(key), candidates):
                configured = dict(params)
                configured_source = "benchmark_yaml"
                break
    if configured is None:
        for key, params in _MODEL_BYTES_PER_TOKEN.items():
            if _model_key_matches(str(key), candidates):
                configured = dict(params)
                configured_source = "builtin_fallback"
                break

    for ref in (model_path, model_id):
        if ref:
            inferred = _infer_model_params_from_config(str(ref))
            if inferred:
                if inferred.get("model_mib", 0) <= 0:
                    configured_model_mib = int(
                        (configured or {}).get("model_mib", 0) or 0
                    )
                    if configured_model_mib > 0:
                        inferred["model_mib"] = configured_model_mib
                        inferred["model_size_source"] = (
                            f"{configured_source}_estimate"
                        )
                    else:
                        print(
                            f"[WARNING] inferred KV geometry for {model_id}, "
                            "but model weight size is unknown; set "
                            "model_params.model_mib for accurate capacity estimates.",
                            file=sys.stderr,
                        )
                return inferred

    if configured is not None:
        configured.setdefault("geometry_source", configured_source)
        configured.setdefault("geometry_dtype", "float16_or_bfloat16_assumed")
        configured.setdefault("model_size_source", f"{configured_source}_estimate")
        return configured

    raise ValueError(
        f"Unknown model geometry for {model_id!r}. Add an exact model_params "
        "entry to the benchmark config or provide a local HuggingFace model "
        "directory with config.json and weight shards."
    )


def _safe_model_slug(model_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", str(model_id).strip()).strip("-")
    return slug or "model"


def _default_served_model_name(model_id: str) -> str:
    return _safe_model_slug(Path(str(model_id)).name).lower()


def _resolve_model_path(args: argparse.Namespace, model_id: str | None = None) -> str:
    """Resolve the actual vLLM load path while preserving logical model id."""
    cfg = getattr(args, "_cfg", {}) or {}
    model_id = model_id or getattr(args, "model", None) or cfg.get("model")
    cli_path = getattr(args, "model_path", None)
    if cli_path:
        return str(cli_path)
    model_paths = cfg.get("model_paths", {}) or {}
    if model_id in model_paths:
        return str(model_paths[model_id])
    top_path = cfg.get("model_path")
    if top_path and (model_id == cfg.get("model") or not cfg.get("model")):
        return str(top_path)
    return str(model_id)


def _served_model_name(args: argparse.Namespace, model_id: str | None = None) -> str:
    return str(
        getattr(args, "served_model_name", None)
        or (getattr(args, "_cfg", {}) or {}).get("served_model_name")
        or _default_served_model_name(model_id or getattr(args, "model", "model"))
    )


def _owned_server_registry_lock_path() -> Path:
    return _OWNED_SERVER_REGISTRY.with_suffix(
        _OWNED_SERVER_REGISTRY.suffix + ".lock"
    )


@contextlib.contextmanager
def _owned_server_registry_transaction():
    """Serialize one cross-process registry read-modify-write transaction."""
    lock_path = _owned_server_registry_lock_path()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _load_owned_servers_unlocked() -> list[dict[str, Any]]:
    try:
        contents = _OWNED_SERVER_REGISTRY.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    payload = json.loads(contents)
    if not isinstance(payload, list):
        raise ValueError("owned server registry must contain a JSON list")
    if not all(isinstance(entry, dict) for entry in payload):
        raise ValueError("owned server registry entries must be JSON objects")
    return payload


def _save_owned_servers_unlocked(entries: list[dict[str, Any]]) -> None:
    """Atomically replace the registry while its transaction lock is held."""
    _OWNED_SERVER_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    descriptor: int | None = None
    temporary: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{_OWNED_SERVER_REGISTRY.name}.",
            suffix=".tmp",
            dir=_OWNED_SERVER_REGISTRY.parent,
        )
        temporary = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            descriptor = None
            json.dump(entries, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, _OWNED_SERVER_REGISTRY)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _load_owned_servers() -> list[dict[str, Any]]:
    with _owned_server_registry_transaction():
        return _load_owned_servers_unlocked()


def _save_owned_servers(entries: list[dict[str, Any]]) -> None:
    with _owned_server_registry_transaction():
        _save_owned_servers_unlocked(entries)


def _server_command_has_port(command: list[str], port: int) -> bool:
    try:
        index = command.index("--port")
    except ValueError:
        return False
    return index + 1 < len(command) and command[index + 1] == str(int(port))


def _register_owned_server(
    proc: subprocess.Popen, *, port: int
) -> dict[str, Any]:
    """Persist the exact identity required before this runner may signal it."""
    import psutil
    process = psutil.Process(proc.pid)
    command = process.cmdline()
    process_group = os.getpgid(proc.pid)
    if (
        process_group != proc.pid
        or not any(
            marker in " ".join(command)
            for marker in (
                "vllm.entrypoints",
                "src.runtime._vllm_serve_wsl",
            )
        )
        or not _server_command_has_port(command, port)
    ):
        raise RuntimeError("runner-owned server identity is not signal-safe")
    identity = {
        "pid": proc.pid,
        "create_time": process.create_time(),
        "process_group": process_group,
        "port": int(port),
        "command_sha256": hashlib.sha256(
            json.dumps(command, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "repo_root": str(_REPO_ROOT),
        "owner_pid": os.getpid(),
        "owner_create_time": psutil.Process(os.getpid()).create_time(),
    }
    with _owned_server_registry_transaction():
        entries = [
            entry
            for entry in _load_owned_servers_unlocked()
            if entry.get("pid") != proc.pid
        ]
        entries.append(identity)
        _save_owned_servers_unlocked(entries)
    proc._saver_owned_identity = dict(identity)
    return identity


def _parse_owned_server_entry(
    entry: dict[str, Any],
    *,
    expected_pid: int | None = None,
) -> dict[str, Any]:
    """Parse the static fields that identify one owned process group."""
    if not isinstance(entry, dict):
        raise RuntimeError("owned server registry entry is not an object")
    try:
        pid = entry["pid"]
        process_group = entry["process_group"]
        port = entry["port"]
        created_at = entry["create_time"]
        owner_pid = entry["owner_pid"]
        owner_created_at = entry["owner_create_time"]
    except KeyError as exc:
        raise RuntimeError("owned server registry entry is malformed") from exc
    if (
        not isinstance(pid, int)
        or isinstance(pid, bool)
        or not isinstance(process_group, int)
        or isinstance(process_group, bool)
        or not isinstance(port, int)
        or isinstance(port, bool)
        or not isinstance(owner_pid, int)
        or isinstance(owner_pid, bool)
        or not isinstance(created_at, (int, float))
        or isinstance(created_at, bool)
        or not isinstance(owner_created_at, (int, float))
        or isinstance(owner_created_at, bool)
    ):
        raise RuntimeError("owned server registry entry has invalid field types")
    created_at = float(created_at)
    owner_created_at = float(owner_created_at)
    if (
        pid <= 0
        or owner_pid <= 0
        or process_group != pid
        or not 0 < port <= 65535
        or not math.isfinite(created_at)
        or not math.isfinite(owner_created_at)
    ):
        raise RuntimeError("owned server registry identity is invalid")
    if expected_pid is not None and pid != expected_pid:
        raise RuntimeError("owned server PID does not match local handle")
    repo_root = entry.get("repo_root")
    if not isinstance(repo_root, str) or not repo_root:
        raise RuntimeError("owned server repository identity is missing")
    if Path(repo_root).resolve() != _REPO_ROOT:
        raise RuntimeError("owned server repository identity changed")
    command_sha256 = entry.get("command_sha256")
    if (
        not isinstance(command_sha256, str)
        or len(command_sha256) != 64
        or any(character not in "0123456789abcdef" for character in command_sha256)
    ):
        raise RuntimeError("owned server command identity is missing")
    return {
        "pid": pid,
        "process_group": process_group,
        "port": port,
        "created_at": created_at,
        "owner_pid": owner_pid,
        "owner_created_at": owner_created_at,
        "command_sha256": command_sha256,
    }


def _validate_owned_server_entry(
    entry: dict[str, Any],
    *,
    expected_pid: int | None = None,
    require_current_owner: bool,
    process: Any | None = None,
) -> Any:
    """Verify every live identity field required before signalling a registry PID."""
    import psutil

    identity = _parse_owned_server_entry(entry, expected_pid=expected_pid)
    pid = identity["pid"]
    process_group = identity["process_group"]
    port = identity["port"]
    created_at = identity["created_at"]
    owner_pid = identity["owner_pid"]
    owner_created_at = identity["owner_created_at"]
    if require_current_owner:
        if owner_pid != os.getpid():
            raise RuntimeError("owned server belongs to a different runner")
        owner = psutil.Process(owner_pid)
        if abs(owner.create_time() - owner_created_at) > 0.01:
            raise RuntimeError("owned server runner identity is stale")
    live_process = process if process is not None else psutil.Process(pid)
    if abs(live_process.create_time() - created_at) > 0.01:
        raise RuntimeError("owned server PID identity is stale")
    if os.getpgid(pid) != process_group:
        raise RuntimeError("owned server process-group identity changed")
    command = live_process.cmdline()
    if not isinstance(command, list) or not all(
        isinstance(argument, str) for argument in command
    ):
        raise RuntimeError("owned server command is malformed")
    command_sha256 = hashlib.sha256(
        json.dumps(command, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if (
        command_sha256 != identity["command_sha256"]
        or not _server_command_has_port(command, port)
        or not any(
            marker in " ".join(command)
            for marker in (
                "vllm.entrypoints",
                "src.runtime._vllm_serve_wsl",
            )
        )
    ):
        raise RuntimeError("owned server command identity changed")
    return live_process


def _validated_owned_server_identity(
    proc: subprocess.Popen,
) -> dict[str, Any]:
    """Fail closed unless registry, live process and local handle all agree."""
    attached = getattr(proc, "_saver_owned_identity", None)
    if not isinstance(attached, dict):
        raise RuntimeError("owned server handle has no registered identity")
    entries = [
        entry for entry in _load_owned_servers()
        if entry.get("pid") == proc.pid
    ]
    if len(entries) != 1 or entries[0] != attached:
        raise RuntimeError("owned server registry identity mismatch")
    identity = entries[0]
    _validate_owned_server_entry(
        identity,
        expected_pid=proc.pid,
        require_current_owner=True,
    )
    return identity


def _abort_fresh_unregistered_server(
    proc: subprocess.Popen,
    *,
    expected_command: list[str],
    timeout_s: float = 5.0,
) -> None:
    """Rollback only the just-created new-session process after registration fails."""
    if (
        proc.pid <= 0
        or list(getattr(proc, "args", [])) != list(expected_command)
        or proc.poll() is not None
    ):
        return
    try:
        process_group = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    if process_group != proc.pid:
        return
    try:
        os.killpg(process_group, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=max(0.1, timeout_s))
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process_group, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass


def _unregister_owned_server(pid: int) -> None:
    with _owned_server_registry_transaction():
        entries = [
            entry
            for entry in _load_owned_servers_unlocked()
            if entry.get("pid") != pid
        ]
        _save_owned_servers_unlocked(entries)


def _owned_offload_mmaps(proc: subprocess.Popen) -> set[Path]:
    """Find only shared mmap files attributable to one runner-owned server."""
    import psutil

    paths: set[Path] = set()
    try:
        processes = [psutil.Process(proc.pid)]
        processes.extend(processes[0].children(recursive=True))
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        processes = []
    for process in processes:
        try:
            open_files = process.open_files()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        for item in open_files:
            path = Path(item.path)
            if (
                path.parent == _SHM_ROOT
                and path.name.startswith(_OFFLOAD_MMAP_PREFIX)
                and path.suffix == ".mmap"
            ):
                paths.add(path)

    log_path = getattr(proc, "_saver_server_log_path", None)
    if log_path:
        try:
            text = Path(log_path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        for match in re.finditer(r"Created mmap file (\S+)", text):
            path = Path(match.group(1))
            if (
                path.parent == _SHM_ROOT
                and path.name.startswith(_OFFLOAD_MMAP_PREFIX)
                and path.suffix == ".mmap"
            ):
                paths.add(path)

    before = {
        Path(path) for path in getattr(proc, "_saver_shm_before", set())
    }
    return {path for path in paths if path not in before}


def _cleanup_owned_offload_mmaps(
    paths: set[Path], marker_path: str | Path | None = None
) -> None:
    marker = {"paths": [], "removed": [], "errors": []}
    for path in sorted(paths):
        marker["paths"].append(str(path))
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            marker["errors"].append(f"{path}: {type(exc).__name__}: {exc}")
        else:
            marker["removed"].append(str(path))
    if marker_path is not None:
        destination = Path(marker_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(marker, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, destination)


def _terminate_owned_server(
    proc: subprocess.Popen, timeout_s: float = 15.0
) -> dict[str, Any]:
    """Stop one runner-owned process group and report bounded teardown evidence."""
    started = time.monotonic()
    sigterm_sent = False
    forced_kill = False
    try:
        identity = _validated_owned_server_identity(proc)
    except Exception as exc:
        return {
            "schema": "saver.owned-process-group-shutdown.v1",
            "available": False,
            "sigterm_sent": False,
            "forced_kill": False,
            "group_absent": False,
            "root_returncode": proc.poll(),
            "stdout_drain_joined": False,
            "elapsed_s": time.monotonic() - started,
            "clean": False,
            "failure_code": "ownership_identity_unverified",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    process_group = int(identity["process_group"])
    mmap_paths = _owned_offload_mmaps(proc)

    def group_alive() -> bool:
        try:
            os.killpg(process_group, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    try:
        os.killpg(process_group, signal.SIGTERM)
        sigterm_sent = True
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + max(0.0, timeout_s)
    while group_alive() and time.monotonic() < deadline:
        try:
            proc.wait(timeout=min(0.1, max(0.01, deadline - time.monotonic())))
        except (subprocess.TimeoutExpired, ProcessLookupError):
            pass
        if group_alive():
            time.sleep(0.02)
    if group_alive():
        forced_kill = True
        try:
            os.killpg(process_group, signal.SIGKILL)
        except ProcessLookupError:
            pass
        kill_deadline = time.monotonic() + 5.0
        while group_alive() and time.monotonic() < kill_deadline:
            try:
                proc.wait(
                    timeout=min(
                        0.1, max(0.01, kill_deadline - time.monotonic())
                    )
                )
            except (subprocess.TimeoutExpired, ProcessLookupError):
                pass
            if group_alive():
                time.sleep(0.02)
    try:
        proc.wait(timeout=0)
    except (subprocess.TimeoutExpired, ProcessLookupError):
        pass
    drain_thread = getattr(proc, "_saver_stdout_drain_thread", None)
    if drain_thread is not None:
        drain_thread.join(timeout=2.0)
    group_absent = not group_alive()
    stdout_drain_joined = (
        drain_thread is None or not bool(drain_thread.is_alive())
    )
    _cleanup_owned_offload_mmaps(
        mmap_paths,
        getattr(proc, "_saver_mmap_cleanup_marker", None),
    )
    if group_absent:
        _unregister_owned_server(proc.pid)
    return {
        "schema": "saver.owned-process-group-shutdown.v1",
        "available": True,
        "sigterm_sent": sigterm_sent,
        "forced_kill": forced_kill,
        "group_absent": group_absent,
        "root_returncode": proc.poll(),
        "stdout_drain_joined": stdout_drain_joined,
        "elapsed_s": time.monotonic() - started,
        "clean": group_absent and not forced_kill and stdout_drain_joined,
    }


def _owned_process_group_absent(process_group: int) -> bool:
    """Return true only when the exact verified process group no longer exists."""
    try:
        os.killpg(process_group, 0)
    except ProcessLookupError:
        return True
    return False


def _cleanup_gpu() -> None:
    """Terminate only benchmark server process groups registered by this repo."""
    import psutil

    # Do not hold the registry lock across process inspection/termination: a
    # stuck foreign process must not block a newly launched runner from
    # registering itself.  The final transaction removes only the exact
    # snapshot identities handled here, so a concurrent PID reuse or new
    # registration cannot be discarded by this cleanup pass.
    with _owned_server_registry_transaction():
        snapshot = _load_owned_servers_unlocked()
    killed = False
    removable: list[dict[str, Any]] = []
    for entry in snapshot:
        if not isinstance(entry, dict):
            continue
        try:
            static_identity = _parse_owned_server_entry(entry)
            owner_pid = static_identity["owner_pid"]
            owner_started = static_identity["owner_created_at"]
            try:
                owner = psutil.Process(owner_pid)
            except psutil.NoSuchProcess:
                pass
            except Exception:
                # Ownership itself is not verifiable, so fail closed.
                continue
            else:
                if abs(owner.create_time() - owner_started) <= 0.01:
                    if owner_pid != os.getpid():
                        # A live, exact foreign owner may still manage this
                        # server; never interfere with it.
                        continue
                elif owner_pid == os.getpid():
                    # This PID is our runner but its creation time does not
                    # match the registration, so it may have been reused.
                    continue
            pid = static_identity["pid"]
            process = psutil.Process(pid)
        except psutil.NoSuchProcess:
            # A leader may leave children in its original process group.  Do
            # not delete the ledger until the stored, statically validated
            # group ID is also absent.
            try:
                if _owned_process_group_absent(
                    static_identity["process_group"]
                ):
                    removable.append(entry)
            except Exception:
                pass
            continue
        except Exception:
            continue
        try:
            process = _validate_owned_server_entry(
                entry,
                expected_pid=pid,
                require_current_owner=False,
                process=process,
            )
        except Exception:
            # create-time, repo, process-group, digest, port and marker must
            # all agree before cleanup is allowed to signal the group.
            continue
        try:
            mmap_paths: set[Path] = set()
            owned_processes = [process, *process.children(recursive=True)]
            for owned in owned_processes:
                open_files = owned.open_files()
                for item in open_files:
                    path = Path(item.path)
                    if (
                        path.parent == _SHM_ROOT
                        and path.name.startswith(_OFFLOAD_MMAP_PREFIX)
                        and path.suffix == ".mmap"
                    ):
                        mmap_paths.add(path)
            process_group = int(entry["process_group"])
            os.killpg(process_group, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except psutil.TimeoutExpired:
                pass
            group_absent = _owned_process_group_absent(process_group)
            if not group_absent:
                os.killpg(process_group, signal.SIGKILL)
                try:
                    process.wait(timeout=5)
                except psutil.TimeoutExpired:
                    pass
                group_absent = _owned_process_group_absent(process_group)
            if not group_absent:
                continue
            _cleanup_owned_offload_mmaps(mmap_paths)
            killed = True
            removable.append(entry)
        except Exception:
            # An uncertain signal, inspection, mmap cleanup or live process
            # group must remain registered for a future verified cleanup.
            continue
    with _owned_server_registry_transaction():
        current_entries = _load_owned_servers_unlocked()
        remaining_entries = [
            current
            for current in current_entries
            if not any(current == completed for completed in removable)
        ]
        _save_owned_servers_unlocked(remaining_entries)
    if killed:
        time.sleep(1)


def _gpu_mib() -> int:
    """Auto-detect GPU memory size (MiB)."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory // 1024**2
    except Exception:
        pass
    return 8188  # fallback for WSL2 / headless environments


def _extract_num_gpu_blocks(lines: list[str]) -> int | None:
    """Extract vLLM's actual GPU KV block count from startup output."""
    import re
    patterns = (
        (r"num_gpu_blocks\s*[=:]\s*([\d,]+)", 1),
        (r"GPU KV cache size:\s*([\d,]+)\s*tokens", 16),
        (r"# GPU blocks:\s*([\d,]+)", 1),
    )
    for line in reversed(lines):
        for pattern, divisor in patterns:
            match = re.search(pattern, line, flags=re.IGNORECASE)
            if match:
                return int(match.group(1).replace(",", "")) // divisor
    return None


def _capture_environment(
    root: Path, *, run_id: str, model: str, server_python_hash_seed: str
) -> Path:
    """Capture host-visible and effective container resources separately."""
    import importlib.metadata
    import platform

    def read_optional(path: str) -> str | None:
        try:
            return Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            return None

    def version(package: str) -> str | None:
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return None

    nvidia_smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    gpu_query = None
    try:
        query = subprocess.run(
            [nvidia_smi, "--query-gpu=name,uuid,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        gpu_query = query.stdout.strip() or query.stderr.strip()
    except OSError:
        pass
    cgroup_v2_cpu_max = read_optional("/sys/fs/cgroup/cpu.max")
    affinity_count = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    )
    cpu_quota_count: float | None = None
    if cgroup_v2_cpu_max:
        parts = cgroup_v2_cpu_max.split()
        if len(parts) == 2 and parts[0] != "max":
            try:
                cpu_quota_count = int(parts[0]) / int(parts[1])
            except (ValueError, ZeroDivisionError):
                pass
    effective_candidates = [value for value in (os.cpu_count(), affinity_count) if value]
    if cpu_quota_count is not None:
        effective_candidates.append(cpu_quota_count)
    effective_cpu_count = min(effective_candidates) if effective_candidates else None
    torch_cuda_runtime = None
    torch_cuda_available = None
    try:
        import torch

        torch_cuda_runtime = torch.version.cuda
        torch_cuda_available = torch.cuda.is_available()
    except Exception:
        pass
    disk = shutil.disk_usage(root)
    payload = {
        "run_id": run_id,
        "model": model,
        "platform": platform.platform(),
        "kernel": platform.release(),
        "host_visible_cpu_count": os.cpu_count(),
        "cpu_affinity_count": affinity_count,
        "cpu_quota_count": cpu_quota_count,
        "effective_cpu_count": effective_cpu_count,
        "cpuset_cpus_effective": read_optional("/sys/fs/cgroup/cpuset.cpus.effective"),
        "meminfo": read_optional("/proc/meminfo"),
        "cgroup_v2_cpu_max": cgroup_v2_cpu_max,
        "cgroup_v2_memory_max": read_optional("/sys/fs/cgroup/memory.max"),
        "cgroup_v1_cpu_quota": read_optional("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
        "cgroup_v1_cpu_period": read_optional("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
        "cgroup_v1_memory_limit": read_optional("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        "artifact_fs": {"total": disk.total, "used": disk.used, "free": disk.free},
        "gpu_query": gpu_query,
        "python": platform.python_version(),
        "torch": version("torch"),
        "torch_cuda_runtime": torch_cuda_runtime,
        "torch_cuda_available": torch_cuda_available,
        "vllm": version("vllm"),
        "lmcache": version("lmcache"),
        "server_python_hash_seed": server_python_hash_seed,
    }
    path = root / "environment.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _fillers_for_config(gpu_util: float, context_len: int, model_id: str,
                        model_params_yaml: dict = None,
                        model_path: str | None = None,
                        gpu_blocks: int | None = None) -> int:
    """Compute filler count to fill GPU KV cache leaving 2-block margin.

    Depends on gpu_util, context_len, and model bytes_per_token.
    """
    mp = _model_params(model_id, model_params_yaml, model_path=model_path)
    gpu_mib = _gpu_mib()
    gpu_cache_bytes = gpu_util * gpu_mib * 1024 * 1024
    model_bytes = mp["model_mib"] * 1024 * 1024
    kv_cache_bytes = max(0, gpu_cache_bytes - model_bytes)
    available_blocks = (
        int(gpu_blocks)
        if gpu_blocks is not None and gpu_blocks > 0
        else int(kv_cache_bytes / mp["bytes_per_token"]) // 16
    )
    filler_blocks = max(1, context_len // 16)
    n = max(1, (available_blocks - 2) // filler_blocks)
    return n


def _required_active_gpu_blocks(context_len: int, output_len: int) -> int:
    """GPU blocks required while one restored request is actively executing."""
    return (max(0, context_len) + max(0, output_len) + 15) // 16 + 2


# ═══════════════════════════════════════════════════════════════════
# Server management
# ═══════════════════════════════════════════════════════════════════

def _build_server_cmd(
    model: str,
    model_path: str | None,
    served_model_name: str,
    port: int,
    max_model_len: int,
    gpu_util: float,
    max_num_seqs: int,
    connector_mode: str,
    lmcache_cpu_gb: float,
    wsl: bool,
    num_gpu_blocks_override: int | None = None,
    enable_prefix_caching: bool = False,
    ablation: str = "",
    saver_params: dict = None,
    model_params: dict = None,
    runtime_root: str = "",
    enable_mlt: bool = False,
    mlt_mode: str = "auto",
    native_cpu_ops: str = "auto",
    disable_chunked_prefill: bool = False,
    enable_request_id_headers: bool = False,
    diagnostic_attention_backend: str | None = None,
    mlt_staging_pool_mb: float = 64.0,
    saver_ssd_gb: float | None = None,
    saver_ssd_root: str | None = None,
    saver_model_fingerprint: str | None = None,
    saver_ssd_fault_mode: str = "none",
    saver_backing_mode: str | None = None,
    saver_store_admission_mode: str | None = None,
    saver_store_probation_tokens: int | None = None,
    saver_store_frontier_growth_factor: int | None = None,
    saver_backing_max_active_requests: int = 0,
    saver_backing_max_inflight_jobs: int = 1,
    promotion_max_owners: int = 2,
    promotion_reserve_ratio: float = 1.0,
    promotion_queue_hard_timeout_s: float = 1.0,
    promotion_queue_safety_factor: float = 2.0,
    promotion_max_waiters: int = 64,
    metrics_mode: str | None = None,
    saver_ghost_clock_mode: str = "scheduler",
    saver_ghost_clock_ab: bool = False,
    saver_policy_mode: str | None = None,
    kv_cache_dtype: str | None = None,
    block_size: int | None = None,
    saver_same_boundary_diagnostic: dict[str, Any] | None = None,
    saver_capacity_boundary_diagnostic: dict[str, Any] | None = None,
) -> list[str]:
    """Build vLLM server command with SAVER or baseline connector.

    ablation: one of None, 'no_ghost_ftrl', 'no_admission',
        'no_force_eviction', or 'no_mlt'
    saver_params: dict of SAVER strategy engine parameters (from YAML config)
    model_params: dict of per-model hardware parameters (bytes_per_token, etc.)
    """
    load_model = model_path or model
    served = served_model_name

    if wsl:
        cmd = [
            sys.executable, "-m", "src.runtime._vllm_serve_wsl",
            "--model", load_model,
            "--port", str(port),
            "--max-model-len", str(max_model_len),
            "--gpu-memory-utilization", str(gpu_util),
            "--enforce-eager",
            "--enable-prompt-tokens-details",
            "--served-model-name", served,
        ]
    else:
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", load_model,
            "--port", str(port),
            "--max-model-len", str(max_model_len),
            "--gpu-memory-utilization", str(gpu_util),
            "--enforce-eager",
            "--enable-prompt-tokens-details",
            "--served-model-name", served,
        ]
    if num_gpu_blocks_override is not None:
        if num_gpu_blocks_override <= 0:
            raise ValueError("num_gpu_blocks_override must be positive")
        cmd.extend(
            ["--num-gpu-blocks-override", str(num_gpu_blocks_override)]
        )
    if kv_cache_dtype:
        cmd.extend(["--kv-cache-dtype", kv_cache_dtype])
    if block_size is not None:
        cmd.extend(["--block-size", str(int(block_size))])
    cmd.extend(["--max-num-seqs", str(max_num_seqs)])
    if disable_chunked_prefill:
        cmd.append("--no-enable-chunked-prefill")
    if enable_request_id_headers:
        cmd.append("--enable-request-id-headers")
    if diagnostic_attention_backend:
        cmd.extend(["--attention-backend", diagnostic_attention_backend])

    if connector_mode == "saver-offload":
        # vLLM's native prefix lifecycle drives external offload lookup. APC
        # counters remain separate from SAVER physical-hit telemetry.
        cmd.extend(["--enable-prefix-caching"])
        # SSD enabled by default — this is the full 3-tier system
        cpu_bytes = int(lmcache_cpu_gb * 1024 ** 3)
        if (
            saver_same_boundary_diagnostic is not None
            and saver_capacity_boundary_diagnostic is not None
        ):
            raise ValueError("SAVER diagnostic connector modes are mutually exclusive")
        if (
            saver_policy_mode not in {None, ""}
            and (
                saver_same_boundary_diagnostic is not None
                or saver_capacity_boundary_diagnostic is not None
            )
        ):
            raise ValueError(
                "SAVER physical diagnostics own policy_mode=lru and reject "
                "--saver-policy-mode"
            )
        if saver_same_boundary_diagnostic is not None:
            connector_name = _SAVER_SAME_BOUNDARY_CONNECTOR_NAME
            connector_module = _SAVER_SAME_BOUNDARY_CONNECTOR_MODULE
        elif saver_capacity_boundary_diagnostic is not None:
            connector_name = _SAVER_CAPACITY_CONNECTOR_NAME
            connector_module = _SAVER_CAPACITY_CONNECTOR_MODULE
        else:
            connector_name = "OffloadingConnector"
            connector_module = (
                "vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector"
            )
        root = Path(runtime_root or "tmp/saver_runtime/manual")
        effective_mlt_mode = "on" if enable_mlt else mlt_mode
        if ablation == "no_mlt":
            effective_mlt_mode = "off"
        effective_backing_mode = saver_backing_mode or (
            "eager" if saver_ssd_root else "deferred"
        )
        effective_store_admission_mode = saver_store_admission_mode or (
            "all" if saver_ssd_root or ablation == "no_admission" else "adaptive"
        )
        effective_persistence_mode = "restart" if saver_ssd_root else "run"
        effective_store_frontier_growth_factor = (
            _effective_store_frontier_growth_factor(
                saver_store_frontier_growth_factor,
                persistence_mode=effective_persistence_mode,
                store_admission_mode=effective_store_admission_mode,
                backing_mode=effective_backing_mode,
            )
        )
        effective_store_frontier_mode = _store_frontier_mode(
            effective_store_admission_mode,
            effective_store_frontier_growth_factor,
        )
        effective_metrics_mode = metrics_mode or (
            "diagnostic" if saver_ssd_root else "summary"
        )
        ghost_clock_config = _saver_ghost_clock_config(
            connector_mode=connector_mode,
            ablation=ablation,
            metrics_mode=effective_metrics_mode,
            saver_ghost_clock_mode=saver_ghost_clock_mode,
            saver_ghost_clock_ab=saver_ghost_clock_ab,
            saver_policy_mode=saver_policy_mode,
        )
        extra_cfg = {
            "spec_name": "SAVEROffloadingSpec",
            "spec_module_path": "src.integration.vllm.offloading.spec",
            "cpu_bytes_to_use": cpu_bytes,
            "ssd_bytes_to_use": int(
                (saver_ssd_gb * 1024 ** 3)
                if saver_ssd_gb is not None
                else cpu_bytes * 2
            ),
            "ssd_root": str(Path(saver_ssd_root) if saver_ssd_root else root / "ssd"),
            "ssd_persistence_mode": "restart" if saver_ssd_root else "run",
            "ssd_backing_mode": effective_backing_mode,
            "store_admission_mode": effective_store_admission_mode,
            "store_frontier_mode": effective_store_frontier_mode,
            "store_frontier_growth_factor": int(
                effective_store_frontier_growth_factor
            ),
            "ssd_backing_max_active_requests": int(
                saver_backing_max_active_requests
            ),
            "ssd_backing_max_inflight_jobs": int(
                saver_backing_max_inflight_jobs
            ),
            "promotion_max_owners": int(promotion_max_owners),
            "promotion_reserve_ratio": float(promotion_reserve_ratio),
            "promotion_queue_hard_timeout_s": float(
                promotion_queue_hard_timeout_s
            ),
            "promotion_queue_safety_factor": float(
                promotion_queue_safety_factor
            ),
            "promotion_max_waiters": int(promotion_max_waiters),
            "mlt_mode": effective_mlt_mode,
            "native_cpu_ops": native_cpu_ops,
            "mlt_staging_pool_bytes": int(mlt_staging_pool_mb * 1024 ** 2),
            "eviction_policy": "lru",
            "policy_mode": _effective_policy_mode(
                connector_mode, ablation, saver_policy_mode
            ),
            "admission_enabled": ablation != "no_admission",
            "metrics_dir": str(root / "metrics"),
            "metrics_run_id": root.name,
            "metrics_mode": effective_metrics_mode,
            **ghost_clock_config,
            "ssd_fault_mode": saver_ssd_fault_mode,
        }
        if saver_model_fingerprint:
            extra_cfg["model_fingerprint"] = saver_model_fingerprint
        if saver_store_probation_tokens is not None:
            extra_cfg["store_probation_tokens"] = int(
                saver_store_probation_tokens
            )
        if saver_same_boundary_diagnostic is not None:
            required_diagnostic_fields = {
                "diagnostic_gate_mode",
                "diagnostic_probe_nonce",
                "diagnostic_pair_nonce",
                "diagnostic_pair_index",
                "diagnostic_expected_gpu_local_tokens",
            }
            missing_diagnostic_fields = required_diagnostic_fields.difference(
                saver_same_boundary_diagnostic
            )
            if missing_diagnostic_fields:
                raise ValueError(
                    "saver same-boundary diagnostic config missing: "
                    + ", ".join(sorted(missing_diagnostic_fields))
                )
            extra_cfg.update(saver_same_boundary_diagnostic)
            # This probe validates the physical data path, not SAVER's victim
            # ranking benefit. A deterministic LRU selector makes displacement
            # reproducible while retaining the same connector, tiers, receipts
            # and transfer implementation.
            extra_cfg["policy_mode"] = "lru"
        if saver_capacity_boundary_diagnostic is not None:
            required_capacity_fields = {
                "diagnostic_gate_mode",
                "capacity_run_nonce",
            }
            if set(saver_capacity_boundary_diagnostic) != required_capacity_fields:
                raise ValueError(
                    "saver capacity-boundary diagnostic config must contain "
                    "exactly diagnostic_gate_mode and capacity_run_nonce"
                )
            if (
                saver_capacity_boundary_diagnostic["diagnostic_gate_mode"]
                != "capacity-boundary-v1"
            ):
                raise ValueError("unsupported SAVER capacity-boundary gate mode")
            if not str(saver_capacity_boundary_diagnostic["capacity_run_nonce"]):
                raise ValueError("SAVER capacity-boundary run nonce is missing")
            extra_cfg.update(saver_capacity_boundary_diagnostic)
            # Qualification uses an eager complete CPU+SSD copy.  The spec
            # independently validates this flag against the effective modes
            # before it reaches the policy coordinator.
            extra_cfg["diagnostic_force_ssd_backing"] = True
        kv_config = {
            "kv_connector": connector_name,
            "kv_connector_module_path": connector_module,
            "kv_role": "kv_both",
            "kv_connector_extra_config": extra_cfg,
        }
    elif connector_mode == "vllm-cpu-offload":
        # Upstream vLLM OffloadingConnector + CPUOffloadingSpec baseline.
        # This isolates SAVER's manager/spec from the shared connector lifecycle.
        cmd.extend(["--enable-prefix-caching"])
        kv_config = {
            "kv_connector": "OffloadingConnector",
            "kv_connector_module_path": (
                "vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector"
            ),
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "spec_name": "CPUOffloadingSpec",
                "spec_module_path": "vllm.v1.kv_offload.cpu.spec",
                "cpu_bytes_to_use": int(lmcache_cpu_gb * 1024 ** 3),
                "eviction_policy": "lru",
            },
        }
    elif connector_mode == "lmcache-cpu":
        # Enable prefix caching for cached_tokens tracking in API responses
        cmd.extend(["--enable-prefix-caching"])
        lmcache_metrics_port = port + 1000
        kv_config = {
            "kv_connector": "LMCacheConnectorV1Dynamic",
            "kv_connector_module_path": "lmcache.integration.vllm.lmcache_connector_v1",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "lmcache.local_cpu": True,
                "lmcache.max_local_cpu_size": lmcache_cpu_gb,
                "lmcache.save_decode_cache": True,
                "lmcache.chunk_size": 64,
                "lmcache.internal_api_server_enabled": True,
                "lmcache.internal_api_server_host": "127.0.0.1",
                "lmcache.internal_api_server_port_start": lmcache_metrics_port,
            },
        }
    elif connector_mode == "apc":
        # vLLM APC only — no external connector
        cmd.extend(["--enable-prefix-caching"])
        return cmd
    elif connector_mode == "native":
        # Pure vLLM without APC or an external connector.
        # vLLM releases may default APC on, so absence of the positive flag is
        # not a stable no-cache baseline contract.
        cmd.extend(["--no-enable-prefix-caching"])
        return cmd
    else:
        raise ValueError(f"Unknown connector_mode: {connector_mode}")

    cmd.extend(["--kv-transfer-config", json.dumps(kv_config)])
    return cmd


def _start_server(args: argparse.Namespace) -> subprocess.Popen:
    _cleanup_gpu()  # kill zombie vLLM processes before starting
    cfg = getattr(args, '_cfg', {})
    saver_params = cfg.get("saver_params", {})
    model_params_yaml = cfg.get("model_params", {})
    model_path = _resolve_model_path(args)
    served_model_name = _served_model_name(args)
    mp = _model_params(args.model, model_params_yaml, model_path=model_path)
    # Trace diagnostics size pressure after startup, outside
    # ``_run_single_config``. Publish the served-model geometry here so both
    # entry paths use the same authoritative KV block size.
    set_model_params(args.model, mp)
    args._resolved_model_params = dict(mp)
    if (
        bool(getattr(args, "service_gate_evidence", False))
        and getattr(args, "workload", None) == "partial_prefix"
    ):
        _configure_partial_prefix_cpu_pool(
            args, _partial_prefix_service_kv_geometry(model_path)
        )
    if bool(getattr(args, "capacity_boundary_diagnostic", False)):
        capacity_budget = _configure_capacity_boundary_cpu_pool(
            args, _partial_prefix_service_kv_geometry(model_path)
        )
        server_contract = getattr(
            args, "_saver_capacity_boundary_server_contract", None
        )
        if not isinstance(capacity_budget, dict) or not isinstance(
            server_contract, dict
        ):
            raise ValueError("capacity-boundary CPU/server contract is unavailable")
        server_contract["cpu_pool"] = dict(capacity_budget)
        server_contract["diagnostic_force_ssd_backing"] = True
    run_id = f"{time.time_ns()}-p{os.getpid()}-port{args.port}"
    runtime_parent = Path(
        getattr(args, "runtime_parent", None)
        or (_REPO_ROOT / "tmp" / "saver_runtime")
    ).expanduser().resolve()
    runtime_root = runtime_parent / run_id
    runtime_root.mkdir(parents=True, exist_ok=True)
    args._runtime_root = str(runtime_root)
    server_python_hash_seed = os.environ.get("PYTHONHASHSEED") or "0"
    _capture_environment(
        runtime_root,
        run_id=run_id,
        model=str(args.model),
        server_python_hash_seed=server_python_hash_seed,
    )
    effective_store_admission_mode = (
        "all"
        if bool(
            getattr(args, "require_offload_roundtrip", False)
            or getattr(args, "require_mlt_roundtrip", False)
        )
        else getattr(args, "saver_store_admission_mode", None)
    )
    args._saver_store_probation_block_tokens = (
        int(getattr(args, "service_gate_block_tokens", 16))
        if (
            bool(getattr(args, "service_gate_evidence", False))
            or bool(getattr(args, "capacity_boundary_diagnostic", False))
            or (
                bool(getattr(args, "trace_pair_diagnostic", False))
                and getattr(args, "trace_pair_diagnostic_mode", "cross-boundary")
                == "saver-same-boundary"
            )
        )
        else 16
    )
    cmd = _build_server_cmd(
        model=args.model,
        model_path=model_path,
        served_model_name=served_model_name,
        port=args.port,
        max_model_len=args.max_model_len,
        gpu_util=args.gpu_memory_utilization,
        num_gpu_blocks_override=getattr(
            args, "num_gpu_blocks_override", None
        ),
        max_num_seqs=args.max_num_seqs,
        connector_mode=args.connector_mode,
        lmcache_cpu_gb=args.lmcache_cpu_gb,
        wsl=args.wsl,
        enable_prefix_caching=args.enable_prefix_caching,
        ablation=getattr(args, 'ablation', ''),
        saver_params=saver_params,
        model_params=mp,
        runtime_root=str(runtime_root),
        enable_mlt=bool(getattr(args, "enable_mlt", False)),
        mlt_mode=str(getattr(args, "mlt_mode", "auto")),
        native_cpu_ops=str(getattr(args, "native_cpu_ops", "auto")),
        disable_chunked_prefill=bool(
            getattr(args, "disable_chunked_prefill", False)
        ),
        enable_request_id_headers=bool(
            getattr(args, "trace_pair_diagnostic", False)
            or getattr(args, "enable_request_id_headers", False)
            or getattr(args, "service_gate_evidence", False)
            or getattr(args, "capacity_boundary_diagnostic", False)
        ),
        diagnostic_attention_backend=(
            str(getattr(args, "diagnostic_attention_backend", "") or "")
            if bool(getattr(args, "trace_pair_diagnostic", False))
            else None
        ),
        mlt_staging_pool_mb=float(
            getattr(args, "mlt_staging_pool_mb", 64.0)
        ),
        saver_ssd_gb=getattr(args, "saver_ssd_gb", None),
        saver_ssd_root=getattr(args, "saver_ssd_root", None),
        saver_model_fingerprint=getattr(args, "saver_model_fingerprint", None),
        saver_ssd_fault_mode=getattr(args, "saver_ssd_fault_mode", "none"),
        saver_backing_mode=getattr(args, "saver_backing_mode", None),
        saver_store_admission_mode=effective_store_admission_mode,
        saver_store_probation_tokens=getattr(
            args, "saver_store_probation_tokens", None
        ),
        saver_store_frontier_growth_factor=getattr(
            args, "saver_store_frontier_growth_factor", None
        ),
        saver_backing_max_active_requests=int(
            getattr(args, "saver_backing_max_active_requests", 0)
        ),
        saver_backing_max_inflight_jobs=int(
            getattr(args, "saver_backing_max_inflight_jobs", 1)
        ),
        promotion_max_owners=int(getattr(args, "promotion_max_owners", 2)),
        promotion_reserve_ratio=float(
            getattr(args, "promotion_reserve_ratio", 1.0)
        ),
        promotion_queue_hard_timeout_s=float(
            getattr(args, "promotion_queue_hard_timeout_s", 1.0)
        ),
        promotion_queue_safety_factor=float(
            getattr(args, "promotion_queue_safety_factor", 2.0)
        ),
        promotion_max_waiters=int(getattr(args, "promotion_max_waiters", 64)),
        metrics_mode=getattr(args, "metrics_mode", None),
        saver_ghost_clock_mode=getattr(
            args, "saver_ghost_clock_mode", "scheduler"
        ),
        saver_ghost_clock_ab=getattr(args, "saver_ghost_clock_ab", False),
        saver_policy_mode=getattr(args, "saver_policy_mode", None),
        kv_cache_dtype=getattr(args, "kv_cache_dtype", None),
        block_size=(
            int(getattr(args, "service_gate_block_tokens", 16))
            if (
                bool(getattr(args, "service_gate_evidence", False))
                or bool(getattr(args, "capacity_boundary_diagnostic", False))
                or (
                    bool(getattr(args, "trace_pair_diagnostic", False))
                    and getattr(args, "trace_pair_diagnostic_mode", "cross-boundary")
                    == "saver-same-boundary"
                )
            )
            else None
        ),
        saver_same_boundary_diagnostic=getattr(
            args, "_saver_same_boundary_diagnostic_config", None
        ),
        saver_capacity_boundary_diagnostic=getattr(
            args, "_saver_capacity_boundary_diagnostic_config", None
        ),
    )
    args._saver_store_admission_mode = effective_store_admission_mode or (
        "all"
        if getattr(args, "saver_ssd_root", None)
        or getattr(args, "ablation", None) == "no_admission"
        else "adaptive"
    )
    effective_backing_mode = str(
        getattr(args, "saver_backing_mode", None)
        or ("eager" if getattr(args, "saver_ssd_root", None) else "deferred")
    ).lower()
    args._saver_store_frontier_growth_factor = (
        _effective_store_frontier_growth_factor(
            getattr(args, "saver_store_frontier_growth_factor", None),
            persistence_mode=(
                "restart" if getattr(args, "saver_ssd_root", None) else "run"
            ),
            store_admission_mode=args._saver_store_admission_mode,
            backing_mode=effective_backing_mode,
        )
    )
    args._saver_store_frontier_mode = _store_frontier_mode(
        args._saver_store_admission_mode,
        args._saver_store_frontier_growth_factor,
    )
    print(f"[bench] Model: id={args.model} load={model_path} served={served_model_name}", flush=True)
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = server_python_hash_seed
    env["PYTHONPATH"] = str(_REPO_ROOT)
    # AutoDL is in China — huggingface.co blocked by GFW, use domestic mirror.
    # Server subprocess inherits its own env; must set explicitly.
    env["HF_ENDPOINT"] = "https://hf-mirror.com"
    # Override HF cache path — system may have root-owned default
    _hf_cache = str(_REPO_ROOT / ".hf_cache")
    if os.path.isdir(_hf_cache):
        env["HF_HOME"] = _hf_cache
        env["HUGGINGFACE_HUB_CACHE"] = os.path.join(_hf_cache, "hub")
    env.pop("VLLM_ENABLE_V1_MULTIPROCESSING", None)
    if args.connector_mode == "saver-offload":
        metrics_path = runtime_root / "metrics"
        metrics_path.mkdir(parents=True, exist_ok=True)
    else:
        metrics_path = _REPO_ROOT / "tmp" / "saver_metrics" / "runs" / f"{run_id}.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.unlink(missing_ok=True)
    args._metrics_run_id = run_id
    args._metrics_path = str(metrics_path)
    env["SAVER_RUN_ID"] = run_id
    env["SAVER_METRICS_PATH"] = str(metrics_path)
    try:
        env["SAVER_GIT_COMMIT"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True
        ).strip()
        env["SAVER_GIT_DIRTY"] = "1" if subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=_REPO_ROOT, text=True
        ).strip() else "0"
    except (OSError, subprocess.CalledProcessError):
        env["SAVER_GIT_COMMIT"] = ""
        env["SAVER_GIT_DIRTY"] = "1"
    args._git_commit = env["SAVER_GIT_COMMIT"]
    args._git_dirty = env["SAVER_GIT_DIRTY"] == "1"
    env["SAVER_MODEL_ID"] = str(args.model)
    env["SAVER_SERVER_PORT"] = str(args.port)
    if args.wsl:
        env.setdefault("VLLM_HOST_IP", "127.0.0.1")
        env.setdefault("GLOO_SOCKET_IFNAME", "lo")
        env.setdefault("NCCL_SOCKET_IFNAME", "lo")
    (runtime_root / "command.json").write_text(json.dumps({
        "schema_version": 2,
        "runner_argv": sys.argv,
        "server_argv": cmd,
        "argv": cmd,
        "server_environment": {
            "PYTHONHASHSEED": env["PYTHONHASHSEED"],
            "VLLM_ENABLE_V1_MULTIPROCESSING": env.get(
                "VLLM_ENABLE_V1_MULTIPROCESSING"
            ),
        },
        "connector_mode": args.connector_mode,
        "workload": getattr(args, "workload", None),
        "enable_mlt": bool(getattr(args, "enable_mlt", False)),
        "mlt_mode": str(getattr(args, "mlt_mode", "auto")),
        "native_cpu_ops": str(getattr(args, "native_cpu_ops", "auto")),
        "mlt_staging_pool_mb": float(
            getattr(args, "mlt_staging_pool_mb", 64.0)
        ),
        "require_offload_roundtrip": bool(
            getattr(args, "require_offload_roundtrip", False)
        ),
        "require_mlt_roundtrip": bool(
            getattr(args, "require_mlt_roundtrip", False)
        ),
        "trace_pair_diagnostic": bool(
            getattr(args, "trace_pair_diagnostic", False)
        ),
        "trace_pair_diagnostic_mode": getattr(
            args, "trace_pair_diagnostic_mode", "cross-boundary"
        ),
        "saver_same_boundary_server_contract": getattr(
            args, "_saver_same_boundary_server_contract", None
        ),
        "saver_capacity_boundary_server_contract": getattr(
            args, "_saver_capacity_boundary_server_contract", None
        ),
        "service_gate_evidence": bool(
            getattr(args, "service_gate_evidence", False)
        ),
        "ablation": getattr(args, "ablation", None),
        "saver_ghost_clock": _single_result_policy_config(args),
        "saver_store_probation": _single_result_store_probation_config(args),
        "saver_store_frontier": _single_result_store_frontier_config(args),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    server_log_path = runtime_root / "server.log"
    server_log_file = server_log_path.open("w", encoding="utf-8", buffering=1)
    shm_before = set(_SHM_ROOT.glob(f"{_OFFLOAD_MMAP_PREFIX}*.mmap"))
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=env, cwd=str(_REPO_ROOT),
        start_new_session=True,  # process group for clean teardown (process-group)
    )
    proc._saver_shm_before = shm_before
    proc._saver_server_log_path = str(server_log_path)
    proc._saver_mmap_cleanup_marker = str(
        runtime_root / "shared_mmap_cleanup.json"
    )
    try:
        _register_owned_server(proc, port=args.port)
    except BaseException:
        _abort_fresh_unregistered_server(proc, expected_command=cmd)
        server_log_file.close()
        raise
    t0 = time.perf_counter()
    startup_detected = False
    server_log: list[str] = []
    while time.perf_counter() - t0 < 180:
        line = proc.stdout.readline()
        server_log.append(line)
        server_log_file.write(line)
        # Capture vLLM errors for diagnosis
        if "ERROR" in line or "Traceback" in line or "Exception" in line or "HTTP 500" in line:
            print(f"  [srv] {line.rstrip()[-200:]}", flush=True)
        if not line:
            rc = proc.poll()
            if rc is not None:
                # Server died — dump last 10 lines for diagnosis
                print(f"[bench] Server early exit (rc={rc}) — last 10 lines:", flush=True)
                for l in server_log[-10:]:
                    print(f"  {l.rstrip()[:200]}", flush=True)
                remaining = proc.stdout.read() if proc.stdout else ""
                if remaining:
                    server_log_file.write(remaining)
                server_log_file.close()
                # Check GPU state for diagnostics
                gpu_free = "?"
                try:
                    import subprocess as _sp
                    r = _sp.run(["/usr/bin/nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=5)
                    gpu_free = f"{r.stdout.strip()}MiB"
                except Exception:
                    pass
                _terminate_owned_server(proc)
                raise RuntimeError(
                    f"Server exited rc={rc} after {time.perf_counter()-t0:.0f}s. "
                    f"GPU free: {gpu_free}. "
                    f"Last output: {remaining[-500:]}"
                )
            continue
        if "Application startup complete" in line:
            startup_detected = True
            print(f"[bench] Server startup log detected ({time.perf_counter()-t0:.0f}s), waiting for HTTP...", flush=True)
            break

    if not startup_detected:
        server_log_file.close()
        _terminate_owned_server(proc)
        raise RuntimeError("Server startup timed out — no 'Application startup complete' in 180s")

    # Drain server stdout in background to prevent pipe-buffer deadlock.
    # MUST start BEFORE the HTTP readiness loop: vLLM may continue writing
    # engine logs (especially from the EngineCore child process). If the
    # 64 KB pipe buffer fills during the up-to-120s HTTP wait, the server
    # blocks on write and never becomes ready.
    import threading
    def _drain_stdout():
        try:
            for line in proc.stdout:
                server_log_file.write(line)
        except Exception:
            pass
        finally:
            server_log_file.close()
    t = threading.Thread(target=_drain_stdout, daemon=True, name="srv-stdout-drain")
    t.start()
    proc._saver_stdout_drain_thread = t

    # Wait for actual HTTP readiness (health check with retry)
    import urllib.request
    http_ready = False
    retry_deadline = time.perf_counter() + 120  # 2 min max for HTTP
    while time.perf_counter() < retry_deadline:
        try:
            resp = urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2)
            if resp.status == 200:
                http_ready = True
                break
        except Exception:
            pass
        time.sleep(1)
    if not http_ready:
        _terminate_owned_server(proc)
        t.join(timeout=2)
        raise RuntimeError(f"Server HTTP not ready within 120s after startup log")
    startup_s = time.perf_counter() - t0
    print(f"[bench] Server HTTP ready ({startup_s:.0f}s)", flush=True)
    args._server_startup_s = startup_s
    args._server_pid = proc.pid
    args._server_log_path = str(server_log_path)
    args._discovered_num_gpu_blocks = _extract_num_gpu_blocks(server_log)
    workload_gpu_blocks = getattr(args, "workload_gpu_blocks", None)
    args._num_gpu_blocks = (
        workload_gpu_blocks
        if workload_gpu_blocks is not None
        else args._discovered_num_gpu_blocks
    )
    capability_path = runtime_root / "runtime_capability.json"
    capability_path.write_text(json.dumps({
        "run_id": run_id,
        "server_pid": proc.pid,
        "num_gpu_blocks": args._discovered_num_gpu_blocks,
        "workload_gpu_blocks": args._num_gpu_blocks,
        "server_log": str(server_log_path),
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "model": args.model,
    }, indent=2), encoding="utf-8")
    return proc


# ═══════════════════════════════════════════════════════════════════
# Request sending (streaming, with TTFT collection)
# ═══════════════════════════════════════════════════════════════════

async def _send_request(
    session: aiohttp.ClientSession,
    base_url: str,
    prompt: str | list[int],
    max_tokens: int,
    model: str,
    kv_transfer_params: dict[str, Any] | None = None,
    request_id: str | None = None,
    ignore_eos: bool = False,
) -> dict[str, Any]:
    payload = {
        "model": model, "prompt": prompt,
        "max_tokens": max_tokens, "temperature": 0,
        "stream": True, "stream_options": {"include_usage": True},
    }
    if kv_transfer_params:
        payload["kv_transfer_params"] = dict(kv_transfer_params)
    if ignore_eos:
        payload["ignore_eos"] = True
    ttft = 0.0; e2el = 0.0; tokens: list[str] = []
    cached = 0; ptoks = 0; completion_tokens = 0
    t_start = time.perf_counter()
    request_headers = {"x-request-id": request_id} if request_id else None
    response_request_id: str | None = None
    try:
        async with session.post(
            f"{base_url}/v1/completions", json=payload, headers=request_headers
        ) as r:
            response_request_id = r.headers.get("x-request-id")
            if r.status != 200:
                return {
                    "success": False,
                    "error": f"HTTP {r.status}",
                    "http_status": r.status,
                    "request_id": request_id,
                    "response_request_id": response_request_id,
                    "request_id_match": (
                        response_request_id == request_id
                        if request_id is not None else None
                    ),
                }
            if request_id is not None and response_request_id != request_id:
                return {
                    "success": False,
                    "error": (
                        "x-request-id response mismatch: "
                        f"sent={request_id!r} received={response_request_id!r}"
                    ),
                    "http_status": r.status,
                    "request_id": request_id,
                    "response_request_id": response_request_id,
                    "request_id_match": False,
                }
            async for line in r.content:
                l = line.decode().strip()
                if not l.startswith("data: "): continue
                d = l[6:]
                if d == "[DONE]": continue
                try:
                    chunk = json.loads(d)
                    choices = chunk.get("choices", [])
                    if choices:
                        text = choices[0].get("text", "")
                        if text:
                            if not tokens: ttft = time.perf_counter() - t_start
                            tokens.append(text)
                    usage = chunk.get("usage")
                    if usage:
                        ptoks = max(ptoks, usage.get("prompt_tokens", 0))
                        completion_tokens = max(
                            completion_tokens, usage.get("completion_tokens", 0)
                        )
                        det = usage.get("prompt_tokens_details")
                        if det: cached = max(cached, det.get("cached_tokens", 0))
                except json.JSONDecodeError: pass
        e2el = time.perf_counter() - t_start
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "http_status": None,
            "request_id": request_id,
            "response_request_id": response_request_id,
            "request_id_match": (
                response_request_id == request_id if request_id is not None else None
            ),
        }
    output_text = "".join(tokens)
    completion_estimated = completion_tokens <= 0 and bool(output_text)
    if completion_estimated:
        # Usage is expected because include_usage=True. This fallback is
        # explicitly marked and counts text, never transport/SSE chunks.
        completion_tokens = max(1, (len(output_text) + 3) // 4)
    return {
        "success": True,
        "http_status": 200,
        "ttft_s": round(ttft, 4),
        "e2el_s": round(e2el, 4),
        "output_text": output_text,
        "output_tokens": completion_tokens,
        "output_tokens_estimated": completion_estimated,
        "prompt_tokens": ptoks,
        "cached_tokens": cached,
        "request_id": request_id,
        "response_request_id": response_request_id,
        "request_id_match": (
            response_request_id == request_id if request_id is not None else None
        ),
    }


async def _send_trace_pair_diagnostic_request(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    source_request_id: str,
    prompt: str,
    max_tokens: int,
    model: str,
    kv_transfer_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send one reproducible trace-pair diagnostic request.

    This intentionally does not share the normal benchmark request path: the
    diagnostic must retain its stable HTTP request ID and the complete SSE
    response for later byte-level review.  It records no benchmark metrics.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if kv_transfer_params is not None:
        if not isinstance(kv_transfer_params, dict):
            raise TypeError("diagnostic kv_transfer_params must be a dictionary")
        payload["kv_transfer_params"] = dict(kv_transfer_params)
    headers = {"x-request-id": source_request_id}
    raw_sse_bytes: list[bytes] = []
    response_request_id: str | None = None
    try:
        async with session.post(
            f"{base_url}/v1/completions", json=payload, headers=headers
        ) as response:
            response_request_id = response.headers.get("x-request-id")
            if response.status != 200:
                error_body = await response.read()
                return {
                    "success": False,
                    "source_request_id": source_request_id,
                    "request_payload": payload,
                    "request_headers": headers,
                    "response_status": response.status,
                    "response_request_id": response_request_id,
                    **_trace_pair_sse_evidence(error_body),
                    **_trace_pair_output_evidence(None),
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                    "error": f"HTTP {response.status}",
                }
            async for raw_line in response.content:
                raw_sse_bytes.append(raw_line)
    except Exception as exc:
        raw_payload = b"".join(raw_sse_bytes)
        return {
            "success": False,
            "source_request_id": source_request_id,
            "request_payload": payload,
            "request_headers": headers,
            "response_status": None,
            "response_request_id": None,
            **_trace_pair_sse_evidence(raw_payload),
            **_trace_pair_output_evidence(None),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }

    raw_payload = b"".join(raw_sse_bytes)
    try:
        sse = _parse_trace_pair_sse_bytes(raw_payload)
    except ValueError as exc:
        return {
            "success": False,
            "source_request_id": source_request_id,
            "request_payload": payload,
            "request_headers": headers,
            "response_status": 200,
            "response_request_id": response_request_id,
            **_trace_pair_sse_evidence(raw_payload),
            **_trace_pair_output_evidence(None),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "sse_parse_errors": [str(exc)],
            "error": str(exc),
        }
    return {
        "success": True,
        "source_request_id": source_request_id,
        "request_payload": payload,
        "request_headers": headers,
        "response_status": 200,
        "response_request_id": response_request_id,
        **_trace_pair_sse_evidence(raw_payload),
        **_trace_pair_output_evidence(sse["output_text"]),
        "prompt_tokens": sse["prompt_tokens"],
        "completion_tokens": sse["completion_tokens"],
        "cached_tokens": sse["cached_tokens"],
        "sse_parse_errors": [],
        "error": None,
    }


def _trace_pair_output_evidence(output_text: str | None) -> dict[str, Any]:
    """Return byte-exact output evidence without treating text as transport data."""
    if not isinstance(output_text, str):
        return {
            "output_text": output_text,
            "output_sha256": None,
            "output_utf8_bytes_length": None,
        }
    output_bytes = output_text.encode("utf-8")
    return {
        "output_text": output_text,
        "output_sha256": hashlib.sha256(output_bytes).hexdigest(),
        "output_utf8_bytes_length": len(output_bytes),
    }


def _trace_pair_sse_evidence(raw_payload: bytes) -> dict[str, Any]:
    """Preserve raw SSE bytes as reviewable text plus lossless evidence."""
    return {
        "raw_sse": raw_payload.decode("utf-8", errors="replace"),
        "raw_sse_bytes_sha256": hashlib.sha256(raw_payload).hexdigest(),
        "raw_sse_bytes_base64": base64.b64encode(raw_payload).decode("ascii"),
        "raw_sse_bytes_length": len(raw_payload),
    }


def _parse_trace_pair_sse_bytes(raw_payload: bytes) -> dict[str, Any]:
    """Strictly reconstruct one completion response from its raw SSE bytes."""
    try:
        text = raw_payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("invalid UTF-8 SSE payload") from exc

    output_parts: list[str] = []
    usage_values: tuple[int, int, int] | None = None
    done_seen = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not line.startswith("data:"):
            raise ValueError("invalid SSE frame without data payload")
        data = line[5:].lstrip()
        if not data:
            raise ValueError("empty SSE data payload")
        if done_seen:
            raise ValueError("SSE data follows [DONE] frame")
        if data == "[DONE]":
            done_seen = True
            continue
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid SSE JSON: {exc.msg}") from exc
        if not isinstance(chunk, dict):
            raise ValueError("SSE JSON frame must be an object")
        choices = chunk.get("choices", [])
        if not isinstance(choices, list):
            raise ValueError("SSE choices must be a list")
        for choice in choices:
            if not isinstance(choice, dict):
                raise ValueError("SSE choice must be an object")
            choice_text = choice.get("text", "")
            if not isinstance(choice_text, str):
                raise ValueError("SSE choice text must be a string")
            output_parts.append(choice_text)
        if "usage" not in chunk:
            continue
        if usage_values is not None:
            raise ValueError("duplicate SSE usage frame")
        usage = chunk["usage"]
        if not isinstance(usage, dict):
            raise ValueError("SSE usage must be an object")
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        if "prompt_tokens_details" not in usage:
            # vLLM omits details for cold/full-prefill responses.  The sender
            # has always interpreted that shape as a verified zero boundary.
            cached_tokens = 0
        else:
            details = usage["prompt_tokens_details"]
            if not isinstance(details, dict):
                raise ValueError("SSE prompt_tokens_details must be an object")
            cached_tokens = details.get("cached_tokens")
        if not (
            _is_strict_int(prompt_tokens)
            and _is_strict_int(completion_tokens)
            and _is_strict_int(cached_tokens)
        ):
            raise ValueError("SSE usage counters must be nonnegative integers")
        usage_values = (prompt_tokens, completion_tokens, cached_tokens)
    if not done_seen:
        raise ValueError("missing SSE [DONE] frame")
    if usage_values is None:
        raise ValueError("missing SSE usage frame")
    prompt_tokens, completion_tokens, cached_tokens = usage_values
    return {
        "text": text,
        "output_text": "".join(output_parts),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
    }


def _load_trace_pair_diagnostic_rows(
    trace_path: str,
    request_ids: list[str] | tuple[str, ...],
) -> tuple[list[dict[str, Any]], dict[str, Any], Path]:
    """Load two ordered exact-validation pairs from a versioned trace bundle."""
    selected_ids = [str(request_id) for request_id in request_ids]
    if len(selected_ids) != 4:
        raise ValueError("trace-pair diagnostic requires exactly four request IDs")
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError("trace-pair diagnostic request IDs must be unique")
    resolved_path = Path(trace_path).expanduser().resolve()
    requests, manifest = load_trace(resolved_path)
    by_id = {str(request["request_id"]): request for request in requests}
    missing = [request_id for request_id in selected_ids if request_id not in by_id]
    if missing:
        raise ValueError(
            "trace-pair diagnostic request IDs missing from trace: "
            + ", ".join(missing)
        )
    selected = [by_id[request_id] for request_id in selected_ids]
    for pair_index in range(0, 4, 2):
        first, repeat = selected[pair_index : pair_index + 2]
        pair_number = pair_index // 2 + 1
        if str(first.get("prompt", "")) != str(repeat.get("prompt", "")):
            raise ValueError(
                f"trace-pair diagnostic pair {pair_number} prompts are not byte-identical"
            )
        if not first.get("prompt"):
            raise ValueError(f"trace-pair diagnostic pair {pair_number} has an empty prompt")
        if int(first.get("output_tokens", 0) or 0) <= 0 or int(
            repeat.get("output_tokens", 0) or 0
        ) <= 0:
            raise ValueError(
                f"trace-pair diagnostic pair {pair_number} has invalid output_tokens"
            )
        if int(first["output_tokens"]) != int(repeat["output_tokens"]):
            raise ValueError(
                f"trace-pair diagnostic pair {pair_number} has different output_tokens"
            )
        if first.get("validation_group") != repeat.get("validation_group"):
            raise ValueError(
                f"trace-pair diagnostic pair {pair_number} has different validation groups"
            )
        if (
            first.get("validation_role") != "first_observation"
            or repeat.get("validation_role") != "repeat_observation"
        ):
            raise ValueError(
                f"trace-pair diagnostic pair {pair_number} is not an ordered exact pair"
            )
    return selected, manifest, resolved_path


def _load_local_trace_tokenizer(model_path: str) -> Any:
    """Load the served tokenizer without permitting an implicit Hub download."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "saver-same-boundary requires transformers AutoTokenizer for "
            "local-only trace verification"
        ) from exc
    try:
        return AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    except Exception as exc:
        raise RuntimeError(
            "saver-same-boundary could not load the served tokenizer locally; "
            "refusing to download tokenizer evidence"
        ) from exc


def _trace_prompt_token_evidence(
    tokenizer: Any,
    request: dict[str, Any],
) -> dict[str, Any]:
    """Bind one selected request to its exact served-tokenizer prompt IDs."""
    request_id = str(request.get("request_id") or "")
    prompt = request.get("prompt")
    if not request_id or not isinstance(prompt, str) or not prompt:
        raise ValueError("same-boundary selected trace request lacks stable prompt identity")
    try:
        token_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    except Exception as exc:
        raise RuntimeError(
            "saver-same-boundary could not encode selected trace prompt"
        ) from exc
    if not token_ids or not all(
        _is_strict_int(token_id) for token_id in token_ids
    ):
        raise ValueError(
            "saver-same-boundary tokenizer returned invalid selected prompt token IDs"
        )
    expected_count = request.get("prompt_tokens")
    if not _is_strict_int(expected_count, minimum=1) or expected_count != len(token_ids):
        raise ValueError(
            "saver-same-boundary selected prompt token count disagrees with "
            f"runtime tokenizer: {request_id}"
        )
    return {
        "request_id": request_id,
        "token_count": len(token_ids),
        "token_ids_sha256": hashlib.sha256(
            json.dumps(token_ids, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


def _saver_same_boundary_json_sha256(value: Any) -> str:
    """Hash a JSON object deterministically for trace TOCTOU detection."""
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def _saver_same_boundary_trace_file_identity(trace_path: Path) -> dict[str, Any]:
    """Return exact on-disk identities for both files in a trace bundle."""
    manifest_path = trace_path.with_name("manifest.json")

    def _file_identity(path: Path) -> dict[str, Any]:
        stat = path.stat()
        return {
            "path": str(path),
            "bytes": stat.st_size,
            "sha256": sha256_file(path),
        }

    try:
        return {
            "trace": _file_identity(trace_path),
            "manifest": _file_identity(manifest_path),
        }
    except OSError as exc:
        raise ValueError(
            "saver-same-boundary could not fingerprint trace bundle files"
        ) from exc


def _saver_same_boundary_trace_snapshot(
    trace_path: Path,
    requests: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Capture file and parsed-object identities for one complete trace read."""
    return {
        "files": _saver_same_boundary_trace_file_identity(trace_path),
        "request_count": len(requests),
        "requests_sha256": _saver_same_boundary_json_sha256(requests),
        "manifest_object_sha256": _saver_same_boundary_json_sha256(manifest),
    }


def _verify_saver_same_boundary_trace_stability(
    args: argparse.Namespace,
    trace_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Reload and compare the complete trace bundle after server teardown."""
    expected = getattr(args, "_saver_same_boundary_trace_preflight", None)
    if not isinstance(expected, dict):
        raise ValueError("saver-same-boundary trace preflight identity is missing")
    before = _saver_same_boundary_trace_file_identity(trace_path)
    requests, manifest = load_trace(trace_path)
    after = _saver_same_boundary_trace_file_identity(trace_path)
    if before != after:
        raise ValueError("saver-same-boundary trace changed during final reload")
    observed = {
        "files": after,
        "request_count": len(requests),
        "requests_sha256": _saver_same_boundary_json_sha256(requests),
        "manifest_object_sha256": _saver_same_boundary_json_sha256(manifest),
    }
    if observed != expected:
        raise ValueError("saver-same-boundary trace changed after preflight")
    return requests, manifest, observed


def _preflight_saver_same_boundary_tokenizer(
    args: argparse.Namespace,
    prepared: tuple[list[dict[str, Any]], dict[str, Any], Path],
) -> None:
    """Verify the complete local trace before the SAVER probe starts serving."""
    if getattr(args, "trace_pair_diagnostic_mode", "cross-boundary") != (
        "saver-same-boundary"
    ):
        return
    selected, manifest, trace_path = prepared
    model_path = _resolve_model_path(args)
    tokenizer = _load_local_trace_tokenizer(model_path)
    # Reload the complete bundle: the selected four requests alone cannot prove
    # formal LCP, reuse eligibility, or v3 lineage against all prior requests.
    before = _saver_same_boundary_trace_file_identity(trace_path)
    complete_requests, complete_manifest = load_trace(trace_path)
    after = _saver_same_boundary_trace_file_identity(trace_path)
    if before != after:
        raise ValueError("saver-same-boundary trace changed during preflight reload")
    if complete_manifest != manifest:
        raise ValueError("saver-same-boundary trace manifest changed during preflight")
    verification = verify_formal_v2_token_lcp(
        complete_requests, complete_manifest, tokenizer
    )
    if (
        verification.get("verified") is not True
        or verification.get("source") != "runtime tokenizer recomputation"
        or verification.get("tokenizer") != complete_manifest.get("tokenizer")
    ):
        raise ValueError("saver-same-boundary runtime tokenizer verification failed")
    selected_evidence = [_trace_prompt_token_evidence(tokenizer, request) for request in selected]
    for pair_index in range(0, len(selected_evidence), 2):
        first, repeat = selected_evidence[pair_index : pair_index + 2]
        if (
            first["token_count"] != repeat["token_count"]
            or first["token_ids_sha256"] != repeat["token_ids_sha256"]
        ):
            raise ValueError(
                "saver-same-boundary selected exact pair token IDs disagree"
            )
    args._trace_token_lcp_verification = verification
    args._saver_same_boundary_tokenizer = tokenizer
    args._saver_same_boundary_selected_prompt_tokens = {
        item["request_id"]: item for item in selected_evidence
    }
    args._saver_same_boundary_trace_preflight = {
        "files": after,
        "request_count": len(complete_requests),
        "requests_sha256": _saver_same_boundary_json_sha256(complete_requests),
        "manifest_object_sha256": _saver_same_boundary_json_sha256(
            complete_manifest
        ),
    }


def _validate_trace_pair_diagnostic_results(
    records: list[dict[str, Any]],
    connector_mode: str,
    diagnostic_mode: str = "cross-boundary",
) -> dict[str, Any]:
    """Validate an isolated cache-boundary diagnostic without performance claims."""
    if diagnostic_mode not in {"cross-boundary", "same-boundary"}:
        raise ValueError("unsupported trace-pair diagnostic mode")
    expected_records = 4 if diagnostic_mode == "cross-boundary" else 6
    if len(records) != expected_records:
        raise ValueError(
            "trace-pair diagnostic must contain exactly "
            f"{expected_records} responses for {diagnostic_mode} mode"
        )
    pairs: list[dict[str, Any]] = []
    errors = [
        str(record.get("source_request_id", ""))
        for record in records
        if not record.get("success")
    ]
    response_request_id_mismatches = [
        str(record.get("source_request_id", ""))
        for record in records
        if not record.get("source_request_id")
        or not record.get("response_request_id")
        or record.get("response_request_id")
        != record.get("source_request_id")
    ]
    prompt_length_mismatches = [
        str(record.get("source_request_id", ""))
        for record in records
        if not record.get("success")
        or int(record.get("expected_prompt_tokens", 0) or 0) <= 0
        or int(record.get("prompt_tokens", -1) or -1)
        != int(record.get("expected_prompt_tokens", -1) or -1)
    ]
    output_length_mismatches = [
        str(record.get("source_request_id", ""))
        for record in records
        if not record.get("success")
        or int(record.get("expected_output_tokens", 0) or 0) <= 0
        or int(record.get("completion_tokens", -1) or -1)
        != int(record.get("expected_output_tokens", -1) or -1)
    ]
    if diagnostic_mode == "cross-boundary":
        for pair_index in range(0, 4, 2):
            first, repeat = records[pair_index : pair_index + 2]
            exact = bool(first.get("success")) and bool(repeat.get("success")) and (
                first.get("output_text") == repeat.get("output_text")
            )
            pairs.append(
                {
                    "pair_index": pair_index // 2,
                    "first_request_id": first.get("source_request_id"),
                    "repeat_request_id": repeat.get("source_request_id"),
                    "strict_output_match": exact,
                    "first_output_sha256": first.get("output_sha256"),
                    "repeat_output_sha256": repeat.get("output_sha256"),
                    "first_cached_tokens": int(first.get("cached_tokens", 0) or 0),
                    "repeat_cached_tokens": int(repeat.get("cached_tokens", 0) or 0),
                }
            )
        repeat_cached = [
            int(records[index].get("cached_tokens", 0) or 0) for index in (1, 3)
        ]
        if connector_mode == "apc":
            cache_predicates = {
                "apc_first_cached_tokens=0": all(
                    int(records[index].get("cached_tokens", 0) or 0) == 0
                    for index in (0, 2)
                ),
                "apc_repeat_cached_tokens>0": all(value > 0 for value in repeat_cached),
            }
        elif connector_mode == "native":
            cache_predicates = {
                "native_cached_tokens=0": all(
                    int(record.get("cached_tokens", 0) or 0) == 0
                    for record in records
                )
            }
        else:
            raise ValueError(
                "trace-pair diagnostic supports only connector modes apc/native"
            )
        output_predicate = "two_pairs_strict_output_match"
        output_passed = all(pair["strict_output_match"] for pair in pairs)
        same_boundary = {
            "available": False,
            "passed": None,
            "authority": "not_applicable",
            "reason": (
                "cross-boundary mode compares full prefill with cached open-tail "
                "execution and cannot validate payload correctness"
            ),
        }
    else:
        for triple_index in range(0, 6, 3):
            primer, reference, candidate = records[triple_index : triple_index + 3]
            exact = (
                bool(reference.get("success"))
                and bool(candidate.get("success"))
                and reference.get("output_text") == candidate.get("output_text")
            )
            pairs.append(
                {
                    "pair_index": triple_index // 3,
                    "primer_request_id": primer.get("source_request_id"),
                    "reference_request_id": reference.get("source_request_id"),
                    "candidate_request_id": candidate.get("source_request_id"),
                    "strict_output_match": exact,
                    "primer_cached_tokens": int(primer.get("cached_tokens", 0) or 0),
                    "reference_cached_tokens": int(
                        reference.get("cached_tokens", 0) or 0
                    ),
                    "candidate_cached_tokens": int(
                        candidate.get("cached_tokens", 0) or 0
                    ),
                    "reference_output_sha256": reference.get("output_sha256"),
                    "candidate_output_sha256": candidate.get("output_sha256"),
                }
            )
        repeat_cached = [
            int(records[index].get("cached_tokens", 0) or 0)
            for index in (1, 2, 4, 5)
        ]
        if connector_mode == "apc":
            cache_predicates = {
                "apc_primers_cached_tokens=0": all(
                    int(records[index].get("cached_tokens", 0) or 0) == 0
                    for index in (0, 3)
                ),
                "apc_reference_candidate_cached_tokens>0": all(
                    value > 0 for value in repeat_cached
                ),
                "apc_reference_candidate_boundary_equal": all(
                    pair["reference_cached_tokens"]
                    == pair["candidate_cached_tokens"]
                    for pair in pairs
                ),
            }
        elif connector_mode == "native":
            cache_predicates = {
                "native_cached_tokens=0": all(
                    int(record.get("cached_tokens", 0) or 0) == 0
                    for record in records
                )
            }
        else:
            raise ValueError(
                "trace-pair diagnostic supports only connector modes apc/native"
            )
        output_predicate = "two_same_boundary_pairs_strict_output_match"
        output_passed = all(pair["strict_output_match"] for pair in pairs)
        same_boundary = {
            "available": True,
            "passed": None,
            "authority": "apc_same_boundary_diagnostic",
            "reason": "reference and candidate reuse the same logical cached boundary",
        }
    predicates = {
        "request_errors=0": not errors,
        "response_request_id_match": not response_request_id_mismatches,
        "prompt_lengths_match": not prompt_length_mismatches,
        "output_lengths_match": not output_length_mismatches,
        output_predicate: output_passed,
        **cache_predicates,
    }
    failed = [name for name, passed in predicates.items() if not passed]
    if same_boundary["available"]:
        same_boundary["passed"] = not failed
    return {
        # ``exact_match`` is retained for historical diagnostic artifacts.  It is
        # only authoritative for an explicit same-boundary run.
        "exact_match": not failed,
        "diagnostic_mode": diagnostic_mode,
        "diagnostic_only": True,
        "authoritative_payload_correctness": diagnostic_mode == "same-boundary",
        "performance_eligibility": None,
        "diagnostic_passed": not failed,
        "same_boundary_correctness": same_boundary,
        "pairs": pairs,
        "repeat_cached_tokens": repeat_cached,
        "request_error_ids": errors,
        "response_request_id_mismatch_ids": response_request_id_mismatches,
        "prompt_length_mismatch_ids": prompt_length_mismatches,
        "output_length_mismatch_ids": output_length_mismatches,
        "predicates": predicates,
        "failed_predicates": failed,
    }


def _is_strict_int(value: Any, *, minimum: int = 0) -> bool:
    """Accept integer telemetry only; ``bool`` is never a count."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _is_positive_capacity(value: Any) -> bool:
    """Return whether a configured capacity is a finite positive scalar."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0
    )


def _saver_same_boundary_request_id(
    pair_index: int,
    role: str,
    *,
    pressure_index: int | None = None,
) -> str:
    """Build deterministic, run-local diagnostic request IDs.

    IDs deliberately do not embed a user-controlled trace request ID.  The
    trace identity is recorded separately, while this bounded format is safe
    to require as an exact telemetry ownership key.
    """
    prefix = f"saver-same-boundary:p{pair_index:02d}"
    if role == "pressure":
        if pressure_index is None or pressure_index < 0:
            raise ValueError("pressure request IDs require a nonnegative index")
        return f"{prefix}:pressure:{pressure_index:04d}"
    if role not in {"primer", "reference", "candidate"}:
        raise ValueError(f"unsupported same-boundary diagnostic role: {role}")
    return f"{prefix}:{role}"


def _saver_same_boundary_pair_diagnostic_config(
    args: argparse.Namespace,
    pair_index: int,
) -> dict[str, Any]:
    """Build the server-only diagnostic contract for one isolated pair."""
    if not _is_strict_int(pair_index, minimum=0):
        raise ValueError("saver-same-boundary pair index must be nonnegative")
    probe_nonce = getattr(args, "_saver_same_boundary_probe_nonce", None)
    configured_pair_nonces = getattr(
        args, "_saver_same_boundary_pair_nonces", None
    )
    pair_nonce = (
        configured_pair_nonces.get(pair_index)
        if isinstance(configured_pair_nonces, dict)
        else getattr(args, "_saver_same_boundary_pair_nonce", None)
    )
    if not isinstance(probe_nonce, str) or not probe_nonce:
        raise ValueError("saver-same-boundary probe nonce is unavailable")
    if not isinstance(pair_nonce, str) or not pair_nonce:
        raise ValueError("saver-same-boundary pair nonce is unavailable")
    return {
        "diagnostic_gate_mode": "same-boundary-v1",
        "diagnostic_probe_nonce": probe_nonce,
        "diagnostic_pair_nonce": pair_nonce,
        "diagnostic_pair_index": pair_index,
        "diagnostic_expected_gpu_local_tokens": 0,
    }


def _saver_same_boundary_candidate_gate_params(
    args: argparse.Namespace,
    pair_index: int,
) -> dict[str, Any]:
    """Return the candidate-only HTTP gate envelope consumed by the adapter."""
    config = _saver_same_boundary_pair_diagnostic_config(args, pair_index)
    return {
        "saver_diagnostic_gate": {
            "schema": _SAVER_SAME_BOUNDARY_GATE_SCHEMA,
            "role": "candidate",
            "probe_nonce": config["diagnostic_probe_nonce"],
            "pair_nonce": config["diagnostic_pair_nonce"],
            "pair_index": config["diagnostic_pair_index"],
            "require_gpu_local_absent": True,
        }
    }


def _saver_same_boundary_request_id_resolution(
    manager_request_id: Any,
    request_ids: list[str],
) -> tuple[str | None, str]:
    """Resolve only the repository's bounded vLLM completion envelopes."""
    if not isinstance(manager_request_id, str):
        return None, "unmatched"
    request_index = {request_id: index for index, request_id in enumerate(request_ids)}
    index, resolution = _trace_request_match(manager_request_id, request_index)
    if index is None:
        return None, resolution
    return request_ids[index], resolution


def _read_saver_same_boundary_raw_metrics(args: argparse.Namespace) -> dict[str, Any]:
    """Read only the current SAVER run's unaggregated telemetry shards.

    The probe intentionally bypasses aggregate counters.  A shard bearing the
    current run ID but containing another (or missing) run ID is evidence
    contamination, not a record to be silently filtered away.
    """
    run_id = str(getattr(args, "_metrics_run_id", "") or "")
    root_value = str(getattr(args, "_metrics_path", "") or "")
    root = Path(root_value).expanduser() if root_value else None
    paths = (
        sorted(root.glob(f"{run_id}.*.jsonl"))
        if root is not None and root.is_dir() and run_id
        else []
    )
    events, parse_errors = load_jsonl_objects(paths)
    file_entries: list[dict[str, Any]] = []
    for path in paths:
        try:
            file_entries.append(
                {
                    "path": str(path),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
            )
        except OSError as exc:
            parse_errors.append(
                {
                    "path": str(path),
                    "line": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    foreign_events = [
        event for event in events if event.get("run_id") != run_id
    ]
    return {
        "run_id": run_id,
        "root": str(root) if root is not None else "",
        "files": file_entries,
        "events": [event for event in events if event.get("run_id") == run_id],
        "parse_errors": parse_errors,
        "foreign_events": foreign_events,
        "foreign_run_ids": sorted(
            {
                str(event.get("run_id"))
                if event.get("run_id") is not None
                else "<missing>"
                for event in foreign_events
            }
        ),
    }


def _read_capacity_store_barrier_raw_metrics(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Read a growing current-run JSONL stream without accepting bad records.

    Diagnostic metrics are flushed but a concurrent reader can still observe a
    final write before its newline.  Ignore only that unfinished final line;
    every newline-terminated malformed record remains fail-closed.
    """
    run_id = str(getattr(args, "_metrics_run_id", "") or "")
    root_value = str(getattr(args, "_metrics_path", "") or "")
    root = Path(root_value).expanduser() if root_value else None
    paths = (
        sorted(root.glob(f"{run_id}.*.jsonl"))
        if root is not None and root.is_dir() and run_id
        else []
    )
    events: list[dict[str, Any]] = []
    parse_errors: list[dict[str, Any]] = []
    for path in paths:
        try:
            data = path.read_bytes()
        except OSError as exc:
            parse_errors.append(
                {"path": str(path), "line": None, "error": f"{type(exc).__name__}: {exc}"}
            )
            continue
        lines = data.splitlines(keepends=True)
        for line_number, raw_line in enumerate(lines, start=1):
            if line_number == len(lines) and not raw_line.endswith(b"\n"):
                continue
            try:
                payload = json.loads(raw_line.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                parse_errors.append(
                    {"path": str(path), "line": line_number, "error": f"{type(exc).__name__}: {exc}"}
                )
                continue
            if not isinstance(payload, dict):
                parse_errors.append(
                    {"path": str(path), "line": line_number, "error": "JSONL record is not an object"}
                )
            else:
                events.append(payload)
    foreign_events = [event for event in events if event.get("run_id") != run_id]
    return {
        "run_id": run_id,
        "root": str(root) if root is not None else "",
        "events": [event for event in events if event.get("run_id") == run_id],
        "parse_errors": parse_errors,
        "foreign_events": foreign_events,
    }


def _capacity_store_manifest_status(
    raw_metrics: dict[str, Any],
    *,
    run_nonce: str,
    expected_prefix_count: int,
) -> dict[str, Any]:
    """Classify materialization before a capacity recovery is allowed to start."""
    if not isinstance(run_nonce, str) or not run_nonce:
        raise ValueError("capacity store barrier requires a run nonce")
    if not _is_strict_int(expected_prefix_count, minimum=1):
        raise ValueError("capacity store barrier requires a positive prefix count")
    events = raw_metrics.get("events")
    if not isinstance(events, list):
        return {"ready": False, "fatal_reason": "raw_events_unavailable"}
    if raw_metrics.get("parse_errors"):
        return {"ready": False, "fatal_reason": "raw_metrics_parse_error"}
    if raw_metrics.get("foreign_events"):
        return {"ready": False, "fatal_reason": "raw_metrics_foreign_event"}

    # A primary-tier admission decision is only an observation.  Capacity
    # recovery must wait for the complete materialization request geometry to
    # reach SSD, so keep its requested and primary-selected sets separate.
    requested_manifests: dict[int, tuple[str, ...]] = {}
    selected_manifests: dict[int, tuple[str, ...]] = {}
    finalized_requested_manifests: dict[int, tuple[str, ...]] = {}
    finalized_selected_manifests: dict[int, tuple[str, ...]] = {}
    completed_key_ids: set[str] = set()
    policy_skipped_key_ids: set[str] = set()
    resource_skipped_key_ids: set[str] = set()
    skipped_existing_key_ids: set[str] = set()
    skipped_pending_key_ids: set[str] = set()

    def strict_key_ids(
        event: dict[str, Any],
        field: str,
        *,
        allow_empty: bool = False,
    ) -> tuple[str, ...]:
        values = event.get(field)
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value for value in values
        ):
            raise ValueError(f"{event.get('event')} has invalid {field}")
        if not allow_empty and not values:
            raise ValueError(f"{event.get('event')} has empty {field}")
        if len(set(values)) != len(values):
            raise ValueError(f"{event.get('event')} has duplicate {field}")
        return tuple(sorted(values))

    try:
        for event in events:
            if not isinstance(event, dict):
                return {"ready": False, "fatal_reason": "invalid_raw_event"}
            name = event.get("event")
            if name == "ssd_load_rejected":
                return {"ready": False, "fatal_reason": "ssd_load_rejected"}
            if name == "capacity_store_manifest_conflict":
                return {
                    "ready": False,
                    "fatal_reason": "capacity_store_manifest_conflict",
                }
            if name in {
                "capacity_store_manifest_published",
                "capacity_store_manifest_finalized",
            }:
                if event.get("run_nonce") != run_nonce:
                    return {
                        "ready": False,
                        "fatal_reason": "capacity_store_manifest_run_conflict",
                    }
                if event.get("success") is not True:
                    return {
                        "ready": False,
                        "fatal_reason": str(
                            event.get("failure_code")
                            or "capacity_store_manifest_failed"
                        ),
                    }
                prefix_index = event.get("prefix_index")
                if (
                    not _is_strict_int(prefix_index, minimum=0)
                    or event.get("evidence_contract")
                    != _SAVER_CAPACITY_BOUNDARY_SCHEMA
                    or event.get("capacity_role") != "materialize"
                ):
                    return {
                        "ready": False,
                        "fatal_reason": "invalid_capacity_store_manifest",
                    }
                requested = strict_key_ids(event, "requested_key_ids")
                selected = strict_key_ids(
                    event,
                    "selected_key_ids",
                    allow_empty=True,
                )
                primary_selected = strict_key_ids(
                    event,
                    "primary_selected_key_ids",
                    allow_empty=True,
                ) if "primary_selected_key_ids" in event else selected
                requested_blocks = event.get("requested_blocks")
                selected_blocks = event.get("selected_blocks")
                primary_selected_blocks = event.get(
                    "primary_selected_blocks",
                    selected_blocks,
                )
                if (
                    requested_blocks != len(requested)
                    or selected_blocks != len(selected)
                    or primary_selected_blocks != len(primary_selected)
                    or tuple(primary_selected) != tuple(selected)
                    or not set(selected).issubset(requested)
                ):
                    return {
                        "ready": False,
                        "fatal_reason": "invalid_capacity_store_selection",
                    }
                prior_requested = requested_manifests.get(prefix_index)
                prior_selected = selected_manifests.get(prefix_index)
                if (
                    prior_requested is not None
                    and not set(prior_requested).issubset(requested)
                ) or (
                    prior_selected is not None
                    and not set(prior_selected).issubset(selected)
                ):
                    return {
                        "ready": False,
                        "fatal_reason": "conflicting_capacity_store_manifest",
                    }
                requested_manifests[prefix_index] = requested
                selected_manifests[prefix_index] = selected
                if name == "capacity_store_manifest_finalized":
                    prior_final_requested = finalized_requested_manifests.get(
                        prefix_index
                    )
                    prior_final_selected = finalized_selected_manifests.get(
                        prefix_index
                    )
                    if (
                        (
                            prior_final_requested is not None
                            and prior_final_requested != requested
                        )
                        or (
                            prior_final_selected is not None
                            and prior_final_selected != selected
                        )
                    ):
                        return {
                            "ready": False,
                            "fatal_reason": (
                                "conflicting_capacity_store_manifest_final"
                            ),
                        }
                    finalized_requested_manifests[prefix_index] = requested
                    finalized_selected_manifests[prefix_index] = selected
            elif name == "capacity_scheduler_boundary_observed":
                if (
                    event.get("run_nonce") == run_nonce
                    and event.get("capacity_role") == "materialize"
                    and event.get("success") is not True
                ):
                    return {
                        "ready": False,
                        "fatal_reason": str(
                            event.get("failure_code")
                            or "materialize_scheduler_rejected"
                        ),
                    }
            elif name == "ssd_store_complete":
                if (
                    event.get("success") is not True
                    or bool(event.get("failure_code"))
                ):
                    return {
                        "ready": False,
                        "fatal_reason": str(
                            event.get("failure_code") or "ssd_store_failed"
                        ),
                    }
                completed_key_ids.update(
                    strict_key_ids(
                        event,
                        "completed_key_ids",
                        allow_empty=True,
                    )
                )
                policy_skipped_key_ids.update(
                    strict_key_ids(
                        event,
                        "policy_skipped_key_ids",
                        allow_empty=True,
                    )
                )
                resource_skipped_key_ids.update(
                    strict_key_ids(
                        event,
                        "resource_skipped_key_ids",
                        allow_empty=True,
                    )
                )
                skipped_existing_key_ids.update(
                    strict_key_ids(
                        event,
                        "skipped_existing_key_ids",
                        allow_empty=True,
                    )
                )
                skipped_pending_key_ids.update(
                    strict_key_ids(
                        event,
                        "skipped_pending_key_ids",
                        allow_empty=True,
                    )
                )
    except ValueError as exc:
        return {"ready": False, "fatal_reason": str(exc)}

    expected_indices = set(range(expected_prefix_count))
    unexpected_indices = set(requested_manifests) - expected_indices
    if unexpected_indices:
        return {
            "ready": False,
            "fatal_reason": "unexpected_capacity_store_manifest_prefix",
            "unexpected_prefix_indices": sorted(unexpected_indices),
        }
    if set(requested_manifests) != expected_indices:
        return {
            "ready": False,
            "fatal_reason": "",
            "missing_prefix_indices": sorted(
                expected_indices - set(requested_manifests)
            ),
        }
    if set(finalized_requested_manifests) != expected_indices:
        return {
            "ready": False,
            "fatal_reason": "",
            "missing_finalized_prefix_indices": sorted(
                expected_indices - set(finalized_requested_manifests)
            ),
        }
    if any(
        requested_manifests[index] != finalized_requested_manifests[index]
        or selected_manifests[index] != finalized_selected_manifests[index]
        for index in expected_indices
    ):
        return {
            "ready": False,
            "fatal_reason": "capacity_store_manifest_changed_after_final",
        }
    requested_key_ids = {
        key_id for keys in requested_manifests.values() for key_id in keys
    }
    selected_key_ids = {
        key_id for keys in selected_manifests.values() for key_id in keys
    }
    for reason, skipped in (
        ("ssd_store_policy_skipped", policy_skipped_key_ids),
        ("ssd_store_resource_skipped", resource_skipped_key_ids),
    ):
        if requested_key_ids & skipped:
            return {"ready": False, "fatal_reason": reason}
    unresolved_existing = (
        requested_key_ids & skipped_existing_key_ids
    ) - completed_key_ids
    if unresolved_existing:
        return {
            "ready": False,
            "fatal_reason": "ssd_store_skipped_existing_without_completion",
        }
    # skipped_pending is not a terminal: keep waiting until a later complete
    # covers the key or the barrier's immutable deadline expires.
    missing_key_ids = sorted(requested_key_ids - completed_key_ids)
    return {
        "ready": not missing_key_ids,
        "fatal_reason": "",
        "missing_prefix_indices": [],
        "missing_key_ids": missing_key_ids,
        "manifest_prefix_count": len(requested_manifests),
        "manifest_requested_key_count": len(requested_key_ids),
        "manifest_selected_key_count": len(selected_key_ids),
        "completed_requested_key_count": len(requested_key_ids)
        - len(missing_key_ids),
        "completed_selected_key_count": len(
            selected_key_ids & completed_key_ids
        ),
    }


async def _wait_for_capacity_store_manifest(
    args: argparse.Namespace,
    *,
    run_nonce: str,
    expected_prefix_count: int,
    timeout_s: float = 30.0,
    poll_interval_s: float = 0.05,
    progress: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Wait for current-run materialization, optionally driving scheduler work."""
    if timeout_s < 0.0 or poll_interval_s <= 0.0:
        raise ValueError("capacity store barrier timeout and poll interval are invalid")
    if progress is not None:
        prompt = progress.get("prompt")
        probe = progress.get("capacity_probe")
        if (
            not isinstance(prompt, list)
            or len(prompt) != 1
            or any(isinstance(token, bool) or not isinstance(token, int) for token in prompt)
            or not isinstance(probe, dict)
            or probe.get("schema") != _SAVER_CAPACITY_BOUNDARY_SCHEMA
            or probe.get("run_nonce") != run_nonce
            or probe.get("prefix_index") != expected_prefix_count - 1
            or probe.get("role") != "progress"
            or probe.get("prompt_tokens") != 1
            or progress.get("max_tokens") != 14
        ):
            raise ValueError("capacity progress request contract is invalid")
    deadline = time.monotonic() + timeout_s
    progress_records: list[dict[str, Any]] = []
    progress_required = False
    while True:
        raw_metrics = _read_capacity_store_barrier_raw_metrics(args)
        status = _capacity_store_manifest_status(
            raw_metrics,
            run_nonce=run_nonce,
            expected_prefix_count=expected_prefix_count,
        )
        fatal_reason = status.get("fatal_reason")
        if isinstance(fatal_reason, str) and fatal_reason:
            raise RuntimeError(
                "capacity materialization store barrier failed: "
                f"{fatal_reason}"
            )
        if status.get("ready") is True:
            return {
                **status,
                "progress_required": progress_required,
                "progress_attempt_count": len(progress_records),
                "progress_records": progress_records,
            }
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "capacity materialization store barrier timed out: "
                + json.dumps(status, sort_keys=True, separators=(",", ":"))
            )
        if progress is not None:
            progress_required = True
            if len(progress_records) >= 64:
                raise TimeoutError(
                    "capacity materialization progress limit reached: "
                    + json.dumps(status, sort_keys=True, separators=(",", ":"))
                )
            attempt = len(progress_records) + 1
            request_id = (
                f"saver-capacity:{run_nonce}:p{expected_prefix_count - 1:06d}:"
                f"progress-a{attempt:03d}"
            )
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0.0:
                raise TimeoutError(
                    "capacity materialization store barrier timed out before "
                    "progress request"
                )
            try:
                response = await asyncio.wait_for(
                    _send_request(
                        progress["session"],
                        str(progress["base_url"]),
                        progress["prompt"],
                        14,
                        str(progress["model"]),
                        kv_transfer_params={
                            "saver_capacity_probe": dict(
                                progress["capacity_probe"]
                            )
                        },
                        request_id=request_id,
                        ignore_eos=True,
                    ),
                    timeout=remaining_s,
                )
            except asyncio.TimeoutError as exc:
                raise TimeoutError(
                    "capacity progress request exceeded store barrier deadline"
                ) from exc
            record = {
                "attempt": attempt,
                "schema": _SAVER_CAPACITY_BOUNDARY_SCHEMA,
                "run_nonce": run_nonce,
                "prefix_index": expected_prefix_count - 1,
                "role": "progress",
                "request_id": request_id,
                "response_request_id": response.get("response_request_id"),
                "request_id_match": response.get("request_id_match"),
                "http_status": response.get("http_status"),
                "success": bool(response.get("success")),
                "prompt_tokens_expected": 1,
                "prompt_tokens_actual": int(response.get("prompt_tokens", 0) or 0),
                "completion_tokens_expected": 14,
                "completion_tokens_actual": int(response.get("output_tokens", 0) or 0),
                "api_cached_tokens": int(response.get("cached_tokens", 0) or 0),
                "usage_authoritative": response.get("output_tokens_estimated") is False,
                "prompt_token_ids_sha256": progress["capacity_probe"].get(
                    "prompt_token_ids_sha256"
                ),
            }
            progress_raw_metrics = _read_capacity_store_barrier_raw_metrics(args)
            events = progress_raw_metrics.get("events", [])
            matching_events: list[dict[str, Any]] = []
            if isinstance(events, list):
                for event in events:
                    if not isinstance(event, dict):
                        continue
                    resolved_request_id, _resolution = (
                        _saver_same_boundary_request_id_resolution(
                            event.get("request_id"), [request_id]
                        )
                    )
                    if resolved_request_id == request_id:
                        matching_events.append(event)
            expected_events = {
                "capacity_scheduler_boundary_observed",
                "capacity_progress_tick",
                "capacity_progress_complete",
            }
            event_identity_valid = bool(matching_events) and all(
                event.get("event") in expected_events
                and event.get("success") is True
                and event.get("evidence_contract")
                == _SAVER_CAPACITY_BOUNDARY_SCHEMA
                and event.get("run_nonce") == run_nonce
                and event.get("prefix_index") == expected_prefix_count - 1
                and event.get("capacity_role") == "progress"
                and event.get("prompt_tokens") == 1
                and event.get("prompt_token_ids_sha256")
                == progress["capacity_probe"].get("prompt_token_ids_sha256")
                for event in matching_events
            ) and {
                name: sum(event.get("event") == name for event in matching_events)
                for name in expected_events
            } == {name: 1 for name in expected_events}
            record["event_identity_valid"] = event_identity_valid
            record["passed"] = bool(
                record["success"]
                and record["http_status"] == 200
                and record["request_id_match"] is True
                and record["usage_authoritative"]
                and record["prompt_tokens_actual"] == 1
                and record["completion_tokens_actual"] == 14
                and record["api_cached_tokens"] == 0
                and event_identity_valid
                and not progress_raw_metrics.get("parse_errors")
                and not progress_raw_metrics.get("foreign_events")
            )
            progress_records.append(record)
            if not record["passed"]:
                raise RuntimeError(
                    "capacity progress request failed: "
                    + json.dumps(record, sort_keys=True, separators=(",", ":"))
                )
            continue
        await asyncio.sleep(min(poll_interval_s, max(0.0, deadline - time.monotonic())))


def _trace_pair_record_output_is_exact(record: dict[str, Any]) -> bool:
    output_text = record.get("output_text")
    output_sha256 = record.get("output_sha256")
    output_length = record.get("output_utf8_bytes_length")
    if not isinstance(output_text, str) or not isinstance(output_sha256, str):
        return False
    output_bytes = output_text.encode("utf-8")
    return (
        _is_strict_int(output_length)
        and output_length == len(output_bytes)
        and output_sha256 == hashlib.sha256(output_bytes).hexdigest()
    )


def _trace_pair_record_sse_is_exact(record: dict[str, Any]) -> bool:
    encoded = record.get("raw_sse_bytes_base64")
    expected_sha256 = record.get("raw_sse_bytes_sha256")
    expected_length = record.get("raw_sse_bytes_length")
    if not isinstance(encoded, str) or not isinstance(expected_sha256, str):
        return False
    try:
        raw = base64.b64decode(encoded, validate=True)
        parsed = _parse_trace_pair_sse_bytes(raw)
    except (ValueError, TypeError):
        return False
    return (
        _is_strict_int(expected_length)
        and expected_length == len(raw)
        and expected_sha256 == hashlib.sha256(raw).hexdigest()
        and record.get("raw_sse") == parsed["text"]
        and record.get("sse_parse_errors") == []
        and record.get("output_text") == parsed["output_text"]
        and record.get("prompt_tokens") == parsed["prompt_tokens"]
        and record.get("completion_tokens") == parsed["completion_tokens"]
        and record.get("cached_tokens") == parsed["cached_tokens"]
        and _trace_pair_record_output_is_exact(record)
    )


def _saver_same_boundary_promotion_fields_are_exact(
    event: dict[str, Any],
    *,
    block_tokens: int,
) -> bool:
    """Verify one physical completion's key/position/token geometry."""
    blocks = event.get("blocks")
    tokens = event.get("tokens")
    key_ids = event.get("completed_key_ids")
    positions = event.get("completed_logical_positions")
    if not (
        _is_strict_int(blocks, minimum=1)
        and _is_strict_int(tokens, minimum=1)
        and isinstance(key_ids, list)
        and isinstance(positions, list)
        and key_ids
        and positions
        and all(isinstance(key_id, str) and key_id for key_id in key_ids)
        and all(_is_strict_int(position, minimum=0) for position in positions)
    ):
        return False
    if len(set(key_ids)) != len(key_ids) or len(set(positions)) != len(positions):
        return False
    return (
        len(key_ids) == blocks
        # A logical prefix position can have multiple canonical KV-group keys.
        # ``blocks`` therefore counts keys, whereas tokens count unique logical
        # positions, exactly as the manager emits this event.
        and len(positions) <= blocks
        # The manager serializes these positions in prefix-lookup order.
        and positions == sorted(positions)
        and tokens == len(positions) * block_tokens
    )


def _saver_same_boundary_promotion_positions_within_cached_boundary(
    event: dict[str, Any],
    *,
    cached_tokens: Any,
    block_tokens: int,
) -> bool:
    """Bind a completed promotion's logical positions to its response boundary.

    ``_logical_position_by_key`` assigns the request's prefix lookup positions
    continuously from zero.  A completion can omit lower positions that remain
    GPU-resident, so it must not be required to cover the entire leading
    prefix; every completed position must nevertheless fall inside the
    candidate's cache-hit boundary.
    """
    positions = event.get("completed_logical_positions")
    if not (
        _is_strict_int(cached_tokens, minimum=1)
        and _is_strict_int(block_tokens, minimum=1)
        and isinstance(positions, list)
        and positions
        and all(_is_strict_int(position, minimum=0) for position in positions)
    ):
        return False
    if cached_tokens % block_tokens != 0:
        return False
    cached_logical_blocks = cached_tokens // block_tokens
    return all(position < cached_logical_blocks for position in positions)


def _saver_same_boundary_cached_boundary_is_block_aligned(
    record: dict[str, Any] | None,
    *,
    block_tokens: int,
) -> bool:
    """Require a positive cache boundary to describe complete KV blocks."""
    return bool(record) and (
        _is_strict_int(block_tokens, minimum=1)
        and _is_strict_int(record.get("cached_tokens"), minimum=1)
        and record.get("cached_tokens") % block_tokens == 0
    )


def _saver_same_boundary_event_key_positions(
    event: dict[str, Any],
) -> tuple[tuple[str, int], ...] | None:
    """Read only an explicit key-to-logical-position mapping.

    Multiple canonical KV-group keys may share one logical position.  Separate
    key and position lists therefore cannot prove which key was bound to which
    position; the diagnostic contract emits ``key_position_pairs`` instead.
    """
    pairs = event.get("key_position_pairs")
    if not isinstance(pairs, list) or not pairs:
        return None
    normalized: list[tuple[str, int]] = []
    for pair in pairs:
        if not isinstance(pair, dict):
            return None
        key_id = pair.get("key_id")
        logical_position = pair.get("logical_position")
        if not (
            isinstance(key_id, str)
            and key_id
            and _is_strict_int(logical_position, minimum=0)
        ):
            return None
        normalized.append((key_id, logical_position))
    binding_keys = [key_id for key_id, _logical_position in normalized]
    if (
        len(set(normalized)) != len(normalized)
        or len(set(binding_keys)) != len(binding_keys)
    ):
        return None
    return tuple(normalized)


def _saver_same_boundary_event_key_ids(event: dict[str, Any]) -> tuple[str, ...] | None:
    """Read a nonempty, unique diagnostic key collection without inference."""
    key_ids = event.get("key_ids", event.get("completed_key_ids"))
    if not (
        isinstance(key_ids, list)
        and key_ids
        and all(isinstance(key_id, str) and key_id for key_id in key_ids)
        and len(set(key_ids)) == len(key_ids)
    ):
        return None
    return tuple(key_ids)


def _saver_same_boundary_diagnostic_chain(
    events: list[dict[str, Any]],
    *,
    candidate_request_id: str | None,
    expected_run_id: str,
    gate_params: dict[str, Any],
) -> dict[str, Any]:
    """Validate the adapter-to-promotion chain for exactly one candidate.

    The runner never infers ownership from time or a key alone.  Every stage
    must carry the candidate request envelope, the current run and both fresh
    nonces.  The adapter is responsible for emitting the same canonical
    key/position binding at each stage.
    """
    if not isinstance(candidate_request_id, str) or not candidate_request_id:
        return {"events": [], "checks": {"candidate_id_present": False}}
    gate = gate_params.get("saver_diagnostic_gate")
    if not isinstance(gate, dict):
        return {"events": [], "checks": {"candidate_gate_present": False}}
    request_ids = [candidate_request_id]

    def _request_matches(event: dict[str, Any]) -> tuple[bool, str]:
        resolved, resolution = _saver_same_boundary_request_id_resolution(
            event.get("request_id"), request_ids
        )
        return resolved == candidate_request_id, resolution

    def _one_request_stage(
        event_names: tuple[str, ...],
    ) -> tuple[dict[str, Any] | None, str | None, bool]:
        matches = []
        for event in events:
            if event.get("event") not in event_names:
                continue
            matches_request, resolution = _request_matches(event)
            if matches_request:
                matches.append((event, resolution))
        if len(matches) != 1:
            return None, None, False
        return matches[0][0], matches[0][1], True

    adapter, adapter_resolution, adapter_once = _one_request_stage(
        _SAVER_SAME_BOUNDARY_GATE_EVENT_STAGES[0]
    )
    receipt, receipt_resolution, receipt_once = _one_request_stage(
        _SAVER_SAME_BOUNDARY_GATE_EVENT_STAGES[1]
    )
    gate_passed, gate_resolution, gate_once = _one_request_stage(
        _SAVER_SAME_BOUNDARY_GATE_EVENT_STAGES[2]
    )
    transferred, transferred_resolution, transferred_once = _one_request_stage(
        _SAVER_SAME_BOUNDARY_GATE_EVENT_STAGES[3]
    )
    promotion, promotion_resolution, promotion_once = _one_request_stage(
        _SAVER_SAME_BOUNDARY_GATE_EVENT_STAGES[5]
    )
    transfer_job_id = transferred.get("job_id") if transferred else None
    load_matches = [
        event
        for event in events
        if event.get("event") == "ssd_load_complete"
        and event.get("job_id") == transfer_job_id
    ] if _is_strict_int(transfer_job_id, minimum=1) else []
    ssd_load = load_matches[0] if len(load_matches) == 1 else None
    # A failure terminal with the same run, candidate and nonce envelope
    # contradicts this chain even if a complete success chain also exists.
    conflicting_terminal_events: list[tuple[dict[str, Any], str]] = []
    for event in events:
        if (
            event.get("event") != "diagnostic_preload_gate_failed"
            or event.get("run_id") != expected_run_id
        ):
            continue
        matches_request, resolution = _request_matches(event)
        if (
            matches_request
            and event.get("probe_nonce") == gate.get("probe_nonce")
            and event.get("pair_nonce") == gate.get("pair_nonce")
            and event.get("pair_index") == gate.get("pair_index")
        ):
            conflicting_terminal_events.append((event, resolution))
    binding_conflict_events: list[tuple[dict[str, Any], str]] = []
    for event in events:
        if (
            event.get("event") != "diagnostic_candidate_binding_conflict"
            or event.get("run_id") != expected_run_id
        ):
            continue
        matches_request, resolution = _request_matches(event)
        existing_identity = event.get("existing_identity")
        if (
            matches_request
            and isinstance(existing_identity, dict)
            and existing_identity.get("probe_nonce") == gate.get("probe_nonce")
            and existing_identity.get("pair_nonce") == gate.get("pair_nonce")
            and existing_identity.get("pair_index") == gate.get("pair_index")
        ):
            binding_conflict_events.append((event, resolution))

    failed_adapter_attestations: list[tuple[dict[str, Any], str]] = []
    for event in events:
        if (
            event.get("event") != "diagnostic_adapter_attested"
            or event.get("run_id") != expected_run_id
        ):
            continue
        matches_request, resolution = _request_matches(event)
        if (
            matches_request
            and event.get("success") is False
            and event.get("evidence_contract") == gate.get("schema")
            and event.get("probe_nonce") == gate.get("probe_nonce")
            and event.get("pair_nonce") == gate.get("pair_nonce")
            and event.get("pair_index") == gate.get("pair_index")
            and event.get("require_gpu_local_absent") is True
        ):
            failed_adapter_attestations.append((event, resolution))

    failed_terminal_events: list[dict[str, Any]] = []
    for source, failures in (
        ("adapter_attestation", failed_adapter_attestations),
        ("preload_gate_failure", conflicting_terminal_events),
        ("candidate_binding_conflict", binding_conflict_events),
    ):
        for ordinal, (event, resolution) in enumerate(failures):
            timestamp = event.get("timestamp_ns")
            failed_terminal_events.append(
                {
                    "event": event,
                    "resolution": resolution,
                    "source": source,
                    "ordinal": ordinal,
                    "timestamp_ns": timestamp,
                }
            )
    failed_terminal_events.sort(
        key=lambda item: (
            0,
            item["timestamp_ns"],
            item["source"],
            item["ordinal"],
        )
        if _is_strict_int(item["timestamp_ns"], minimum=1)
        else (1, 0, item["source"], item["ordinal"])
    )

    stage_checks: dict[str, bool] = {
        "adapter_attested_exactly_one": adapter_once,
        "adapter_attestation_failed_exactly_zero": not failed_adapter_attestations,
        "receipt_acquired_exactly_one": receipt_once,
        "preload_gate_passed_exactly_one": gate_once,
        "preload_gate_failed_exactly_zero": not conflicting_terminal_events,
        "candidate_binding_conflict_exactly_zero": not binding_conflict_events,
        "receipt_transferred_exactly_one": transferred_once,
        "ssd_load_complete_linked_by_job_id_exactly_one": len(load_matches) == 1,
        "promotion_completed_exactly_one": promotion_once,
    }
    selected_events = [
        event
        for event in (adapter, receipt, gate_passed, transferred, ssd_load, promotion)
        if isinstance(event, dict)
    ]
    stage_checks["all_stages_present_once"] = len(selected_events) == 6
    timestamps = [event.get("timestamp_ns") for event in selected_events]
    stage_checks["timestamps_strictly_increasing"] = (
        len(timestamps) == 6
        and all(_is_strict_int(timestamp, minimum=1) for timestamp in timestamps)
        and timestamps == sorted(timestamps)
        and len(set(timestamps)) == len(timestamps)
    )
    request_stages = (adapter, receipt, gate_passed, transferred)
    stage_checks["request_probe_pair_identity_exact"] = all(
        isinstance(event, dict)
        and event.get("run_id") == expected_run_id
        and event.get("success") is True
        and _request_matches(event)[0]
        and event.get("probe_nonce") == gate.get("probe_nonce")
        and event.get("pair_nonce") == gate.get("pair_nonce")
        and event.get("pair_index") == gate.get("pair_index")
        for event in request_stages
    )
    stage_checks["adapter_attests_gpu_local_absent"] = (
        isinstance(adapter, dict)
        and adapter.get("gpu_local_tokens") == 0
        and adapter.get("require_gpu_local_absent") is True
        and adapter.get("success") is True
    )
    stage_checks["preload_gate_gpu_local_tokens=0"] = (
        isinstance(gate_passed, dict)
        and gate_passed.get("gpu_local_tokens") == 0
        and gate_passed.get("success") is True
    )
    stage_checks["ssd_load_run_identity_exact"] = (
        isinstance(ssd_load, dict)
        and ssd_load.get("run_id") == expected_run_id
        and ssd_load.get("success") is True
        and ssd_load.get("job_id") == transfer_job_id
    )
    stage_checks["promotion_request_identity_exact"] = (
        isinstance(promotion, dict)
        and promotion.get("run_id") == expected_run_id
        and promotion.get("success") is True
        and _request_matches(promotion)[0]
    )
    receipt_metadata = [
        (event.get("receipt_id"), event.get("generation_digest"))
        for event in (receipt, gate_passed, transferred)
        if isinstance(event, dict)
    ]
    stage_checks["receipt_id_generation_digest_exact"] = (
        len(receipt_metadata) == 3
        and all(
            isinstance(receipt_id, str)
            and receipt_id
            and isinstance(generation_digest, str)
            and generation_digest
            for receipt_id, generation_digest in receipt_metadata
        )
        and len(set(receipt_metadata)) == 1
    )
    receipt_keys = _saver_same_boundary_event_key_ids(receipt) if receipt else None
    gate_keys = _saver_same_boundary_event_key_ids(gate_passed) if gate_passed else None
    transferred_keys = (
        _saver_same_boundary_event_key_ids(transferred) if transferred else None
    )
    load_keys = _saver_same_boundary_event_key_ids(ssd_load) if ssd_load else None
    promotion_binding = (
        _saver_same_boundary_event_key_positions(promotion) if promotion else None
    )
    gate_binding = (
        _saver_same_boundary_event_key_positions(gate_passed)
        if gate_passed else None
    )
    promotion_keys = (
        _saver_same_boundary_event_key_ids(promotion) if promotion else None
    )
    receipt_generations = receipt.get("generations") if isinstance(receipt, dict) else None
    stage_checks["receipt_read_lease_and_generations_exact"] = (
        isinstance(receipt, dict)
        and receipt.get("read_lease_acquired") is True
        and receipt_keys is not None
        and receipt.get("leased_key_count") == len(receipt_keys)
        and isinstance(receipt_generations, list)
        and len(receipt_generations) == len(receipt_keys)
        and all(_is_strict_int(generation, minimum=1) for generation in receipt_generations)
    )
    stage_checks["receipt_transfer_lease_enqueued"] = (
        isinstance(transferred, dict)
        and transferred.get("lease_transferred") is True
        and transferred.get("executor_enqueued") is True
    )
    stage_checks["receipt_gate_transfer_key_sets_exact"] = (
        receipt_keys is not None
        and gate_keys is not None
        and transferred_keys is not None
        and set(receipt_keys) == set(gate_keys) == set(transferred_keys)
    )
    stage_checks["transfer_load_key_sets_exact"] = (
        transferred_keys is not None
        and load_keys is not None
        and set(transferred_keys) == set(load_keys)
    )
    gate_binding_keys = (
        {key_id for key_id, _logical_position in gate_binding}
        if gate_binding is not None
        else set()
    )
    promotion_binding_keys = (
        {key_id for key_id, _logical_position in promotion_binding}
        if promotion_binding is not None
        else set()
    )
    stage_checks["gate_binding_physical_key_set_exact"] = (
        gate_binding is not None
        and receipt_keys is not None
        and gate_keys is not None
        and transferred_keys is not None
        and load_keys is not None
        and len(gate_binding) == len(gate_keys)
        and gate_binding_keys
        == set(receipt_keys)
        == set(gate_keys)
        == set(transferred_keys)
        == set(load_keys)
    )
    stage_checks["promotion_binding_physical_key_set_exact"] = (
        promotion_binding is not None
        and promotion_keys is not None
        and receipt_keys is not None
        and len(promotion_binding) == len(promotion_keys)
        and promotion_binding_keys
        == set(promotion_keys)
        == set(receipt_keys)
    )
    stage_checks["gate_promotion_key_positions_exact"] = (
        gate_binding is not None
        and promotion_binding is not None
        and set(gate_binding) == set(promotion_binding)
    )
    return {
        "events": [
            {
                "event": event,
                "resolution": resolution,
            }
            for event, resolution in (
                (adapter, adapter_resolution),
                (receipt, receipt_resolution),
                (gate_passed, gate_resolution),
                (transferred, transferred_resolution),
                (ssd_load, "job_id"),
                (promotion, promotion_resolution),
            )
            if isinstance(event, dict)
        ],
        "conflicting_terminal_events": [
            {
                "event": event,
                "resolution": resolution,
            }
            for event, resolution in conflicting_terminal_events
        ],
        "binding_conflict_events": [
            {
                "event": event,
                "resolution": resolution,
            }
            for event, resolution in binding_conflict_events
        ],
        "failed_adapter_attestations": [
            {
                "event": event,
                "resolution": resolution,
            }
            for event, resolution in failed_adapter_attestations
        ],
        "failed_terminal_events": failed_terminal_events,
        "checks": stage_checks,
    }


def _saver_same_boundary_run_identity(
    events: list[dict[str, Any]],
    *,
    expected_model: str,
    expected_git_commit: str,
) -> tuple[dict[str, Any], dict[str, bool]]:
    """Extract identity from process-start events without trusting a summary."""
    starts = [event for event in events if event.get("event") == "process_start"]
    commits = {
        value
        for event in starts
        if isinstance((value := event.get("git_commit")), str) and value
    }
    dirty_values = {
        value
        for event in starts
        if isinstance((value := event.get("git_dirty")), bool)
    }
    model_ids = {
        value
        for event in starts
        if isinstance((value := event.get("model_id")), str) and value
    }
    identity = {
        "process_start_event_count": len(starts),
        "git_commit": next(iter(commits)) if len(commits) == 1 else None,
        "git_dirty": next(iter(dirty_values)) if len(dirty_values) == 1 else None,
        "model_id": next(iter(model_ids)) if len(model_ids) == 1 else None,
        "observed_git_commits": sorted(commits),
        "observed_git_dirty_values": sorted(dirty_values),
        "observed_model_ids": sorted(model_ids),
    }
    every_start_complete = bool(starts) and all(
        isinstance(event.get("git_commit"), str)
        and bool(event.get("git_commit"))
        and isinstance(event.get("git_dirty"), bool)
        and isinstance(event.get("model_id"), str)
        and bool(event.get("model_id"))
        for event in starts
    )
    every_start_matches = every_start_complete and all(
        event.get("git_commit") == expected_git_commit
        and event.get("git_dirty") is False
        and event.get("model_id") == expected_model
        for event in starts
    )
    checks = {
        "run_identity_process_start_present": bool(starts),
        "run_identity_all_process_starts_complete": every_start_complete,
        "run_identity_all_process_starts_match_runner": every_start_matches,
        "run_identity_git_commit_unambiguous": len(commits) == 1,
        "run_identity_git_dirty_unambiguous": len(dirty_values) == 1,
        "run_identity_git_dirty=false": (
            len(dirty_values) == 1 and next(iter(dirty_values)) is False
        ),
        "run_identity_git_commit_matches_runner": (
            bool(expected_git_commit)
            and len(commits) == 1
            and next(iter(commits)) == expected_git_commit
        ),
        "run_identity_model_unambiguous": len(model_ids) == 1,
        "run_identity_model_matches_requested": (
            len(model_ids) == 1 and next(iter(model_ids)) == expected_model
        ),
    }
    return identity, checks


def _validate_saver_same_boundary_probe(
    records: list[dict[str, Any]],
    raw_metrics: dict[str, Any],
    *,
    expected_run_id: str,
    expected_model: str,
    expected_git_commit: str,
    tokenizer_identity: Any,
    runtime_tokenizer_verification: Any,
    block_tokens: int,
    server_contract: dict[str, Any],
    expected_pair_indices: list[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Fail-closed per-request SAVER same-boundary correctness oracle.

    Physical completion is accepted only from the unaggregated current-run
    event with the candidate's exact stable request ID.  Catalog, policy and
    aggregate counters are deliberately absent from this validator.
    """
    if expected_pair_indices is None:
        expected_pair_indices = [0, 1]
    expected_pair_indices = list(expected_pair_indices)
    if (
        not expected_pair_indices
        or len(set(expected_pair_indices)) != len(expected_pair_indices)
        or not all(
            _is_strict_int(pair_index, minimum=0)
            for pair_index in expected_pair_indices
        )
    ):
        raise ValueError("expected saver-same-boundary pair indices are invalid")
    diagnostic_connector = server_contract.get("diagnostic_connector")
    checks: dict[str, bool] = {
        "connector_mode=saver-offload": (
            server_contract.get("connector_mode") == "saver-offload"
        ),
        "diagnostic_connector=saver-same-boundary": (
            isinstance(diagnostic_connector, dict)
            and diagnostic_connector.get("name")
            == _SAVER_SAME_BOUNDARY_CONNECTOR_NAME
            and diagnostic_connector.get("module")
            == _SAVER_SAME_BOUNDARY_CONNECTOR_MODULE
            and diagnostic_connector.get("gate_mode") == "same-boundary-v1"
        ),
        "forced_eager_backing": server_contract.get("backing_mode") == "eager",
        "forced_store_admission=all": (
            server_contract.get("store_admission_mode") == "all"
        ),
        "forced_metrics_mode=diagnostic": (
            server_contract.get("metrics_mode") == "diagnostic"
        ),
        "positive_ssd_capacity": _is_positive_capacity(
            server_contract.get("ssd_capacity_gb")
        ),
        "trace_tokenizer_identity_available": (
            isinstance(tokenizer_identity, dict) and bool(tokenizer_identity)
        ),
        "runtime_tokenizer_verified": (
            isinstance(runtime_tokenizer_verification, dict)
            and runtime_tokenizer_verification.get("verified") is True
            and runtime_tokenizer_verification.get("source")
            == "runtime tokenizer recomputation"
            and runtime_tokenizer_verification.get("tokenizer") == tokenizer_identity
        ),
        "raw_metrics_run_id_matches": raw_metrics.get("run_id") == expected_run_id,
        "raw_metrics_files_present": bool(raw_metrics.get("files")),
        "raw_metrics_parse_errors=0": not raw_metrics.get("parse_errors"),
        "raw_metrics_foreign_run_events=0": not raw_metrics.get("foreign_events"),
        "promotion_events_assigned_to_known_requests": False,
        "stable_request_ids_unique": False,
        "request_order_contiguous": False,
    }
    events = raw_metrics.get("events")
    if not isinstance(events, list):
        events = []
    identity, identity_checks = _saver_same_boundary_run_identity(
        events,
        expected_model=expected_model,
        expected_git_commit=expected_git_commit,
    )
    checks.update(identity_checks)

    request_ids = [record.get("source_request_id") for record in records]
    checks["stable_request_ids_unique"] = (
        bool(request_ids)
        and all(isinstance(request_id, str) and request_id for request_id in request_ids)
        and len(set(request_ids)) == len(request_ids)
    )
    order_values = [record.get("request_order") for record in records]
    checks["request_order_contiguous"] = (
        all(_is_strict_int(value) for value in order_values)
        and sorted(order_values) == list(range(len(records)))
    )
    known_request_ids = {
        request_id for request_id in request_ids if isinstance(request_id, str)
    }
    promotion_events = [
        event
        for event in events
        if event.get("event") == "promotion_gpu_load_completed"
    ]
    promotion_assignments = [
        (
            event,
            *_saver_same_boundary_request_id_resolution(
                event.get("request_id"), sorted(known_request_ids)
            ),
        )
        for event in promotion_events
    ]
    checks["promotion_events_assigned_to_known_requests"] = all(
        request_id is not None
        for _event, request_id, _resolution in promotion_assignments
    )

    pair_indices = sorted(
        {
            record.get("pair_index")
            for record in records
            if _is_strict_int(record.get("pair_index"))
        }
    )
    pair_check_name = (
        "exactly_two_trace_pairs"
        if expected_pair_indices == [0, 1]
        else "expected_trace_pair_indices"
    )
    checks[pair_check_name] = pair_indices == expected_pair_indices
    pairs: list[dict[str, Any]] = []
    for pair_index in pair_indices:
        pair_records = sorted(
            [record for record in records if record.get("pair_index") == pair_index],
            key=lambda record: record.get("request_order", -1),
        )
        primer_records = [
            record for record in pair_records if record.get("diagnostic_role") == "primer"
        ]
        reference_records = [
            record
            for record in pair_records
            if record.get("diagnostic_role") == "reference"
        ]
        candidate_records = [
            record
            for record in pair_records
            if record.get("diagnostic_role") == "candidate"
        ]
        pressure_records = [
            record
            for record in pair_records
            if record.get("diagnostic_role") == "pressure"
        ]
        primer = primer_records[0] if len(primer_records) == 1 else None
        reference = reference_records[0] if len(reference_records) == 1 else None
        candidate = candidate_records[0] if len(candidate_records) == 1 else None
        prefix = f"pair-{pair_index}"

        expected_roles = (
            ["primer", "reference"]
            + ["pressure"] * len(pressure_records)
            + ["candidate"]
        )
        checks[f"{prefix}.ordered_primer_reference_pressure_candidate"] = (
            len(pair_records) >= 4
            and [record.get("diagnostic_role") for record in pair_records]
            == expected_roles
            and len(primer_records) == len(reference_records) == len(candidate_records) == 1
        )
        checks[f"{prefix}.pressure_nonempty"] = bool(pressure_records)
        checks[f"{prefix}.pressure_all_success"] = bool(pressure_records) and all(
            record.get("success") is True
            and record.get("response_request_id") == record.get("source_request_id")
            for record in pressure_records
        )

        stable_ids = True
        for record in pair_records:
            role = record.get("diagnostic_role")
            if role == "pressure":
                pressure_index = record.get("pressure_index")
                stable_ids = stable_ids and _is_strict_int(pressure_index)
                if stable_ids:
                    stable_ids = (
                        record.get("source_request_id")
                        == _saver_same_boundary_request_id(
                            pair_index, "pressure", pressure_index=pressure_index
                        )
                    )
            elif role in {"primer", "reference", "candidate"}:
                stable_ids = stable_ids and (
                    record.get("source_request_id")
                    == _saver_same_boundary_request_id(pair_index, role)
                )
            else:
                stable_ids = False
        checks[f"{prefix}.stable_request_ids"] = stable_ids

        def _response_matches(record: dict[str, Any] | None) -> bool:
            return bool(record) and (
                record.get("response_request_id") == record.get("source_request_id")
            )

        checks[f"{prefix}.primer_success"] = bool(primer) and primer.get("success") is True
        checks[f"{prefix}.primer_response_request_id_match"] = _response_matches(primer)
        checks[f"{prefix}.primer_cached_tokens=0"] = bool(primer) and (
            _is_strict_int(primer.get("cached_tokens"))
            and primer.get("cached_tokens") == 0
        )
        checks[f"{prefix}.reference_success"] = (
            bool(reference) and reference.get("success") is True
        )
        checks[f"{prefix}.reference_response_request_id_match"] = _response_matches(
            reference
        )
        checks[f"{prefix}.reference_cached_tokens>0"] = bool(reference) and (
            _is_strict_int(reference.get("cached_tokens"), minimum=1)
        )
        checks[f"{prefix}.reference_cached_boundary_block_aligned"] = (
            _saver_same_boundary_cached_boundary_is_block_aligned(
                reference, block_tokens=block_tokens
            )
        )
        checks[f"{prefix}.reference_cached_boundary<=prompt_tokens"] = (
            bool(reference)
            and _is_strict_int(reference.get("cached_tokens"), minimum=1)
            and _is_strict_int(reference.get("prompt_tokens"), minimum=1)
            and reference.get("cached_tokens") <= reference.get("prompt_tokens")
        )
        checks[f"{prefix}.candidate_success"] = (
            bool(candidate) and candidate.get("success") is True
        )
        checks[f"{prefix}.candidate_response_request_id_match"] = _response_matches(
            candidate
        )
        checks[f"{prefix}.candidate_cached_tokens>0"] = bool(candidate) and (
            _is_strict_int(candidate.get("cached_tokens"), minimum=1)
        )
        checks[f"{prefix}.candidate_cached_boundary_block_aligned"] = (
            _saver_same_boundary_cached_boundary_is_block_aligned(
                candidate, block_tokens=block_tokens
            )
        )
        checks[f"{prefix}.candidate_cached_boundary<=prompt_tokens"] = (
            bool(candidate)
            and _is_strict_int(candidate.get("cached_tokens"), minimum=1)
            and _is_strict_int(candidate.get("prompt_tokens"), minimum=1)
            and candidate.get("cached_tokens") <= candidate.get("prompt_tokens")
        )
        checks[f"{prefix}.reference_candidate_cached_boundary_equal"] = (
            bool(reference)
            and bool(candidate)
            and _is_strict_int(reference.get("cached_tokens"), minimum=1)
            and _is_strict_int(candidate.get("cached_tokens"), minimum=1)
            and reference.get("cached_tokens") == candidate.get("cached_tokens")
        )

        prompt_values = [
            record.get("prompt_tokens")
            for record in (reference, candidate)
            if isinstance(record, dict)
        ]
        expected_prompt_values = [
            record.get("expected_prompt_tokens")
            for record in (reference, candidate)
            if isinstance(record, dict)
        ]
        completion_values = [
            record.get("completion_tokens")
            for record in (reference, candidate)
            if isinstance(record, dict)
        ]
        expected_output_values = [
            record.get("expected_output_tokens")
            for record in (reference, candidate)
            if isinstance(record, dict)
        ]
        reference_prompt = (
            reference.get("request_payload", {}).get("prompt")
            if isinstance(reference, dict)
            and isinstance(reference.get("request_payload"), dict)
            else None
        )
        candidate_prompt = (
            candidate.get("request_payload", {}).get("prompt")
            if isinstance(candidate, dict)
            and isinstance(candidate.get("request_payload"), dict)
            else None
        )
        checks[f"{prefix}.reference_candidate_prompt_equal"] = (
            isinstance(reference_prompt, str)
            and reference_prompt
            and reference_prompt == candidate_prompt
            and bool(reference)
            and bool(candidate)
            and reference.get("source_prompt_sha256")
            == candidate.get("source_prompt_sha256")
        )
        three_role_records = (primer, reference, candidate)
        three_role_prompts = [
            record.get("request_payload", {}).get("prompt")
            if isinstance(record, dict)
            and isinstance(record.get("request_payload"), dict)
            else None
            for record in three_role_records
        ]
        three_role_prompt_hashes = [
            record.get("source_prompt_sha256")
            if isinstance(record, dict)
            else None
            for record in three_role_records
        ]
        checks[f"{prefix}.primer_reference_candidate_prompt_exact"] = (
            all(isinstance(prompt, str) and prompt for prompt in three_role_prompts)
            and len(set(three_role_prompts)) == 1
            and all(
                isinstance(prompt_hash, str) and prompt_hash
                for prompt_hash in three_role_prompt_hashes
            )
            and len(set(three_role_prompt_hashes)) == 1
            and all(
                prompt_hash == hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                for prompt, prompt_hash in zip(
                    three_role_prompts, three_role_prompt_hashes
                )
                if isinstance(prompt, str) and isinstance(prompt_hash, str)
            )
        )
        reference_token_evidence = (
            reference.get("source_prompt_token_evidence")
            if isinstance(reference, dict)
            else None
        )
        candidate_token_evidence = (
            candidate.get("source_prompt_token_evidence")
            if isinstance(candidate, dict)
            else None
        )
        checks[f"{prefix}.reference_candidate_runtime_prompt_tokens_exact"] = (
            isinstance(reference_token_evidence, dict)
            and isinstance(candidate_token_evidence, dict)
            and reference_token_evidence.get("request_id")
            == reference.get("source_trace_request_id")
            and candidate_token_evidence.get("request_id")
            == candidate.get("source_trace_request_id")
            and _is_strict_int(reference_token_evidence.get("token_count"), minimum=1)
            and _is_strict_int(candidate_token_evidence.get("token_count"), minimum=1)
            and isinstance(reference_token_evidence.get("token_ids_sha256"), str)
            and isinstance(candidate_token_evidence.get("token_ids_sha256"), str)
            and reference_token_evidence.get("token_count")
            == candidate_token_evidence.get("token_count")
            == reference.get("expected_prompt_tokens")
            == candidate.get("expected_prompt_tokens")
            and reference_token_evidence.get("token_ids_sha256")
            == candidate_token_evidence.get("token_ids_sha256")
        )
        primer_token_evidence = (
            primer.get("source_prompt_token_evidence")
            if isinstance(primer, dict)
            else None
        )
        three_role_token_evidence = (
            primer_token_evidence,
            reference_token_evidence,
            candidate_token_evidence,
        )
        checks[f"{prefix}.primer_reference_candidate_runtime_prompt_tokens_exact"] = (
            all(isinstance(evidence, dict) for evidence in three_role_token_evidence)
            and all(
                evidence.get("request_id") == record.get("source_trace_request_id")
                for evidence, record in zip(three_role_token_evidence, three_role_records)
                if isinstance(evidence, dict) and isinstance(record, dict)
            )
            and all(
                _is_strict_int(evidence.get("token_count"), minimum=1)
                and isinstance(evidence.get("token_ids_sha256"), str)
                and evidence.get("token_ids_sha256")
                for evidence in three_role_token_evidence
                if isinstance(evidence, dict)
            )
            and len(
                {
                    evidence.get("token_count")
                    for evidence in three_role_token_evidence
                    if isinstance(evidence, dict)
                }
            )
            == 1
            and len(
                {
                    evidence.get("token_ids_sha256")
                    for evidence in three_role_token_evidence
                    if isinstance(evidence, dict)
                }
            )
            == 1
            and all(
                evidence.get("token_count") == record.get("expected_prompt_tokens")
                == record.get("prompt_tokens")
                for evidence, record in zip(three_role_token_evidence, three_role_records)
                if isinstance(evidence, dict) and isinstance(record, dict)
            )
        )
        checks[f"{prefix}.input_lengths_exact"] = (
            len(prompt_values) == 2
            and len(expected_prompt_values) == 2
            and all(_is_strict_int(value, minimum=1) for value in prompt_values)
            and all(_is_strict_int(value, minimum=1) for value in expected_prompt_values)
            and prompt_values == expected_prompt_values
            and prompt_values[0] == prompt_values[1]
        )
        checks[f"{prefix}.output_token_lengths_exact"] = (
            len(completion_values) == 2
            and len(expected_output_values) == 2
            and all(_is_strict_int(value, minimum=1) for value in completion_values)
            and all(_is_strict_int(value, minimum=1) for value in expected_output_values)
            and completion_values == expected_output_values
            and completion_values[0] == completion_values[1]
        )
        checks[f"{prefix}.output_evidence_integrity"] = (
            bool(reference)
            and bool(candidate)
            and _trace_pair_record_output_is_exact(reference)
            and _trace_pair_record_output_is_exact(candidate)
        )
        checks[f"{prefix}.reference_candidate_output_text_equal"] = (
            bool(reference)
            and bool(candidate)
            and reference.get("output_text") == candidate.get("output_text")
        )
        checks[f"{prefix}.reference_candidate_output_sha256_equal"] = (
            bool(reference)
            and bool(candidate)
            and reference.get("output_sha256") == candidate.get("output_sha256")
        )
        checks[f"{prefix}.reference_candidate_output_utf8_length_equal"] = (
            bool(reference)
            and bool(candidate)
            and reference.get("output_utf8_bytes_length")
            == candidate.get("output_utf8_bytes_length")
        )
        checks[f"{prefix}.raw_sse_evidence_integrity"] = (
            bool(reference)
            and bool(candidate)
            and _trace_pair_record_sse_is_exact(reference)
            and _trace_pair_record_sse_is_exact(candidate)
        )
        checks[f"{prefix}.all_successful_raw_sse_evidence_integrity"] = all(
            record.get("success") is not True
            or _trace_pair_record_sse_is_exact(record)
            for record in pair_records
        )

        candidate_id = candidate.get("source_request_id") if candidate else None
        primer_id = primer.get("source_request_id") if primer else None
        reference_id = reference.get("source_request_id") if reference else None
        candidate_events = [
            (event, resolution)
            for event, assigned_request_id, resolution in promotion_assignments
            if assigned_request_id == candidate_id
        ]
        primer_events = [
            event
            for event, assigned_request_id, _resolution in promotion_assignments
            if assigned_request_id == primer_id
        ]
        reference_events = [
            event
            for event, assigned_request_id, _resolution in promotion_assignments
            if assigned_request_id == reference_id
        ]
        checks[f"{prefix}.primer_promotion_events=0"] = not primer_events
        checks[f"{prefix}.reference_promotion_events=0"] = not reference_events
        checks[f"{prefix}.candidate_promotion_exactly_one"] = len(candidate_events) == 1
        candidate_event = (
            candidate_events[0][0] if len(candidate_events) == 1 else None
        )
        candidate_gate_params = (
            candidate.get("request_payload", {}).get("kv_transfer_params")
            if isinstance(candidate, dict)
            and isinstance(candidate.get("request_payload"), dict)
            else None
        )
        candidate_gates_by_pair = server_contract.get(
            "candidate_gate_params_by_pair"
        )
        expected_candidate_gate = (
            candidate_gates_by_pair.get(pair_index)
            if isinstance(candidate_gates_by_pair, dict)
            else server_contract.get("candidate_gate_params")
        )
        checks[f"{prefix}.candidate_gate_params_exact"] = (
            isinstance(candidate_gate_params, dict)
            and candidate_gate_params == expected_candidate_gate
        )
        checks[f"{prefix}.noncandidate_gate_params_absent"] = all(
            isinstance(record.get("request_payload"), dict)
            and "kv_transfer_params" not in record["request_payload"]
            for record in pair_records
            if record.get("diagnostic_role") != "candidate"
        )
        diagnostic_chain = _saver_same_boundary_diagnostic_chain(
            events,
            candidate_request_id=candidate_id,
            expected_run_id=expected_run_id,
            gate_params=(
                expected_candidate_gate
                if isinstance(expected_candidate_gate, dict)
                else {}
            ),
        )
        for name, passed in diagnostic_chain["checks"].items():
            checks[f"{prefix}.diagnostic_chain.{name}"] = passed
        checks[f"{prefix}.candidate_promotion_success"] = (
            bool(candidate_event) and candidate_event.get("success") is True
        )
        checks[f"{prefix}.candidate_promotion_request_id_resolved"] = (
            bool(candidate_event)
            and isinstance(candidate_event.get("request_id"), str)
            and candidate_events[0][1]
            in {"direct", "cmpl_exact", "cmpl_envelope"}
        )
        checks[f"{prefix}.candidate_promotion_geometry_exact"] = (
            bool(candidate_event)
            and _saver_same_boundary_promotion_fields_are_exact(
                candidate_event, block_tokens=block_tokens
            )
        )
        checks[f"{prefix}.candidate_promotion_positions_within_cached_boundary"] = (
            bool(candidate)
            and bool(candidate_event)
            and _saver_same_boundary_promotion_positions_within_cached_boundary(
                candidate_event,
                cached_tokens=candidate.get("cached_tokens"),
                block_tokens=block_tokens,
            )
        )
        checks[f"{prefix}.candidate_promotion_tokens<=cached_boundary"] = (
            bool(candidate)
            and bool(candidate_event)
            and _is_strict_int(candidate.get("cached_tokens"), minimum=1)
            and _is_strict_int(candidate_event.get("tokens"), minimum=1)
            and candidate_event.get("tokens") <= candidate.get("cached_tokens")
        )
        pairs.append(
            {
                "pair_index": pair_index,
                "source_trace_request_ids": {
                    "primer": primer.get("source_trace_request_id") if primer else None,
                    "reference": (
                        reference.get("source_trace_request_id") if reference else None
                    ),
                    "candidate": (
                        candidate.get("source_trace_request_id") if candidate else None
                    ),
                },
                "execution_order": [
                    {
                        "request_order": record.get("request_order"),
                        "request_id": record.get("source_request_id"),
                        "role": record.get("diagnostic_role"),
                        "planned_delay_s": record.get("planned_delay_s"),
                    }
                    for record in pair_records
                ],
                "primer": primer,
                "reference": reference,
                "pressure": pressure_records,
                "candidate": candidate,
                "candidate_promotion_events": [
                    event for event, _resolution in candidate_events
                ],
                "candidate_promotion_resolutions": [
                    {
                        "request_id": event.get("request_id"),
                        "resolution": resolution,
                    }
                    for event, resolution in candidate_events
                ],
                "diagnostic_chain": diagnostic_chain,
            }
        )

    available = all(
        checks[name]
        for name in (
            "connector_mode=saver-offload",
            "diagnostic_connector=saver-same-boundary",
            "raw_metrics_run_id_matches",
            "raw_metrics_files_present",
            "raw_metrics_parse_errors=0",
            "raw_metrics_foreign_run_events=0",
            "run_identity_process_start_present",
            "run_identity_all_process_starts_complete",
            "run_identity_all_process_starts_match_runner",
            "run_identity_git_commit_unambiguous",
            "run_identity_git_dirty_unambiguous",
            "run_identity_git_dirty=false",
            "run_identity_git_commit_matches_runner",
            "run_identity_model_unambiguous",
            "run_identity_model_matches_requested",
            "trace_tokenizer_identity_available",
            "runtime_tokenizer_verified",
            pair_check_name,
        )
    )
    failed_checks = [name for name, passed in checks.items() if not passed]
    return {
        "available": available,
        "passed": available and not failed_checks,
        "checks": checks,
        "failed_checks": failed_checks,
        "pairs": pairs,
        "raw_metrics": {
            "root": raw_metrics.get("root"),
            "files": raw_metrics.get("files", []),
            "parse_errors": raw_metrics.get("parse_errors", []),
            "foreign_run_ids": raw_metrics.get("foreign_run_ids", []),
            "event_count": len(events),
        },
        "run_identity": identity,
        "performance_claim_eligible": False,
    }


def _saver_same_boundary_pressure_contract(
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build a bounded, pair-local displacement pool and capacity contract."""
    selected_pair_index = getattr(
        args, "_saver_same_boundary_selected_pair_index", None
    )
    if selected_pair_index not in {0, 1}:
        raise ValueError(
            "saver-same-boundary pressure requires one selected pair"
        )
    gpu_blocks = getattr(args, "_discovered_num_gpu_blocks", None)
    if not _is_strict_int(gpu_blocks, minimum=1):
        raise ValueError(
            "saver-same-boundary pressure requires discovered GPU blocks"
        )
    block_tokens = int(getattr(args, "service_gate_block_tokens", 16))
    model_params = getattr(args, "_resolved_model_params", None)
    if not isinstance(model_params, dict):
        model_path = _resolve_model_path(args)
        model_params = _model_params(
            str(args.model),
            getattr(args, "_cfg", {}).get("model_params", {}),
            model_path=model_path,
        )
    bytes_per_token = int(model_params.get("bytes_per_token", 0) or 0)
    if bytes_per_token <= 0:
        raise ValueError("saver-same-boundary KV geometry is unavailable")
    block_bytes = bytes_per_token * block_tokens
    cpu_capacity_blocks = int(
        float(getattr(args, "lmcache_cpu_gb", 0.0)) * 1024**3
    ) // block_bytes
    ssd_capacity_blocks = int(
        float(getattr(args, "saver_ssd_gb", 0.0)) * 1024**3
    ) // block_bytes
    if min(cpu_capacity_blocks, ssd_capacity_blocks) <= 0:
        raise ValueError(
            "saver-same-boundary CPU/SSD block capacity is unavailable"
        )
    prepared = getattr(args, "_trace_pair_diagnostic_input", None)
    selected = prepared[0] if isinstance(prepared, tuple) and prepared else None
    replay_offset = selected_pair_index * 2 + 1
    if not isinstance(selected, list) or replay_offset >= len(selected):
        raise ValueError(
            "saver-same-boundary selected trace pair is unavailable"
        )
    replay = selected[replay_offset]
    token_evidence = getattr(
        args, "_saver_same_boundary_selected_prompt_tokens", {}
    )
    evidence = (
        token_evidence.get(str(replay.get("request_id")))
        if isinstance(token_evidence, dict)
        else None
    )
    target_tokens = (
        evidence.get("token_count") if isinstance(evidence, dict) else None
    )
    if not _is_strict_int(target_tokens, minimum=1):
        raise ValueError(
            "saver-same-boundary target tokenizer evidence is unavailable"
        )
    target_output_tokens = replay.get("output_tokens")
    if not _is_strict_int(target_output_tokens, minimum=1):
        raise ValueError(
            "saver-same-boundary target output geometry is unavailable"
        )
    target_prefix_blocks = int(target_tokens) // block_tokens
    target_occupancy_blocks = math.ceil(
        (int(target_tokens) + int(target_output_tokens)) / block_tokens
    )

    workload = _build_tier_stress_workload(
        model_id=str(args.model),
        gpu_util=float(args.gpu_memory_utilization),
        context_len=int(args.context_len),
        cpu_capacity_gb=float(getattr(args, "lmcache_cpu_gb", 0.032)),
        seed=int(args.seed),
        gpu_blocks=getattr(args, "_num_gpu_blocks", None),
    )
    pressure: list[dict[str, Any]] = []
    for phase in workload.phases[2:-1]:
        prompts = list(phase.prompts)
        if not prompts:
            continue
        for prompt in prompts:
            pressure.append(
                {
                    # Generic tier-stress phase names imply placement that this
                    # correctness probe has not yet observed. Use one neutral
                    # displacement phase and let the gate prove placement.
                    "phase": "displacement",
                    "source_phase": phase.name,
                    "prompt": str(prompt),
                    "phase_min_delay_s": 0.0,
                }
            )
    if not pressure:
        raise ValueError("saver-same-boundary tier_stress pressure is empty")
    output_tokens = int(args.output_len)
    if output_tokens <= 0:
        raise ValueError("saver-same-boundary requires positive --output-len")
    return pressure, {
        "schema": "saver.same-boundary-displacement-pressure.v2",
        "source_workload": workload.name,
        "bounded": True,
        "pool_request_count": len(pressure),
        "pair_count": 1,
        "context_len": int(args.context_len),
        "gpu_util": float(args.gpu_memory_utilization),
        "cpu_capacity_gb": float(getattr(args, "lmcache_cpu_gb", 0.032)),
        "ssd_capacity_gb": float(getattr(args, "saver_ssd_gb", 0.0)),
        "block_tokens": block_tokens,
        "block_bytes": block_bytes,
        "geometry_bytes_per_token": bytes_per_token,
        "geometry_source": model_params.get("geometry_source"),
        "gpu_capacity_blocks": int(gpu_blocks),
        "cpu_capacity_blocks": cpu_capacity_blocks,
        "ssd_capacity_blocks": ssd_capacity_blocks,
        "target_prefix_blocks": target_prefix_blocks,
        "target_occupancy_blocks": target_occupancy_blocks,
        "output_tokens": output_tokens,
        "primer_planned_delay_s": workload.phases[0].min_delay_s,
        "reference_planned_delay_s": workload.phases[1].min_delay_s,
        "candidate_planned_delay_s": workload.phases[-1].min_delay_s,
        "policy_mode": "lru",
        "placement_authority": "gate_time_reclassification_and_receipt",
    }


def _saver_same_boundary_pair_pressure(
    pressure: list[dict[str, Any]],
    pair_index: int,
    *,
    args: argparse.Namespace,
    pressure_contract: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select the shortest exact-token pressure prefix within the SSD budget."""
    prefix = f"[SAVER same-boundary pressure pair {pair_index:02d}]\n"
    tokenizer = getattr(args, "_saver_same_boundary_tokenizer", None)
    if tokenizer is None or tokenizer is False:
        raise ValueError(
            "saver-same-boundary pressure tokenizer is unavailable"
        )
    block_tokens = int(pressure_contract["block_tokens"])
    output_tokens = int(pressure_contract["output_tokens"])
    encoded_pool: list[dict[str, Any]] = []
    for item in pressure:
        prompt = prefix + str(item["prompt"])
        try:
            token_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
        except Exception as exc:
            raise ValueError(
                "saver-same-boundary could not tokenize displacement pressure"
            ) from exc
        if not token_ids:
            raise ValueError(
                "saver-same-boundary displacement prompt is empty"
            )
        allocated_blocks = math.ceil(
            (len(token_ids) + output_tokens) / block_tokens
        )
        encoded_pool.append(
            {
                "phase": "displacement",
                "source_phase": item.get("source_phase"),
                "prompt": prompt,
                "phase_min_delay_s": item.get("phase_min_delay_s", 0.0),
                "token_count": len(token_ids),
                "allocated_blocks": allocated_blocks,
            }
        )
    if not encoded_pool:
        raise ValueError("saver-same-boundary displacement pool is empty")
    request_safety_blocks = max(
        item["allocated_blocks"] for item in encoded_pool
    )
    required_pressure_blocks = (
        int(pressure_contract["gpu_capacity_blocks"])
        + int(pressure_contract["cpu_capacity_blocks"])
        + request_safety_blocks
    )
    conservative_ssd_blocks = (
        int(pressure_contract["target_occupancy_blocks"])
        + int(pressure_contract["cpu_capacity_blocks"])
        + 2 * request_safety_blocks
    )
    if conservative_ssd_blocks > int(pressure_contract["ssd_capacity_blocks"]):
        raise ValueError(
            "saver-same-boundary displacement cannot preserve target in SSD "
            "within the requested capacity"
        )
    materialized: list[dict[str, Any]] = []
    pressure_blocks = 0
    for item in encoded_pool:
        materialized.append(item)
        pressure_blocks += int(item["allocated_blocks"])
        if pressure_blocks >= required_pressure_blocks:
            break
    if pressure_blocks < required_pressure_blocks:
        raise ValueError(
            "saver-same-boundary displacement pool cannot cross GPU and CPU"
        )
    backed_blocks_upper_bound = (
        int(pressure_contract["target_occupancy_blocks"])
        + max(
            0,
            pressure_blocks - int(pressure_contract["gpu_capacity_blocks"]),
        )
    )
    if backed_blocks_upper_bound > int(pressure_contract["ssd_capacity_blocks"]):
        raise ValueError(
            "saver-same-boundary selected displacement exceeds SSD capacity"
        )
    prompt_hashes = [
        hashlib.sha256(item["prompt"].encode("utf-8")).hexdigest()
        for item in materialized
    ]
    if len(set(prompt_hashes)) != len(prompt_hashes):
        raise ValueError(
            "saver-same-boundary displacement prompts are not content-distinct"
        )
    return materialized, {
        "pair_index": pair_index,
        "prefix_sha256": hashlib.sha256(prefix.encode("utf-8")).hexdigest(),
        "prompt_sha256": prompt_hashes,
        "phases": [item["phase"] for item in materialized],
        "source_phases": [item.get("source_phase") for item in materialized],
        "phase_min_delays_s": [
            item["phase_min_delay_s"] for item in materialized
        ],
        "request_count": len(materialized),
        "token_counts": [item["token_count"] for item in materialized],
        "allocated_blocks": [
            item["allocated_blocks"] for item in materialized
        ],
        "pressure_blocks": pressure_blocks,
        "required_pressure_blocks": required_pressure_blocks,
        "request_safety_blocks": request_safety_blocks,
        "backed_blocks_upper_bound": backed_blocks_upper_bound,
        "ssd_capacity_blocks": int(pressure_contract["ssd_capacity_blocks"]),
        "budget_passed": True,
    }


def _saver_same_boundary_planned_delay_s(replay_spec: dict[str, Any]) -> float:
    """Return one bounded phase-boundary delay from a replay specification."""
    planned_delay = replay_spec.get("planned_delay_s", 0.0)
    if isinstance(planned_delay, bool):
        raise ValueError("saver-same-boundary planned delay must be numeric")
    try:
        delay_s = float(planned_delay)
    except (TypeError, ValueError) as exc:
        raise ValueError("saver-same-boundary planned delay must be numeric") from exc
    if (
        not math.isfinite(delay_s)
        or delay_s < 0
        or delay_s > _SAVER_SAME_BOUNDARY_MAX_PHASE_DELAY_S
    ):
        raise ValueError(
            "saver-same-boundary planned delay must be within "
            f"[0, {_SAVER_SAME_BOUNDARY_MAX_PHASE_DELAY_S}] seconds"
        )
    return delay_s


async def _run_trace_pair_diagnostic(args: argparse.Namespace) -> dict[str, Any]:
    """Replay trace pairs serially; SAVER mode is a physical correctness probe."""
    prepared = getattr(args, "_trace_pair_diagnostic_input", None)
    if prepared is None:
        prepared = _load_trace_pair_diagnostic_rows(
            args.diagnostic_trace_path, args.diagnostic_request_ids
        )
    selected, manifest, trace_path = prepared
    served_model = _served_model_name(args)
    timeout = aiohttp.ClientTimeout(total=600, connect=10, sock_read=300)
    records: list[dict[str, Any]] = []
    diagnostic_mode = getattr(args, "trace_pair_diagnostic_mode", "cross-boundary")
    pressure_contract: dict[str, Any] | None = None
    selected_pair_index = getattr(
        args, "_saver_same_boundary_selected_pair_index", None
    )
    if diagnostic_mode != "saver-same-boundary" and selected_pair_index is not None:
        raise ValueError("only saver-same-boundary can select one diagnostic pair")
    if selected_pair_index is not None and selected_pair_index not in {0, 1}:
        raise ValueError("saver-same-boundary selected pair index must be 0 or 1")
    async with aiohttp.ClientSession(timeout=timeout) as session:
        replays: list[dict[str, Any]] = []
        if diagnostic_mode == "cross-boundary":
            replays = [
                {
                    "request": request,
                    "request_id": str(request["request_id"]),
                    "role": "observation",
                    "pair_index": None,
                    "pressure_index": None,
                }
                for request in selected
            ]
        elif diagnostic_mode == "same-boundary":
            for pair_index in range(0, len(selected), 2):
                primer, replay = selected[pair_index : pair_index + 2]
                replays.extend(
                    [
                        {
                            "request": primer,
                            "request_id": f"{primer['request_id']}:primer",
                            "role": "primer",
                            "pair_index": pair_index // 2,
                            "pressure_index": None,
                        },
                        {
                            "request": replay,
                            "request_id": f"{replay['request_id']}:reference",
                            "role": "reference",
                            "pair_index": pair_index // 2,
                            "pressure_index": None,
                        },
                        {
                            "request": replay,
                            "request_id": f"{replay['request_id']}:candidate",
                            "role": "candidate",
                            "pair_index": pair_index // 2,
                            "pressure_index": None,
                        },
                    ]
                )
        elif diagnostic_mode == "saver-same-boundary":
            pressure, pressure_contract = _saver_same_boundary_pressure_contract(args)
            pressure_contract = {
                **pressure_contract,
                "pairs": [],
            }
            for pair_index in range(0, len(selected), 2):
                primer, replay = selected[pair_index : pair_index + 2]
                stable_pair_index = pair_index // 2
                if (
                    selected_pair_index is not None
                    and stable_pair_index != selected_pair_index
                ):
                    continue
                pair_pressure, pair_pressure_contract = _saver_same_boundary_pair_pressure(
                    pressure,
                    stable_pair_index,
                    args=args,
                    pressure_contract=pressure_contract,
                )
                pressure_contract["pairs"].append(pair_pressure_contract)
                pressure_contract["per_pair_request_count"] = len(pair_pressure)
                pressure_contract["total_pressure_request_count"] = len(
                    pair_pressure
                )
                replays.extend(
                    [
                        {
                            "request": primer,
                            "request_id": _saver_same_boundary_request_id(
                                stable_pair_index, "primer"
                            ),
                            "role": "primer",
                            "pair_index": stable_pair_index,
                            "pressure_index": None,
                            "planned_delay_s": pressure_contract.get(
                                "primer_planned_delay_s", 0.0
                            ),
                        },
                        {
                            "request": replay,
                            "request_id": _saver_same_boundary_request_id(
                                stable_pair_index, "reference"
                            ),
                            "role": "reference",
                            "pair_index": stable_pair_index,
                            "pressure_index": None,
                            "planned_delay_s": pressure_contract.get(
                                "reference_planned_delay_s", 0.0
                            ),
                        },
                    ]
                )
                previous_pressure_phase: str | None = None
                for pressure_index, pressure_request in enumerate(pair_pressure):
                    pressure_phase = str(pressure_request["phase"])
                    phase_boundary = pressure_phase != previous_pressure_phase
                    replays.append(
                        {
                            "request": {
                                "request_id": None,
                                "prompt": pressure_request["prompt"],
                                "prompt_tokens": pressure_request["token_count"],
                                "output_tokens": pressure_contract["output_tokens"],
                            },
                            "request_id": _saver_same_boundary_request_id(
                                stable_pair_index,
                                "pressure",
                                pressure_index=pressure_index,
                            ),
                            "role": "pressure",
                            "pair_index": stable_pair_index,
                            "pressure_index": pressure_index,
                            "pressure_phase": pressure_phase,
                            "planned_delay_s": (
                                pressure_request.get("phase_min_delay_s", 0.0)
                                if phase_boundary
                                else 0.0
                            ),
                        }
                    )
                    previous_pressure_phase = pressure_phase
                replays.append(
                    {
                        "request": replay,
                        "request_id": _saver_same_boundary_request_id(
                            stable_pair_index, "candidate"
                        ),
                        "role": "candidate",
                        "pair_index": stable_pair_index,
                        "pressure_index": None,
                        "planned_delay_s": pressure_contract.get(
                            "candidate_planned_delay_s", 0.0
                        ),
                        "kv_transfer_params": (
                            _saver_same_boundary_candidate_gate_params(
                                args, stable_pair_index
                            )
                        ),
                    }
                )
        else:
            raise ValueError("unsupported trace-pair diagnostic mode")
        for order, replay_spec in enumerate(replays):
            request = replay_spec["request"]
            request_id = replay_spec["request_id"]
            role = replay_spec["role"]
            planned_delay_s = (
                _saver_same_boundary_planned_delay_s(replay_spec)
                if diagnostic_mode == "saver-same-boundary"
                else 0.0
            )
            if planned_delay_s > 0:
                await asyncio.sleep(planned_delay_s)
            request_kwargs: dict[str, Any] = {
                "source_request_id": request_id,
                "prompt": str(request["prompt"]),
                "max_tokens": int(request["output_tokens"]),
                "model": served_model,
            }
            if replay_spec.get("kv_transfer_params") is not None:
                request_kwargs["kv_transfer_params"] = replay_spec[
                    "kv_transfer_params"
                ]
            record = await _send_trace_pair_diagnostic_request(
                session,
                f"http://127.0.0.1:{args.port}",
                **request_kwargs,
            )
            record["request_order"] = order
            record["source_trace_request_id"] = (
                str(request["request_id"])
                if request.get("request_id") is not None
                else None
            )
            source_token_evidence = getattr(
                args, "_saver_same_boundary_selected_prompt_tokens", {}
            )
            if record["source_trace_request_id"] is not None and isinstance(
                source_token_evidence, dict
            ):
                record["source_prompt_token_evidence"] = source_token_evidence.get(
                    record["source_trace_request_id"]
                )
            record["diagnostic_role"] = role
            record["pair_index"] = replay_spec["pair_index"]
            record["pressure_index"] = replay_spec["pressure_index"]
            if diagnostic_mode == "saver-same-boundary":
                record["planned_delay_s"] = planned_delay_s
            if "pressure_phase" in replay_spec:
                record["pressure_phase"] = replay_spec["pressure_phase"]
            record["source_prompt_sha256"] = hashlib.sha256(
                str(request["prompt"]).encode("utf-8")
            ).hexdigest()
            record["expected_output_tokens"] = int(request["output_tokens"])
            record["expected_prompt_tokens"] = int(request.get("prompt_tokens", 0))
            records.append(record)
    if diagnostic_mode != "saver-same-boundary":
        validation = _validate_trace_pair_diagnostic_results(
            records,
            args.connector_mode,
            diagnostic_mode,
        )
        return {
            "schema_version": 1,
            "diagnostic_only": True,
            "performance_metrics": None,
            "connector_mode": args.connector_mode,
            "diagnostic_mode": diagnostic_mode,
            "run_id": getattr(args, "_metrics_run_id", ""),
            "trace": {
                "path": str(trace_path),
                "trace_sha256": manifest.get("trace_sha256"),
                "request_ids": list(args.diagnostic_request_ids),
            },
            "requests": records,
            "validation": validation,
        }

    server_contract = dict(
        getattr(args, "_saver_same_boundary_server_contract", {}) or {}
    )
    return {
        "_saver_same_boundary_pending": True,
        "records": records,
        "server_contract": server_contract,
        "pressure_contract": pressure_contract,
        "trace_path": str(trace_path),
        "initial_manifest": manifest,
        "served_model": served_model,
        "expected_pair_indices": (
            [selected_pair_index]
            if selected_pair_index is not None
            else [0, 1]
        ),
        "pair_isolation": getattr(args, "_saver_same_boundary_pair_isolation", None),
    }


async def _run_saver_same_boundary_pair_isolated_diagnostic(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run, stop and validate each SAVER pair before the next pair can start."""
    output_dir = _require_artifact_owner(args)
    base_contract = dict(
        getattr(args, "_saver_same_boundary_server_contract", {}) or {}
    )
    if not base_contract:
        raise ValueError("saver-same-boundary server contract is unavailable")
    original_runtime_parent = getattr(args, "runtime_parent", None)
    original_selected_pair_index = getattr(
        args, "_saver_same_boundary_selected_pair_index", None
    )
    pair_results: list[dict[str, Any]] = []
    args._saver_same_boundary_probe_nonce = secrets.token_hex(16)
    try:
        for pair_index in (0, 1):
            pair_root = output_dir / "pairs" / f"p{pair_index:02d}"
            runtime_parent = pair_root / "runtime"
            runtime_parent.mkdir(parents=True, exist_ok=False)
            args.runtime_parent = str(runtime_parent)
            args._saver_same_boundary_selected_pair_index = pair_index
            args._saver_same_boundary_pair_nonce = secrets.token_hex(16)
            args._saver_same_boundary_pair_nonces = {
                pair_index: args._saver_same_boundary_pair_nonce
            }
            args._saver_same_boundary_pair_isolation = None
            diagnostic_config = _saver_same_boundary_pair_diagnostic_config(
                args, pair_index
            )
            candidate_gate_params = _saver_same_boundary_candidate_gate_params(
                args, pair_index
            )
            args._saver_same_boundary_diagnostic_config = diagnostic_config
            server_contract = {
                **base_contract,
                "diagnostic_connector": {
                    "name": _SAVER_SAME_BOUNDARY_CONNECTOR_NAME,
                    "module": _SAVER_SAME_BOUNDARY_CONNECTOR_MODULE,
                    "gate_mode": diagnostic_config["diagnostic_gate_mode"],
                },
                "diagnostic_config": diagnostic_config,
                "candidate_gate_params": candidate_gate_params,
            }
            args._saver_same_boundary_server_contract = server_contract
            proc: subprocess.Popen | None = None
            try:
                proc = _start_server(args)
                runtime_root = Path(str(args._runtime_root)).resolve()
                pair_isolation = {
                    "pair_index": pair_index,
                    "server_pid": getattr(args, "_server_pid", None),
                    "run_id": str(getattr(args, "_metrics_run_id", "") or ""),
                    "runtime_root": str(runtime_root),
                    "metrics_root": str(runtime_root / "metrics"),
                    "ssd_root": str(runtime_root / "ssd"),
                    "pair_root": str(pair_root.resolve()),
                }
                args._saver_same_boundary_pair_isolation = pair_isolation
                pending = await _run_trace_pair_diagnostic(args)
                shutdown = _terminate_owned_server(proc)
                proc = None
                if not isinstance(shutdown, dict):
                    shutdown = {
                        "schema": "saver.owned-process-group-shutdown.v1",
                        "available": False,
                        "clean": True,
                    }
                pair_isolation["shutdown"] = shutdown
                pair_result = _finalize_saver_same_boundary_diagnostic(args, pending)
                if pair_result.get("pair_index") != pair_index:
                    raise ValueError(
                        "saver-same-boundary finalizer returned a mismatched pair index"
                    )
                pair_result.setdefault("checks", {})[
                    "owned_process_group_shutdown_clean"
                ] = shutdown.get("clean") is True
                if shutdown.get("clean") is not True:
                    pair_result["passed"] = False
                    pair_result["failed_checks"] = list(
                        dict.fromkeys(
                            [
                                *pair_result.get("failed_checks", []),
                                "owned_process_group_shutdown_clean",
                            ]
                        )
                    )
                    validation = pair_result.get("validation")
                    if isinstance(validation, dict):
                        validation["exact_match"] = False
                        same_boundary = validation.get(
                            "same_boundary_correctness"
                        )
                        if isinstance(same_boundary, dict):
                            same_boundary["passed"] = False
                            same_boundary["checks"][
                                "owned_process_group_shutdown_clean"
                            ] = False
                            same_boundary["failed_checks"] = list(
                                dict.fromkeys(
                                    [
                                        *same_boundary.get(
                                            "failed_checks", []
                                        ),
                                        "owned_process_group_shutdown_clean",
                                    ]
                                )
                            )
                pair_results.append(pair_result)
            except BaseException as exc:
                if proc is not None:
                    shutdown = _terminate_owned_server(proc)
                    pair_isolation = getattr(
                        args, "_saver_same_boundary_pair_isolation", None
                    )
                    if isinstance(pair_isolation, dict):
                        pair_isolation["shutdown"] = shutdown
                    proc = None
                pair_results.append(
                    {
                        "pair_index": pair_index,
                        "available": False,
                        "passed": False,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "pair_isolation": getattr(
                            args, "_saver_same_boundary_pair_isolation", None
                        ),
                    }
                )
            if pair_results[-1].get("passed") is not True:
                break
    finally:
        args.runtime_parent = original_runtime_parent
        args._saver_same_boundary_selected_pair_index = original_selected_pair_index
        # Pair runtime roots are already below the artifact root.  Keeping them
        # in place preserves both raw shards instead of moving only the last
        # pair's metrics during normal run finalization.
        args._runtime_root = ""

    completed_pair_indices = [
        result.get("pair_index")
        for result in pair_results
        if _is_strict_int(result.get("pair_index"), minimum=0)
    ]
    isolation_records = [
        result.get("pair_isolation")
        for result in pair_results
        if isinstance(result.get("pair_isolation"), dict)
    ]
    isolation_fields = ("run_id", "runtime_root", "metrics_root", "ssd_root")
    isolation_checks = {
        "two_pairs_completed": completed_pair_indices == [0, 1],
        "pair_runs_independent": (
            len(isolation_records) == 2
            and all(
                isinstance(record.get(field), str) and record.get(field)
                for record in isolation_records
                for field in isolation_fields
            )
            and all(
                len({record[field] for record in isolation_records}) == 2
                for field in isolation_fields
            )
        ),
        "first_pair_failure_stops_second": (
            not pair_results
            or pair_results[0].get("passed") is True
            or len(pair_results) == 1
        ),
    }
    pair_checks = {
        f"pair-{result.get('pair_index')}.passed": result.get("passed") is True
        for result in pair_results
        if _is_strict_int(result.get("pair_index"), minimum=0)
    }
    checks = {**isolation_checks, **pair_checks}
    failed_checks = [name for name, passed in checks.items() if not passed]
    passed = not failed_checks and len(pair_results) == 2
    available = len(pair_results) == 2 and all(
        result.get("available") is True for result in pair_results
    )
    first_failed_pair: dict[str, Any] | None = None
    for pair_result in pair_results:
        if pair_result.get("passed") is True:
            continue
        failure_code = pair_result.get("failure_code")
        for pair in pair_result.get("pairs", []):
            if not isinstance(pair, dict):
                continue
            chain = pair.get("diagnostic_chain")
            terminal_failures = (
                chain.get("failed_terminal_events", [])
                if isinstance(chain, dict)
                else []
            )
            if not terminal_failures and isinstance(chain, dict):
                # Preserve compatibility with previously materialized local
                # diagnostic artifacts while new runs emit one time-sorted
                # terminal sequence.
                terminal_failures = [
                    *chain.get("conflicting_terminal_events", []),
                    *chain.get("binding_conflict_events", []),
                ]
            if terminal_failures and isinstance(terminal_failures[0], dict):
                event = terminal_failures[0].get("event")
                code = event.get("failure_code") if isinstance(event, dict) else None
                if isinstance(code, str) and code:
                    failure_code = code
                else:
                    failure_code = None
            if isinstance(failure_code, str) and failure_code:
                break
        if not isinstance(failure_code, str) or not failure_code:
            failure_code = (
                "owned_process_group_shutdown_unclean"
                if "owned_process_group_shutdown_clean"
                in pair_result.get("failed_checks", [])
                else pair_result.get("error_type") or "validation_failed"
            )
        first_failed_pair = {
            "pair_index": pair_result.get("pair_index"),
            "failure_code": failure_code,
            "failed_checks": list(pair_result.get("failed_checks", [])),
            "error_type": pair_result.get("error_type"),
            "error": pair_result.get("error"),
        }
        break
    return {
        "schema": "saver.same-boundary-correctness-probe.v1",
        "diagnostic_only": True,
        "performance_claim_eligible": False,
        "performance_metrics": None,
        "connector_mode": args.connector_mode,
        "diagnostic_mode": "saver-same-boundary",
        "available": available,
        "passed": passed,
        "checks": checks,
        "failed_checks": failed_checks,
        "pair_runs": pair_results,
        "pair_isolation": isolation_records,
        "raw_metrics": [
            {
                "pair_index": result.get("pair_index"),
                "raw_metrics": result.get("raw_metrics"),
            }
            for result in pair_results
        ],
        "server_contracts": [
            {
                "pair_index": result.get("pair_index"),
                "server_contract": result.get("server_contract"),
            }
            for result in pair_results
        ],
        "trace": next(
            (
                result.get("trace")
                for result in pair_results
                if isinstance(result.get("trace"), dict)
            ),
            None,
        ),
        "pairs": [
            pair
            for result in pair_results
            for pair in result.get("pairs", [])
            if isinstance(pair, dict)
        ],
        "stopped_before_pair_index": (
            1
            if len(pair_results) == 1 and pair_results[0].get("passed") is not True
            else None
        ),
        "first_failed_pair": first_failed_pair,
        "probe_nonce": getattr(args, "_saver_same_boundary_probe_nonce", None),
        "validation": {
            "exact_match": passed,
            "diagnostic_only": True,
            "same_boundary_correctness": {
                "available": available,
                "passed": passed,
                "checks": checks,
                "failed_checks": failed_checks,
            },
        },
    }


def _finalize_saver_same_boundary_diagnostic(
    args: argparse.Namespace,
    pending: dict[str, Any],
) -> dict[str, Any]:
    """Validate a SAVER probe only after its owned server has fully stopped."""
    if pending.get("_saver_same_boundary_pending") is not True:
        raise ValueError("saver-same-boundary diagnostic finalizer requires pending replay")
    records = pending.get("records")
    server_contract = pending.get("server_contract")
    trace_path_value = pending.get("trace_path")
    initial_manifest = pending.get("initial_manifest")
    if not (
        isinstance(records, list)
        and isinstance(server_contract, dict)
        and isinstance(trace_path_value, str)
        and isinstance(initial_manifest, dict)
    ):
        raise ValueError("saver-same-boundary pending replay is incomplete")
    expected_pair_indices = pending.get("expected_pair_indices")
    if not (
        isinstance(expected_pair_indices, list)
        and len(expected_pair_indices) == 1
        and _is_strict_int(expected_pair_indices[0], minimum=0)
    ):
        raise ValueError(
            "saver-same-boundary isolated finalizer requires one exact pair index"
        )
    pair_index = int(expected_pair_indices[0])
    pair_isolation = pending.get("pair_isolation")
    if not (
        isinstance(pair_isolation, dict)
        and pair_isolation.get("pair_index") == pair_index
    ):
        raise ValueError(
            "saver-same-boundary pair isolation identity does not match pending replay"
        )
    trace_path = Path(trace_path_value)
    _complete_requests, final_manifest, trace_identity = (
        _verify_saver_same_boundary_trace_stability(args, trace_path)
    )
    if final_manifest != initial_manifest:
        raise ValueError("saver-same-boundary trace manifest changed before validation")

    # This raw read intentionally follows server termination in ``main`` so
    # worker shards have completed their final flush before enumeration/hash.
    raw_metrics = _read_saver_same_boundary_raw_metrics(args)
    runtime_tokenizer_verification = getattr(
        args, "_trace_token_lcp_verification", None
    )
    same_boundary = _validate_saver_same_boundary_probe(
        records,
        raw_metrics,
        expected_run_id=str(getattr(args, "_metrics_run_id", "") or ""),
        expected_model=str(args.model),
        expected_git_commit=str(getattr(args, "_git_commit", "") or ""),
        tokenizer_identity=final_manifest.get("tokenizer"),
        runtime_tokenizer_verification=runtime_tokenizer_verification,
        block_tokens=int(server_contract.get("block_tokens", 0) or 0),
        server_contract=server_contract,
        expected_pair_indices=pending.get("expected_pair_indices"),
    )
    validation = {
        "exact_match": same_boundary["passed"],
        "diagnostic_only": True,
        "same_boundary_correctness": same_boundary,
    }
    return {
        "schema": "saver.same-boundary-correctness-probe.v1",
        "diagnostic_only": True,
        "performance_claim_eligible": False,
        "performance_metrics": None,
        "connector_mode": args.connector_mode,
        "diagnostic_mode": "saver-same-boundary",
        "pair_index": pair_index,
        "run_id": getattr(args, "_metrics_run_id", ""),
        "available": same_boundary["available"],
        "passed": same_boundary["passed"],
        "checks": same_boundary["checks"],
        "failed_checks": same_boundary["failed_checks"],
        "pairs": same_boundary["pairs"],
        "server_contract": server_contract,
        "pair_isolation": pair_isolation,
        "pressure_contract": pending.get("pressure_contract"),
        "run_identity": same_boundary["run_identity"],
        "model_identity": {
            "requested_model": str(args.model),
            "resolved_model_path": _resolve_model_path(args),
            "served_model_name": pending.get("served_model"),
            "trace_tokenizer": final_manifest.get("tokenizer"),
        },
        "runtime_tokenizer_verification": runtime_tokenizer_verification,
        "trace": {
            "path": str(trace_path),
            "trace_sha256": final_manifest.get("trace_sha256"),
            "manifest_path": str(trace_path.with_name("manifest.json")),
            "request_ids": list(args.diagnostic_request_ids),
            "selected_prompt_token_evidence": getattr(
                args, "_saver_same_boundary_selected_prompt_tokens", None
            ),
            "preflight_identity": trace_identity,
        },
        "requests": records,
        "raw_metrics": same_boundary["raw_metrics"],
        "validation": validation,
    }


# ═══════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════
# Comprehensive metrics — covers all 5 competition scoring dimensions
# ═══════════════════════════════════════════════════════════════════

def _collect_system_metrics(server_pid: int = 0) -> dict:
    """Collect one process-tree snapshot for the owned vLLM server."""
    info: dict[str, Any] = {}
    process_pids: set[int] = set()
    try:
        import psutil
        if server_pid > 0:
            proc = psutil.Process(server_pid)
        else:
            proc = psutil.Process()
        processes = [proc, *proc.children(recursive=True)]
        rss = 0
        cpu_time = 0.0
        io_read = 0
        io_write = 0
        for process in processes:
            try:
                process_pids.add(process.pid)
                rss += process.memory_info().rss
                cpu = process.cpu_times()
                cpu_time += cpu.user + cpu.system
                io = process.io_counters()
                io_read += io.read_bytes
                io_write += io.write_bytes
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        info["cpu_rss_mb"] = round(rss / (1024 * 1024), 1)
        info["cpu_time_s"] = cpu_time
        info["process_read_bytes"] = io_read
        info["process_write_bytes"] = io_write
        info["sampled_process_count"] = len(process_pids)
        try:
            affinity_cores = len(proc.cpu_affinity())
        except (AttributeError, psutil.AccessDenied):
            affinity_cores = len(os.sched_getaffinity(proc.pid))
        quota_cores: float | None = None
        cpu_max = Path("/sys/fs/cgroup/cpu.max")
        if cpu_max.is_file():
            quota, period = cpu_max.read_text(encoding="utf-8").split()[:2]
            if quota != "max" and float(period) > 0:
                quota_cores = float(quota) / float(period)
        info["cpu_capacity_cores"] = round(
            min(float(affinity_cores), quota_cores)
            if quota_cores is not None
            else float(affinity_cores),
            3,
        )
    except Exception:
        info["cpu_rss_mb"] = 0
        info["cpu_time_s"] = 0.0
        info["process_read_bytes"] = 0
        info["process_write_bytes"] = 0
        info["sampled_process_count"] = 0
        info["cpu_capacity_cores"] = float(os.cpu_count() or 1)

    # Prefer NVML so the sampler does not launch nvidia-smi every interval.
    info["gpu_allocated_mb"] = 0.0
    info["gpu_metric_source"] = "unavailable"
    info["gpu_sm_util_pct"] = None
    info["gpu_util_metric_source"] = "unavailable"
    nvml_available = False
    try:
        import pynvml

        pynvml.nvmlInit()
        nvml_available = True
        memory_by_device_pid: dict[tuple[int, int], int] = {}
        sm_util = 0.0
        matched_samples = 0
        since_us = int((time.time() - 2.0) * 1_000_000)
        for device_index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            for getter_name in (
                "nvmlDeviceGetComputeRunningProcesses",
                "nvmlDeviceGetGraphicsRunningProcesses",
            ):
                getter = getattr(pynvml, getter_name, None)
                if getter is None:
                    continue
                try:
                    running = getter(handle)
                except Exception:
                    continue
                for process in running:
                    pid = int(process.pid)
                    used = int(getattr(process, "usedGpuMemory", 0) or 0)
                    if pid in process_pids and 0 <= used < 2**60:
                        memory_by_device_pid[(device_index, pid)] = used
            try:
                samples = pynvml.nvmlDeviceGetProcessUtilization(handle, since_us)
            except Exception:
                samples = []
            latest_by_pid: dict[int, Any] = {}
            for sample in samples:
                if int(sample.pid) in process_pids:
                    previous = latest_by_pid.get(int(sample.pid))
                    if previous is None or sample.timeStamp > previous.timeStamp:
                        latest_by_pid[int(sample.pid)] = sample
            sm_util += sum(float(sample.smUtil) for sample in latest_by_pid.values())
            matched_samples += len(latest_by_pid)
        info["gpu_allocated_mb"] = round(
            sum(memory_by_device_pid.values()) / (1024 * 1024), 1
        )
        info["gpu_metric_source"] = (
            "nvml-process-tree"
            if memory_by_device_pid
            else "unavailable-no-matched-process"
        )
        if matched_samples:
            info["gpu_sm_util_pct"] = sm_util
            info["gpu_util_metric_source"] = "nvml-process-tree"
        else:
            info["gpu_util_metric_source"] = "unavailable-no-process-sample"
        pynvml.nvmlShutdown()
    except Exception:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    if not nvml_available:
        try:
            nvidia_smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
            result = subprocess.run(
                [
                    nvidia_smi,
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            gpu_mb = 0.0
            matched_process = False
            for line in result.stdout.splitlines():
                fields = [field.strip() for field in line.split(",")]
                if len(fields) != 2:
                    continue
                try:
                    if int(fields[0]) in process_pids:
                        gpu_mb += float(fields[1])
                        matched_process = True
                except ValueError:
                    continue
            info["gpu_allocated_mb"] = round(gpu_mb, 1)
            info["gpu_metric_source"] = (
                "nvidia-smi-process-tree"
                if matched_process
                else "unavailable-no-matched-process"
            )
        except Exception:
            pass
    return info


class _SystemMetricsSampler:
    """Low-frequency sampler that preserves process-tree peak observations."""

    def __init__(self, server_pid: int, interval_s: float = 1.0):
        import threading
        self.server_pid = server_pid
        self.interval_s = interval_s
        self.samples: list[tuple[float, dict[str, Any]]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _sample(self) -> tuple[float, dict[str, Any]]:
        started = time.monotonic()
        metrics = _collect_system_metrics(self.server_pid)
        finished = time.monotonic()
        metrics["collector_duration_s"] = finished - started
        return finished, metrics

    def _run(self) -> None:
        while not self._stop.is_set():
            self.samples.append(self._sample())
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=self.interval_s + 6)
        self.samples.append(self._sample())
        if not self.samples:
            return {}
        first_t, first = self.samples[0]
        last_t, last = self.samples[-1]
        result = dict(last)
        result["cpu_rss_peak_mb"] = max(
            sample.get("cpu_rss_mb", 0) for _, sample in self.samples
        )
        result["gpu_mem_peak_mb"] = max(
            sample.get("gpu_allocated_mb", 0) for _, sample in self.samples
        )
        result["cpu_rss_idle_mb"] = float(first.get("cpu_rss_mb", 0) or 0)
        result["cpu_rss_delta_mb"] = max(
            0.0, result["cpu_rss_peak_mb"] - result["cpu_rss_idle_mb"]
        )
        result["gpu_mem_idle_mb"] = float(first.get("gpu_allocated_mb", 0) or 0)
        result["gpu_mem_delta_mb"] = max(
            0.0, result["gpu_mem_peak_mb"] - result["gpu_mem_idle_mb"]
        )
        elapsed = max(1e-6, last_t - first_t)
        cpu_delta = max(0.0, last.get("cpu_time_s", 0) - first.get("cpu_time_s", 0))
        result["sample_window_s"] = elapsed
        result["cpu_core_seconds"] = cpu_delta
        result["cpu_pct"] = round(cpu_delta / elapsed * 100.0, 1)
        interval_cpu_pct: list[float] = []
        for (before_t, before), (after_t, after) in zip(
            self.samples, self.samples[1:], strict=False
        ):
            interval = after_t - before_t
            if interval <= 0:
                continue
            interval_cpu_pct.append(
                max(
                    0.0,
                    float(after.get("cpu_time_s", 0) or 0)
                    - float(before.get("cpu_time_s", 0) or 0),
                )
                / interval
                * 100.0
            )
        sorted_cpu = sorted(interval_cpu_pct)

        def percentile(values: list[float], fraction: float) -> float | None:
            if not values:
                return None
            position = (len(values) - 1) * fraction
            lower = int(position)
            upper = min(len(values) - 1, lower + 1)
            weight = position - lower
            return values[lower] * (1.0 - weight) + values[upper] * weight

        result["cpu_pct_p50"] = percentile(sorted_cpu, 0.50)
        result["cpu_pct_p95"] = percentile(sorted_cpu, 0.95)
        capacity = max(
            1e-6,
            min(
                float(sample.get("cpu_capacity_cores", 1) or 1)
                for _, sample in self.samples
            ),
        )
        result["cpu_capacity_cores"] = capacity
        result["cpu_pct_normalized"] = round(result["cpu_pct"] / capacity, 2)
        result["cpu_saturation_fraction"] = (
            sum(value / capacity >= 90.0 for value in interval_cpu_pct)
            / len(interval_cpu_pct)
            if interval_cpu_pct
            else None
        )
        gpu_util = [
            float(sample["gpu_sm_util_pct"])
            for _, sample in self.samples
            if isinstance(sample.get("gpu_sm_util_pct"), (int, float))
        ]
        sorted_gpu_util = sorted(gpu_util)
        result["gpu_sm_util_pct_mean"] = (
            statistics.mean(gpu_util) if gpu_util else None
        )
        result["gpu_sm_util_pct_p50"] = percentile(sorted_gpu_util, 0.50)
        result["gpu_sm_util_pct_p95"] = percentile(sorted_gpu_util, 0.95)
        result["gpu_util_valid_sample_count"] = len(gpu_util)
        result["gpu_util_metric_source"] = (
            "nvml-process-tree" if gpu_util else "unavailable"
        )
        result["process_read_delta_bytes"] = max(
            0, last.get("process_read_bytes", 0) - first.get("process_read_bytes", 0)
        )
        result["process_write_delta_bytes"] = max(
            0, last.get("process_write_bytes", 0) - first.get("process_write_bytes", 0)
        )
        result["sample_count"] = len(self.samples)
        collector_durations = [
            float(sample.get("collector_duration_s", 0) or 0)
            for _, sample in self.samples
        ]
        result["sampler_collection_time_s"] = sum(collector_durations)
        result["sampler_collection_p95_ms"] = (
            percentile(sorted(collector_durations), 0.95) * 1000.0
            if collector_durations
            else None
        )
        result["sampler_duty_fraction"] = min(
            1.0, sum(collector_durations) / elapsed
        )
        process_tree_valid = bool(
            len(self.samples) >= 2
            and any(
                int(sample.get("sampled_process_count", 0) or 0) > 0
                for _, sample in self.samples
            )
        )
        gpu_memory_valid = any(
            sample.get("gpu_metric_source")
            in {"nvml-process-tree", "nvidia-smi-process-tree"}
            for _, sample in self.samples
        )
        invalid_reasons: list[str] = []
        if not process_tree_valid:
            invalid_reasons.append("owned process tree was not sampled")
        if not gpu_memory_valid:
            invalid_reasons.append("owned GPU process memory was not attributed")
        result["process_tree_valid"] = process_tree_valid
        result["gpu_memory_valid"] = gpu_memory_valid
        result["invalid_reasons"] = invalid_reasons
        result["valid"] = process_tree_valid and gpu_memory_valid
        return result


def _collect_saver_internals(path: str = "", expected_run_id: str = "") -> dict:
    """Collect SAVER internal metrics from the vLLM worker process.

    SAVERMetrics is a per-process singleton.  The connector (running in
    vLLM's worker process) periodically dumps metrics to a file via
    ``SAVERMetrics.dump_to_file()``.  We read that file from the
    benchmark process to get cross-process eviction/ghost/FTLR data.
    """
    info: dict[str, Any] = {}
    try:
        if path and Path(path).is_dir() and expected_run_id:
            from src.integration.vllm.offloading.metrics import aggregate_metrics

            return aggregate_metrics(path, expected_run_id)
        from src.saver.telemetry.metrics_collector import SAVERMetrics
        d = SAVERMetrics.load_from_file(path, expected_run_id=expected_run_id)
        if not d and not expected_run_id:
            d = SAVERMetrics.dump()  # fallback: same-process
        info.update({
            "metrics_schema_version": d.get("schema_version", ""),
            "metrics_run_id": d.get("run_id", ""),
            "metrics_writer_pid": d.get("writer_pid", 0),
            "metrics_git_commit": d.get("git_commit", ""),
            "metrics_git_dirty": d.get("git_dirty", True),
            "metrics_model_id": d.get("model_id", ""),
            "metrics_server_port": d.get("server_port", 0),
            "save_count": d.get("save_count", 0),
            "save_bytes": d.get("save_bytes", 0),
            "save_errors": d.get("save_errors", 0),
            "load_count": d.get("load_count", 0),
            "load_bytes": d.get("load_bytes", 0),
            "load_errors": d.get("load_errors", 0),
            "load_hit_count": d.get("load_hit_count", 0),
            "load_miss_count": d.get("load_miss_count", 0),
            "load_hit_rate": d.get("load_hit_rate", 0.0),
            "external_hit_tokens": d.get("external_hit_tokens", 0),
            "external_lookup_count": d.get("external_lookup_count", 0),
            "external_lookup_positive_count": d.get("external_lookup_positive_count", 0),
            "load_metadata_enqueued_count": d.get("load_metadata_enqueued_count", 0),
            "load_metadata_received_count": d.get("load_metadata_received_count", 0),
            "load_handler_call_count": d.get("load_handler_call_count", 0),
            "load_block_attempt_count": d.get("load_block_attempt_count", 0),
            "load_avg_latency_us": d.get("load_avg_latency_us", 0.0),
            "ghost_hits": d.get("ghost_hits", {}),
            "ghost_total": sum(d.get("ghost_hits", {}).values()),
            "ftrl_updates": d.get("ftrl_updates", 0),
            "policy_weight_updates": d.get("policy_weight_updates", 0),
            "pace_weight_updates": d.get("pace_weight_updates", 0),
            "policy_eviction_learner_commits": d.get(
                "policy_eviction_learner_commits", 0
            ),
            "pace_logical_eviction_commits": d.get(
                "pace_logical_eviction_commits", 0
            ),
            "eviction_count": d.get("eviction_count", 0),
            "forced_eviction_count": d.get("forced_eviction_count", 0),
            "demote_count": d.get("demote_count", 0),
            "demote_bytes": d.get("demote_bytes", 0),
            "promote_count": d.get("promote_count", 0),
            "promote_bytes": d.get("promote_bytes", 0),
            "admission_accepts": d.get("admission_accepts", 0),
            "admission_rejects": d.get("admission_rejects", 0),
            "cpu_usage_mb": d.get("cpu_usage_mb", 0.0),
            "gpu_usage_mb": d.get("gpu_usage_mb", 0.0),
            "ssd_usage_mb": d.get("ssd_usage_mb", 0.0),
            "pinned_blocks": d.get("pinned_blocks", 0),
            "num_requests": d.get("num_requests", 0),
            "ttft_cold_us": d.get("ttft_cold_us", 0.0),
            "ttft_warm_us": d.get("ttft_warm_us", 0.0),
            "ttft_ratio": d.get("ttft_ratio", 0.0),
            "elapsed_s": d.get("elapsed_s", 0.0),
        })
    except Exception:
        pass
    return info


def _parse_lmcache_prometheus(text: str) -> dict[str, Any]:
    """Extract physical LMCache counters and latency sums from /metrics."""
    try:
        from prometheus_client.parser import text_string_to_metric_families
    except ImportError:
        return {"available": False, "reason": "prometheus_client parser unavailable"}

    wanted = {
        "lmcache_num_requested_tokens_total": "requested_tokens",
        "lmcache_num_hit_tokens_total": "hit_tokens",
        "lmcache_num_vllm_hit_tokens_total": "vllm_hit_tokens",
        "lmcache_num_prompt_tokens_total": "prompt_tokens",
        "lmcache_time_to_retrieve_count": "retrieve_count",
        "lmcache_time_to_retrieve_sum": "retrieve_time_s",
        "lmcache_retrieve_to_gpu_time_count": "retrieve_to_gpu_count",
        "lmcache_retrieve_to_gpu_time_sum": "retrieve_to_gpu_time_s",
    }
    values = {field: 0.0 for field in wanted.values()}
    found: set[str] = set()
    try:
        for family in text_string_to_metric_families(text):
            for sample in family.samples:
                normalized = sample.name.replace(":", "_")
                field = wanted.get(normalized)
                if field is not None:
                    values[field] += float(sample.value)
                    found.add(field)
    except (TypeError, ValueError) as exc:
        return {"available": False, "reason": f"invalid prometheus payload: {exc}"}

    if "hit_tokens" not in found:
        return {"available": False, "reason": "LMCache physical hit counter not exposed"}
    return {"available": True, "source": "lmcache_prometheus", **values}


def _delta_lmcache_metrics(before: dict, after: dict) -> dict[str, Any]:
    if not after.get("available"):
        return dict(after)
    fields = (
        "requested_tokens",
        "hit_tokens",
        "vllm_hit_tokens",
        "prompt_tokens",
        "retrieve_count",
        "retrieve_time_s",
        "retrieve_to_gpu_count",
        "retrieve_to_gpu_time_s",
    )
    result: dict[str, Any] = {
        "available": True,
        "source": "lmcache_prometheus_delta",
        "selected_port": after.get("selected_port"),
        "available_ports": after.get("available_ports", []),
        "other_available_ports": after.get("other_available_ports", []),
        "partial_failures": after.get("partial_failures", []),
        "field_ports": after.get("field_ports", {}),
    }
    for field in fields:
        result[field] = max(
            0.0,
            float(after.get(field, 0.0)) - float(before.get(field, 0.0)),
        )
    for prefix in ("retrieve", "retrieve_to_gpu"):
        count = result[f"{prefix}_count"]
        total_s = result[f"{prefix}_time_s"]
        result[f"{prefix}_mean_latency_us"] = (
            total_s * 1_000_000.0 / count if count > 0 else None
        )
    return result


def _combine_lmcache_snapshots(
    snapshots: list[dict[str, Any]], failures: list[str]
) -> dict[str, Any]:
    """Merge role registries without double-counting shared collectors."""
    if not snapshots:
        return {"available": False, "reason": "; ".join(failures)}
    fields = (
        "requested_tokens",
        "hit_tokens",
        "vllm_hit_tokens",
        "prompt_tokens",
        "retrieve_count",
        "retrieve_time_s",
        "retrieve_to_gpu_count",
        "retrieve_to_gpu_time_s",
    )
    ports = sorted(int(snapshot["port"]) for snapshot in snapshots)
    combined: dict[str, Any] = {
        "available": True,
        "source": "lmcache_role_registry_max_prometheus",
        "selected_port": None,
        "available_ports": ports,
        "other_available_ports": ports,
        "partial_failures": failures,
        "field_ports": {},
    }
    for field in fields:
        selected = max(
            snapshots,
            key=lambda snapshot: float(snapshot.get(field, 0.0) or 0.0),
        )
        combined[field] = float(selected.get(field, 0.0) or 0.0)
        combined["field_ports"][field] = int(selected["port"])
    return combined


async def _scrape_lmcache_metrics(
    session: aiohttp.ClientSession, port_start: int
) -> dict[str, Any]:
    snapshots: list[dict[str, Any]] = []
    failures: list[str] = []
    for port in (port_start, port_start + 1):
        try:
            async with session.get(f"http://127.0.0.1:{port}/metrics") as response:
                if response.status != 200:
                    failures.append(f"port {port}: HTTP {response.status}")
                    continue
                snapshot = _parse_lmcache_prometheus(await response.text())
                if snapshot.get("available"):
                    snapshot["port"] = port
                    snapshots.append(snapshot)
                else:
                    failures.append(f"port {port}: {snapshot.get('reason', 'unavailable')}")
        except Exception as exc:
            failures.append(f"port {port}: {type(exc).__name__}: {exc}")
    return _combine_lmcache_snapshots(snapshots, failures)


async def _wait_for_lmcache_metrics(
    session: aiohttp.ClientSession,
    port_start: int,
    before: dict[str, Any],
    *,
    timeout_s: float = 12.0,
    interval_s: float = 0.5,
) -> dict[str, Any]:
    """Wait for LMCache's 10-second stats logger to publish physical events."""
    deadline = time.monotonic() + timeout_s
    latest: dict[str, Any] = {}
    while True:
        latest = await _scrape_lmcache_metrics(session, port_start)
        delta = _delta_lmcache_metrics(before, latest)
        if (
            float(delta.get("hit_tokens", 0.0) or 0.0) > 0
            or float(delta.get("retrieve_count", 0.0) or 0.0) > 0
        ):
            return latest
        if time.monotonic() >= deadline:
            return latest
        await asyncio.sleep(interval_s)


def _merge_all_metrics(
    report,
    pre_sys: dict,
    post_sys: dict,
    saver_int: dict,
    server_startup_s: float,
    num_success: int,
    num_errors: int,
    connector_mode: str = "",
    lmcache_int: dict | None = None,
) -> dict:
    """Merge competition metrics, system overhead, and SAVER internals."""
    report.cpu_rss_idle_mb = pre_sys.get("cpu_rss_mb", 0)
    report.cpu_rss_peak_mb = max(
        pre_sys.get("cpu_rss_mb", 0),
        post_sys.get("cpu_rss_peak_mb", post_sys.get("cpu_rss_mb", 0)),
    )
    report.cpu_pct_mean = post_sys.get("cpu_pct", 0)
    report.gpu_mem_idle_mb = pre_sys.get("gpu_allocated_mb", 0)
    report.gpu_mem_peak_mb = post_sys.get(
        "gpu_mem_peak_mb", post_sys.get("gpu_allocated_mb", 0)
    )
    report.gpu_mem_delta_mb = max(0, report.gpu_mem_peak_mb - report.gpu_mem_idle_mb)
    report.server_startup_s = server_startup_s
    report.saver_ghost_hits = saver_int.get("ghost_total", 0)
    report.saver_ftrl_updates = saver_int.get("ftrl_updates", 0)
    report.saver_eviction_count = saver_int.get("eviction_count", 0)
    report.saver_forced_eviction_count = saver_int.get("forced_eviction_count", 0)
    report.saver_demote_count = saver_int.get("demote_count", 0)
    report.saver_promote_count = saver_int.get("promote_count", 0)
    report.saver_admission_accepts = saver_int.get("admission_accepts", 0)
    report.saver_admission_rejects = saver_int.get("admission_rejects", 0)
    report.saver_load_avg_latency_us = saver_int.get("load_avg_latency_us")
    report.saver_external_hit_tokens = saver_int.get("external_hit_tokens", 0)
    report.ssd_read_bytes = saver_int.get("promote_bytes", 0)
    report.ssd_write_bytes = saver_int.get("demote_bytes", 0)

    # External (CPU/SSD) cache hit tokens — SAVER's own physical metric that
    # depend on vLLM's cached_tokens API field (which only tracks APC-internal
    # GPU hits).  When SAVER loads KV blocks from CPU/SSD back into GPU, it
    # records the number of tokens served.  This directly measures the value
    # of the three-tier storage system.
    ext_hit = saver_int.get("external_hit_tokens", 0)
    if int(saver_int.get("metrics_schema_version", 0) or 0) >= 2:
        report.cache_hit_metric_source = "saver_external_hit_tokens"
        report.cache_hit_tokens = int(ext_hit)
        report.external_cache_hit_tokens = int(ext_hit)
        report.cache_eligible_tokens = int(report.total_prompt_tokens)
        if ext_hit > report.total_prompt_tokens:
            report.cache_hit_rate = None
            report.external_cache_hit_rate = None
            report.cache_hit_valid = False
            report.cache_hit_invalid_reason = (
                "external_hit_tokens exceeds measured prompt-token denominator"
            )
        else:
            report.cache_hit_rate = ext_hit / max(1, report.total_prompt_tokens)
            report.external_cache_hit_rate = report.cache_hit_rate
        # CPU->GPU completion events are currently run-scoped, not attributed
        # to one HTTP request. Do not fabricate a warm-only denominator.
        report.cache_hit_rate_warm = None
    if num_errors > 0:
        report.cache_hit_valid = False
        report.cache_hit_invalid_reason = (
            report.cache_hit_invalid_reason or "request errors present"
        )

    if connector_mode == "lmcache-cpu":
        lmcache_int = lmcache_int or {}
        report.cache_hit_rate_warm = None
        if lmcache_int.get("available"):
            lmcache_hits = int(lmcache_int.get("hit_tokens", 0) or 0)
            report.cache_hit_metric_source = "lmcache_physical_retrieved_tokens"
            report.cache_hit_tokens = lmcache_hits
            report.external_cache_hit_tokens = lmcache_hits
            report.cache_eligible_tokens = int(report.total_prompt_tokens)
            report.cache_hit_valid = (
                num_errors == 0 and 0 <= lmcache_hits <= report.total_prompt_tokens
            )
            report.cache_hit_invalid_reason = ""
            if lmcache_hits > report.total_prompt_tokens:
                report.cache_hit_invalid_reason = (
                    "LMCache hit tokens exceeds measured prompt-token denominator"
                )
            elif num_errors > 0:
                report.cache_hit_invalid_reason = "request errors present"
            report.cache_hit_rate = (
                lmcache_hits / report.total_prompt_tokens
                if report.cache_hit_valid and report.total_prompt_tokens > 0
                else None
            )
            report.external_cache_hit_rate = report.cache_hit_rate
        else:
            report.cache_hit_rate = None
            report.cache_hit_metric_source = (
                "unavailable_lmcache_physical_token_counter"
            )
            report.cache_hit_tokens = 0
            report.cache_hit_valid = False
            report.cache_hit_invalid_reason = lmcache_int.get(
                "reason", "LMCache physical token counter unavailable"
            )

    report.saver_tier_latency_us = saver_int.get("tier_latency_us", {})
    report.saver_ssd_phase_latency_us = saver_int.get(
        "ssd_phase_latency_us", {}
    )
    report.saver_ssd_durability_counts = saver_int.get(
        "ssd_durability_counts", {}
    )

    report.num_success = num_success
    report.num_errors = num_errors
    return report


# ═══════════════════════════════════════════════════════════════════
# Output correctness validation
# ═══════════════════════════════════════════════════════════════════

def _validate_output(
    *,
    warmup_output: str,
    recovery_output: str,
) -> dict[str, Any]:
    """Compare warmup and recovery outputs for correctness.

    Returns a dict with match status and per-character match details.
    """
    if not warmup_output or not recovery_output:
        return {"match": False, "error": "empty output", "exact_match": False}

    exact = warmup_output == recovery_output
    # Also compute prefix match length for partial-mismatch diagnostics
    prefix_len = 0
    for a, b in zip(warmup_output, recovery_output):
        if a == b: prefix_len += 1
        else: break

    return {
        "match": exact,
        "exact_match": exact,
        "prefix_match_chars": prefix_len,
        "warmup_len": len(warmup_output),
        "recovery_len": len(recovery_output),
        "prefix_match_pct": round(
            prefix_len / max(len(warmup_output), 1) * 100, 1
        ),
        "warmup_hash": hashlib.md5(warmup_output.encode()).hexdigest()[:12],
        "recovery_hash": hashlib.md5(recovery_output.encode()).hexdigest()[:12],
    }


# ═══════════════════════════════════════════════════════════════════
# Benchmark runner
# ═══════════════════════════════════════════════════════════════════

def _capacity_prompt_token_evidence(prompt: str | list[int]) -> dict[str, Any]:
    """Bind a capacity request to an exact local-tokenizer prompt vector."""
    if not isinstance(prompt, list) or not prompt or not all(
        isinstance(token_id, int) and not isinstance(token_id, bool)
        for token_id in prompt
    ):
        raise ValueError(
            "capacity-boundary requests require non-empty integer-token prompts"
        )
    return {
        "prompt_tokens": len(prompt),
        "prompt_token_ids_sha256": hashlib.sha256(
            json.dumps(prompt, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


def _capacity_probe_for_request(
    workload: SAVERWorkload,
    phase: WorkloadPhase,
    request_index: int,
    prompt: str | list[int],
    run_nonce: str | None,
) -> tuple[str, dict[str, Any]] | None:
    """Build the sole accepted capacity transfer envelope for one request."""
    if workload.name != "working-set-reuse" or not run_nonce:
        return None
    if phase.name.startswith("capacity_warmup_"):
        suffix = phase.name.removeprefix("capacity_warmup_")
        if not suffix.isdecimal() or request_index != 0:
            raise ValueError("invalid capacity materialize phase identity")
        prefix_index, role = int(suffix), "materialize"
    elif phase.name.startswith("reference_"):
        suffix = phase.name.removeprefix("reference_")
        if not suffix.isdecimal() or request_index != 0:
            raise ValueError("invalid capacity reference phase identity")
        prefix_index, role = int(suffix), "reference"
    elif phase.name == "capacity_recovery":
        prefix_index, role = request_index, "recovery"
    else:
        return None
    token_evidence = _capacity_prompt_token_evidence(prompt)
    probe = {
        "schema": _SAVER_CAPACITY_BOUNDARY_SCHEMA,
        "run_nonce": run_nonce,
        "prefix_index": prefix_index,
        "role": role,
        **token_evidence,
    }
    request_id = f"saver-capacity:{run_nonce}:p{prefix_index:06d}:{role}"
    return request_id, {"saver_capacity_probe": probe}


async def _run_workload_phases(
    session: aiohttp.ClientSession,
    base_url: str,
    workload: SAVERWorkload,
    model: str,
    max_tokens: int,
    metrics: SAVERMetricsCollector,
    enable_recompute_profile: bool = False,
    service_gate_evidence: bool = False,
    service_gate_block_tokens: int = 16,
    capacity_run_nonce: str | None = None,
    capacity_metrics_args: argparse.Namespace | None = None,
) -> dict[str, Any]:
    """Run all phases of a workload, collecting metrics and validating output."""
    cold_warmup_output = ""
    reference_output = ""
    reference_phase = "warmup"
    reference_cached_tokens = 0
    recovery_output = ""
    recovery_cached_tokens = 0
    capacity_reference_outputs: list[str] = []
    capacity_recovery_outputs: list[str] = []
    capacity_reference_cached_by_request: list[int] = []
    capacity_recovery_cached_by_request: list[int] = []
    capacity_recovery_cached_tokens = 0
    capacity_recovery_prompt_tokens = 0
    capacity_store_barrier: dict[str, Any] | None = None
    capacity_store_barriers: list[dict[str, Any]] = []
    capacity_progress_records: list[dict[str, Any]] = []
    all_results: list[dict] = []
    cold_cost_per_token_samples: list[float] = []
    recompute_profile: dict[str, Any] | None = None

    for phase_idx, phase in enumerate(workload.phases):
        if phase.min_delay_s > 0:
            await asyncio.sleep(phase.min_delay_s)
        if phase.name == "capacity_recovery" and capacity_run_nonce:
            if capacity_metrics_args is None:
                raise ValueError(
                    "capacity recovery requires current-run metrics arguments"
                )
            capacity_store_barrier = await _wait_for_capacity_store_manifest(
                capacity_metrics_args,
                run_nonce=capacity_run_nonce,
                expected_prefix_count=len(phase.prompts),
            )

        request_plan: list[dict[str, Any]] = []
        for req_idx, prompt in enumerate(phase.prompts):
            if req_idx % 3 == 0:  # heartbeat: prevent sandbox idle-kill
                print(".", end="", flush=True)
            rid = f"{phase.name}-{req_idx}"
            capacity_request = _capacity_probe_for_request(
                workload,
                phase,
                req_idx,
                prompt,
                capacity_run_nonce,
            )
            if capacity_request is None:
                kv_transfer_params = recompute_profile
                stable_request_id = rid if service_gate_evidence else None
                capacity_probe = None
            else:
                stable_request_id, kv_transfer_params = capacity_request
                capacity_probe = kv_transfer_params["saver_capacity_probe"]
            request_plan.append(
                {
                    "request_index": req_idx,
                    "prompt": prompt,
                    "rid": rid,
                    "request_id": stable_request_id,
                    "kv_transfer_params": kv_transfer_params,
                    "capacity_probe": capacity_probe,
                }
            )

        if phase.concurrent:
            # A diagnostic concurrent phase must create every client request
            # before releasing any of them. Other workload phases retain the
            # existing serial issuance semantics.
            start_barrier = asyncio.Event()

            async def _send_after_barrier(
                request: dict[str, Any],
            ) -> dict[str, Any]:
                await start_barrier.wait()
                return await _send_request(
                    session,
                    base_url,
                    request["prompt"],
                    max_tokens,
                    model,
                    kv_transfer_params=request["kv_transfer_params"],
                    request_id=request["request_id"],
                )

            tasks = [
                asyncio.create_task(_send_after_barrier(request))
                for request in request_plan
            ]
            await asyncio.sleep(0)
            start_barrier.set()
            responses = await asyncio.gather(*tasks, return_exceptions=True)
        else:
            responses = []
            for request in request_plan:
                responses.append(
                    await _send_request(
                        session,
                        base_url,
                        request["prompt"],
                        max_tokens,
                        model,
                        kv_transfer_params=request["kv_transfer_params"],
                        request_id=request["request_id"],
                    )
                )

        phase_results: list[dict[str, Any]] = []
        for request, response in zip(request_plan, responses):
            req_idx = int(request["request_index"])
            prompt = request["prompt"]
            rid = str(request["rid"])
            stable_request_id = request["request_id"]
            capacity_probe = request["capacity_probe"]
            if isinstance(response, BaseException):
                r: dict[str, Any] = {
                    "success": False,
                    "error": f"{type(response).__name__}: {response}",
                    "request_id": stable_request_id,
                    "response_request_id": None,
                    "request_id_match": (
                        False if stable_request_id is not None else None
                    ),
                }
            else:
                r = response

            if r.get("success"):
                is_warm = (phase.validate_output)
                actual_cached = r.get("cached_tokens", 0)
                if (
                    enable_recompute_profile
                    and phase_idx == 0
                    and int(actual_cached or 0) == 0
                    and int(r.get("prompt_tokens", 0) or 0) > 0
                    and float(r.get("ttft_s", 0.0) or 0.0) > 0.0
                ):
                    prompt_tokens = int(r["prompt_tokens"])
                    cold_cost_per_token_samples.append(
                        float(r["ttft_s"]) * 1_000_000.0 / prompt_tokens
                    )
                    per_token_us = statistics.median(
                        cold_cost_per_token_samples
                    )
                    recompute_profile = {
                        "saver_recompute_cost_us": per_token_us * prompt_tokens,
                        "saver_recompute_tokens": prompt_tokens,
                        "saver_recompute_source": "saver_bench_cold_ttft_median",
                    }
                is_reference = phase.name == "reference" or phase.name.startswith(
                    "reference_"
                )
                metric_role = (
                    "recovery" if phase.validate_output
                    else "gpu_reference" if is_reference
                    else "cold" if phase_idx == 0
                    else "pressure"
                )
                metrics.record_request(
                    rid=rid,
                    prompt_tokens=r["prompt_tokens"],
                    completion_tokens=r["output_tokens"],
                    cached_tokens=actual_cached,
                    ttft_s=r["ttft_s"],
                    e2el_s=r["e2el_s"],
                    is_warm=is_warm,
                    phase=phase.name,
                    metric_role=metric_role,
                )
                if (phase_idx == 0 and not phase.validate_output) or "warmup" in phase.name:
                    cold_warmup_output = r["output_text"]
                    if not reference_output:
                        reference_output = cold_warmup_output
                if is_reference:
                    # Match external recovery against a GPU-resident APC replay.
                    # Comparing it with cold full-prefill can conflate harmless
                    # kernel partitioning differences with payload corruption.
                    reference_output = r["output_text"]
                    reference_phase = phase.name
                    reference_cached_tokens = int(actual_cached or 0)
                    if workload.name == "working-set-reuse":
                        capacity_reference_outputs.append(r["output_text"])
                        capacity_reference_cached_by_request.append(
                            int(actual_cached or 0)
                        )
                if phase.validate_output:
                    recovery_output = r["output_text"]
                    recovery_cached_tokens = int(actual_cached or 0)
                    if workload.name == "working-set-reuse":
                        capacity_recovery_outputs.append(r["output_text"])
                        capacity_recovery_cached_by_request.append(
                            int(actual_cached or 0)
                        )
                        capacity_recovery_cached_tokens += int(actual_cached or 0)
                        capacity_recovery_prompt_tokens += int(r["prompt_tokens"] or 0)
            else:
                err_msg = r.get("error", "unknown")
                # Log first few errors for diagnosis
                if req_idx < 3:
                    print(f"  [!] {phase.name}[{req_idx}] error: {err_msg[:200]}", flush=True)
                metrics.record_request(
                    rid=rid, prompt_tokens=0, completion_tokens=0,
                    cached_tokens=0, ttft_s=0, e2el_s=0, is_warm=False,
                    phase=phase.name,
                    metric_role=("cold" if phase_idx == 0 else "pressure"),
                )

            r["rid"] = rid
            r["phase"] = phase.name
            r["prompt_sha256"] = hashlib.sha256(
                json.dumps(
                    prompt,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            if isinstance(prompt, list):
                r["prompt_token_count_exact"] = len(prompt)
                r["prompt_token_ids_sha256"] = r["prompt_sha256"]
            if capacity_probe is not None:
                r["capacity_probe"] = dict(capacity_probe)
                r["capacity_prefix_index"] = int(capacity_probe["prefix_index"])
                r["capacity_role"] = str(capacity_probe["role"])
                r["expected_prompt_tokens"] = int(capacity_probe["prompt_tokens"])
                r["actual_prompt_tokens"] = int(r.get("prompt_tokens", 0) or 0)
            if r.get("success"):
                r["output_sha256"] = hashlib.sha256(
                    str(r.get("output_text", "")).encode("utf-8")
                ).hexdigest()
            all_results.append(r)

            phase_results.append(r)

        if phase.name.startswith("capacity_warmup_") and capacity_run_nonce:
            if capacity_metrics_args is None:
                raise ValueError(
                    "capacity materialization requires current-run metrics arguments"
                )
            suffix = phase.name.removeprefix("capacity_warmup_")
            if not suffix.isdecimal() or len(request_plan) != 1:
                raise ValueError("invalid capacity materialize phase identity")
            if len(phase_results) != 1 or not phase_results[0].get("success"):
                raise RuntimeError(
                    "capacity materialization request failed before store barrier"
                )
            prefix_index = int(suffix)
            materialize_prompt = request_plan[0]["prompt"]
            if (
                not isinstance(materialize_prompt, list)
                or not materialize_prompt
                or isinstance(materialize_prompt[0], bool)
                or not isinstance(materialize_prompt[0], int)
            ):
                raise ValueError("capacity materialization prompt is not tokenized")
            progress_prompt = [materialize_prompt[0]]
            progress_probe = {
                "schema": _SAVER_CAPACITY_BOUNDARY_SCHEMA,
                "run_nonce": capacity_run_nonce,
                "prefix_index": prefix_index,
                "role": "progress",
                **_capacity_prompt_token_evidence(progress_prompt),
            }
            status = await _wait_for_capacity_store_manifest(
                capacity_metrics_args,
                run_nonce=capacity_run_nonce,
                expected_prefix_count=prefix_index + 1,
                progress={
                    "session": session,
                    "base_url": base_url,
                    "model": model,
                    "prompt": progress_prompt,
                    "max_tokens": 14,
                    "capacity_probe": progress_probe,
                },
            )
            progress_records = status.get("progress_records", [])
            if not isinstance(progress_records, list) or not all(
                isinstance(record, dict) for record in progress_records
            ):
                raise RuntimeError("capacity progress evidence is malformed")
            capacity_progress_records.extend(progress_records)
            capacity_store_barriers.append(
                {
                    "phase": phase.name,
                    "prefix_index": prefix_index,
                    "expected_prefix_count": prefix_index + 1,
                    **status,
                }
            )

    print(flush=True)  # newline after per-request dots
    # Validate output correctness
    validation = {}
    if workload.name == "working-set-reuse" and capacity_run_nonce:
        expected_count = sum(
            len(phase.prompts) for phase in workload.phases if phase.validate_output
        )
        capacity_records = [
            record for record in all_results if record.get("capacity_probe")
        ]
        by_prefix_role: dict[tuple[int, str], list[dict[str, Any]]] = {}
        for record in capacity_records:
            prefix_index = record.get("capacity_prefix_index")
            role = record.get("capacity_role")
            if isinstance(prefix_index, int) and role in {
                "materialize", "reference", "recovery"
            }:
                by_prefix_role.setdefault((prefix_index, role), []).append(record)
        prefix_indices = list(range(expected_count))
        per_prefix: list[dict[str, Any]] = []
        client_records: list[dict[str, Any]] = []
        for prefix_index in prefix_indices:
            materializations = by_prefix_role.get(
                (prefix_index, "materialize"), []
            )
            references = by_prefix_role.get((prefix_index, "reference"), [])
            recoveries = by_prefix_role.get((prefix_index, "recovery"), [])
            materialize = materializations[0] if len(materializations) == 1 else None
            reference = references[0] if len(references) == 1 else None
            recovery = recoveries[0] if len(recoveries) == 1 else None

            def client_record(item: dict[str, Any] | None, role: str) -> dict[str, Any]:
                return {
                    "prefix_index": prefix_index,
                    "role": role,
                    "schema": (
                        item.get("capacity_probe", {}).get("schema")
                        if item else None
                    ),
                    "run_nonce": (
                        item.get("capacity_probe", {}).get("run_nonce")
                        if item else None
                    ),
                    "request_id": item.get("request_id") if item else None,
                    "response_request_id": (
                        item.get("response_request_id") if item else None
                    ),
                    "request_id_match": item.get("request_id_match") if item else False,
                    "success": bool(item and item.get("success")),
                    "prompt_tokens_expected": (
                        item.get("expected_prompt_tokens") if item else None
                    ),
                    "prompt_tokens_actual": (
                        item.get("actual_prompt_tokens") if item else None
                    ),
                    "prompt_token_ids_sha256": (
                        item.get("prompt_token_ids_sha256") if item else None
                    ),
                    "prompt_sha256": item.get("prompt_sha256") if item else None,
                    "output_sha256": item.get("output_sha256") if item else None,
                    "api_cached_tokens": (
                        int(item.get("cached_tokens", 0) or 0) if item else None
                    ),
                }

            materialize_record = client_record(materialize, "materialize")
            reference_record = client_record(reference, "reference")
            recovery_record = client_record(recovery, "recovery")
            client_records.extend(
                (materialize_record, reference_record, recovery_record)
            )
            materialize_valid = bool(
                materialize
                and materialize.get("success")
                and materialize.get("request_id_match") is True
                and materialize.get("capacity_probe", {}).get("run_nonce")
                == capacity_run_nonce
                and int(materialize.get("expected_prompt_tokens", 0) or 0)
                == int(materialize.get("actual_prompt_tokens", -1) or -1)
                and materialize.get("prompt_token_ids_sha256")
                == materialize.get("prompt_sha256")
                and int(materialize.get("cached_tokens", 0) or 0) == 0
            )
            reference_valid = bool(
                reference
                and reference.get("success")
                and reference.get("request_id_match") is True
                and int(reference.get("expected_prompt_tokens", 0) or 0)
                == int(reference.get("actual_prompt_tokens", -1) or -1)
                and int(reference.get("cached_tokens", 0) or 0)
                == (
                    (
                        int(reference.get("expected_prompt_tokens", 0) or 0)
                        - 1
                    )
                    // int(service_gate_block_tokens)
                    * int(service_gate_block_tokens)
                )
            )
            recovery_valid = bool(
                recovery
                and recovery.get("success")
                and recovery.get("request_id_match") is True
                and int(recovery.get("expected_prompt_tokens", 0) or 0)
                == int(recovery.get("actual_prompt_tokens", -1) or -1)
            )
            prompt_identity = bool(
                materialize_valid
                and reference_valid
                and recovery_valid
                and materialize.get("prompt_token_ids_sha256")
                == reference.get("prompt_token_ids_sha256")
                and materialize.get("prompt_sha256")
                == reference.get("prompt_sha256")
                and reference.get("prompt_token_ids_sha256")
                == recovery.get("prompt_token_ids_sha256")
                and reference.get("prompt_sha256") == recovery.get("prompt_sha256")
            )
            output_exact = bool(
                prompt_identity
                and reference.get("output_sha256") == recovery.get("output_sha256")
            )
            per_prefix.append(
                {
                    "prefix_index": prefix_index,
                    "materialize_record_count": len(materializations),
                    "reference_record_count": len(references),
                    "recovery_record_count": len(recoveries),
                    "materialize_gpu_local_tokens_zero": bool(
                        materialize
                        and int(materialize.get("cached_tokens", -1) or -1) == 0
                    ),
                    "reference_api_cached_tokens_positive": (
                        bool(reference and int(reference.get("cached_tokens", 0) or 0) > 0)
                    ),
                    "recovery_api_cached_tokens_diagnostic": (
                        int(recovery.get("cached_tokens", 0) or 0)
                        if recovery is not None
                        else None
                    ),
                    "materialize_valid": materialize_valid,
                    "reference_valid": reference_valid,
                    "recovery_valid": recovery_valid,
                    "prompt_identity": prompt_identity,
                    "output_exact": output_exact,
                    "passed": (
                        materialize_valid
                        and reference_valid
                        and recovery_valid
                        and prompt_identity
                        and output_exact
                    ),
                }
            )
        exact = bool(per_prefix) and all(item["passed"] for item in per_prefix)
        progress_contract_passed = all(
            record.get("passed") is True
            and record.get("prompt_tokens_expected") == 1
            and record.get("completion_tokens_expected") == 14
            for record in capacity_progress_records
        ) and all(
            not barrier.get("progress_required", False)
            or int(barrier.get("progress_attempt_count", 0) or 0) > 0
            for barrier in capacity_store_barriers
        )
        client_records.extend(capacity_progress_records)
        validation = {
            "match": exact,
            "exact_match": exact,
            "schema": _SAVER_CAPACITY_BOUNDARY_SCHEMA,
            "client_contract_passed": exact and progress_contract_passed,
            "expected_prefix_count": expected_count,
            "observed_capacity_record_count": len(capacity_records),
            "per_prefix": per_prefix,
            "client_records": client_records,
            "materialization_store_barrier": capacity_store_barrier,
            "materialization_store_barriers": capacity_store_barriers,
            "progress_records": capacity_progress_records,
            "progress_contract_passed": progress_contract_passed,
            "recovery_cached_tokens_diagnostic": capacity_recovery_cached_tokens,
            "recovery_prompt_tokens": capacity_recovery_prompt_tokens,
        }
    elif workload.name == "working-set-reuse":
        pair_count = min(
            len(capacity_reference_outputs), len(capacity_recovery_outputs)
        )
        mismatches = [
            index
            for index in range(pair_count)
            if capacity_reference_outputs[index] != capacity_recovery_outputs[index]
        ]
        reference_miss_indices = [
            index
            for index, cached in enumerate(capacity_reference_cached_by_request)
            if cached <= 0
        ]
        mismatch_details = [
            {
                "index": index,
                **_validate_output(
                    warmup_output=capacity_reference_outputs[index],
                    recovery_output=capacity_recovery_outputs[index],
                ),
            }
            for index in mismatches[:16]
        ]
        expected_count = sum(
            len(phase.prompts)
            for phase in workload.phases
            if phase.validate_output
        )
        exact = bool(
            pair_count
            == len(capacity_reference_outputs)
            == len(capacity_recovery_outputs)
            == expected_count
            and pair_count > 0
            and not mismatches
            and not reference_miss_indices
        )
        validation = {
            "match": exact,
            "exact_match": exact,
            "schema": "saver.effective-context.v2",
            "reference_count": len(capacity_reference_outputs),
            "recovery_count": len(capacity_recovery_outputs),
            "exact_match_count": pair_count - len(mismatches),
            "mismatch_indices": mismatches[:16],
            "mismatch_details": mismatch_details,
            "reference_miss_indices": reference_miss_indices[:16],
            "reference_cached_tokens_by_request": (
                capacity_reference_cached_by_request
            ),
            "recovery_cached_tokens_by_request_diagnostic": (
                capacity_recovery_cached_by_request
            ),
            "recovery_cached_tokens": capacity_recovery_cached_tokens,
            "recovery_prompt_tokens": capacity_recovery_prompt_tokens,
        }
    elif reference_output and recovery_output:
        validation = _validate_output(
            warmup_output=reference_output,
            recovery_output=recovery_output,
        )
        validation["reference_phase"] = reference_phase
        validation["reference_hash"] = validation["warmup_hash"]
        validation["reference_len"] = validation["warmup_len"]
        validation["reference_cached_tokens"] = reference_cached_tokens
        validation["recovery_cached_tokens"] = recovery_cached_tokens
        if cold_warmup_output:
            validation["cold_warmup_hash"] = hashlib.md5(
                cold_warmup_output.encode()
            ).hexdigest()[:12]
            validation["cold_matches_reference"] = (
                cold_warmup_output == reference_output
            )

    if workload.name == "load-cancel-recovery":
        # The normal validation payload represents the final recovery.  This
        # diagnostic has two meaningful recoveries: the hook-affected
        # fail-open response and a later physical retry.  Keep their evidence
        # separate, and make a successful final retry insufficient to hide an
        # incorrect first fail-open response.
        reference = next(
            (
                item
                for item in reversed(all_results)
                if item.get("phase") == "reference" and item.get("success")
            ),
            None,
        )
        recovery_phase_validation: dict[str, dict[str, Any]] = {}
        for phase in workload.phases:
            if not phase.validate_output:
                continue
            records = [
                item for item in all_results if item.get("phase") == phase.name
            ]
            same_prompt_boundary = bool(
                reference
                and len(records) == len(phase.prompts)
                and all(
                    item.get("prompt_sha256") == reference.get("prompt_sha256")
                    for item in records
                )
            )
            output_exact = bool(
                reference
                and records
                and all(
                    item.get("success")
                    and item.get("output_sha256") == reference.get("output_sha256")
                    for item in records
                )
            )
            recovery_phase_validation[phase.name] = {
                "expected_request_count": len(phase.prompts),
                "observed_request_count": len(records),
                "success_count": sum(bool(item.get("success")) for item in records),
                "same_prompt_boundary": same_prompt_boundary,
                "output_exact": output_exact,
                "exact_match": same_prompt_boundary and output_exact,
            }
        all_recoveries_exact = bool(recovery_phase_validation) and all(
            item["exact_match"] for item in recovery_phase_validation.values()
        )
        validation["recovery_phase_validation"] = recovery_phase_validation
        validation["all_recovery_phases_exact"] = all_recoveries_exact
        validation["exact_match"] = bool(validation.get("exact_match")) and (
            all_recoveries_exact
        )

    client_service_gate_evidence: dict[str, Any] | None = None
    if service_gate_evidence:
        def _client_request_record(item: dict[str, Any]) -> dict[str, Any]:
            return {
                "rid": item.get("rid"),
                "phase": item.get("phase"),
                "success": bool(item.get("success")),
                "request_id": item.get("request_id"),
                "response_request_id": item.get("response_request_id"),
                "request_id_match": item.get("request_id_match"),
                "prompt_sha256": item.get("prompt_sha256"),
                "prompt_token_count_exact": item.get("prompt_token_count_exact"),
                "prompt_token_ids_sha256": item.get("prompt_token_ids_sha256"),
                "prompt_tokens": int(item.get("prompt_tokens", 0) or 0),
                "cached_tokens": int(item.get("cached_tokens", 0) or 0),
                "output_tokens": int(item.get("output_tokens", 0) or 0),
                "output_sha256": item.get("output_sha256"),
            }

        references = [
            item for item in all_results
            if item.get("phase") == "reference"
            or str(item.get("phase", "")).startswith("reference_")
        ]
        recovery_requests = [
            item for item in all_results
            if any(
                phase.name == item.get("phase") and phase.validate_output
                for phase in workload.phases
            )
        ]
        reference = references[-1] if references else None
        same_boundary_exact = bool(
            reference
            and reference.get("success")
            and reference.get("request_id_match") is True
            and recovery_requests
            and all(
                item.get("success")
                and item.get("request_id_match") is True
                and item.get("prompt_sha256") == reference.get("prompt_sha256")
                and item.get("output_sha256") == reference.get("output_sha256")
                for item in recovery_requests
            )
        )
        client_service_gate_evidence = {
            "schema_version": 2,
            "diagnostic_only": True,
            "kind": (
                "shared_flight_client"
                if workload.name == "shared-flight"
                else "partial_prefix_client"
                if workload.name == "partial-prefix"
                else "same_boundary_client"
            ),
            "request_identity": [
                _client_request_record(item) for item in all_results
            ],
            "reference_request_id": (
                reference.get("request_id") if reference is not None else None
            ),
            "recovery_request_ids": [
                item.get("request_id") for item in recovery_requests
            ],
            "reference_cached_tokens": int(
                reference.get("cached_tokens", 0) if reference else 0
            ),
            "same_boundary_exact": same_boundary_exact,
        }
        if workload.name == "shared-flight":
            client_service_gate_evidence["concurrent_request_count"] = len(
                recovery_requests
            )
        if workload.name == "partial-prefix":
            primer = next(
                (item for item in all_results if item.get("phase") == "primer"),
                None,
            )
            client_service_gate_evidence["primer_request_id"] = (
                primer.get("request_id") if primer is not None else None
            )
            primer_prompt = next(
                (
                    phase.prompts[0]
                    for phase in workload.phases
                    if phase.name == "primer" and phase.prompts
                ),
                None,
            )
            reference_prompt = next(
                (
                    phase.prompts[0]
                    for phase in workload.phases
                    if phase.name == "reference" and phase.prompts
                ),
                None,
            )
            recovery_prompts = [
                prompt
                for phase in workload.phases
                if phase.validate_output
                for prompt in phase.prompts
            ]

            def _token_ids_digest(token_ids: list[int]) -> str:
                return hashlib.sha256(
                    json.dumps(
                        token_ids,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()

            if (
                isinstance(primer_prompt, list)
                and isinstance(reference_prompt, list)
                and recovery_prompts
                and all(isinstance(prompt, list) for prompt in recovery_prompts)
            ):
                prefix_tokens = len(primer_prompt)
                client_service_gate_evidence["token_boundary"] = {
                    "block_tokens": int(service_gate_block_tokens),
                    "primer_token_count": prefix_tokens,
                    "primer_token_ids_sha256": _token_ids_digest(primer_prompt),
                    "reference_prefix_token_ids_sha256": _token_ids_digest(
                        reference_prompt[:prefix_tokens]
                    ),
                    "recovery_prefix_token_ids_sha256": [
                        _token_ids_digest(prompt[:prefix_tokens])
                        for prompt in recovery_prompts
                    ],
                }

    return {
        "num_requests": len(all_results),
        "num_success": sum(1 for r in all_results if r.get("success")),
        "num_errors": sum(1 for r in all_results if not r.get("success")),
        "completion_token_estimate_count": sum(
            1 for r in all_results if r.get("output_tokens_estimated")
        ),
        "validation": validation,
        "warmup_output": cold_warmup_output[:200],
        "reference_output": reference_output[:200],
        "recovery_output": recovery_output[:200],
        "recompute_profile": recompute_profile,
        "recompute_calibration_samples": len(cold_cost_per_token_samples),
        "service_gate_evidence": client_service_gate_evidence,
    }


def _validate_capacity_boundary_evidence(
    client_validation: dict[str, Any],
    raw_metrics: dict[str, Any],
    aggregate: dict[str, Any],
) -> dict[str, Any]:
    """Fail closed on per-request capacity coverage or provenance ambiguity."""
    records = client_validation.get("client_records", [])
    events = raw_metrics.get("events", [])
    if not isinstance(records, list):
        records = []
    if not isinstance(events, list):
        events = []
    invalid_raw_event_count = sum(
        not isinstance(event, dict) for event in events
    )
    events = [event for event in events if isinstance(event, dict)]
    known_ids = {
        str(record.get("request_id"))
        for record in records
        if isinstance(record, dict)
        and isinstance(record.get("request_id"), str)
        and record.get("request_id")
    }
    known_id_list = sorted(known_ids)
    raw_capacity_events = [
        event for event in events
        if str(event.get("event", "")).startswith("capacity_")
    ]
    capacity_events: list[dict[str, Any]] = []
    foreign_capacity_events: list[dict[str, Any]] = []
    request_id_resolution_counts: dict[str, int] = {}
    for event in raw_capacity_events:
        resolved_request_id, resolution = (
            _saver_same_boundary_request_id_resolution(
                event.get("request_id"),
                known_id_list,
            )
        )
        request_id_resolution_counts[resolution] = (
            request_id_resolution_counts.get(resolution, 0) + 1
        )
        if resolved_request_id is None:
            foreign_capacity_events.append(event)
            continue
        capacity_events.append(
            {
                **event,
                "_manager_request_id": event.get("request_id"),
                "_resolved_request_id": resolved_request_id,
                "_request_id_resolution": resolution,
            }
        )
    raw_promotion_events = [
        event
        for event in events
        if event.get("event") == "promotion_gpu_load_completed"
    ]
    promotion_events: list[dict[str, Any]] = []
    foreign_promotion_events: list[dict[str, Any]] = []
    promotion_request_id_resolution_counts: dict[str, int] = {}
    for event in raw_promotion_events:
        resolved_request_id, resolution = (
            _saver_same_boundary_request_id_resolution(
                event.get("request_id"),
                known_id_list,
            )
        )
        promotion_request_id_resolution_counts[resolution] = (
            promotion_request_id_resolution_counts.get(resolution, 0) + 1
        )
        if resolved_request_id is None:
            foreign_promotion_events.append(event)
            continue
        promotion_events.append(
            {
                **event,
                "_manager_request_id": event.get("request_id"),
                "_resolved_request_id": resolved_request_id,
                "_request_id_resolution": resolution,
            }
        )
    failed_promotion_events = [
        event
        for event in raw_promotion_events
        if event.get("success") is not True
    ]
    # SSD workers normally do not have a scheduler request ID.  This is
    # intentional: their asynchronous events are bound to the current raw
    # telemetry run, then to the capacity probe by its nonce-derived physical
    # key.  Promotion is the request-scoped final step of that chain.
    raw_ssd_store_events: list[dict[str, Any]] = []
    raw_ssd_load_events: list[dict[str, Any]] = []
    failed_ssd_chain_events: list[dict[str, Any]] = []
    for event in events:
        if event.get("event") not in {
            "ssd_store_complete",
            "ssd_load_complete",
            "ssd_load_rejected",
        }:
            continue
        if event["event"] == "ssd_store_complete":
            raw_ssd_store_events.append(event)
        elif event["event"] == "ssd_load_complete":
            raw_ssd_load_events.append(event)
        if event.get("success") is not True:
            failed_ssd_chain_events.append(event)
    allowed_capacity_events = {
        "capacity_scheduler_boundary_observed",
        "capacity_store_manifest_published",
        "capacity_store_manifest_finalized",
        "capacity_store_manifest_conflict",
        "capacity_external_gpu_load_prepared",
        "capacity_external_gpu_load_completed",
        "capacity_progress_tick",
        "capacity_progress_complete",
        "capacity_progress_lookup_rejected",
        "capacity_progress_store_rejected",
        "capacity_progress_gpu_load_rejected",
    }
    unexpected_capacity_events = [
        event
        for event in raw_capacity_events
        if event.get("event") not in allowed_capacity_events
    ]
    failed_capacity_events = [
        event
        for event in raw_capacity_events
        if event.get("success") is not True
    ]
    failure_codes = sorted(
        {
            str(event.get("failure_code", "unknown") or "unknown")
            for event in failed_capacity_events
        }
    )
    promotion_failure_codes = sorted(
        {
            str(event.get("failure_code", "unknown") or "unknown")
            for event in failed_promotion_events
        }
    )

    def strict_int(value: Any, *, minimum: int | None = None) -> int | None:
        if not isinstance(value, int) or isinstance(value, bool):
            return None
        if minimum is not None and value < minimum:
            return None
        return value

    def event_timestamp_ns(event: dict[str, Any]) -> int | None:
        return strict_int(event.get("timestamp_ns"), minimum=1)

    def event_key_ids(event: dict[str, Any]) -> set[str] | None:
        value = event.get("completed_key_ids")
        if not isinstance(value, list) or any(
            not isinstance(key, str) or not key for key in value
        ):
            return None
        keys = set(value)
        return keys if len(keys) == len(value) else None

    def event_relates_to_key(event: dict[str, Any], key: str) -> bool:
        key_ids = event_key_ids(event)
        return bool(
            (key_ids is not None and key in key_ids)
            or event.get("failed_key") == key
            or event.get("key_id") == key
        )

    def event_identity(event: dict[str, Any], record: dict[str, Any]) -> bool:
        return bool(
            event.get("evidence_contract") == _SAVER_CAPACITY_BOUNDARY_SCHEMA
            and event.get("_resolved_request_id") == record.get("request_id")
            and event.get("run_nonce") == record.get("run_nonce")
            and event.get("prefix_index") == record.get("prefix_index")
            and event.get("capacity_role") == record.get("role")
            and event.get("prompt_tokens") == record.get("prompt_tokens_expected")
            and event.get("prompt_token_ids_sha256")
            == record.get("prompt_token_ids_sha256")
        )

    def strict_positions(value: Any) -> list[int] | None:
        if not isinstance(value, list) or any(
            not isinstance(position, int) or isinstance(position, bool)
            for position in value
        ):
            return None
        return value

    per_request: list[dict[str, Any]] = []
    request_ssd_keys: dict[str, set[str]] = {}
    capacity_completed_at: dict[str, int | None] = {}
    raw_complete_tokens = raw_cpu_tokens = raw_ssd_tokens = 0
    evidence_records = [
        record
        for record in records
        if isinstance(record, dict)
        and record.get("role") in {"reference", "recovery"}
    ]
    record_identity_valid = bool(evidence_records) and len(known_ids) == len(records)
    for record in evidence_records:
        request_id = str(record.get("request_id", "") or "")
        request_events = [
            event for event in capacity_events
            if event.get("_resolved_request_id") == request_id
        ]
        scheduler = [
            event for event in request_events
            if event.get("event") == "capacity_scheduler_boundary_observed"
        ]
        prepared = [
            event for event in request_events
            if event.get("event") == "capacity_external_gpu_load_prepared"
        ]
        completed = [
            event for event in request_events
            if event.get("event") == "capacity_external_gpu_load_completed"
        ]
        scheduler_valid = (
            len(scheduler) == 1
            and scheduler[0].get("success") is True
            and event_identity(scheduler[0], record)
        )
        block_tokens = (
            scheduler[0].get("block_tokens") if scheduler_valid else None
        )
        prompt_tokens = record.get("prompt_tokens_expected")
        cacheable_tokens = (
            ((int(prompt_tokens) - 1) // int(block_tokens))
            * int(block_tokens)
            if isinstance(block_tokens, int)
            and not isinstance(block_tokens, bool)
            and block_tokens > 0
            and isinstance(prompt_tokens, int)
            and not isinstance(prompt_tokens, bool)
            else 0
        )
        geometry_valid = bool(
            isinstance(block_tokens, int)
            and not isinstance(block_tokens, bool)
            and block_tokens > 0
            and isinstance(prompt_tokens, int)
            and prompt_tokens > 0
            and cacheable_tokens > 0
        )
        full_tokens = cacheable_tokens if geometry_valid else 0
        gpu_local_tokens = strict_int(
            scheduler[0].get("gpu_local_tokens") if scheduler_valid else None,
            minimum=0,
        )
        gpu_valid = bool(
            geometry_valid
            and gpu_local_tokens is not None
            and gpu_local_tokens <= full_tokens
            and gpu_local_tokens % int(block_tokens) == 0
        )
        external_valid = False
        external_positions: set[int] = set()
        external_tokens = cpu_tokens = ssd_tokens = 0
        ssd_keys: set[str] = set()
        if not prepared and not completed and gpu_valid and gpu_local_tokens == full_tokens:
            external_valid = True
        elif len(prepared) == len(completed) == 1:
            prepared_event, completed_event = prepared[0], completed[0]
            matching_events = (
                prepared_event.get("success") is True
                and completed_event.get("success") is True
                and event_identity(prepared_event, record)
                and event_identity(completed_event, record)
                and prepared_event.get("block_tokens") == block_tokens
                and completed_event.get("block_tokens") == block_tokens
                and prepared_event.get("gpu_local_tokens") == gpu_local_tokens
                and completed_event.get("gpu_local_tokens") == gpu_local_tokens
                and all(
                    prepared_event.get(field) == completed_event.get(field)
                    for field in (
                        "block_tokens",
                        "expected_kv_groups",
                        "completed_key_ids",
                        "key_position_pairs",
                        "complete_group_positions",
                        "cpu_complete_group_positions",
                        "ssd_complete_group_positions",
                        "complete_tokens",
                        "cpu_complete_tokens",
                        "ssd_complete_tokens",
                    )
                )
            )
            positions = strict_positions(completed_event.get("complete_group_positions"))
            cpu_positions = strict_positions(
                completed_event.get("cpu_complete_group_positions")
            )
            ssd_positions = strict_positions(
                completed_event.get("ssd_complete_group_positions")
            )
            pairs = completed_event.get("key_position_pairs")
            pair_valid = isinstance(pairs, list) and all(
                isinstance(pair, dict)
                and set(pair) == {"key_id", "group_index", "logical_position", "source"}
                and isinstance(pair.get("key_id"), str)
                and isinstance(pair.get("group_index"), int)
                and not isinstance(pair.get("group_index"), bool)
                and isinstance(pair.get("logical_position"), int)
                and not isinstance(pair.get("logical_position"), bool)
                and pair.get("source") in {"cpu", "ssd"}
                for pair in pairs
            )
            expected_groups = completed_event.get("expected_kv_groups")
            if (
                matching_events
                and positions is not None
                and cpu_positions is not None
                and ssd_positions is not None
                and pair_valid
                and isinstance(expected_groups, int)
                and not isinstance(expected_groups, bool)
                and expected_groups > 0
            ):
                position_groups: dict[int, list[dict[str, Any]]] = {}
                for pair in pairs:
                    position_groups.setdefault(pair["logical_position"], []).append(pair)
                pairs_complete = all(
                    len(group) == expected_groups
                    and {pair["group_index"] for pair in group}
                    == set(range(expected_groups))
                    and len({pair["source"] for pair in group}) == 1
                    for group in position_groups.values()
                )
                external_positions = set(positions)
                position_partition = (
                    len(positions) == len(external_positions)
                    and set(cpu_positions).isdisjoint(ssd_positions)
                    and set(cpu_positions) | set(ssd_positions) == external_positions
                    and set(position_groups) == external_positions
                    and pairs_complete
                )
                external_tokens = strict_int(
                    completed_event.get("complete_tokens"), minimum=0
                )
                cpu_tokens = strict_int(
                    completed_event.get("cpu_complete_tokens"), minimum=0
                )
                ssd_tokens = strict_int(
                    completed_event.get("ssd_complete_tokens"), minimum=0
                )
                token_totals = (
                    external_tokens is not None
                    and cpu_tokens is not None
                    and ssd_tokens is not None
                    and external_tokens == len(external_positions) * int(block_tokens)
                    and cpu_tokens == len(cpu_positions) * int(block_tokens)
                    and ssd_tokens == len(ssd_positions) * int(block_tokens)
                    and external_tokens == cpu_tokens + ssd_tokens
                )
                completed_keys = event_key_ids(completed_event)
                pair_keys = {str(pair["key_id"]) for pair in pairs}
                ssd_keys = {
                    str(pair["key_id"])
                    for pair in pairs
                    if pair["source"] == "ssd"
                }
                external_valid = bool(
                    position_partition
                    and token_totals
                    and completed_keys is not None
                    and len(pair_keys) == len(pairs)
                    and pair_keys == completed_keys
                )
                if not external_valid:
                    external_tokens = cpu_tokens = ssd_tokens = 0
        gpu_positions = (
            set(range(int(gpu_local_tokens) // int(block_tokens)))
            if gpu_valid else set()
        )
        expected_positions = set(range(full_tokens // int(block_tokens))) if geometry_valid else set()
        observed_positions = gpu_positions | external_positions
        prompt_positions = (
            set(range(int(prompt_tokens) // int(block_tokens)))
            if geometry_valid
            else set()
        )
        surplus_positions = observed_positions - expected_positions
        coverage_valid = bool(
            gpu_valid
            and external_valid
            and gpu_positions.isdisjoint(external_positions)
            and expected_positions.issubset(observed_positions)
            and observed_positions.issubset(prompt_positions)
        )
        request_ssd_keys[request_id] = set(ssd_keys)
        capacity_completed_at[request_id] = (
            event_timestamp_ns(completed[0]) if len(completed) == 1 else None
        )
        per_request.append(
            {
                "request_id": request_id,
                "prefix_index": record.get("prefix_index"),
                "role": record.get("role"),
                "scheduler_valid": scheduler_valid,
                "external_event_valid": external_valid,
                "coverage_valid": coverage_valid,
                "ssd_chain_valid": True,
                "ssd_chain_failures": [],
                "gpu_local_tokens": gpu_local_tokens if gpu_valid else None,
                "cacheable_tokens": full_tokens if geometry_valid else None,
                "surplus_complete_tokens": (
                    len(surplus_positions) * int(block_tokens)
                    if geometry_valid
                    else None
                ),
                "external_complete_tokens": external_tokens,
                "cpu_complete_tokens": cpu_tokens,
                "ssd_complete_tokens": ssd_tokens,
                "passed": coverage_valid,
            }
        )
        raw_complete_tokens += external_tokens
        raw_cpu_tokens += cpu_tokens
        raw_ssd_tokens += ssd_tokens

    # The authenticated capacity completion assigns each observed physical key
    # to one probe request inside this run-scoped metrics stream.  This lets us
    # bind worker events without inventing a request ID that asynchronous
    # store/load workers never emit.  The nonce authenticates the probe
    # contract; it does not alter content-derived physical keys.  If a key
    # appears in two capacity requests, its worker events are ambiguous and the
    # entire evidence point is invalid.
    ssd_key_owners: dict[str, set[str]] = {}
    for request_id, keys in request_ssd_keys.items():
        for key in keys:
            ssd_key_owners.setdefault(key, set()).add(request_id)
    shared_ssd_keys = {
        key for key, owners in ssd_key_owners.items() if len(owners) != 1
    }
    for item in per_request:
        request_id = str(item["request_id"])
        failures: list[str] = []
        completed_at = capacity_completed_at.get(request_id)
        for key in sorted(request_ssd_keys.get(request_id, set())):
            if key in shared_ssd_keys:
                failures.append(f"{key}:multiple_request_owners")
                continue
            # Failed SSD terminals are requestless in the real worker path.
            # A failure for this exact physical key blocks the probe globally,
            # even if a different request happened to issue the failed job.
            if any(
                event_relates_to_key(event, key)
                for event in failed_ssd_chain_events
            ):
                failures.append(f"{key}:failed_ssd_event")
                continue
            stores = [
                event
                for event in raw_ssd_store_events
                if event.get("success") is True
                and event_relates_to_key(event, key)
            ]
            loads = [
                event
                for event in raw_ssd_load_events
                if event.get("success") is True
                and event_relates_to_key(event, key)
            ]
            promotions = [
                event
                for event in promotion_events
                if event.get("success") is True
                and event.get("_resolved_request_id") == request_id
                and event_relates_to_key(event, key)
            ]
            # Do not stitch an arbitrary sequence from repeated publications
            # or loads.  The diagnostic accepts exactly one strictly ordered
            # (store, load, same-request promotion) chain inside the capacity
            # completion window; zero is missing/late and more than one is
            # ambiguous evidence.
            chains = [
                (store, load, promotion)
                for store in stores
                for load in loads
                for promotion in promotions
                if (
                    (store_at := event_timestamp_ns(store)) is not None
                    and (load_at := event_timestamp_ns(load)) is not None
                    and (promotion_at := event_timestamp_ns(promotion))
                    is not None
                    and completed_at is not None
                    and store_at < load_at < promotion_at <= completed_at
                )
            ]
            if not chains:
                failures.append(f"{key}:missing_or_late_causal_chain")
            elif len(chains) != 1:
                failures.append(f"{key}:ambiguous_causal_chain")
        item["ssd_chain_failures"] = failures
        item["ssd_chain_valid"] = not failures
        item["passed"] = bool(item["coverage_valid"] and not failures)
    aggregate_boundary = aggregate.get("capacity_boundary", {})
    aggregate_completed_ids = (
        aggregate_boundary.get("completed_request_ids")
        if isinstance(aggregate_boundary, dict)
        else None
    )
    aggregate_resolved_ids: list[str] | None = None
    if (
        isinstance(aggregate_completed_ids, list)
        and all(
            isinstance(request_id, str) and request_id
            for request_id in aggregate_completed_ids
        )
    ):
        aggregate_resolved_ids = []
        for manager_request_id in aggregate_completed_ids:
            resolved_request_id, _resolution = (
                _saver_same_boundary_request_id_resolution(
                    manager_request_id,
                    known_id_list,
                )
            )
            if resolved_request_id is None:
                aggregate_resolved_ids = None
                break
            aggregate_resolved_ids.append(resolved_request_id)
    aggregate_id_set = (
        set(aggregate_resolved_ids)
        if aggregate_resolved_ids is not None
        and len(set(aggregate_resolved_ids)) == len(aggregate_resolved_ids)
        else None
    )
    expected_aggregate_ids = {
        item["request_id"]
        for item in per_request
        if item["external_complete_tokens"] > 0
    }
    aggregate_reconciled = bool(
        isinstance(aggregate_boundary, dict)
        and strict_int(aggregate_boundary.get("complete_tokens"), minimum=0)
        == raw_complete_tokens
        and strict_int(aggregate_boundary.get("cpu_complete_tokens"), minimum=0)
        == raw_cpu_tokens
        and strict_int(aggregate_boundary.get("ssd_complete_tokens"), minimum=0)
        == raw_ssd_tokens
        and strict_int(
            aggregate_boundary.get("completed_request_count"), minimum=0
        ) == len(expected_aggregate_ids)
        and aggregate_id_set == expected_aggregate_ids
    )
    expected_prefix_count = client_validation.get("expected_prefix_count")
    materialization_store_barriers = client_validation.get(
        "materialization_store_barriers"
    )
    per_prefix_store_barriers_valid = bool(
        _is_strict_int(expected_prefix_count, minimum=1)
        and isinstance(materialization_store_barriers, list)
        and len(materialization_store_barriers) == expected_prefix_count
        and all(
            isinstance(barrier, dict)
            and barrier.get("prefix_index") == index
            and barrier.get("expected_prefix_count") == index + 1
            and barrier.get("ready") is True
            for index, barrier in enumerate(materialization_store_barriers)
        )
    )
    passed = bool(
        client_validation.get("client_contract_passed") is True
        and not raw_metrics.get("parse_errors")
        and not raw_metrics.get("foreign_events")
        and invalid_raw_event_count == 0
        and not foreign_capacity_events
        and not foreign_promotion_events
        and not unexpected_capacity_events
        and not failure_codes
        and not promotion_failure_codes
        and not failed_ssd_chain_events
        and record_identity_valid
        and len(per_request) == len(evidence_records)
        and bool(per_request)
        and client_validation.get("materialization_store_barrier", {}).get("ready") is True
        and per_prefix_store_barriers_valid
        and all(item["passed"] for item in per_request)
        and aggregate_reconciled
    )
    return {
        "schema": _SAVER_CAPACITY_BOUNDARY_SCHEMA,
        "client_contract_passed": client_validation.get("client_contract_passed") is True,
        "passed": passed,
        "classification": "pass" if passed else "invalid_measurement",
        "boundary_eligible_failure": False,
        "boundary_limitation": (
            ""
            if passed
            else "coverage shortfall lacks an authoritative terminal lookup reason"
        ),
        "failure_codes": failure_codes,
        "promotion_failure_codes": promotion_failure_codes,
        "ssd_chain_failure_event_count": len(failed_ssd_chain_events),
        "raw_metrics_parse_error_count": len(raw_metrics.get("parse_errors", [])),
        "raw_metrics_foreign_event_count": len(raw_metrics.get("foreign_events", [])),
        "invalid_raw_event_count": invalid_raw_event_count,
        "foreign_capacity_event_count": len(foreign_capacity_events),
        "request_id_resolution_counts": request_id_resolution_counts,
        "foreign_promotion_event_count": len(foreign_promotion_events),
        "promotion_request_id_resolution_counts": (
            promotion_request_id_resolution_counts
        ),
        "unexpected_capacity_event_count": len(unexpected_capacity_events),
        "per_request": per_request,
        "raw_complete_tokens": raw_complete_tokens,
        "raw_cpu_complete_tokens": raw_cpu_tokens,
        "raw_ssd_complete_tokens": raw_ssd_tokens,
        "aggregate_reconciled": aggregate_reconciled,
        "per_prefix_store_barriers_valid": per_prefix_store_barriers_valid,
        "aggregate_capacity_boundary": aggregate_boundary,
    }


def _working_set_ssd_capacity_bytes(args: argparse.Namespace) -> int | None:
    """Return the SSD fit limit only for the SAVER connector."""
    if getattr(args, "connector_mode", None) != "saver-offload":
        return None
    configured_ssd_gb = getattr(args, "saver_ssd_gb", None)
    if configured_ssd_gb is None or float(configured_ssd_gb) <= 0.0:
        return None
    return int(float(configured_ssd_gb) * 1024**3)


async def _run_single_config(args: argparse.Namespace) -> dict[str, Any]:
    """Run a single benchmark configuration."""
    print(".", end="", flush=True)  # heartbeat: sandbox idle-kill guard
    model_path = _resolve_model_path(args)
    served_model = _served_model_name(args)
    set_tokenizer_model(model_path)
    yaml_mp = getattr(args, '_cfg', {}).get('model_params', {})
    mp = _model_params(args.model, yaml_mp, model_path=model_path)
    set_model_params(args.model, mp)
    # Build workload — select by type
    wl_type = getattr(args, "workload", "prefix_reuse")
    if wl_type == 'tier_stress':
        workload = _build_tier_stress_workload(
            model_id=args.model,
            gpu_util=args.gpu_memory_utilization,
            context_len=args.context_len,
            cpu_capacity_gb=getattr(args, 'lmcache_cpu_gb', 0.032),
            seed=args.seed,
            gpu_blocks=getattr(args, "_num_gpu_blocks", None),
        )
    elif wl_type == 'load_cancel_recovery':
        workload = _build_load_cancel_recovery_workload(
            model_id=args.model,
            gpu_util=args.gpu_memory_utilization,
            context_len=args.context_len,
            cpu_capacity_gb=getattr(args, 'lmcache_cpu_gb', 0.032),
            seed=args.seed,
            gpu_blocks=getattr(args, "_num_gpu_blocks", None),
        )
    elif wl_type == 'shared_flight':
        workload = _build_shared_flight_workload(
            model_id=args.model,
            gpu_util=args.gpu_memory_utilization,
            context_len=args.context_len,
            cpu_capacity_gb=getattr(args, 'lmcache_cpu_gb', 0.032),
            seed=args.seed,
            gpu_blocks=getattr(args, "_num_gpu_blocks", None),
        )
    elif wl_type == 'partial_prefix':
        workload = _build_partial_prefix_workload(
            model_id=args.model,
            gpu_util=args.gpu_memory_utilization,
            context_len=args.context_len,
            cpu_capacity_gb=getattr(args, 'lmcache_cpu_gb', 0.032),
            seed=args.seed,
            gpu_blocks=getattr(args, "_num_gpu_blocks", None),
            block_size_tokens=int(
                getattr(args, "service_gate_block_tokens", 16)
            ),
        )
    elif wl_type == 'prefix_bomb':
        workload = _build_prefix_bomb_workload(
            context_len=args.context_len,
            seed=args.seed,
        )
    elif wl_type == 'anchor_loop':
        workload = _build_anchor_loop_workload(
            doc_tokens=min(args.context_len * 4, 16384),
            filler_tokens=args.context_len,
            seed=args.seed,
        )
    elif wl_type == 'multi_round':
        workload = _build_multi_round_workload(
            model_id=args.model,
            gpu_util=args.gpu_memory_utilization,
            context_len=args.context_len,
            cpu_capacity_gb=getattr(args, 'lmcache_cpu_gb', 0.032),
            num_rounds=5,
            seed=args.seed,
            gpu_blocks=getattr(args, "_num_gpu_blocks", None),
        )
    elif wl_type == 'prefix_fork':
        workload = _build_prefix_fork_workload(
            shared_tokens=args.context_len,
            branch_tokens=min(512, args.context_len // 4),
            num_branches=4,
            noise_tokens=args.context_len,
            num_noise=6,
            seed=args.seed,
        )
    elif wl_type == 'recency_trap':
        workload = _build_recency_trap_workload(
            context_len=args.context_len,
            num_hot=3,
            num_noise=8,
            seed=args.seed,
        )
    elif wl_type == 'hot_prefix_then_noise':
        workload = _build_hot_prefix_then_noise_workload(
            context_len=args.context_len,
            num_hot_rounds=3,
            num_noise=6,
            seed=args.seed,
        )

    elif wl_type == 'working_set_reuse':
        from src.integration.vllm.saver_workload import (
            build_working_set_reuse_workload,
        )
        explicit_prefixes = getattr(args, "capacity_fillers", None)
        if explicit_prefixes is None or int(explicit_prefixes) <= 0:
            raise ValueError(
                "working_set_reuse requires a positive --capacity-fillers"
            )
        workload_geometry = getattr(args, "_resolved_model_params", mp)
        if not isinstance(workload_geometry, dict):
            raise ValueError("working-set reuse requires resolved KV geometry")
        bytes_per_token = int(workload_geometry.get("bytes_per_token", 0) or 0)
        if bytes_per_token <= 0:
            raise ValueError("working-set reuse KV bytes per token are unavailable")
        ssd_capacity_bytes = _working_set_ssd_capacity_bytes(args)
        workload = build_working_set_reuse_workload(
            context_tokens=args.context_len,
            num_prefixes=int(explicit_prefixes),
            seed=args.seed,
            block_size_tokens=int(getattr(args, "service_gate_block_tokens", 16)),
            bytes_per_token=bytes_per_token,
            geometry_source=str(workload_geometry.get("geometry_source", "") or ""),
            geometry_dtype=str(workload_geometry.get("geometry_dtype", "") or ""),
            ssd_capacity_bytes=ssd_capacity_bytes,
        )

    else:  # prefix_reuse (default)
        from src.integration.vllm.saver_workload import build_prefix_reuse_workload
        explicit_fillers = getattr(args, "capacity_fillers", None)
        fillers = (
            int(explicit_fillers)
            if explicit_fillers is not None
            else 2 if getattr(args, "smoke", False)
            else _fillers_for_config(
                args.gpu_memory_utilization, args.context_len, args.model, yaml_mp,
                model_path=model_path,
                gpu_blocks=getattr(args, "_num_gpu_blocks", None),
            )
        )
        if fillers < 0:
            raise ValueError("capacity_fillers must be non-negative")
        workload = build_prefix_reuse_workload(
            filler_tokens=args.context_len,
            num_fillers=fillers,
            seed=args.seed,
        )

    # Compute max GPU tokens for context extension metric
    yaml_mp = getattr(args, '_cfg', {}).get('model_params', {})
    gpu_mib = _gpu_mib()
    gpu_cache_bytes = args.gpu_memory_utilization * gpu_mib * 1024 * 1024
    model_bytes = mp["model_mib"] * 1024 * 1024
    kv_cache_bytes = max(0, gpu_cache_bytes - model_bytes)
    max_gpu_tokens = int(kv_cache_bytes / mp["bytes_per_token"]) if kv_cache_bytes > 0 else 4096

    metrics = SAVERMetricsCollector(
        output_dir=str(_single_result_dir(args)),
        max_gpu_tokens=max_gpu_tokens,
    )

    # Pre-benchmark metrics
    pre_sys = _collect_system_metrics(server_pid=getattr(args, '_server_pid', 0))
    system_sampler: _SystemMetricsSampler | None = _SystemMetricsSampler(
        getattr(args, '_server_pid', 0)
    )
    system_sampler.start()
    post_sys: dict[str, Any] = {}
    measurement_active = False
    timeout = aiohttp.ClientTimeout(total=600, connect=10, sock_read=300)
    lmcache_before: dict[str, Any] = {}
    lmcache_after: dict[str, Any] = {}
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            if args.connector_mode == "lmcache-cpu":
                lmcache_before = await _scrape_lmcache_metrics(
                    session, args.port + 1000
                )
            metrics.start_measurement()
            measurement_active = True
            phase_result = await _run_workload_phases(
                session, f"http://127.0.0.1:{args.port}",
                workload, served_model, args.output_len, metrics,
                enable_recompute_profile=args.connector_mode == "saver-offload",
                service_gate_evidence=bool(
                    getattr(args, "service_gate_evidence", False)
                ),
                service_gate_block_tokens=int(
                    getattr(args, "service_gate_block_tokens", 16) or 16
                ),
                capacity_run_nonce=getattr(args, "_capacity_run_nonce", None),
                capacity_metrics_args=(
                    args
                    if bool(getattr(args, "capacity_boundary_diagnostic", False))
                    else None
                ),
            )
            metrics.stop_measurement()
            measurement_active = False
            post_sys = system_sampler.stop()
            system_sampler = None
            if args.connector_mode == "lmcache-cpu":
                lmcache_after = await _wait_for_lmcache_metrics(
                    session, args.port + 1000, lmcache_before
                )
    finally:
        if measurement_active:
            metrics.stop_measurement()
        if system_sampler is not None:
            post_sys = system_sampler.stop()

    # Post-benchmark metrics — all 5 competition dimensions
    saver_int = _collect_saver_internals(
        getattr(args, "_metrics_path", ""),
        getattr(args, "_metrics_run_id", ""),
    )
    capacity_boundary_evidence: dict[str, Any] | None = None
    if bool(getattr(args, "capacity_boundary_diagnostic", False)):
        raw_capacity_metrics = _read_saver_same_boundary_raw_metrics(args)
        capacity_boundary_evidence = _validate_capacity_boundary_evidence(
            phase_result["validation"],
            raw_capacity_metrics,
            saver_int,
        )
        phase_result["validation"]["capacity_boundary_evidence"] = (
            capacity_boundary_evidence
        )
    lmcache_int = _delta_lmcache_metrics(lmcache_before, lmcache_after)
    report = metrics.compute()
    report = _merge_all_metrics(
        report, pre_sys, post_sys, saver_int,
        server_startup_s=getattr(args, '_server_startup_s', 0),
        num_success=phase_result.get("num_success", 0),
        num_errors=phase_result.get("num_errors", 0),
        connector_mode=args.connector_mode,
        lmcache_int=lmcache_int,
    )
    metrics.write_report(report)
    metrics.write_samples()

    # Count total filler prompts from workload (non-warmup, non-recovery phases)
    _total_fillers = sum(
        len(p.prompts) for p in workload.phases
        if (
            p.name != "reference"
            and "warmup" not in p.name
            and "recovery" not in p.name
        )
    )
    run_git_commit, run_git_dirty = _resolve_run_git_identity(saver_int, args)
    claim_status = _single_result_claim_status(args)
    return {
        **claim_status,
        "config": {
            "run_id": getattr(args, "_metrics_run_id", ""),
            "metrics_run_id": saver_int.get("metrics_run_id", ""),
            "metrics_schema_version": saver_int.get("metrics_schema_version", ""),
            "metrics_git_commit": run_git_commit,
            "metrics_git_dirty": run_git_dirty,
            "port": args.port,
            "model": args.model,
            "model_path": model_path if model_path != args.model else "",
            "served_model_name": served_model,
            "context_len": args.context_len,
            "gpu_util": args.gpu_memory_utilization,
            "output_len": args.output_len,
            "max_model_len": args.max_model_len,
            "max_num_seqs": args.max_num_seqs,
            "lmcache_cpu_gb": args.lmcache_cpu_gb,
            **_single_result_partial_prefix_cpu_config(args),
            "saver_ssd_gb": getattr(args, "saver_ssd_gb", None),
            "saver_backing_mode": getattr(args, "saver_backing_mode", None),
            "saver_store_admission_mode": getattr(
                args, "_saver_store_admission_mode", None
            ),
            "metrics_mode": getattr(args, "metrics_mode", None),
            "saver_capacity_boundary_server_contract": getattr(
                args, "_saver_capacity_boundary_server_contract", None
            ),
            **_single_result_store_probation_config(args),
            **_single_result_store_frontier_config(args),
            **_single_result_capacity_boundary_cpu_config(args),
            "saver_backing_max_active_requests": getattr(
                args, "saver_backing_max_active_requests", 0
            ),
            "saver_backing_max_inflight_jobs": getattr(
                args, "saver_backing_max_inflight_jobs", 1
            ),
            "promotion_queue_hard_timeout_s": getattr(
                args, "promotion_queue_hard_timeout_s", 1.0
            ),
            "promotion_queue_safety_factor": getattr(
                args, "promotion_queue_safety_factor", 2.0
            ),
            "promotion_max_waiters": getattr(args, "promotion_max_waiters", 64),
            "connector_mode": args.connector_mode,
            **_single_result_policy_config(args),
            "compression_requested": False,
            "compression_preset": "none",
            "compression_effective": "none",
            "workload": wl_type,
            "workload_contract": dict(getattr(workload, "contract", {}) or {}),
            "num_fillers": _total_fillers,
            "capacity_fillers": getattr(args, "capacity_fillers", None),
            "capacity_boundary_diagnostic": bool(
                getattr(args, "capacity_boundary_diagnostic", False)
            ),
            "capacity_run_nonce": (
                getattr(args, "_capacity_run_nonce", None)
                if bool(getattr(args, "capacity_boundary_diagnostic", False))
                else None
            ),
            "num_gpu_blocks": getattr(args, "_discovered_num_gpu_blocks", None),
            "workload_gpu_blocks": getattr(args, "_num_gpu_blocks", None),
        },
        "phase": phase_result,
        "capacity_boundary_evidence": capacity_boundary_evidence,
        "service_gate_evidence": phase_result.get("service_gate_evidence"),
        # ── Performance (30%) ──
        "metrics": {
            "cache_hit_rate": report.cache_hit_rate,
            "cache_hit_rate_warm": report.cache_hit_rate_warm,
            "cache_hit_metric_source": report.cache_hit_metric_source,
            "cache_hit_tokens": report.cache_hit_tokens,
            "cache_eligible_tokens": report.cache_eligible_tokens,
            "cache_hit_valid": report.cache_hit_valid,
            "cache_hit_invalid_reason": report.cache_hit_invalid_reason,
            "api_cache_hit_tokens": report.api_cache_hit_tokens,
            "api_cache_hit_rate": report.api_cache_hit_rate,
            "external_cache_hit_tokens": report.external_cache_hit_tokens,
            "external_cache_hit_rate": report.external_cache_hit_rate,
            "avg_ttft_cold_ms": report.avg_ttft_cold_ms,
            "avg_ttft_warm_ms": report.avg_ttft_warm_ms,
            "ttft_ratio": report.avg_ttft_ratio,
            "avg_e2e_cold_ms": report.avg_e2e_cold_ms,
            "avg_e2e_warm_ms": report.avg_e2e_warm_ms,
            "latency_by_phase": report.latency_by_phase,
            "context_extension_factor": report.context_extension_factor,
            "throughput_tok_s": report.throughput_tok_s,
            "output_throughput_tok_s": report.output_throughput_tok_s,
            "request_throughput_rps": report.request_throughput_rps,
            "throughput_ratio": report.throughput_ratio,
            "throughput_measurement_scope": report.throughput_measurement_scope,
        },
        # ── System overhead (20%) ──
        "system": {
            "cpu_rss_idle_mb": report.cpu_rss_idle_mb,
            "cpu_rss_peak_mb": report.cpu_rss_peak_mb,
            "cpu_rss_delta_mb": max(0, report.cpu_rss_peak_mb - report.cpu_rss_idle_mb),
            "cpu_pct_mean": report.cpu_pct_mean,
            "cpu_pct_p50": post_sys.get("cpu_pct_p50"),
            "cpu_pct_p95": post_sys.get("cpu_pct_p95"),
            "cpu_pct_normalized": post_sys.get("cpu_pct_normalized"),
            "cpu_capacity_cores": post_sys.get("cpu_capacity_cores"),
            "cpu_saturation_fraction": post_sys.get("cpu_saturation_fraction"),
            "cpu_core_seconds": post_sys.get("cpu_core_seconds"),
            "gpu_mem_idle_mb": report.gpu_mem_idle_mb,
            "gpu_mem_peak_mb": report.gpu_mem_peak_mb,
            "gpu_mem_delta_mb": report.gpu_mem_delta_mb,
            "gpu_metric_source": post_sys.get("gpu_metric_source", "unavailable"),
            "gpu_sm_util_pct_mean": post_sys.get("gpu_sm_util_pct_mean"),
            "gpu_sm_util_pct_p50": post_sys.get("gpu_sm_util_pct_p50"),
            "gpu_sm_util_pct_p95": post_sys.get("gpu_sm_util_pct_p95"),
            "gpu_util_valid_sample_count": post_sys.get(
                "gpu_util_valid_sample_count", 0
            ),
            "gpu_util_metric_source": post_sys.get(
                "gpu_util_metric_source", "unavailable"
            ),
            "sample_count": post_sys.get("sample_count", 0),
            "sample_window_s": post_sys.get("sample_window_s"),
            "sampler_collection_time_s": post_sys.get(
                "sampler_collection_time_s"
            ),
            "sampler_collection_p95_ms": post_sys.get(
                "sampler_collection_p95_ms"
            ),
            "sampler_duty_fraction": post_sys.get("sampler_duty_fraction"),
            "valid": post_sys.get("valid", False),
            "process_read_bytes": post_sys.get("process_read_delta_bytes", 0),
            "process_write_bytes": post_sys.get("process_write_delta_bytes", 0),
            "ssd_read_bytes": report.ssd_read_bytes,
            "ssd_write_bytes": report.ssd_write_bytes,
            "server_startup_s": report.server_startup_s,
        },
        # ── SAVER internals — innovation (15%) ──
        "saver": {
            "metrics_schema_version": saver_int.get("metrics_schema_version", 0),
            "metrics_parse_error_count": saver_int.get("parse_error_count", 0),
            "metrics_parse_errors": saver_int.get("parse_errors", []),
            "mlt_requested": saver_int.get("mlt_requested", ""),
            "mlt_effective": saver_int.get("mlt_effective", ""),
            "mlt_fallback_reasons": saver_int.get("mlt_fallback_reasons", {}),
            "transfer_engine_blocks": saver_int.get("transfer_engine_blocks", {}),
            "transfer_engine_batches": saver_int.get("transfer_engine_batches", {}),
            "save_count": saver_int.get("save_count", 0),
            "save_bytes": saver_int.get("save_bytes", 0),
            "load_count": saver_int.get("load_count", 0),
            "load_bytes": saver_int.get("load_bytes", 0),
            "load_hit_count": saver_int.get("load_hit_count", 0),
            "external_hit_tokens": saver_int.get("external_hit_tokens", 0),
            "external_lookup_count": saver_int.get("external_lookup_count", 0),
            "external_lookup_positive_count": saver_int.get("external_lookup_positive_count", 0),
            "load_metadata_enqueued_count": saver_int.get("load_metadata_enqueued_count", 0),
            "load_metadata_received_count": saver_int.get("load_metadata_received_count", 0),
            "ghost_hits": report.saver_ghost_hits,
            "ftrl_updates": report.saver_ftrl_updates,
            "eviction_count": report.saver_eviction_count,
            "forced_eviction_count": report.saver_forced_eviction_count,
            "demote_count": report.saver_demote_count,
            "demote_bytes": saver_int.get("demote_bytes", 0),
            "promote_count": report.saver_promote_count,
            "promote_bytes": saver_int.get("promote_bytes", 0),
            "event_failures": saver_int.get("event_failures", {}),
            "ssd_gpu_load_prepared_blocks": saver_int.get(
                "ssd_gpu_load_prepared_blocks", 0
            ),
            "ssd_gpu_load_prepared_tokens": saver_int.get(
                "ssd_gpu_load_prepared_tokens", 0
            ),
            "ssd_gpu_load_completed_blocks": saver_int.get(
                "ssd_gpu_load_completed_blocks", 0
            ),
            "ssd_gpu_load_completed_tokens": saver_int.get(
                "ssd_gpu_load_completed_tokens", 0
            ),
            "admission_accepts": report.saver_admission_accepts,
            "admission_rejects": report.saver_admission_rejects,
            "load_avg_latency_us": report.saver_load_avg_latency_us,
            "tier_latency_us": report.saver_tier_latency_us,
            "ssd_phase_latency_us": report.saver_ssd_phase_latency_us,
            "ssd_durability_counts": report.saver_ssd_durability_counts,
            "policy_decisions": saver_int.get("policy_decisions", {}),
            "policy_reasons": saver_int.get("policy_reasons", {}),
            "policy_backing_tiers": saver_int.get("policy_backing_tiers", {}),
            "policy_unavailable_fields": saver_int.get(
                "policy_unavailable_fields", {}
            ),
            "policy_feedback": saver_int.get("policy_feedback", {}),
            "policy_fallbacks": saver_int.get("policy_fallbacks", {}),
            "policy_weight_updates": saver_int.get("policy_weight_updates", 0),
            "pace_weight_updates": saver_int.get("pace_weight_updates", 0),
            "policy_eviction_learner_commits": saver_int.get(
                "policy_eviction_learner_commits", 0
            ),
            "pace_logical_eviction_commits": saver_int.get(
                "pace_logical_eviction_commits", 0
            ),
            "policy_feature_summary": saver_int.get(
                "policy_feature_summary", {}
            ),
            "backing_admissions": saver_int.get("backing_admissions", {}),
            "backing_admission_reasons": saver_int.get(
                "backing_admission_reasons", {}
            ),
            "sticky_store_upgrades": saver_int.get(
                "sticky_store_upgrades", {}
            ),
            "backing_deferred_reasons": saver_int.get(
                "backing_deferred_reasons", {}
            ),
            "observed_window_backing_utility": saver_int.get(
                "observed_window_backing_utility", {}
            ),
            "observed_window_tier_chain": saver_int.get(
                "observed_window_tier_chain", {}
            ),
        },
        "lmcache": lmcache_int,
        "validation": phase_result["validation"],
    }


def _resolve_run_git_identity(
    saver_int: dict[str, Any], args: argparse.Namespace
) -> tuple[str, bool]:
    """Use run-scoped connector identity, or the runner identity for baselines."""
    if saver_int.get("metrics_run_id"):
        return (
            str(saver_int.get("metrics_git_commit", "")),
            bool(saver_int.get("metrics_git_dirty", True)),
        )
    return (
        str(getattr(args, "_git_commit", "")),
        bool(getattr(args, "_git_dirty", True)),
    )


def _single_result_dir(args: argparse.Namespace) -> Path:
    """Return one immutable run-scoped artifact directory."""
    prepared = str(getattr(args, "_artifact_output_dir", "") or "").strip()
    if prepared:
        return Path(prepared)
    configured = str(getattr(args, "output_dir", "") or "").strip()
    if configured:
        output_dir = Path(configured).expanduser()
    else:
        output_dir = Path("experiments/results") / (
            f"{_safe_model_slug(args.model)}_"
            f"{args.context_len}_{args.gpu_memory_utilization}_"
            f"{time.time_ns()}-p{os.getpid()}"
        )
    args._artifact_output_dir = str(output_dir)
    return output_dir


def _prepare_single_result_dir(args: argparse.Namespace) -> Path:
    """Atomically reserve an empty artifact directory for this runner."""
    output_dir = _single_result_dir(args)
    owner_path = output_dir / ".saver-artifact-owner.json"
    owner_token = str(getattr(args, "_artifact_owner_token", "") or "")
    if owner_path.is_file():
        try:
            existing = json.loads(owner_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(
                f"artifact directory has an unreadable owner: {output_dir}"
            ) from exc
        if owner_token and existing.get("owner_token") == owner_token:
            return output_dir
        raise SystemExit(
            "artifact directory is already owned by another run; "
            f"refusing concurrent writes: {output_dir}"
        )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(
            "single-config --output-dir must be empty; refusing to overwrite "
            f"existing artifacts: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    if not owner_token:
        owner_token = hashlib.sha256(
            f"{os.getpid()}:{time.time_ns()}:{id(args)}".encode("ascii")
        ).hexdigest()
        args._artifact_owner_token = owner_token
    owner_payload = {
        "schema_version": 1,
        "owner_token": owner_token,
        "pid": os.getpid(),
        "created_ns": time.time_ns(),
    }
    try:
        descriptor = os.open(
            owner_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError:
        try:
            existing = json.loads(owner_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(
                f"artifact directory has an unreadable owner: {output_dir}"
            ) from exc
        if existing.get("owner_token") != owner_token:
            raise SystemExit(
                "artifact directory is already owned by another run; "
                f"refusing concurrent writes: {output_dir}"
            )
        return output_dir
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(owner_payload, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        owner_path.unlink(missing_ok=True)
        raise
    foreign_entries = [path for path in output_dir.iterdir() if path != owner_path]
    if foreign_entries:
        owner_path.unlink(missing_ok=True)
        rendered = ", ".join(path.name for path in foreign_entries[:8])
        raise SystemExit(
            "single-config --output-dir changed during reservation; refusing "
            f"to overwrite artifacts in {output_dir}: {rendered}"
        )
    return output_dir


def _require_artifact_owner(args: argparse.Namespace) -> Path:
    """Claim lazily for helper callers and verify this run still owns the path."""
    output_dir = _prepare_single_result_dir(args)
    owner_path = output_dir / ".saver-artifact-owner.json"
    try:
        owner = json.loads(owner_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"artifact ownership is unavailable: {output_dir}") from exc
    if owner.get("owner_token") != getattr(args, "_artifact_owner_token", None):
        raise RuntimeError(f"artifact ownership changed during run: {output_dir}")
    return output_dir


def _write_single_result(args: argparse.Namespace, result: dict[str, Any]) -> Path:
    """Atomically persist a one-configuration result beside metric artifacts."""
    output_dir = _require_artifact_owner(args)
    result_path = output_dir / "single_result.json"
    if result_path.exists():
        raise FileExistsError(f"refusing to overwrite existing result: {result_path}")
    temporary_path = result_path.with_suffix(result_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary_path, result_path)
    return result_path


def _write_trace_pair_diagnostic_result(
    args: argparse.Namespace, result: dict[str, Any]
) -> Path:
    """Atomically write the non-performance trace-pair diagnostic artifact."""
    output_dir = _require_artifact_owner(args)
    result_path = output_dir / "trace_pair_diagnostic.json"
    if result_path.exists():
        raise FileExistsError(
            f"refusing to overwrite existing diagnostic: {result_path}"
        )
    temporary_path = result_path.with_suffix(result_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary_path, result_path)
    return result_path


def _validate_functional_evidence(
    args: argparse.Namespace, result: dict[str, Any]
) -> None:
    """Fail a functional run unless the requested physical path completed."""
    require_mlt = bool(getattr(args, "require_mlt_roundtrip", False))
    require_offload = (
        bool(getattr(args, "require_offload_roundtrip", False)) or require_mlt
    )
    if not require_offload:
        return
    if getattr(args, "connector_mode", None) != "saver-offload":
        raise RuntimeError(
            "functional evidence gates require --connector-mode saver-offload"
        )

    phase = result.get("phase", {})
    validation = result.get("validation", {})
    saver = result.get("saver", {})
    system = result.get("system", {})
    event_failures = saver.get("event_failures", {})
    if not isinstance(event_failures, dict):
        event_failures = {}
    predicates = {
        "metrics_parse_errors=0": int(
            saver.get("metrics_parse_error_count", 0) or 0
        ) == 0,
        "request_errors=0": int(phase.get("num_errors", 0) or 0) == 0,
        "exact_match=true": validation.get("exact_match") is True,
        "gpu_reference_cached_tokens>0": int(
            validation.get("reference_cached_tokens", 0) or 0
        ) > 0,
        "gpu_to_cpu_blocks>0": int(saver.get("save_count", 0) or 0) > 0,
        "ssd_demote_blocks>0": int(saver.get("demote_count", 0) or 0) > 0,
        "ssd_promote_blocks>0": int(saver.get("promote_count", 0) or 0) > 0,
        "ssd_store_failures=0": int(
            event_failures.get("ssd_store_complete", 0) or 0
        ) == 0,
        "ssd_load_failures=0": int(
            event_failures.get("ssd_load_complete", 0) or 0
        ) == 0,
        "ssd_gpu_load_completed_blocks>0": int(
            saver.get("ssd_gpu_load_completed_blocks", 0) or 0
        ) > 0,
        "same_key_three_tier_roundtrip>0": int(
            saver.get("observed_window_tier_chain", {}).get(
                "same_run_roundtrip_completed_keys", 0
            )
            or 0
        ) > 0,
        "cpu_to_gpu_blocks>0": int(saver.get("load_count", 0) or 0) > 0,
        "external_hit_tokens>0": int(saver.get("external_hit_tokens", 0) or 0) > 0,
        "ssd_write_bytes>0": int(system.get("ssd_write_bytes", 0) or 0) > 0,
        "ssd_read_bytes>0": int(system.get("ssd_read_bytes", 0) or 0) > 0,
    }
    if require_mlt:
        engine_blocks = saver.get("transfer_engine_blocks", {})
        if not isinstance(engine_blocks, dict):
            engine_blocks = {}
        d2h = engine_blocks.get("gpu_to_cpu", {})
        h2d = engine_blocks.get("cpu_to_gpu", {})
        save_count = int(saver.get("save_count", 0) or 0)
        load_count = int(saver.get("load_count", 0) or 0)
        d2h_total = sum(
            int(value or 0) for value in d2h.values()
        ) if isinstance(d2h, dict) else 0
        h2d_total = sum(
            int(value or 0) for value in h2d.values()
        ) if isinstance(h2d, dict) else 0
        d2h_mlt = int(d2h.get("mlt", 0) or 0) if isinstance(d2h, dict) else 0
        h2d_mlt = int(h2d.get("mlt", 0) or 0) if isinstance(h2d, dict) else 0
        predicates.update(
            {
                "mlt_effective=mlt": saver.get("mlt_effective") == "mlt",
                "mlt_gpu_to_cpu_blocks>0": d2h_mlt > 0,
                "mlt_cpu_to_gpu_blocks>0": h2d_mlt > 0,
                "mlt_gpu_to_cpu_all_successful_blocks": (
                    save_count > 0 and d2h_mlt == save_count == d2h_total
                ),
                "mlt_cpu_to_gpu_all_successful_blocks": (
                    load_count > 0 and h2d_mlt == load_count == h2d_total
                ),
            }
        )
    failed = [name for name, passed in predicates.items() if not passed]
    result["functional_evidence_gate"] = {
        "requested": "mlt-roundtrip" if require_mlt else "offload-roundtrip",
        "passed": not failed,
        "predicates": predicates,
        "failed_predicates": failed,
    }
    if failed:
        raise RuntimeError(
            "functional evidence gate failed: " + ", ".join(failed)
        )


def _finalize_run_artifacts(
    args: argparse.Namespace,
    *,
    status: str,
    error: BaseException | None = None,
) -> Path:
    """Publish one portable artifact directory for successful or failed runs."""
    output_dir = _require_artifact_owner(args)
    runtime_root_value = str(getattr(args, "_runtime_root", ""))
    runtime_root = Path(runtime_root_value) if runtime_root_value else None
    if runtime_root is not None and runtime_root.is_dir():
        for source_name in (
            "server.log",
            "runtime_capability.json",
            "environment.json",
            "command.json",
        ):
            source = runtime_root / source_name
            if source.is_file() and source.stat().st_size > 0:
                shutil.copy2(source, output_dir / source_name)
        metrics_source = runtime_root / "metrics"
        metrics_target = output_dir / "raw_metrics"
        if metrics_source.is_dir():
            if metrics_target.exists():
                raise FileExistsError(
                    "refusing to replace existing raw metrics outside this "
                    f"finalization: {metrics_target}"
                )
            if metrics_source.stat().st_dev == output_dir.stat().st_dev:
                # Runtime metrics may be multi-GiB when tier pressure is high.
                # Moving within one filesystem avoids doubling disk use during
                # finalization while preserving the portable artifact layout.
                os.replace(metrics_source, metrics_target)
            else:
                metrics_bytes = sum(
                    path.stat().st_size
                    for path in metrics_source.rglob("*")
                    if path.is_file()
                )
                available = shutil.disk_usage(output_dir).free
                if available < metrics_bytes:
                    raise OSError(
                        errno.ENOSPC,
                        "insufficient space to publish raw metrics across "
                        f"filesystems: required={metrics_bytes}, available={available}",
                    )
                shutil.copytree(metrics_source, metrics_target)
    run_status = {
        "schema_version": 1,
        "status": status,
        "error_type": type(error).__name__ if error is not None else None,
        "error": str(error) if error is not None else None,
        "runtime_root": str(runtime_root) if runtime_root is not None else None,
        "timestamp_ns": time.time_ns(),
    }
    diagnostic_status = getattr(args, "_trace_pair_diagnostic_status", None)
    if isinstance(diagnostic_status, dict):
        run_status["trace_pair_diagnostic"] = diagnostic_status
    status_tmp = output_dir / "run_status.json.tmp"
    status_path = output_dir / "run_status.json"
    if status_path.exists():
        raise FileExistsError(
            f"refusing to overwrite existing run status: {status_path}"
        )
    status_tmp.write_text(
        json.dumps(run_status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(status_tmp, status_path)
    return _write_sha256_manifest(output_dir)


async def _run_context_expansion_sweep(args: argparse.Namespace) -> None:
    """Reject the retired single-request OOM sweep."""
    raise SystemExit(
        "--expansion-sweep已退役：单请求max_model_len不能代表可复用KV工作集。"
        "请使用experiments/run_competition_metrics.py --phase capacity；"
        "新入口使用物理命中门禁、指数扩张和二分搜索。"
    )

# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def _load_config(path: str) -> dict:
    """Load YAML config, fail with clear error if missing or unparseable."""
    import yaml
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {p.resolve()}")
    try:
        cfg = yaml.safe_load(p.read_text()) or {}
    except Exception as e:
        raise ValueError(f"Failed to parse {p.resolve()}: {e}") from e
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a YAML dict, got {type(cfg).__name__}")
    return cfg


def _parse_args():
    p = argparse.ArgumentParser(description="SAVERConnector dedicated benchmark")
    p.add_argument("--config", type=str, default="configs/benchmark.yaml",
                   help="YAML config file (default: configs/benchmark.yaml)")
    # CLI overrides (all None = read from config)
    p.add_argument("--model", default=None)
    p.add_argument("--model-path", default=None,
                   help="Actual HuggingFace id or local path loaded by vLLM. "
                        "Defaults to --model/config model.")
    p.add_argument("--served-model-name", default=None,
                   help="OpenAI API model name exposed by vLLM. Defaults to "
                        "the basename of --model.")
    p.add_argument("--context-len", type=int, default=None)
    p.add_argument("--gpu-memory-utilization", "--gpu", type=float, default=None)
    p.add_argument("--output-len", type=int, default=None)
    p.add_argument("--connector-mode", default=None,
                   choices=["saver-offload", "vllm-cpu-offload",
                            "lmcache-cpu", "apc", "native"])
    p.add_argument("--max-num-seqs", type=int, default=None)
    p.add_argument("--max-model-len", type=int, default=None)
    p.add_argument(
        "--workload-gpu-blocks",
        type=int,
        default=None,
        help=(
            "Fixed GPU block budget used only to construct pressure workloads. "
            "Use the same calibrated value across compared connector modes."
        ),
    )
    p.add_argument(
        "--capacity-fillers",
        type=int,
        default=None,
        help=(
            "Explicit unique filler count for prefix_reuse capacity probes. "
            "Used by the bounded effective-context search."
        ),
    )
    p.add_argument(
        "--capacity-boundary-diagnostic",
        action="store_true",
        help=(
            "run the fixed saver.capacity-boundary.v1 working-set diagnostic; "
            "never a performance claim or a capacity search"
        ),
    )
    p.add_argument("--lmcache-cpu-gb", type=float, default=None)
    p.add_argument("--saver-ssd-gb", type=float, default=None,
                   help="SSD capacity for saver-offload; defaults to 2x CPU bytes")
    p.add_argument("--saver-ssd-root", type=str, default=None,
                   help="Persistent SSD root for saver-offload; defaults to the run directory")
    p.add_argument("--saver-model-fingerprint", type=str, default=None,
                   help="Explicit immutable model fingerprint for mutable local model paths")
    p.add_argument(
        "--saver-ssd-fault-mode",
        choices=[
            "none",
            "enospc_before_write",
            "short_write_after_partial",
            "error_after_publish",
            "cancel_before_load_commit",
            "queue_saturation",
        ],
        default="none",
        help="One-shot saver-offload SSD fault for correctness gates only",
    )
    p.add_argument(
        "--saver-backing-mode",
        choices=["eager", "deferred"],
        default=None,
        help="SSD backing lifecycle; run defaults to deferred, restart to eager",
    )
    p.add_argument(
        "--saver-store-admission-mode",
        choices=["adaptive", "all"],
        default=None,
        help="Store/backing admission: adaptive for performance, all for qualification",
    )
    p.add_argument(
        "--saver-store-probation-tokens",
        type=int,
        default=None,
        help=(
            "Explicit first-owner frontier tokens; omitted uses 64 logical "
            "blocks only for run+adaptive+deferred, otherwise 16"
        ),
    )
    p.add_argument(
        "--saver-store-frontier-growth-factor",
        type=int,
        default=None,
        help=(
            "Canonical-owner adaptive frontier growth; defaults to geometric "
            "4 only for run+adaptive+deferred, otherwise legacy linear 1"
        ),
    )
    p.add_argument(
        "--saver-backing-max-active-requests",
        type=int,
        default=0,
        help="Maximum foreground requests while non-urgent SSD backing may start",
    )
    p.add_argument(
        "--saver-backing-max-inflight-jobs",
        type=int,
        default=1,
        help="Maximum in-flight background SSD backing jobs",
    )
    p.add_argument(
        "--promotion-max-owners",
        type=int,
        default=2,
        help="Maximum concurrent request-level SSD prefix assemblies",
    )
    p.add_argument(
        "--promotion-reserve-ratio",
        type=float,
        default=1.0,
        help="Maximum fraction of CPU primary blocks reserved by active prefixes",
    )
    p.add_argument(
        "--promotion-queue-hard-timeout-s",
        type=float,
        default=1.0,
        help="Bounded queue wait timeout before a promotion fails open",
    )
    p.add_argument(
        "--promotion-queue-safety-factor",
        type=float,
        default=2.0,
        help="Multiplier for the observed promotion queue wait budget",
    )
    p.add_argument(
        "--promotion-max-waiters",
        type=int,
        default=64,
        help="Maximum queued promotion waiters before fail-open",
    )
    p.add_argument("--port", type=int, default=18910)
    p.add_argument(
        "--runtime-parent",
        default=None,
        help="Parent directory for this server's run-scoped runtime artifacts",
    )
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--enable-prefix-caching", action="store_true")
    p.add_argument("--enable-mlt", action="store_true",
                   help="Opt in to native MLT H2D+D2H after correctness qualification")
    p.add_argument("--mlt-mode", choices=["auto", "on", "off"], default="auto",
                   help="MLT transfer policy for saver-offload (default: auto)")
    p.add_argument(
        "--native-cpu-ops",
        choices=["auto", "on", "off"],
        default="auto",
        help="C++ host page pack/unpack policy for MLT (default: auto)",
    )
    p.add_argument(
        "--mlt-staging-pool-mb",
        type=float,
        default=64.0,
        help="Bounded reusable pinned staging memory for MLT",
    )
    p.add_argument("--kv-cache-dtype", default=None,
                   help="vLLM KV cache dtype (auto/bfloat16/float16/fp8); default follows vLLM auto")
    p.add_argument(
        "--metrics-mode",
        choices=["off", "summary", "diagnostic"],
        default=None,
        help="SAVER telemetry detail; run defaults to summary, restart to diagnostic",
    )
    p.add_argument(
        "--saver-ghost-clock-mode",
        choices=["scheduler", "local_access"],
        default="scheduler",
        help=(
            "Ghost feedback clock; local_access is a diagnostic A/B mode and "
            "requires --metrics-mode diagnostic plus --saver-ghost-clock-ab"
        ),
    )
    p.add_argument(
        "--saver-ghost-clock-ab",
        action="store_true",
        help="Explicitly opt in to the diagnostic ghost-clock A/B experiment",
    )
    p.add_argument(
        "--service-gate-evidence",
        action="store_true",
        help=(
            "Diagnostic-only client request-identity evidence for shared-flight "
            "or partial-prefix service gates; never a performance benchmark"
        ),
    )
    p.add_argument(
        "--service-gate-block-tokens",
        type=int,
        default=16,
        help=(
            "Explicit vLLM block size used only by --service-gate-evidence so "
            "the token-ID primer and manager geometry are identical"
        ),
    )
    p.add_argument("--require-offload-roundtrip", action="store_true",
                   help="Fail unless GPU->CPU->SSD->CPU->GPU recovery is physically observed")
    p.add_argument("--require-mlt-roundtrip", action="store_true",
                   help="Fail unless the offload roundtrip uses MLT in both directions")
    p.add_argument("--wsl", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--expansion-sweep",
        action="store_true",
        help=(
            "Retired compatibility flag; use "
            "experiments/run_competition_metrics.py --phase capacity"
        ),
    )
    p.add_argument("--output-dir", type=str, default="")
    p.add_argument("--workload", type=str, default=None,
                   choices=["prefix_reuse", "working_set_reuse", "tier_stress", "shared_flight", "partial_prefix", "prefix_bomb", "anchor_loop",
                            "multi_round", "prefix_fork", "recency_trap", "hot_prefix_then_noise", "load_cancel_recovery"])
    p.add_argument("--ablation", choices=_ABLATION_MODES, default=None,
                   help="Disable one implemented component for an ablation run")
    p.add_argument(
        "--saver-policy-mode",
        choices=["saver", "pace", "lru"],
        default=None,
        help=(
            "Explicit SAVER CPU replacement selector; pace is the non-default "
            "Ghost-PACE candidate and is never inferred from an ablation"
        ),
    )
    p.add_argument("--cpu-pressure", action="store_true")
    p.add_argument(
        "--trace-pair-diagnostic",
        action="store_true",
        help=(
            "Replay two ordered trace validation pairs for APC/native numerical "
            "diagnosis or the SAVER physical same-boundary probe only; never a "
            "performance benchmark"
        ),
    )
    p.add_argument(
        "--trace-pair-diagnostic-mode",
        choices=["cross-boundary", "same-boundary", "saver-same-boundary"],
        default="cross-boundary",
        help=(
            "cross-boundary compares cold prefill with cached reuse as a numerical "
            "diagnostic; same-boundary replays APC/native primer/reference/candidate "
            "triples; saver-same-boundary proves per-request SSD promotion"
        ),
    )
    p.add_argument(
        "--diagnostic-trace-path",
        type=str,
        default=None,
        help="Versioned trace JSONL used only with --trace-pair-diagnostic",
    )
    p.add_argument(
        "--diagnostic-request-ids",
        nargs=4,
        metavar="REQUEST_ID",
        default=None,
        help=(
            "Four request IDs ordered as first/repeat, first/repeat; same-boundary "
            "modes derive primer/reference/candidate replays from each pair"
        ),
    )
    p.add_argument(
        "--diagnostic-attention-backend",
        choices=["TRITON_ATTN"],
        default=None,
        help=(
            "Trace-pair diagnostic only: pass the named vLLM attention backend; "
            "never used by formal or normal benchmark runs"
        ),
    )
    args = p.parse_args()

    # Load config (fail loudly if missing)
    cfg = _load_config(args.config)
    print(f"[bench] Config: {Path(args.config).resolve()}", flush=True)

    # Apply config defaults, CLI overrides (CLI wins when set)
    d = cfg.get("defaults", {})
    _apply_if_none(args, "model", cfg.get("model"))
    _apply_if_none(args, "lmcache_cpu_gb", cfg.get("cpu_pool_gb"))
    _apply_if_none(args, "saver_ssd_gb", cfg.get("ssd_pool_gb"))
    _apply_if_none(args, "connector_mode", d.get("connector_mode", "saver-offload"))
    _apply_if_none(args, "workload", d.get("workload"))
    _apply_if_none(args, "context_len", d.get("context_len"))
    _apply_if_none(args, "gpu_memory_utilization", d.get("gpu_memory_utilization"))
    _apply_if_none(args, "output_len", d.get("output_len"))
    _apply_if_none(args, "max_model_len", d.get("max_model_len"))
    _apply_if_none(args, "max_num_seqs", d.get("max_num_seqs"))
    _apply_if_none(args, "seed", d.get("seed"))

    # Keep the parsed config for model and runtime parameter resolution.
    args._cfg = cfg
    return args


def _apply_if_none(args, attr: str, value):
    """Set args.attr to value only if currently None."""
    if getattr(args, attr, None) is None and value is not None:
        setattr(args, attr, value)


def _single_result_claim_status(args: argparse.Namespace) -> dict[str, Any]:
    reasons: list[str] = []
    if bool(getattr(args, "service_gate_evidence", False)):
        reasons.append("service-gate evidence workload is diagnostic-only")
    if bool(getattr(args, "capacity_boundary_diagnostic", False)):
        reasons.append("capacity-boundary evidence workload is diagnostic-only")
    if getattr(args, "workload", None) == "load_cancel_recovery":
        reasons.append("load-cancel recovery workload is diagnostic-only")
    if getattr(args, "saver_ssd_fault_mode", "none") != "none":
        reasons.append("SSD fault-injection run is diagnostic-only")
    diagnostic_only = bool(reasons)
    return {
        "diagnostic_only": diagnostic_only,
        "performance_claim_eligible": not diagnostic_only,
        "performance_claim_ineligible_reason": (
            "; ".join(dict.fromkeys(reasons)) if diagnostic_only else None
        ),
    }


def _validate_trace_pair_diagnostic_args(args: argparse.Namespace) -> bool:
    """Reject accidental use of pair replay as a formal benchmark."""
    enabled = bool(getattr(args, "trace_pair_diagnostic", False))
    diagnostic_mode = getattr(args, "trace_pair_diagnostic_mode", "cross-boundary")
    supplied_options = (
        getattr(args, "diagnostic_trace_path", None) is not None
        or getattr(args, "diagnostic_request_ids", None) is not None
        or getattr(args, "diagnostic_attention_backend", None) is not None
        or diagnostic_mode != "cross-boundary"
    )
    if not enabled:
        if supplied_options:
            raise SystemExit(
                "--diagnostic-trace-path/--diagnostic-request-ids/"
                "--diagnostic-attention-backend require "
                "--trace-pair-diagnostic"
            )
        return False
    attention_backend = getattr(args, "diagnostic_attention_backend", None)
    if diagnostic_mode not in {
        "cross-boundary",
        "same-boundary",
        "saver-same-boundary",
    }:
        raise SystemExit(
            "--trace-pair-diagnostic-mode must be cross-boundary, same-boundary, "
            "or saver-same-boundary"
        )
    if attention_backend not in {None, "TRITON_ATTN"}:
        raise SystemExit(
            "--diagnostic-attention-backend supports only TRITON_ATTN"
        )
    if not getattr(args, "diagnostic_trace_path", None):
        raise SystemExit(
            "--trace-pair-diagnostic requires --diagnostic-trace-path"
        )
    if not getattr(args, "diagnostic_request_ids", None):
        raise SystemExit(
            "--trace-pair-diagnostic requires --diagnostic-request-ids"
        )
    if diagnostic_mode == "saver-same-boundary":
        if getattr(args, "connector_mode", None) != "saver-offload":
            raise SystemExit(
                "--trace-pair-diagnostic-mode saver-same-boundary requires "
                "--connector-mode saver-offload"
            )
        ssd_capacity = getattr(args, "saver_ssd_gb", None)
        if not _is_positive_capacity(ssd_capacity):
            raise SystemExit(
                "saver-same-boundary requires a positive --saver-ssd-gb"
            )
        if getattr(args, "saver_ssd_root", None) is not None:
            raise SystemExit(
                "saver-same-boundary rejects persistent --saver-ssd-root; "
                "each diagnostic pair owns a fresh run-scoped SSD root"
            )
        if getattr(args, "workload_gpu_blocks", None) is not None:
            raise SystemExit(
                "saver-same-boundary rejects --workload-gpu-blocks; "
                "correctness pressure uses the server-discovered GPU capacity"
            )
        if getattr(args, "ablation", None) not in {None, ""}:
            raise SystemExit(
                "saver-same-boundary rejects --ablation; the diagnostic owns "
                "its deterministic LRU policy contract"
            )
        block_tokens = getattr(args, "service_gate_block_tokens", 16)
        if not _is_strict_int(block_tokens, minimum=1):
            raise SystemExit(
                "saver-same-boundary requires a positive integer block size"
            )
        args._saver_same_boundary_server_contract = {
            "connector_mode": "saver-offload",
            "requested_backing_mode": getattr(args, "saver_backing_mode", None),
            "requested_store_admission_mode": getattr(
                args, "saver_store_admission_mode", None
            ),
            "requested_metrics_mode": getattr(args, "metrics_mode", None),
            "backing_mode": "eager",
            "store_admission_mode": "all",
            "metrics_mode": "diagnostic",
            "policy_mode": "lru",
            "policy_mode_reason": "diagnostic_deterministic_displacement",
            "ssd_capacity_gb": ssd_capacity,
            "block_tokens": block_tokens,
            "diagnostic_connector": {
                "name": _SAVER_SAME_BOUNDARY_CONNECTOR_NAME,
                "module": _SAVER_SAME_BOUNDARY_CONNECTOR_MODULE,
                "gate_mode": "same-boundary-v1",
            },
        }
        # This is a correctness probe, so do not leave its physical preconditions
        # to config defaults or a caller-selected performance setting.
        args.saver_backing_mode = "eager"
        args.saver_store_admission_mode = "all"
        args.metrics_mode = "diagnostic"
    elif getattr(args, "connector_mode", None) not in {"apc", "native"}:
        raise SystemExit(
            "--trace-pair-diagnostic supports only --connector-mode apc or native"
        )
    if not str(getattr(args, "output_dir", "") or "").strip():
        raise SystemExit(
            "--trace-pair-diagnostic requires an explicit run-scoped --output-dir"
        )
    output_dir = Path(str(args.output_dir)).expanduser()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(
            "--trace-pair-diagnostic requires an empty --output-dir to avoid "
            "overwriting benchmark artifacts"
        )
    prohibited = (
        "smoke",
        "expansion_sweep",
        "require_offload_roundtrip",
        "require_mlt_roundtrip",
        "service_gate_evidence",
    )
    enabled_prohibited = [
        flag for flag in prohibited if bool(getattr(args, flag, False))
    ]
    if enabled_prohibited:
        raise SystemExit(
            "--trace-pair-diagnostic cannot be combined with benchmark/formal "
            "execution flags: " + ", ".join(enabled_prohibited)
        )
    return True


def _validate_promotion_queue_args(args: argparse.Namespace) -> None:
    """Reject invalid bounded-promotion queue controls before serving starts."""
    if float(getattr(args, "promotion_queue_hard_timeout_s", 1.0)) <= 0:
        raise SystemExit("--promotion-queue-hard-timeout-s must be positive")
    if float(getattr(args, "promotion_queue_safety_factor", 2.0)) <= 0:
        raise SystemExit("--promotion-queue-safety-factor must be positive")
    if int(getattr(args, "promotion_max_waiters", 64)) <= 0:
        raise SystemExit("--promotion-max-waiters must be positive")


def _validate_service_gate_evidence_args(args: argparse.Namespace) -> bool:
    """Keep service-gate producers outside normal/formal benchmark modes."""
    workload = getattr(args, "workload", None)
    fault_mode = getattr(args, "saver_ssd_fault_mode", "none")
    fault_diagnostic = fault_mode != "none"
    load_cancel_diagnostic = workload == "load_cancel_recovery"
    cancel_hook = fault_mode == "cancel_before_load_commit"
    if load_cancel_diagnostic != cancel_hook:
        raise SystemExit(
            "--workload load_cancel_recovery and "
            "--saver-ssd-fault-mode cancel_before_load_commit must be used together"
        )
    if fault_diagnostic:
        if getattr(args, "connector_mode", None) != "saver-offload":
            raise SystemExit(
                "SSD fault injection requires --connector-mode saver-offload"
            )
        if getattr(args, "metrics_mode", None) != "diagnostic":
            raise SystemExit(
                "SSD fault injection requires --metrics-mode diagnostic"
            )
        if not str(getattr(args, "output_dir", "") or "").strip():
            raise SystemExit(
                "SSD fault injection requires an explicit "
                "run-scoped --output-dir"
            )
        if not bool(getattr(args, "require_offload_roundtrip", False)):
            raise SystemExit(
                "SSD fault injection requires "
                "--require-offload-roundtrip"
            )
        if bool(getattr(args, "service_gate_evidence", False)):
            raise SystemExit(
                "SSD fault injection cannot use --service-gate-evidence"
            )
        expected_workload = (
            "load_cancel_recovery" if cancel_hook else "tier_stress"
        )
        if workload != expected_workload:
            raise SystemExit(
                f"SSD fault mode {fault_mode} requires "
                f"--workload {expected_workload}"
            )
        prohibited = (
            "smoke",
            "expansion_sweep",
            "trace_pair_diagnostic",
            "cpu_pressure",
            "require_mlt_roundtrip",
        )
        enabled_prohibited = [
            flag for flag in prohibited if bool(getattr(args, flag, False))
        ]
        if getattr(args, "ablation", None) is not None:
            enabled_prohibited.append("ablation")
        if enabled_prohibited:
            raise SystemExit(
                "SSD fault injection cannot be combined with: "
                + ", ".join(enabled_prohibited)
            )
    if not bool(getattr(args, "service_gate_evidence", False)):
        if getattr(args, "workload", None) in {
            "shared_flight",
            "partial_prefix",
        }:
            raise SystemExit(
                "--workload shared_flight/partial_prefix requires "
                "--service-gate-evidence"
            )
        if int(getattr(args, "service_gate_block_tokens", 16) or 16) != 16:
            raise SystemExit(
                "--service-gate-block-tokens requires --service-gate-evidence"
            )
        return False
    if getattr(args, "connector_mode", None) != "saver-offload":
        raise SystemExit(
            "--service-gate-evidence requires --connector-mode saver-offload"
        )
    if int(getattr(args, "service_gate_block_tokens", 16) or 16) <= 0:
        raise SystemExit("--service-gate-block-tokens must be positive")
    if getattr(args, "metrics_mode", None) != "diagnostic":
        raise SystemExit(
            "--service-gate-evidence requires --metrics-mode diagnostic"
        )
    if getattr(args, "workload", None) not in {
        "shared_flight",
        "partial_prefix",
    }:
        raise SystemExit(
            "--service-gate-evidence requires --workload shared_flight, "
            "or partial_prefix"
        )
    if not str(getattr(args, "output_dir", "") or "").strip():
        raise SystemExit(
            "--service-gate-evidence requires an explicit run-scoped --output-dir"
        )
    if not bool(getattr(args, "require_offload_roundtrip", False)):
        raise SystemExit(
            "--service-gate-evidence requires --require-offload-roundtrip"
        )
    if (
        getattr(args, "workload", None) == "shared_flight"
        and int(getattr(args, "max_num_seqs", 0) or 0) < 2
    ):
        raise SystemExit(
            "--service-gate-evidence shared_flight requires --max-num-seqs >= 2"
        )
    ablation = getattr(args, "ablation", None)
    if workload == "partial_prefix" and ablation != "no_ghost_ftrl":
        raise SystemExit(
            "--service-gate-evidence partial_prefix requires "
            "--ablation no_ghost_ftrl"
        )
    if workload == "shared_flight" and ablation is not None:
        raise SystemExit(
            "--service-gate-evidence shared_flight requires no --ablation"
        )
    prohibited = (
        "smoke",
        "expansion_sweep",
        "trace_pair_diagnostic",
    )
    enabled_prohibited = [
        flag for flag in prohibited if bool(getattr(args, flag, False))
    ]
    if enabled_prohibited:
        raise SystemExit(
            "--service-gate-evidence cannot be combined with: "
            + ", ".join(enabled_prohibited)
        )
    return True


def _validate_capacity_boundary_diagnostic_args(args: argparse.Namespace) -> bool:
    """Configure the isolated per-request capacity evidence contract."""
    if not bool(getattr(args, "capacity_boundary_diagnostic", False)):
        return False
    if getattr(args, "connector_mode", None) != "saver-offload":
        raise SystemExit(
            "--capacity-boundary-diagnostic requires --connector-mode saver-offload"
        )
    if getattr(args, "workload", None) != "working_set_reuse":
        raise SystemExit(
            "--capacity-boundary-diagnostic requires --workload working_set_reuse"
        )
    if int(getattr(args, "capacity_fillers", 0) or 0) <= 0:
        raise SystemExit(
            "--capacity-boundary-diagnostic requires positive --capacity-fillers"
        )
    if getattr(args, "metrics_mode", None) != "diagnostic":
        raise SystemExit(
            "--capacity-boundary-diagnostic requires --metrics-mode diagnostic"
        )
    if not str(getattr(args, "output_dir", "") or "").strip():
        raise SystemExit(
            "--capacity-boundary-diagnostic requires an explicit --output-dir"
        )
    forbidden = (
        "service_gate_evidence",
        "trace_pair_diagnostic",
        "require_mlt_roundtrip",
        "expansion_sweep",
    )
    enabled = [name for name in forbidden if bool(getattr(args, name, False))]
    if enabled or getattr(args, "ablation", None) is not None:
        raise SystemExit(
            "--capacity-boundary-diagnostic cannot be combined with: "
            + ", ".join(enabled + (["ablation"] if getattr(args, "ablation", None) else []))
        )
    run_nonce = secrets.token_hex(16)
    args._capacity_run_nonce = run_nonce
    args._saver_capacity_boundary_diagnostic_config = {
        "diagnostic_gate_mode": "capacity-boundary-v1",
        "capacity_run_nonce": run_nonce,
    }
    # Capacity-boundary is a physical qualification probe.  It must store the
    # complete working set eagerly regardless of a caller's normal performance
    # tuning.  Preserve both sides in a separate contract before mutating the
    # runtime arguments, so its diagnostic artifact cannot be mistaken for an
    # adaptive/deferred performance point.
    args._saver_capacity_boundary_server_contract = {
        "connector_mode": "saver-offload",
        "requested_backing_mode": getattr(args, "saver_backing_mode", None),
        "requested_store_admission_mode": getattr(
            args, "saver_store_admission_mode", None
        ),
        "requested_metrics_mode": getattr(args, "metrics_mode", None),
        "backing_mode": "eager",
        "store_admission_mode": "all",
        "metrics_mode": "diagnostic",
        "diagnostic_connector": {
            "name": _SAVER_CAPACITY_CONNECTOR_NAME,
            "module": _SAVER_CAPACITY_CONNECTOR_MODULE,
            "gate_mode": "capacity-boundary-v1",
        },
        "diagnostic_force_ssd_backing": True,
    }
    args.saver_backing_mode = "eager"
    args.saver_store_admission_mode = "all"
    return True


def main():
    args = _parse_args()
    _saver_ghost_clock_config(
        connector_mode=args.connector_mode,
        ablation=args.ablation,
        metrics_mode=(
            args.metrics_mode
            or ("diagnostic" if args.saver_ssd_root else "summary")
        ),
        saver_ghost_clock_mode=args.saver_ghost_clock_mode,
        saver_ghost_clock_ab=args.saver_ghost_clock_ab,
        saver_policy_mode=args.saver_policy_mode,
    )
    if (
        args.saver_store_frontier_growth_factor is not None
        and args.saver_store_frontier_growth_factor <= 0
    ):
        raise SystemExit(
            "--saver-store-frontier-growth-factor must be positive"
        )
    _validate_promotion_queue_args(args)
    _validate_service_gate_evidence_args(args)
    _validate_capacity_boundary_diagnostic_args(args)
    trace_pair_diagnostic = _validate_trace_pair_diagnostic_args(args)
    if trace_pair_diagnostic:
        _prepare_single_result_dir(args)
        # The trace preflight stays inside this try/finalize lifecycle: invalid
        # input cannot start vLLM, but still leaves a failed run artifact.
        proc: subprocess.Popen | None = None
        result_path: Path | None = None
        try:
            args._trace_pair_diagnostic_input = _load_trace_pair_diagnostic_rows(
                args.diagnostic_trace_path, args.diagnostic_request_ids
            )
            _preflight_saver_same_boundary_tokenizer(
                args, args._trace_pair_diagnostic_input
            )
            if not args.wsl:
                try:
                    import platform
                    if "microsoft" in platform.uname().release.lower():
                        args.wsl = True
                except Exception:
                    pass
            if (
                getattr(args, "trace_pair_diagnostic_mode", "cross-boundary")
                == "saver-same-boundary"
            ):
                result = asyncio.run(
                    _run_saver_same_boundary_pair_isolated_diagnostic(args)
                )
            else:
                proc = _start_server(args)
                result = asyncio.run(_run_trace_pair_diagnostic(args))
            args._trace_pair_diagnostic_status = {
                "schema": result.get("schema"),
                "diagnostic_mode": result.get("diagnostic_mode"),
                "available": result.get("available"),
                "passed": result.get("passed"),
                "failed_checks": list(result.get("failed_checks", [])),
                "stopped_before_pair_index": result.get(
                    "stopped_before_pair_index"
                ),
                "first_failed_pair": result.get("first_failed_pair"),
                "pair_isolation": result.get("pair_isolation"),
            }
            result_path = _write_trace_pair_diagnostic_result(args, result)
            validation = result.get("validation", {})
            if validation.get("exact_match") is not True:
                same_boundary = validation.get("same_boundary_correctness")
                failed = (
                    same_boundary.get("failed_checks", [])
                    if isinstance(same_boundary, dict)
                    else validation.get("failed_predicates", [])
                )
                first_failed_pair = result.get("first_failed_pair")
                root_cause = ""
                if isinstance(first_failed_pair, dict):
                    root_cause = (
                        f"pair={first_failed_pair.get('pair_index')}, "
                        f"failure_code={first_failed_pair.get('failure_code')}; "
                    )
                raise RuntimeError(
                    "trace-pair diagnostic failed: "
                    + root_cause
                    + ", ".join(failed)
                )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            print(f"[bench] Result: {result_path}", flush=True)
        except BaseException as exc:
            if proc is not None:
                _terminate_owned_server(proc)
                proc = None
            manifest_path = _finalize_run_artifacts(
                args, status="failed", error=exc
            )
            print(f"[bench] Failure manifest: {manifest_path}", flush=True)
            raise
        finally:
            if proc is not None:
                _terminate_owned_server(proc)
        if result_path is not None:
            manifest_path = _finalize_run_artifacts(args, status="passed")
            print(f"[bench] Manifest: {manifest_path}", flush=True)
        return

    evidence_gate = bool(
        args.require_offload_roundtrip or args.require_mlt_roundtrip
    )
    if evidence_gate and any(
        (
            args.expansion_sweep,
        )
    ):
        raise SystemExit("functional evidence gates support single-config runs only")
    if evidence_gate and args.connector_mode != "saver-offload":
        raise SystemExit(
            "functional evidence gates require --connector-mode saver-offload"
        )
    if args.require_mlt_roundtrip and (
        args.mlt_mode == "off" or args.ablation == "no_mlt"
    ):
        raise SystemExit("--require-mlt-roundtrip conflicts with disabled MLT")

    # Auto-detect WSL
    if not args.wsl:
        try:
            import platform
            if "microsoft" in platform.uname().release.lower():
                args.wsl = True
        except Exception:
            pass

    if args.smoke:
        # Override with minimal config for quick correctness testing.
        # Keep args.model/model_path from CLI or config so smoke can test
        # non-default models.
        args.workload = "prefix_reuse"  # fast correctness, not pressure
        args.context_len = 1024
        args.gpu_memory_utilization = 0.65
        args.output_len = 16
        args.max_model_len = 1536

    if getattr(args, 'expansion_sweep', False):
        asyncio.run(_run_context_expansion_sweep(args))
        return

    # Normal single-config run.
    _prepare_single_result_dir(args)
    proc: subprocess.Popen | None = None
    result_path: Path | None = None
    try:
        proc = _start_server(args)
        result = asyncio.run(_run_single_config(args))
        try:
            _validate_functional_evidence(args, result)
        finally:
            result_path = _write_single_result(args, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print(f"[bench] Result: {result_path}", flush=True)
    except BaseException as exc:
        if proc is not None:
            _terminate_owned_server(proc)
            proc = None
        manifest_path = _finalize_run_artifacts(args, status="failed", error=exc)
        print(f"[bench] Failure manifest: {manifest_path}", flush=True)
        raise
    finally:
        if proc is not None:
            _terminate_owned_server(proc)
    if result_path is not None:
        manifest_path = _finalize_run_artifacts(args, status="passed")
        print(f"[bench] Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
