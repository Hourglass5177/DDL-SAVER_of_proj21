"""SAVERConnector dedicated benchmark.

Runs a single SAVERConnector configuration for focused correctness and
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
import errno
import hashlib
import json
import math
import os
import re
import signal
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.runtime.artifacts import write_sha256_manifest as _write_sha256_manifest

_OWNED_SERVER_REGISTRY = _REPO_ROOT / "tmp" / "saver_owned_servers.json"
_SHM_ROOT = Path("/dev/shm")
_OFFLOAD_MMAP_PREFIX = "vllm_offload_"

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
from src.runtime.adaptive_trace import load_trace


def _effective_policy_mode(
    connector_mode: str | None, ablation: str | None
) -> str | None:
    """Return the policy mode owned by the primary SAVER offload path.

    Other connectors do not implement this public SAVER policy contract, so
    their result artifacts must not imply a SAVER or LRU policy mode.
    """
    if connector_mode != "saver-offload":
        return None
    return "lru" if ablation == "no_ghost_ftrl" else "saver"


def _single_result_policy_config(args: argparse.Namespace) -> dict[str, Any]:
    """Build the policy fields persisted in ``single_result.config``."""
    ablation = getattr(args, "ablation", None)
    return {
        "ablation": ablation,
        "effective_policy_mode": _effective_policy_mode(
            getattr(args, "connector_mode", None), ablation
        ),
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


def _load_owned_servers() -> list[dict[str, Any]]:
    try:
        payload = json.loads(_OWNED_SERVER_REGISTRY.read_text(encoding="utf-8"))
        return payload if isinstance(payload, list) else []
    except Exception:
        return []


def _save_owned_servers(entries: list[dict[str, Any]]) -> None:
    _OWNED_SERVER_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    temp = _OWNED_SERVER_REGISTRY.with_suffix(".json.tmp")
    temp.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    os.replace(temp, _OWNED_SERVER_REGISTRY)


def _register_owned_server(proc: subprocess.Popen) -> None:
    import psutil
    try:
        process = psutil.Process(proc.pid)
        entries = [e for e in _load_owned_servers() if e.get("pid") != proc.pid]
        entries.append({
            "pid": proc.pid,
            "create_time": process.create_time(),
            "repo_root": str(_REPO_ROOT),
            "owner_pid": os.getpid(),
            "owner_create_time": psutil.Process(os.getpid()).create_time(),
        })
        _save_owned_servers(entries)
    except Exception:
        pass


def _unregister_owned_server(pid: int) -> None:
    _save_owned_servers([e for e in _load_owned_servers() if e.get("pid") != pid])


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


def _terminate_owned_server(proc: subprocess.Popen, timeout_s: float = 15.0) -> None:
    """Stop one runner-owned process group and remove its registry entry."""
    mmap_paths = _owned_offload_mmaps(proc)
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=timeout_s)
    except (subprocess.TimeoutExpired, ProcessLookupError):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5)
        except (subprocess.TimeoutExpired, ProcessLookupError):
            pass
    finally:
        _cleanup_owned_offload_mmaps(
            mmap_paths,
            getattr(proc, "_saver_mmap_cleanup_marker", None),
        )
        _unregister_owned_server(proc.pid)


def _cleanup_gpu() -> None:
    """Terminate only benchmark server process groups registered by this repo."""
    import psutil
    killed = False
    retained: list[dict[str, Any]] = []
    for entry in _load_owned_servers():
        try:
            owner_pid = int(entry.get("owner_pid", 0) or 0)
            if owner_pid and owner_pid != os.getpid():
                try:
                    owner = psutil.Process(owner_pid)
                    owner_started = float(entry.get("owner_create_time", 0) or 0)
                    if abs(owner.create_time() - owner_started) <= 0.01:
                        retained.append(entry)
                        continue
                except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
                    pass
            pid = int(entry["pid"])
            process = psutil.Process(pid)
            if abs(process.create_time() - float(entry["create_time"])) > 0.01:
                continue
            if Path(entry.get("repo_root", "")).resolve() != _REPO_ROOT:
                continue
            command = " ".join(process.cmdline())
            if not any(
                marker in command
                for marker in ("vllm.entrypoints", "src.runtime._vllm_serve_wsl")
            ):
                continue
            mmap_paths: set[Path] = set()
            try:
                owned_processes = [process, *process.children(recursive=True)]
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                owned_processes = [process]
            for owned in owned_processes:
                try:
                    open_files = owned.open_files()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
                for item in open_files:
                    path = Path(item.path)
                    if (
                        path.parent == _SHM_ROOT
                        and path.name.startswith(_OFFLOAD_MMAP_PREFIX)
                        and path.suffix == ".mmap"
                    ):
                        mmap_paths.add(path)
            process_group = os.getpgid(pid)
            os.killpg(process_group, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except psutil.TimeoutExpired:
                pass
            try:
                os.killpg(process_group, 0)
                os.killpg(process_group, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _cleanup_owned_offload_mmaps(mmap_paths)
            killed = True
        except Exception:
            pass
    _save_owned_servers(retained)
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
    saver_backing_max_active_requests: int = 0,
    saver_backing_max_inflight_jobs: int = 1,
    promotion_max_owners: int = 2,
    promotion_reserve_ratio: float = 1.0,
    metrics_mode: str | None = None,
    kv_cache_dtype: str | None = None,
    block_size: int | None = None,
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

    if connector_mode in ("saver-v2-legacy", "saver-offload"):
        # Enable prefix caching for cached_tokens tracking in API responses.
        # Scheduler patch ensures SAVER connector is evaluated correctly.
        cmd.extend(["--enable-prefix-caching"])
        # SSD enabled by default — this is the full 3-tier system
        cpu_bytes = int(lmcache_cpu_gb * 1024 ** 3)
        if connector_mode == "saver-offload":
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
                "ssd_backing_max_active_requests": int(
                    saver_backing_max_active_requests
                ),
                "ssd_backing_max_inflight_jobs": int(
                    saver_backing_max_inflight_jobs
                ),
                "promotion_max_owners": int(promotion_max_owners),
                "promotion_reserve_ratio": float(promotion_reserve_ratio),
                "mlt_mode": effective_mlt_mode,
                "native_cpu_ops": native_cpu_ops,
                "mlt_staging_pool_bytes": int(mlt_staging_pool_mb * 1024 ** 2),
                "eviction_policy": "lru",
                "policy_mode": _effective_policy_mode(
                    connector_mode, ablation
                ),
                "admission_enabled": ablation != "no_admission",
                "metrics_dir": str(root / "metrics"),
                "metrics_run_id": root.name,
                "metrics_mode": metrics_mode or (
                    "diagnostic" if saver_ssd_root else "summary"
                ),
                "ssd_fault_mode": saver_ssd_fault_mode,
            }
            if saver_model_fingerprint:
                extra_cfg["model_fingerprint"] = saver_model_fingerprint
            if saver_store_probation_tokens is not None:
                extra_cfg["store_probation_tokens"] = int(
                    saver_store_probation_tokens
                )
        else:
            connector_name = "SAVERConnectorV2"
            connector_module = "src.integration.vllm.connector_v2"
            extra_cfg = {
                "cpu_capacity_bytes": cpu_bytes,
                "ssd_capacity_bytes": int(cpu_bytes * 2),
                "enable_ssd": True,
            }
            if runtime_root:
                root = Path(runtime_root)
                extra_cfg.update({
                    "payload_store_path": str(root / "payload"),
                    "ssd_data_path": str(root / "ssd" / "data.bin"),
                    "ssd_index_path": str(root / "ssd" / "index.json"),
                })
        # MLT is explicit opt-in until the exact vLLM/LMCache/layout
        # combination passes native correctness gates.
        if enable_mlt and not wsl and connector_mode == "saver-v2-legacy":
            extra_cfg["enable_multi_layer_transfer"] = True
            extra_cfg["enable_mlt_save"] = True
        # Inject SAVER strategy engine parameters (all configurable, no hardcoding)
        if saver_params and connector_mode != "saver-offload":
            for k, v in saver_params.items():
                extra_cfg.setdefault(k, v)
        # Inject model params for auto-scaling
        if model_params and connector_mode != "saver-offload":
            extra_cfg["model_params_mib"] = model_params.get("model_mib", 0)
        # Ablation flags: injected directly into kv_connector_extra_config
        if ablation == "no_mlt" and connector_mode != "saver-offload":
            extra_cfg["enable_multi_layer_transfer"] = False
            # The native runner otherwise enables MLT D2H save separately.
            # A no-MLT ablation must remove both H2D and D2H kernel paths;
            # leaving bulk save enabled would confound the comparison.
            extra_cfg["enable_mlt_save"] = False
        elif ablation == "no_ghost_ftrl" and connector_mode != "saver-offload":
            extra_cfg["no_ghost_ftrl"] = True
        elif ablation == "no_admission" and connector_mode != "saver-offload":
            extra_cfg["no_admission"] = True
        elif ablation == "no_force_eviction" and connector_mode != "saver-offload":
            extra_cfg["no_force_eviction"] = True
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
    if (
        bool(getattr(args, "service_gate_evidence", False))
        and getattr(args, "workload", None) == "partial_prefix"
    ):
        _configure_partial_prefix_cpu_pool(
            args, _partial_prefix_service_kv_geometry(model_path)
        )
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
    cmd = _build_server_cmd(
        model=args.model,
        model_path=model_path,
        served_model_name=served_model_name,
        port=args.port,
        max_model_len=args.max_model_len,
        gpu_util=args.gpu_memory_utilization,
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
        metrics_mode=getattr(args, "metrics_mode", None),
        kv_cache_dtype=getattr(args, "kv_cache_dtype", None),
        block_size=(
            int(getattr(args, "service_gate_block_tokens", 16))
            if bool(getattr(args, "service_gate_evidence", False))
            else None
        ),
    )
    args._saver_store_admission_mode = effective_store_admission_mode or (
        "all"
        if getattr(args, "saver_ssd_root", None)
        or getattr(args, "ablation", None) == "no_admission"
        else "adaptive"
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
    # SAVER relies on class-level state sharing between scheduler and worker.
    # vLLM V1 normally runs them in separate processes, which breaks SAVER's
    # catalog and payload store. Single-process mode is REQUIRED on all platforms.
    if args.connector_mode == "saver-v2-legacy":
        env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    else:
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
    if args.connector_mode == "saver-v2-legacy":
        manifest_root = runtime_root / "manifest"
        shutil.rmtree(manifest_root, ignore_errors=True)
        env["SAVER_V2_MANIFEST_ROOT"] = str(manifest_root)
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
        "service_gate_evidence": bool(
            getattr(args, "service_gate_evidence", False)
        ),
        "ablation": getattr(args, "ablation", None),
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
    _register_owned_server(proc)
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
) -> dict[str, Any]:
    payload = {
        "model": model, "prompt": prompt,
        "max_tokens": max_tokens, "temperature": 0,
        "stream": True, "stream_options": {"include_usage": True},
    }
    if kv_transfer_params:
        payload["kv_transfer_params"] = dict(kv_transfer_params)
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
    headers = {"x-request-id": source_request_id}
    raw_sse_bytes: list[bytes] = []
    tokens: list[str] = []
    cached_tokens = 0
    prompt_tokens = 0
    completion_tokens = 0
    response_request_id: str | None = None
    done_seen = False
    sse_parse_errors: list[str] = []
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
                    "output_text": None,
                    "output_sha256": None,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                    "error": f"HTTP {response.status}",
                }
            async for raw_line in response.content:
                raw_sse_bytes.append(raw_line)
                line = raw_line.decode("utf-8", errors="replace")
                stripped = line.strip()
                if not stripped.startswith("data:"):
                    continue
                data = stripped[5:].lstrip()
                if data == "[DONE]":
                    done_seen = True
                    continue
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError as exc:
                    sse_parse_errors.append(
                        f"invalid SSE JSON: {exc.msg}"
                    )
                    continue
                choices = chunk.get("choices", [])
                if choices:
                    text = choices[0].get("text", "")
                    if text:
                        tokens.append(text)
                usage = chunk.get("usage")
                if usage:
                    prompt_tokens = max(
                        prompt_tokens, int(usage.get("prompt_tokens", 0) or 0)
                    )
                    completion_tokens = max(
                        completion_tokens,
                        int(usage.get("completion_tokens", 0) or 0),
                    )
                    details = usage.get("prompt_tokens_details")
                    if details:
                        cached_tokens = max(
                            cached_tokens,
                            int(details.get("cached_tokens", 0) or 0),
                        )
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
            "output_text": None,
            "output_sha256": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }

    raw_payload = b"".join(raw_sse_bytes)
    output_text = "".join(tokens)
    if not done_seen:
        sse_parse_errors.append("missing SSE [DONE] frame")
    if sse_parse_errors:
        return {
            "success": False,
            "source_request_id": source_request_id,
            "request_payload": payload,
            "request_headers": headers,
            "response_status": 200,
            "response_request_id": response_request_id,
            **_trace_pair_sse_evidence(raw_payload),
            "output_text": output_text,
            "output_sha256": hashlib.sha256(
                output_text.encode("utf-8")
            ).hexdigest(),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "sse_parse_errors": sse_parse_errors,
            "error": "; ".join(sse_parse_errors),
        }
    return {
        "success": True,
        "source_request_id": source_request_id,
        "request_payload": payload,
        "request_headers": headers,
        "response_status": 200,
        "response_request_id": response_request_id,
        **_trace_pair_sse_evidence(raw_payload),
        "output_text": output_text,
        "output_sha256": hashlib.sha256(output_text.encode("utf-8")).hexdigest(),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "sse_parse_errors": [],
        "error": None,
    }


def _trace_pair_sse_evidence(raw_payload: bytes) -> dict[str, str]:
    """Preserve raw SSE bytes as reviewable text plus lossless evidence."""
    return {
        "raw_sse": raw_payload.decode("utf-8", errors="replace"),
        "raw_sse_bytes_sha256": hashlib.sha256(raw_payload).hexdigest(),
        "raw_sse_bytes_base64": base64.b64encode(raw_payload).decode("ascii"),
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


async def _run_trace_pair_diagnostic(args: argparse.Namespace) -> dict[str, Any]:
    """Replay two trace validation pairs serially for APC/native diagnosis only."""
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
    async with aiohttp.ClientSession(timeout=timeout) as session:
        replays: list[tuple[dict[str, Any], str, str]] = []
        if diagnostic_mode == "cross-boundary":
            replays = [
                (request, str(request["request_id"]), "observation")
                for request in selected
            ]
        elif diagnostic_mode == "same-boundary":
            for pair_index in range(0, len(selected), 2):
                primer, replay = selected[pair_index : pair_index + 2]
                replays.extend(
                    [
                        (
                            primer,
                            f"{primer['request_id']}:primer",
                            "primer",
                        ),
                        (
                            replay,
                            f"{replay['request_id']}:reference",
                            "reference",
                        ),
                        (
                            replay,
                            f"{replay['request_id']}:candidate",
                            "candidate",
                        ),
                    ]
                )
        else:
            raise ValueError("unsupported trace-pair diagnostic mode")
        for order, (request, request_id, role) in enumerate(replays):
            record = await _send_trace_pair_diagnostic_request(
                session,
                f"http://127.0.0.1:{args.port}",
                source_request_id=request_id,
                prompt=str(request["prompt"]),
                max_tokens=int(request["output_tokens"]),
                model=served_model,
            )
            record["request_order"] = order
            record["source_trace_request_id"] = str(request["request_id"])
            record["diagnostic_role"] = role
            record["source_prompt_sha256"] = hashlib.sha256(
                str(request["prompt"]).encode("utf-8")
            ).hexdigest()
            record["expected_output_tokens"] = int(request["output_tokens"])
            record["expected_prompt_tokens"] = int(request["prompt_tokens"])
            records.append(record)
    validation = _validate_trace_pair_diagnostic_results(
        records,
        args.connector_mode,
        getattr(args, "trace_pair_diagnostic_mode", "cross-boundary"),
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


def _collect_payload_metrics() -> dict:
    """Collect payload store metrics."""
    root = Path("tmp/saver_payload_store")
    if not root.exists():
        return {"pt_files": 0, "payload_mb": 0.0}
    pt_files = list(root.glob("**/*.pt"))
    total_bytes = sum(f.stat().st_size for f in pt_files)
    return {
        "pt_files": len(pt_files),
        "payload_mb": round(total_bytes / 1024 / 1024, 2),
    }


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
    payload: dict,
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

    report.pt_files_added = payload.get("pt_files", 0) - pre_payload_files
    report.payload_mb_added = payload.get("payload_mb", 0) - pre_payload_mb
    report.num_success = num_success
    report.num_errors = num_errors
    return report


# Track pre-benchmark payload state (set per run)
pre_payload_files: int = 0
pre_payload_mb: float = 0.0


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
    all_results: list[dict] = []
    cold_cost_per_token_samples: list[float] = []
    recompute_profile: dict[str, Any] | None = None

    for phase_idx, phase in enumerate(workload.phases):
        if phase.min_delay_s > 0:
            await asyncio.sleep(phase.min_delay_s)

        request_plan: list[tuple[int, str | list[int], str]] = []
        for req_idx, prompt in enumerate(phase.prompts):
            if req_idx % 3 == 0:  # heartbeat: prevent sandbox idle-kill
                print(".", end="", flush=True)
            rid = f"{phase.name}-{req_idx}"
            request_plan.append((req_idx, prompt, rid))

        if phase.concurrent:
            # A diagnostic concurrent phase must create every client request
            # before releasing any of them. Other workload phases retain the
            # existing serial issuance semantics.
            start_barrier = asyncio.Event()

            async def _send_after_barrier(
                prompt: str | list[int],
                rid: str,
            ) -> dict[str, Any]:
                await start_barrier.wait()
                return await _send_request(
                    session,
                    base_url,
                    prompt,
                    max_tokens,
                    model,
                    kv_transfer_params=recompute_profile,
                    request_id=rid if service_gate_evidence else None,
                )

            tasks = [
                asyncio.create_task(_send_after_barrier(prompt, rid))
                for _req_idx, prompt, rid in request_plan
            ]
            await asyncio.sleep(0)
            start_barrier.set()
            responses = await asyncio.gather(*tasks, return_exceptions=True)
        else:
            responses = []
            for _req_idx, prompt, rid in request_plan:
                responses.append(
                    await _send_request(
                        session,
                        base_url,
                        prompt,
                        max_tokens,
                        model,
                        kv_transfer_params=recompute_profile,
                        request_id=rid if service_gate_evidence else None,
                    )
                )

        for (req_idx, prompt, rid), response in zip(request_plan, responses):
            if isinstance(response, BaseException):
                r: dict[str, Any] = {
                    "success": False,
                    "error": f"{type(response).__name__}: {response}",
                    "request_id": rid if service_gate_evidence else None,
                    "response_request_id": None,
                    "request_id_match": False if service_gate_evidence else None,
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
            if r.get("success"):
                r["output_sha256"] = hashlib.sha256(
                    str(r.get("output_text", "")).encode("utf-8")
                ).hexdigest()
            all_results.append(r)

    print(flush=True)  # newline after per-request dots
    # Validate output correctness
    validation = {}
    if workload.name == "working-set-reuse":
        pair_count = min(
            len(capacity_reference_outputs), len(capacity_recovery_outputs)
        )
        mismatches = [
            index
            for index in range(pair_count)
            if capacity_reference_outputs[index] != capacity_recovery_outputs[index]
        ]
        cache_boundary_mismatches = [
            index
            for index in range(pair_count)
            if capacity_reference_cached_by_request[index]
            != capacity_recovery_cached_by_request[index]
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
            len(phase.prompts) for phase in workload.phases if phase.validate_output
        )
        exact = (
            pair_count == len(capacity_reference_outputs)
            == len(capacity_recovery_outputs)
            == expected_count
            and pair_count > 0
            and not mismatches
            and not cache_boundary_mismatches
            and not reference_miss_indices
        )
        validation = {
            "match": exact,
            "exact_match": exact,
            "reference_count": len(capacity_reference_outputs),
            "recovery_count": len(capacity_recovery_outputs),
            "exact_match_count": pair_count - len(mismatches),
            "mismatch_indices": mismatches[:16],
            "mismatch_details": mismatch_details,
            "cache_boundary_match": not cache_boundary_mismatches,
            "cache_boundary_mismatch_indices": cache_boundary_mismatches[:16],
            "reference_miss_indices": reference_miss_indices[:16],
            "reference_cached_tokens_by_request": (
                capacity_reference_cached_by_request
            ),
            "recovery_cached_tokens_by_request": (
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
        workload = build_working_set_reuse_workload(
            context_tokens=args.context_len,
            num_prefixes=int(explicit_prefixes),
            seed=args.seed,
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
    global pre_payload_files, pre_payload_mb
    pre_payload = _collect_payload_metrics()
    pre_payload_files = pre_payload["pt_files"]
    pre_payload_mb = pre_payload["payload_mb"]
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
    post_payload = _collect_payload_metrics()
    saver_int = _collect_saver_internals(
        getattr(args, "_metrics_path", ""),
        getattr(args, "_metrics_run_id", ""),
    )
    lmcache_int = _delta_lmcache_metrics(lmcache_before, lmcache_after)
    report = metrics.compute()
    report = _merge_all_metrics(
        report, pre_sys, post_sys, saver_int, post_payload,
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
            "saver_store_admission_mode": getattr(
                args, "_saver_store_admission_mode", None
            ),
            "saver_store_probation_tokens": getattr(
                args, "saver_store_probation_tokens", None
            ),
            "saver_store_probation_default_blocks": 16,
            "saver_backing_max_active_requests": getattr(
                args, "saver_backing_max_active_requests", 0
            ),
            "saver_backing_max_inflight_jobs": getattr(
                args, "saver_backing_max_inflight_jobs", 1
            ),
            "connector_mode": args.connector_mode,
            **_single_result_policy_config(args),
            "compression_requested": False,
            "compression_preset": "none",
            "compression_effective": "none",
            "workload": wl_type,
            "num_fillers": _total_fillers,
            "capacity_fillers": getattr(args, "capacity_fillers", None),
            "num_gpu_blocks": getattr(args, "_discovered_num_gpu_blocks", None),
            "workload_gpu_blocks": getattr(args, "_num_gpu_blocks", None),
        },
        "phase": phase_result,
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
            "pt_files_added": report.pt_files_added,
            "payload_mb_added": report.payload_mb_added,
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
                   choices=["saver-v2-legacy", "saver-offload",
                            "vllm-cpu-offload", "lmcache-cpu", "apc", "native"])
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
            "error_after_publish",
            "cancel_before_load_commit",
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
        help="First-observation logical prefix tokens admitted to CPU",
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
    p.add_argument("--cpu-pressure", action="store_true")
    p.add_argument(
        "--trace-pair-diagnostic",
        action="store_true",
        help=(
            "Replay two ordered trace validation pairs for APC/native numerical "
            "or same-boundary diagnosis only; never a performance benchmark"
        ),
    )
    p.add_argument(
        "--trace-pair-diagnostic-mode",
        choices=["cross-boundary", "same-boundary"],
        default="cross-boundary",
        help=(
            "cross-boundary compares cold prefill with cached reuse as a numerical "
            "diagnostic; same-boundary replays primer/reference/candidate triples"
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
            "mode derives primer/reference/candidate replays from each pair"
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
    if diagnostic_mode not in {"cross-boundary", "same-boundary"}:
        raise SystemExit(
            "--trace-pair-diagnostic-mode must be cross-boundary or same-boundary"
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
    if getattr(args, "connector_mode", None) not in {"apc", "native"}:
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


def main():
    args = _parse_args()
    _validate_service_gate_evidence_args(args)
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
            if not args.wsl:
                try:
                    import platform
                    if "microsoft" in platform.uname().release.lower():
                        args.wsl = True
                except Exception:
                    pass
            proc = _start_server(args)
            result = asyncio.run(_run_trace_pair_diagnostic(args))
            result_path = _write_trace_pair_diagnostic_result(args, result)
            validation = result.get("validation", {})
            if validation.get("exact_match") is not True:
                failed = validation.get("failed_predicates", [])
                raise RuntimeError(
                    "trace-pair diagnostic failed: " + ", ".join(failed)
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
