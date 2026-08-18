"""Typed, policy-independent native execution profile construction."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import math
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .system_metrics import storage_mount_identity
from .workload_identity import ResolvedModelCacheDomain

FORMAL_MAX_CONCURRENCY = 32
FORMAL_STORE_ADMISSION_MODE = "adaptive"
FORMAL_RESOURCE_SAMPLE_INTERVAL_S = 1.0
FORMAL_REQUEST_TIMEOUT_S = 600.0
RUN_PROFILE_SCHEMA_VERSION = "saver.native-run-profile.v3"


@dataclass(frozen=True)
class NativeModelRoute:
    route: str
    served_model_name: str
    engine_id: str
    lora_name: str | None = None

    def validate(self) -> None:
        if any(
            not isinstance(value, str) or not value
            for value in (self.route, self.served_model_name, self.engine_id)
        ):
            raise ValueError("native model route is incomplete")
        ResolvedModelCacheDomain(self.engine_id, self.lora_name).validate()

    def as_dict(self) -> dict[str, str | None]:
        self.validate()
        return asdict(self)

    @property
    def cache_domain(self) -> ResolvedModelCacheDomain:
        self.validate()
        return ResolvedModelCacheDomain(self.engine_id, self.lora_name)


@dataclass(frozen=True)
class NativeRunProfile:
    """All non-policy settings that can affect one native result."""

    model_path: str
    repo_path: str
    git_commit: str
    git_dirty: bool
    vllm_version: str
    gpu_blocks: int
    cpu_bytes: int
    ssd_bytes: int
    logical_block_bytes: int
    block_tokens: int
    max_model_len: int
    max_concurrency: int
    worker_world_size: int
    gpu_memory_utilization: float
    resource_sample_interval_s: float
    request_timeout_s: float
    served_model_name: str
    model_routes: tuple[NativeModelRoute, ...]
    store_admission_mode: str
    ssd_persistence_mode: str
    ssd_backing_mode: str
    ssd_last_copy_admission: bool
    promotion_destructive_threshold_blocks: int
    active_kv_streaming: bool
    active_kv_scratch_blocks: int
    allow_gpu_capacity_failure: bool
    regret2_hot_path_profiling: bool
    server_port: int = 8000
    add_special_tokens: bool = False
    server_arguments: tuple[str, ...] = ()
    schema_version: str = RUN_PROFILE_SCHEMA_VERSION

    def validate(self) -> None:
        if self.schema_version != RUN_PROFILE_SCHEMA_VERSION:
            raise ValueError("native run profile schema is invalid")
        if not self.model_path or not self.repo_path or not self.git_commit:
            raise ValueError("native run profile paths and commit are required")
        if not isinstance(self.git_dirty, bool):
            raise TypeError("native run profile dirty flag must be boolean")
        if type(self.server_port) is not int or not 1 <= self.server_port <= 65_535:
            raise ValueError("native run profile server port is invalid")
        if self.vllm_version != "0.23.0":
            raise ValueError("formal benchmark requires vLLM 0.23.0")
        positive = (
            self.gpu_blocks,
            self.logical_block_bytes,
            self.block_tokens,
            self.max_model_len,
            self.max_concurrency,
            self.worker_world_size,
        )
        nonnegative = (
            self.cpu_bytes,
            self.ssd_bytes,
            self.promotion_destructive_threshold_blocks,
            self.active_kv_scratch_blocks,
        )
        if any(type(value) is not int or value <= 0 for value in positive) or any(
            type(value) is not int or value < 0 for value in nonnegative
        ):
            raise ValueError("native run profile geometry is invalid")
        if self.cpu_bytes % self.logical_block_bytes or self.ssd_bytes % self.logical_block_bytes:
            raise ValueError("native tier bytes must contain whole logical blocks")
        rates = (
            self.gpu_memory_utilization,
            self.resource_sample_interval_s,
            self.request_timeout_s,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0
            for value in rates
        ) or self.gpu_memory_utilization > 1.0:
            raise ValueError("native run profile rate or ratio is invalid")
        if not self.served_model_name or not self.model_routes:
            raise ValueError("native run profile needs a served model route")
        for route in self.model_routes:
            route.validate()
        if len({route.route for route in self.model_routes}) != len(self.model_routes):
            raise ValueError("native model routes must be unique")
        if self.store_admission_mode not in {"adaptive", "all"}:
            raise ValueError("native run store-admission mode is invalid")
        if self.ssd_persistence_mode != "run" or self.ssd_backing_mode != "deferred":
            raise ValueError("formal benchmark requires the registered SSD modes")
        if (
            not self.ssd_last_copy_admission
            or self.active_kv_streaming != (self.active_kv_scratch_blocks > 0)
            or self.add_special_tokens
            or self.regret2_hot_path_profiling
            or self.server_arguments
        ):
            raise ValueError("native run profile differs from the formal settings")

    def as_dict(self) -> dict[str, Any]:
        self.validate()
        payload = asdict(self)
        payload["model_routes"] = [route.as_dict() for route in self.model_routes]
        payload["server_arguments"] = list(self.server_arguments)
        return payload

    def cache_domains(self) -> dict[str, ResolvedModelCacheDomain]:
        self.validate()
        return {route.route: route.cache_domain for route in self.model_routes}


@dataclass(frozen=True)
class NativeRuntimeGeometry:
    tier_profile_id: str
    gpu_blocks: int
    cpu_blocks: int
    ssd_blocks: int
    logical_block_bytes: int
    cpu_bytes: int
    ssd_bytes: int
    block_tokens: int
    max_model_len: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def registered_runtime_geometry(
    manifest: Mapping[str, Any], *, logical_block_bytes: int
) -> NativeRuntimeGeometry:
    if type(logical_block_bytes) is not int or logical_block_bytes <= 0:
        raise ValueError("logical KV block bytes must be positive")
    business = manifest.get("business_workload")
    if not isinstance(business, Mapping):
        raise TypeError("native manifest has no business-workload contract")
    profile = business.get("tier_profile")
    if not isinstance(profile, Mapping):
        raise TypeError("native manifest has no registered tier profile")
    blocks = profile.get("tier_blocks")
    if (
        not isinstance(blocks, Sequence)
        or isinstance(blocks, (str, bytes))
        or len(blocks) != 3
        or any(type(value) is not int or value <= 0 for value in blocks)
    ):
        raise ValueError("native tier block geometry is invalid")
    gpu_blocks, cpu_blocks, ssd_blocks = blocks
    block_tokens = int(profile["block_tokens"])
    tier_max_model_len = int(profile["max_model_len"])
    actual = business.get("actual_geometry")
    max_model_len = (
        actual.get("max_request_tokens")
        if isinstance(actual, Mapping)
        else None
    )
    if (
        type(max_model_len) is not int
        or max_model_len <= 0
        or max_model_len > tier_max_model_len
        or max_model_len > gpu_blocks * block_tokens
    ):
        raise ValueError("native request length does not fit the registered GPU tier")
    return NativeRuntimeGeometry(
        tier_profile_id=str(profile["tier_profile_id"]),
        gpu_blocks=gpu_blocks,
        cpu_blocks=cpu_blocks,
        ssd_blocks=ssd_blocks,
        logical_block_bytes=logical_block_bytes,
        cpu_bytes=cpu_blocks * logical_block_bytes,
        ssd_bytes=ssd_blocks * logical_block_bytes,
        block_tokens=block_tokens,
        max_model_len=max_model_len,
    )


def _runtime_module_paths(repo: Path) -> dict[str, str]:
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        raise RuntimeError("vLLM module origin is unavailable")
    offloading_root = repo / "src/integration/vllm/offloading"
    vllm_root = Path(spec.origin).resolve().parent
    return {
        "python_executable": str(Path(sys.executable).resolve()),
        "saver_metrics_module_path": str((offloading_root / "metrics.py").resolve()),
        "saver_spec_module_path": str((offloading_root / "spec.py").resolve()),
        "saver_manager_module_path": str((offloading_root / "manager.py").resolve()),
        "saver_policy_module_path": str((offloading_root / "policy.py").resolve()),
        "saver_repo_path": str(repo.resolve()),
        "vllm_module_path": str(Path(spec.origin).resolve()),
        "vllm_offloading_scheduler_module_path": str(
            (vllm_root / "distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py").resolve()
        ),
        "vllm_offloading_worker_module_path": str(
            (vllm_root / "distributed/kv_transfer/kv_connector/v1/offloading/worker.py").resolve()
        ),
    }


def runtime_environment(*, repo: Path | None = None) -> dict[str, Any]:
    packages: dict[str, str] = {}
    for name in (
        "vllm",
        "lmcache",
        "torch",
        "flashinfer-python",
        "transformers",
        "aiohttp",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "unavailable"
    gpu = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    nvcc_path = shutil.which("nvcc")
    nvcc_version = "unavailable"
    if nvcc_path is not None:
        nvcc = subprocess.run(
            [nvcc_path, "--version"],
            text=True,
            capture_output=True,
            check=False,
        )
        nvcc_version = (nvcc.stdout or nvcc.stderr).strip() or "unavailable"
    path_first = os.environ.get("PATH", "").split(os.pathsep, 1)[0]
    repository = (repo or Path(__file__).resolve().parents[2]).resolve()
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "packages": packages,
        "gpu": gpu.stdout.strip() if gpu.returncode == 0 else "unavailable",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_home": os.environ.get("CUDA_HOME"),
        "path_first": path_first,
        "nvcc_path": (
            str(Path(nvcc_path).resolve()) if nvcc_path is not None else "unavailable"
        ),
        "nvcc_version": nvcc_version,
        "vllm_use_flashinfer_sampler": os.environ.get(
            "VLLM_USE_FLASHINFER_SAMPLER"
        ),
        "runtime_module_paths": _runtime_module_paths(repository),
    }


def build_native_run_profile(
    *,
    manifest: Mapping[str, Any],
    model_path: Path,
    repo: Path,
    ssd_root: Path,
    logical_block_bytes: int,
    served_model_name: str,
    host: str,
    port: int,
    gpu_memory_utilization: float,
    git_commit: str,
    git_dirty: bool,
    streaming_enabled: bool = False,
) -> tuple[NativeRunProfile, NativeRuntimeGeometry, dict[str, Any]]:
    geometry = registered_runtime_geometry(
        manifest, logical_block_bytes=logical_block_bytes
    )
    environment = runtime_environment(repo=repo)
    resolved_model = str(model_path.resolve())
    route = NativeModelRoute(
        route="model-a",
        served_model_name=served_model_name,
        engine_id=f"engine:model-a:{resolved_model}",
    )
    server_contract = {
        "entrypoint": "vllm.entrypoints.openai.api_server",
        "model_path": resolved_model,
        "served_model_name": served_model_name,
        "host": host,
        "port": port,
        "max_model_len": geometry.max_model_len,
        "max_num_seqs": FORMAL_MAX_CONCURRENCY,
        "tensor_parallel_size": 1,
        "worker_world_size": 1,
        "gpu_memory_utilization": gpu_memory_utilization,
        "block_tokens": geometry.block_tokens,
        "gpu_blocks": geometry.gpu_blocks,
        "prefix_caching": True,
        "prompt_token_details": True,
        "request_id_headers": True,
        "add_special_tokens": False,
    }
    kv_contract = {
        **geometry.as_dict(),
        "connector": "SAVEROffloadingConnector",
        "spec": "SAVEROffloadingSpec",
        "store_admission_mode": FORMAL_STORE_ADMISSION_MODE,
        "ssd_persistence_mode": "run",
        "ssd_backing_mode": "deferred",
        "ssd_last_copy_admission": True,
        "promotion_destructive_threshold_blocks": 0,
        "active_kv_streaming": streaming_enabled,
        "active_kv_scratch_blocks": 64 if streaming_enabled else 0,
    }
    client_contract = {
        "arrival_process": manifest.get("arrival_process"),
        "sampling": manifest.get("sampling"),
        "endpoint": {"host": host, "port": port},
        "max_concurrency": FORMAL_MAX_CONCURRENCY,
        "request_timeout_s": FORMAL_REQUEST_TIMEOUT_S,
        "dependency_failure_mode": "fail-dependent-request",
        "model_routes": [route.as_dict()],
    }
    mount = storage_mount_identity(ssd_root)
    profile = NativeRunProfile(
        model_path=resolved_model,
        repo_path=str(repo.resolve()),
        git_commit=git_commit,
        git_dirty=git_dirty,
        vllm_version=importlib.metadata.version("vllm"),
        gpu_blocks=geometry.gpu_blocks,
        cpu_bytes=geometry.cpu_bytes,
        ssd_bytes=geometry.ssd_bytes,
        logical_block_bytes=geometry.logical_block_bytes,
        block_tokens=geometry.block_tokens,
        max_model_len=geometry.max_model_len,
        max_concurrency=FORMAL_MAX_CONCURRENCY,
        worker_world_size=1,
        gpu_memory_utilization=gpu_memory_utilization,
        resource_sample_interval_s=FORMAL_RESOURCE_SAMPLE_INTERVAL_S,
        request_timeout_s=FORMAL_REQUEST_TIMEOUT_S,
        served_model_name=served_model_name,
        model_routes=(route,),
        store_admission_mode=FORMAL_STORE_ADMISSION_MODE,
        ssd_persistence_mode="run",
        ssd_backing_mode="deferred",
        ssd_last_copy_admission=True,
        promotion_destructive_threshold_blocks=0,
        active_kv_streaming=streaming_enabled,
        active_kv_scratch_blocks=64 if streaming_enabled else 0,
        allow_gpu_capacity_failure=False,
        regret2_hot_path_profiling=False,
        server_port=port,
    )
    profile.validate()
    return profile, geometry, {
        "environment": environment,
        "ssd_filesystem": mount,
        "server_contract": server_contract,
        "kv_cache_contract": kv_contract,
        "client_contract": client_contract,
    }


def validate_native_server_process_identity(
    observed: Mapping[str, Any],
    *,
    model_path: Path,
    repo: Path,
    server_port: int,
    git: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare worker-reported process fields with the runner's loaded paths."""

    expected = {
        "commit": str(git.get("commit") or ""),
        "dirty": bool(git.get("dirty", True)),
        "model_id": str(model_path.resolve()),
        "server_port": int(server_port),
        **_runtime_module_paths(repo.resolve()),
    }
    if observed.get("valid") is not True or any(
        observed.get(field) != value for field, value in expected.items()
    ):
        raise RuntimeError("native server process fields differ from the runner")
    return {
        "schema_version": "saver.native-server-process-identity.v2",
        "valid": True,
        "expected": expected,
        "observed": dict(observed),
    }


__all__ = [
    "FORMAL_MAX_CONCURRENCY",
    "FORMAL_REQUEST_TIMEOUT_S",
    "FORMAL_RESOURCE_SAMPLE_INTERVAL_S",
    "FORMAL_STORE_ADMISSION_MODE",
    "RUN_PROFILE_SCHEMA_VERSION",
    "NativeModelRoute",
    "NativeRunProfile",
    "NativeRuntimeGeometry",
    "build_native_run_profile",
    "registered_runtime_geometry",
    "runtime_environment",
    "validate_native_server_process_identity",
]
