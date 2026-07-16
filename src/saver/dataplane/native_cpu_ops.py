"""Optional C++ fast path for synchronous CPU KV page packing."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

import torch


logger = logging.getLogger(__name__)

_ABI_VERSION = 1
_MODES = {"auto", "on", "off"}
_SOURCE = Path(__file__).with_name("cpu_page_ops.cpp")
_LIBRARY: ctypes.CDLL | None = None
_LOAD_ERROR: Exception | None = None


class NativeCpuOpsError(RuntimeError):
    """Native CPU page operation is unavailable or rejected an input."""


def _cache_root() -> Path:
    configured = os.environ.get("SAVER_NATIVE_CACHE_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path.home() / ".cache" / "ddl-saver" / "native"


def _compiler() -> str:
    requested = os.environ.get("CXX", "c++")
    resolved = shutil.which(requested)
    if resolved is None:
        raise NativeCpuOpsError(f"C++ compiler is unavailable: {requested}")
    return resolved


def _library_path() -> Path:
    source = _SOURCE.read_bytes()
    identity = hashlib.sha256(source + f"abi={_ABI_VERSION}".encode()).hexdigest()[:16]
    return _cache_root() / f"cpu_page_ops-{identity}.so"


def build_native_cpu_ops(*, force: bool = False) -> Path:
    """Build the small ABI-independent library into a user cache."""

    if os.name != "posix":
        raise NativeCpuOpsError("native CPU page ops currently require POSIX")
    compiler = _compiler()
    destination = _library_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_path = destination.with_suffix(destination.suffix + ".lock")
    with lock_path.open("a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if destination.is_file() and not force:
            return destination
        fd, temporary_name = tempfile.mkstemp(
            prefix=destination.name + ".",
            suffix=".tmp",
            dir=destination.parent,
        )
        os.close(fd)
        temporary = Path(temporary_name)
        try:
            command = [
                compiler,
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-fvisibility=hidden",
                "-shared",
                str(_SOURCE),
                "-o",
                str(temporary),
            ]
            completed = subprocess.run(
                command,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if completed.returncode != 0:
                detail = completed.stderr.strip() or completed.stdout.strip()
                raise NativeCpuOpsError(
                    f"native CPU page ops build failed ({completed.returncode}): {detail}"
                )
            os.chmod(temporary, 0o755)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination


def _configure_library(library: ctypes.CDLL) -> ctypes.CDLL:
    pointer_array = ctypes.POINTER(ctypes.c_size_t)
    integer_array = ctypes.POINTER(ctypes.c_int64)
    signature = [
        ctypes.c_void_p,
        pointer_array,
        integer_array,
        integer_array,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
    ]
    library.saver_cpu_page_ops_abi.argtypes = []
    library.saver_cpu_page_ops_abi.restype = ctypes.c_int32
    library.saver_pack_cpu_pages.argtypes = signature
    library.saver_pack_cpu_pages.restype = ctypes.c_int
    library.saver_unpack_cpu_pages.argtypes = signature
    library.saver_unpack_cpu_pages.restype = ctypes.c_int
    abi = int(library.saver_cpu_page_ops_abi())
    if abi != _ABI_VERSION:
        raise NativeCpuOpsError(
            f"native CPU page ops ABI mismatch: expected {_ABI_VERSION}, got {abi}"
        )
    return library


def load_native_cpu_ops(mode: str = "auto") -> ctypes.CDLL | None:
    """Load the cached library, building once when capability permits."""

    global _LIBRARY, _LOAD_ERROR
    normalized = str(mode).lower()
    if normalized not in _MODES:
        raise ValueError("native CPU ops mode must be auto, on, or off")
    if normalized == "off":
        return None
    if _LIBRARY is not None:
        return _LIBRARY
    if _LOAD_ERROR is not None:
        if normalized == "on":
            raise NativeCpuOpsError(str(_LOAD_ERROR)) from _LOAD_ERROR
        return None
    try:
        _LIBRARY = _configure_library(ctypes.CDLL(str(build_native_cpu_ops())))
        return _LIBRARY
    except Exception as exc:
        _LOAD_ERROR = exc
        if normalized == "on":
            raise NativeCpuOpsError(str(exc)) from exc
        logger.warning("SAVER native CPU page ops unavailable; using Python: %s", exc)
        return None


class NativeCpuPageOps:
    """Bound native pack/unpack functions for a fixed CPU page geometry."""

    def __init__(
        self,
        cpu_layers: Sequence[torch.Tensor],
        *,
        page_sizes: Sequence[int],
        block_size: int,
        num_heads: int,
        head_size: int,
        dtype: torch.dtype,
        layout: str,
        mode: str = "auto",
    ) -> None:
        library = load_native_cpu_ops(mode)
        if library is None:
            raise NativeCpuOpsError("native CPU page ops are disabled or unavailable")
        if not cpu_layers or len(cpu_layers) != len(page_sizes):
            raise ValueError("native CPU page ops require matching non-empty layers")
        normalized_layout = str(layout).upper()
        if normalized_layout not in {"NHD", "HND"}:
            raise ValueError("native CPU page ops require NHD or HND layout")
        element_size = int(dtype.itemsize)
        expected_page_size = (
            2 * int(block_size) * int(num_heads) * int(head_size) * element_size
        )
        rows = int(cpu_layers[0].shape[0])
        for layer, page_size in zip(cpu_layers, page_sizes):
            if layer.device.type != "cpu" or layer.dtype != torch.int8 or layer.ndim != 2:
                raise ValueError("native CPU page layers must be two-dimensional CPU int8")
            if int(layer.shape[0]) != rows or int(layer.stride(1)) != 1:
                raise ValueError("native CPU page layers require equal rows and byte stride")
            if int(page_size) != expected_page_size or int(layer.shape[1]) < int(page_size):
                raise ValueError("native CPU page geometry does not match logical dtype")

        self._library = library
        self._cpu_layers = tuple(cpu_layers)
        self._num_layers = len(cpu_layers)
        self._num_cpu_rows = rows
        self._block_size = int(block_size)
        self._num_heads = int(num_heads)
        self._head_size = int(head_size)
        self._element_size = element_size
        self._layout_code = 0 if normalized_layout == "NHD" else 1
        pointer_type = ctypes.c_size_t * self._num_layers
        stride_type = ctypes.c_int64 * self._num_layers
        self._bases = pointer_type(*(int(layer.data_ptr()) for layer in cpu_layers))
        self._row_strides = stride_type(
            *(int(layer.stride(0)) for layer in cpu_layers)
        )

    def _call(
        self,
        function: object,
        staging: torch.Tensor,
        cpu_blocks: Sequence[int],
    ) -> None:
        if staging.device.type != "cpu" or not staging.is_contiguous():
            raise ValueError("native CPU page staging must be contiguous CPU memory")
        if int(staging.element_size()) != self._element_size:
            raise ValueError("native CPU page staging dtype does not match geometry")
        blocks = [int(value) for value in cpu_blocks]
        if not blocks:
            raise ValueError("native CPU page operation requires at least one block")
        if any(value < 0 or value >= self._num_cpu_rows for value in blocks):
            raise ValueError("native CPU page block id is out of range")
        expected_shape = (
            2,
            self._num_layers,
            len(blocks) * self._block_size,
            self._num_heads * self._head_size,
        )
        if tuple(staging.shape) != expected_shape:
            raise ValueError(
                f"native CPU page staging shape mismatch: expected {expected_shape}, "
                f"got {tuple(staging.shape)}"
            )
        block_type = ctypes.c_int64 * len(blocks)
        block_array = block_type(*blocks)
        result = int(
            function(
                ctypes.c_void_p(int(staging.data_ptr())),
                self._bases,
                self._row_strides,
                block_array,
                self._num_layers,
                self._num_cpu_rows,
                len(blocks),
                self._block_size,
                self._num_heads,
                self._head_size,
                self._element_size,
                self._layout_code,
            )
        )
        if result != 0:
            raise NativeCpuOpsError(f"native CPU page operation failed with code {result}")

    def pack(self, staging: torch.Tensor, cpu_blocks: Sequence[int]) -> None:
        self._call(self._library.saver_pack_cpu_pages, staging, cpu_blocks)

    def unpack(self, staging: torch.Tensor, cpu_blocks: Sequence[int]) -> None:
        self._call(self._library.saver_unpack_cpu_pages, staging, cpu_blocks)
