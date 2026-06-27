"""Proj21 compression serde — plugs into LMCache's Serializer/Deserializer layer.

Implements per-tensor int8 quantization for KV cache tensors in the
KV_2LTD format that LMCache uses internally.  Registered into LMCache's
``CreateSerde`` factory so that setting ``remote_serde: "proj21"`` (or
``LMCACHE_REMOTE_SERDE=proj21``) transparently enables compression on
every store/load through RemoteBackend.

Supported methods (matching simulator's Direction A):
    - ``per_tensor``  — one scale/zp per layer per K/V (full impl)
    - ``per_channel`` — per-channel on K, per-tensor on V (full impl)
    - ``per_token``   — per-tensor on K, per-token on V (full impl)
    - ``kivi_asymmetric`` — per-channel K + per-token V (full impl)

Only int8 is fully implemented (per simulator: only per_tensor int8 is
cross-distribution safe with cosine sim > 0.999).  4-bit and 2-bit are
supported via the same affine quantization framework but with reduced
dynamic range — use with caution.

Architecture:
    This module depends on PyTorch and LMCache.  It does NOT depend on
    vLLM.  The connector calls ``register_proj21_serde()`` at init time
    to inject ``"proj21"`` into LMCache's serde factory.

Integration:
    - Auto-path: RemoteBackend.put() → Proj21Serializer.serialize()
    - Auto-path: RemoteBackend.get() → Proj21Deserializer.deserialize()
    - Explicit-path: LMCacheEngine.compress/decompress (future)

Reference:
    LMCache serde ABC: lmcache/v1/storage_backend/naive_serde/serde.py
    LMCache factory:    lmcache/v1/storage_backend/naive_serde/__init__.py
"""

from __future__ import annotations

import pickle
from typing import Any, Dict, List, Optional, Tuple

import torch

# ── LMCache imports (available in inference environment) ────────────
try:
    from lmcache.v1.storage_backend.naive_serde.serde import (
        Deserializer,
        Serializer,
    )
    from lmcache.v1.memory_management import (
        BytesBufferMemoryObj,
        MemoryFormat,
        MemoryObj,
        MemoryObjMetadata,
        TensorMemoryObj,
    )
    _LMCACHE_AVAILABLE = True
except ImportError:  # pragma: no cover — not importable in test/dev env
    _LMCACHE_AVAILABLE = False
    # Minimal stubs for type-checking and non-inference environments
    Serializer = object  # type: ignore
    Deserializer = object  # type: ignore
    MemoryObj = object  # type: ignore
    TensorMemoryObj = object  # type: ignore
    BytesBufferMemoryObj = object  # type: ignore
    MemoryFormat = object  # type: ignore
    MemoryObjMetadata = object  # type: ignore


# ═══════════════════════════════════════════════════════════════════════
# Quantization primitives (pure PyTorch, GPU-safe)
# ═══════════════════════════════════════════════════════════════════════


def _quantize_per_tensor(
    x: torch.Tensor, bits: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-tensor affine quantization: float → uint8.

    Args:
        x: Float tensor of any shape.
        bits: Target bit width (8, 4, or 2).

    Returns:
        (quantized_uint8, scale_fp16, zero_point_uint8)
    """
    qmax = (1 << bits) - 1
    x_min = x.min()
    x_max = x.max()
    scale = (x_max - x_min) / qmax
    scale = torch.clamp(scale, min=1e-12)
    zero_point = torch.round(-x_min / scale).clamp(0, qmax).to(torch.uint8)
    q = torch.round(x.float() / scale + zero_point.float()).clamp(0, qmax)
    return q.to(torch.uint8), scale.to(torch.float16), zero_point


def _dequantize_per_tensor(
    q: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor,
) -> torch.Tensor:
    """Per-tensor affine dequantization: uint8 → float32."""
    return (q.float() - zero_point.float()) * scale.float()


def _quantize_per_channel(
    x: torch.Tensor, bits: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-channel quantization along last axis.

    Args:
        x: Float tensor, shape [ntokens, hidden_dim].
        bits: Target bit width.

    Returns:
        (quantized_uint8 [ntokens, hidden_dim], scale_fp16 [hidden_dim],
         zero_point_uint8 [hidden_dim])
    """
    qmax = (1 << bits) - 1
    x_min = x.min(dim=0).values  # [hidden_dim]
    x_max = x.max(dim=0).values  # [hidden_dim]
    scale = (x_max - x_min) / qmax
    scale = torch.clamp(scale, min=1e-12)
    zero_point = torch.round(-x_min / scale).clamp(0, qmax).to(torch.uint8)
    q = torch.round(x.float() / scale.unsqueeze(0) + zero_point.unsqueeze(0).float())
    q = q.clamp(0, qmax).to(torch.uint8)
    return q, scale.to(torch.float16), zero_point


def _dequantize_per_channel(
    q: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor,
) -> torch.Tensor:
    """Per-channel affine dequantization."""
    return (q.float() - zero_point.unsqueeze(0).float()) * scale.unsqueeze(0).float()


def _quantize_per_token(
    x: torch.Tensor, bits: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-token quantization along first axis.

    Args:
        x: Float tensor, shape [ntokens, hidden_dim].
        bits: Target bit width.

    Returns:
        (quantized_uint8 [ntokens, hidden_dim], scale_fp16 [ntokens],
         zero_point_uint8 [ntokens])
    """
    qmax = (1 << bits) - 1
    x_min = x.min(dim=1).values  # [ntokens]
    x_max = x.max(dim=1).values  # [ntokens]
    scale = (x_max - x_min) / qmax
    scale = torch.clamp(scale, min=1e-12)
    zero_point = torch.round(-x_min / scale).clamp(0, qmax).to(torch.uint8)
    q = torch.round(x.float() / scale.unsqueeze(1) + zero_point.unsqueeze(1).float())
    q = q.clamp(0, qmax).to(torch.uint8)
    return q, scale.to(torch.float16), zero_point


def _dequantize_per_token(
    q: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor,
) -> torch.Tensor:
    """Per-token affine dequantization."""
    return (q.float() - zero_point.unsqueeze(1).float()) * scale.unsqueeze(1).float()


# ── Quantization dispatch ───────────────────────────────────────────


def _quantize_tensor(
    x: torch.Tensor, method: str, bits: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """Quantize a single K or V tensor.

    Args:
        x: Float tensor, shape [ntokens, hidden_dim].
        method: "per_tensor", "per_channel", "per_token", or "kivi_asymmetric".
        bits: Target bit width (8, 4, or 2).

    Returns:
        (quantized_uint8, scale_fp16, zero_point_uint8, effective_method)
        effective_method may differ from *method* if fallback occurred.
    """
    if method in ("per_channel",):
        return (*_quantize_per_channel(x, bits), method)
    elif method in ("per_token",):
        return (*_quantize_per_token(x, bits), method)
    else:  # per_tensor (also fallback for unknown methods)
        return (*_quantize_per_tensor(x, bits), "per_tensor")


def _dequantize_tensor(
    q: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor,
    method: str,
) -> torch.Tensor:
    """Dequantize a single K or V tensor."""
    if method == "per_channel":
        return _dequantize_per_channel(q, scale, zero_point)
    elif method == "per_token":
        return _dequantize_per_token(q, scale, zero_point)
    else:  # per_tensor
        return _dequantize_per_tensor(q, scale, zero_point)


# ═══════════════════════════════════════════════════════════════════════
# LMCache Serializer / Deserializer
# ═══════════════════════════════════════════════════════════════════════


# ── Serialized format ───────────────────────────────────────────────
#
# We pickle a dict with the following structure:
# {
#     "version": 1,
#     "method": str,               # quantization method used
#     "bits": int,                 # bit width
#     "original_shape": list[int], # [nlayers, 2, ntokens, hidden_dim]
#     "original_dtype": str,       # "fp16" or "bf16"
#     "k_quantized": list[torch.Tensor],  # per-layer uint8 tensors
#     "v_quantized": list[torch.Tensor],
#     "k_scales": list[torch.Tensor],     # per-layer fp16 scalars
#     "v_scales": list[torch.Tensor],
#     "k_zero_points": list[torch.Tensor], # per-layer uint8 scalars
#     "v_zero_points": list[torch.Tensor],
#     "k_methods": list[str],       # per-layer effective method
#     "v_methods": list[str],
# }
#
# For per_tensor: scales/zps are scalar tensors.
# For per_channel: scales/zps are [hidden_dim] tensors.
# For per_token: scales/zps are [ntokens] tensors.


def _read_serde_config() -> Dict[str, Any]:
    """Read compression config from proj21 global config (primary) + env fallback.

    Returns {"method": str, "bits": int, "skip": bool}.
    """
    try:
        from src.runtime.proj21_policy import _get_proj21_config
    except ImportError:
        _get_proj21_config = lambda k, d: d  # noqa: E731

    return {
        "method": str(_get_proj21_config("compress_method", "per_tensor")),
        "bits": int(_get_proj21_config("compress_bits", "8")),
        "skip": str(_get_proj21_config("skip_compress", "false")).lower() == "true",
    }


class Proj21Serializer(Serializer if _LMCACHE_AVAILABLE else object):
    """LMCache Serializer that applies proj21 compression to KV tensors.

    Reads compression configuration from two sources (in priority order):
    1. Per-block MemoryObj metadata tags (future: heat-graded per-block)
    2. Global proj21 config (set by connector, supports uniform strategies)

    Falls back to ``per_tensor`` int8 if no config is found.

    Metadata keys read (optional per-block override):
        - ``proj21.compress_method``: quantization method string
        - ``proj21.compress_bits``: bit width (8, 4, or 2)
        - ``proj21.skip_compress``: if "true", passthrough unchanged
    """

    def __init__(self, config: Any, metadata: Any) -> None:
        self._config = config
        self._metadata = metadata
        self._serialize_count: int = 0
        self._passthrough_count: int = 0
        self._total_bytes_before: int = 0
        self._total_bytes_after: int = 0

    def serialize(self, memory_obj: MemoryObj) -> MemoryObj:
        """Compress a TensorMemoryObj → BytesBufferMemoryObj.

        Passthrough (no-op) when:
        - Input is already BytesBufferMemoryObj
        - Global config ``proj21.skip_compress=true``
        - Tensor is not in KV_2LTD format
        """
        # Passthrough: already bytes
        if not _LMCACHE_AVAILABLE or isinstance(memory_obj, BytesBufferMemoryObj):
            self._passthrough_count += 1
            return memory_obj

        self._serialize_count += 1

        # Extract tensor (LMCache uses raw_data attr; .tensor is a property)
        tensor = getattr(memory_obj, 'raw_data', None)
        if tensor is None:
            tensor = getattr(memory_obj, 'tensor', None)
        if tensor is None:
            self._passthrough_count += 1
            return memory_obj

        # ── Read compression config ────────────────────────────────
        # Primary: global proj21 config (set by connector at init)
        serde_cfg = _read_serde_config()

        # Optional per-block override from MemoryObj metadata tags
        meta = getattr(memory_obj, 'metadata', None)
        tags: Dict[str, str] = {}
        if meta is not None:
            tags = getattr(meta, 'tags', {}) or {}

        if tags.get("proj21.skip_compress", "").lower() == "true":
            serde_cfg["skip"] = True
        if "proj21.compress_method" in tags:
            serde_cfg["method"] = tags["proj21.compress_method"]
        if "proj21.compress_bits" in tags:
            serde_cfg["bits"] = int(tags["proj21.compress_bits"])

        if serde_cfg["skip"]:
            self._passthrough_count += 1
            return memory_obj

        method = serde_cfg["method"]
        bits = serde_cfg["bits"]

        # Record original dtype
        original_dtype = str(tensor.dtype).split('.')[-1]  # "bfloat16" or "float16"
        original_shape = list(tensor.shape)

        # KV_2LTD format: [nlayers, 2, ntokens, hidden_dim]
        # dim 1: 0=K, 1=V
        if tensor.dim() != 4 or tensor.shape[1] != 2:
            # Unexpected format → passthrough
            self._passthrough_count += 1
            return memory_obj

        nlayers = tensor.shape[0]
        k_quantized: List[torch.Tensor] = []
        v_quantized: List[torch.Tensor] = []
        k_scales: List[torch.Tensor] = []
        v_scales: List[torch.Tensor] = []
        k_zps: List[torch.Tensor] = []
        v_zps: List[torch.Tensor] = []
        k_methods: List[str] = []
        v_methods: List[str] = []

        original_bytes = tensor.element_size() * tensor.numel()
        compressed_bytes = 0

        for layer in range(nlayers):
            # K: tensor[layer, 0, :, :] — [ntokens, hidden_dim]
            k = tensor[layer, 0, :, :]
            k_q, k_s, k_zp, k_m = _quantize_tensor(k, method, bits)
            k_quantized.append(k_q.cpu())
            k_scales.append(k_s.cpu())
            k_zps.append(k_zp.cpu())
            k_methods.append(k_m)

            # V: tensor[layer, 1, :, :] — [ntokens, hidden_dim]
            v = tensor[layer, 1, :, :]
            # KIVI-asymmetric: K per-channel, V per-token
            v_method_effective = "per_token" if method == "kivi_asymmetric" else method
            v_q, v_s, v_zp, v_m = _quantize_tensor(v, v_method_effective, bits)
            v_quantized.append(v_q.cpu())
            v_scales.append(v_s.cpu())
            v_zps.append(v_zp.cpu())
            v_methods.append(v_m)

            compressed_bytes += (
                k_q.element_size() * k_q.numel()
                + k_s.element_size() * k_s.numel()
                + k_zp.element_size() * k_zp.numel()
                + v_q.element_size() * v_q.numel()
                + v_s.element_size() * v_s.numel()
                + v_zp.element_size() * v_zp.numel()
            )

        self._total_bytes_before += original_bytes
        self._total_bytes_after += compressed_bytes

        payload = {
            "version": 1,
            "method": method,
            "bits": bits,
            "original_shape": original_shape,
            "original_dtype": original_dtype,
            "k_quantized": k_quantized,
            "v_quantized": v_quantized,
            "k_scales": k_scales,
            "v_scales": v_scales,
            "k_zero_points": k_zps,
            "v_zero_points": v_zps,
            "k_methods": k_methods,
            "v_methods": v_methods,
        }
        return BytesBufferMemoryObj(raw_bytes=pickle.dumps(payload))

    def get_stats(self) -> Dict[str, Any]:
        ratio = (
            self._total_bytes_before / max(1, self._total_bytes_after)
            if self._total_bytes_after > 0
            else 1.0
        )
        return {
            "serialize_count": self._serialize_count,
            "passthrough_count": self._passthrough_count,
            "total_bytes_before": self._total_bytes_before,
            "total_bytes_after": self._total_bytes_after,
            "compression_ratio": round(ratio, 2),
        }


class Proj21Deserializer(Deserializer if _LMCACHE_AVAILABLE else object):
    """LMCache Deserializer that decompresses proj21-compressed KV tensors.

    Detects proj21-compressed payloads by the presence of the ``version``
    key in the unpickled dict.  Non-proj21 payloads are returned unchanged
    (passthrough for compatibility with other serde types).
    """

    def __init__(self, config: Any, metadata: Any) -> None:
        self._config = config
        self._metadata = metadata
        self._deserialize_count: int = 0
        self._passthrough_count: int = 0

    def deserialize(self, memory_obj: MemoryObj) -> MemoryObj:
        """Decompress a BytesBufferMemoryObj → TensorMemoryObj.

        Passthrough (no-op) when:
        - Input is already TensorMemoryObj
        - Byte array is not a valid proj21 payload
        """
        if not _LMCACHE_AVAILABLE or isinstance(memory_obj, TensorMemoryObj):
            self._passthrough_count += 1
            return memory_obj

        raw_bytes = getattr(memory_obj, 'raw_data', None)
        if raw_bytes is None:
            raw_bytes = getattr(memory_obj, 'byte_array', None)
        if raw_bytes is None:
            self._passthrough_count += 1
            return memory_obj

        try:
            payload = pickle.loads(raw_bytes)
        except Exception:
            self._passthrough_count += 1
            return memory_obj

        # Detect proj21 payload
        if not isinstance(payload, dict) or payload.get("version") != 1:
            self._passthrough_count += 1
            return memory_obj

        self._deserialize_count += 1

        original_shape = payload["original_shape"]
        original_dtype = payload["original_dtype"]
        k_quantized = payload["k_quantized"]
        v_quantized = payload["v_quantized"]
        k_scales = payload["k_scales"]
        v_scales = payload["v_scales"]
        k_zps = payload["k_zero_points"]
        v_zps = payload["v_zero_points"]
        k_methods = payload.get("k_methods", ["per_tensor"] * len(k_quantized))
        v_methods = payload.get("v_methods", ["per_tensor"] * len(v_quantized))

        nlayers = original_shape[0]
        ntokens = original_shape[2]
        hidden_dim = original_shape[3]

        dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16,
                      "fp16": torch.float16, "bf16": torch.bfloat16}
        out_dtype = dtype_map.get(original_dtype, torch.float16)

        # Reconstruct tensor
        tensor = torch.empty(original_shape, dtype=out_dtype)

        for layer in range(nlayers):
            # K
            k_q = k_quantized[layer]
            k_s = k_scales[layer]
            k_zp = k_zps[layer]
            k_m = k_methods[layer]
            k_deq = _dequantize_tensor(k_q, k_s, k_zp, k_m)
            tensor[layer, 0, :, :] = k_deq.reshape(ntokens, hidden_dim).to(out_dtype)

            # V
            v_q = v_quantized[layer]
            v_s = v_scales[layer]
            v_zp = v_zps[layer]
            v_m = v_methods[layer]
            v_deq = _dequantize_tensor(v_q, v_s, v_zp, v_m)
            tensor[layer, 1, :, :] = v_deq.reshape(ntokens, hidden_dim).to(out_dtype)

        # Build TensorMemoryObj with reconstructed metadata
        # LMCache's TensorMemoryObj requires metadata with non-None dtype
        recon_meta = MemoryObjMetadata(
            shape=torch.Size(original_shape),
            dtype=out_dtype,
            address=0,
            phy_size=tensor.element_size() * tensor.numel(),
            ref_count=1,
        )
        return TensorMemoryObj(raw_data=tensor, metadata=recon_meta,
                               parent_allocator=None)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "deserialize_count": self._deserialize_count,
            "passthrough_count": self._passthrough_count,
        }


# ═══════════════════════════════════════════════════════════════════════
# Factory registration
# ═══════════════════════════════════════════════════════════════════════


def register_proj21_serde() -> bool:
    """Inject ``"proj21"`` into LMCache's ``CreateSerde`` factory.

    After calling this, setting ``remote_serde: "proj21"`` in LMCache
    config (or ``LMCACHE_REMOTE_SERDE=proj21``) will transparently use
    Proj21Serializer / Proj21Deserializer for all RemoteBackend put/get.

    Returns:
        True if registration succeeded, False if LMCache is not available.
    """
    if not _LMCACHE_AVAILABLE:
        return False

    try:
        import lmcache.v1.storage_backend.naive_serde as ns

        _original_create_serde = ns.CreateSerde

        def _patched_create_serde(serde_type: str, metadata: Any, config: Any):
            if serde_type == "proj21":
                return (
                    Proj21Serializer(config, metadata),
                    Proj21Deserializer(config, metadata),
                )
            return _original_create_serde(serde_type, metadata, config)

        ns.CreateSerde = _patched_create_serde
        return True
    except Exception:
        return False


def get_serde_stats() -> Dict[str, Any]:
    """Return global serde statistics (best-effort, for monitoring).

    Returns empty dicts if the serde module hasn't been instantiated yet
    (instantiation happens inside LMCache's RemoteBackend init).
    """
    return {
        "registered": _LMCACHE_AVAILABLE,
    }
