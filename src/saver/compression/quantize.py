"""PyTorch-native KV cache quantization engine.

Pure PyTorch implementation (no NumPy dependency).  Operates on CPU or GPU
tensors of shape ``(num_tokens, num_kv_heads, head_dim)``.

Supported methods:
  - ``per_tensor``      — global scale/zero_point (production default)
  - ``per_channel``     — K grouped along head_dim axis
  - ``per_token``       — V grouped along token axis
  - ``kivi_asymmetric`` — K per_channel + V per_token

Each method supports 8-bit and 4-bit precision, plus an optional
``symmetric=True`` mode that eliminates the zero_point (fixed at
quantisation midpoint) to reduce per-group direction distortion.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    _HAS_TORCH = False


def _require_torch():
    if not _HAS_TORCH:
        raise ImportError(
            "src.saver.compression.quantize requires PyTorch. "
            "Install with: pip install torch"
        )


# ═══════════════════════════════════════════════════════════════════════
# Enums and data classes
# ═══════════════════════════════════════════════════════════════════════


class QuantMethod(str, enum.Enum):
    """Supported quantisation grouping strategies."""
    PER_TENSOR = "per_tensor"
    PER_CHANNEL = "per_channel"
    PER_TOKEN = "per_token"
    KIVI_ASYMMETRIC = "kivi_asymmetric"


@dataclass
class CompressionConfig:
    """Compression method and precision configuration.

    Attributes:
        method: Quantisation grouping strategy.
        bits: Target bit-width (8, 4, or 2).
        symmetric: If True, use symmetric quantisation (zero_point
            fixed at quantisation midpoint).
        group_size: Sub-group size along the grouping axis.
            None = full axis (per_channel: 128 groups of 1 element each).
            16 = split head_dim into blocks of 16 (8 groups of 16).
            Reduces outlier channel contamination by isolating outliers
            within their sub-group.
        clip_quantile: Outlier clipping threshold.  0.0 = use min/max
            (no clipping).  0.01 = clip to [P1, P99] before quantising.
            Suppresses extreme outliers at the cost of saturating them.
        seq_group_size: Group size along the token (seq_len) dimension.
            When set (e.g. 128), tokens are split into groups of this size,
            and each group independently quantises per-channel.  Each
            (token_group, channel) pair gets its own scale/zp.
            None = no token grouping (current default).
        residual_channels: Number of leading head_dim channels to preserve
            as raw FP16 rather than quantising.  These are concatenated
            at the front of head_dim on decompression (e.g. 8 = 6.25%
            overhead for head_dim=128).  Combines with seq_group_size.
    """
    method: QuantMethod = QuantMethod.PER_TENSOR
    bits: int = 8
    symmetric: bool = False
    group_size: Optional[int] = None
    clip_quantile: float = 0.0
    seq_group_size: Optional[int] = None
    residual_channels: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.method, str):
            self.method = QuantMethod(self.method)
        if self.bits not in (2, 4, 8):
            raise ValueError(f"bits must be 2, 4, or 8, got {self.bits}")
        if self.clip_quantile < 0.0 or self.clip_quantile >= 0.5:
            raise ValueError(f"clip_quantile must be in [0.0, 0.5), got {self.clip_quantile}")
        if self.seq_group_size is not None and self.seq_group_size < 1:
            raise ValueError(f"seq_group_size must be >= 1, got {self.seq_group_size}")
        if self.residual_channels < 0:
            raise ValueError(f"residual_channels must be >= 0, got {self.residual_channels}")

    @property
    def label(self) -> str:
        sym = "_sym" if self.symmetric else ""
        parts = [f"{self.method.value}_{self.bits}bit{sym}"]
        if self.group_size:
            parts.append(f"gs{self.group_size}")
        if self.clip_quantile > 0:
            parts.append(f"cq{self.clip_quantile}")
        if self.seq_group_size:
            parts.append(f"seqsg{self.seq_group_size}")
        if self.residual_channels:
            parts.append(f"res{self.residual_channels}")
        return "_".join(parts)

    @property
    def qmax(self) -> int:
        return (1 << self.bits) - 1


@dataclass
class QuantizedTensor:
    """Quantised tensor with metadata for reconstruction.

    Attributes:
        data: Quantised integer data (uint8, packed for 4-bit).
        scale: Per-group scale factors (float32).
        zero_point: Per-group zero points (int32, or None for symmetric).
        method: Quantisation method used.
        bits: Bit-width.
        original_shape: Shape of the quantised portion of the tensor
            (excluding any residual_channels).
        group_axis: Axis along which groups were formed (None = no grouping, i.e. per_tensor).
        symmetric: Whether symmetric quantisation was used.
        group_size: Sub-group size along the grouping axis.
        clip_quantile: Outlier clipping threshold used.
        seq_group_size: Token sequence group size.
        residual_channels: Number of head_dim channels preserved as FP16.
        residual_data: Raw FP16 data for preserved channels, shape
            ``(*original_shape[:-1], residual_channels)``, or None.
    """
    data: torch.Tensor
    scale: torch.Tensor
    zero_point: Optional[torch.Tensor]
    method: str
    bits: int
    original_shape: tuple
    group_axis: Optional[int] = None
    group_size: Optional[int] = None
    symmetric: bool = False
    clip_quantile: float = 0.0
    seq_group_size: Optional[int] = None
    residual_channels: int = 0
    residual_data: Optional[torch.Tensor] = None
    data_shape: Optional[tuple] = None

    @property
    def storage_bytes(self) -> int:
        """Total bytes for the quantised representation (data + metadata + residual)."""
        d = self.data.element_size() * self.data.numel()
        s = self.scale.element_size() * self.scale.numel()
        z = 0 if self.zero_point is None else (
            self.zero_point.element_size() * self.zero_point.numel()
        )
        r = 0 if self.residual_data is None else (
            self.residual_data.element_size() * self.residual_data.numel()
        )
        return d + s + z + r

    @property
    def compression_ratio(self) -> float:
        """Effective compression ratio (original fp16 bytes / storage bytes)."""
        if self.residual_channels > 0 and self.residual_data is not None:
            full_shape = list(self.original_shape)
            full_shape[-1] += self.residual_channels
            original_bytes = 2 * int(torch.prod(torch.tensor(full_shape)).item())
        else:
            original_bytes = 2 * int(torch.prod(torch.tensor(self.original_shape)).item())
        return original_bytes / max(1, self.storage_bytes)


# ═══════════════════════════════════════════════════════════════════════
# Core quantisation / dequantisation
# ═══════════════════════════════════════════════════════════════════════


def _quantize_group(
    x: torch.Tensor,
    bits: int,
    axis: Optional[int] = None,
    symmetric: bool = False,
    group_size: Optional[int] = None,
    clip_quantile: float = 0.0,
    seq_group_size: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Quantize *x* to *bits* with grouping along *axis*.

    Args:
        x: Float tensor to quantise.
        bits: Target bit-width (4 or 8).
        axis: Grouping axis.  None → per-tensor (single group).
              int → groups along that axis.
        symmetric: If True, use symmetric quantisation (zp = qmax//2).
        group_size: Sub-group size along *axis*.  When set, the axis is
            split into blocks of *group_size* elements, each with its own
            scale/zp.  None = one group per axis element (current default).
        clip_quantile: Outlier clipping.  0.0 = use min/max.
            e.g. 0.01 = clip to [P1, P99] before computing range.
        seq_group_size: Token sequence group size.  When set and *axis*
            is not None/0, the token sequence (original dim 0, now dim 1)
            is split into groups of this size, and each group merges into
            the grouping axis so every (token_group, channel) pair gets
            independent scale/zp.

    Returns:
        (quantized_data: uint8, scale: float32, zero_point: int32 or None)
    """
    qmax = (1 << bits) - 1

    def _compute_range(x_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute per-group min/max, optionally with quantile clipping."""
        if clip_quantile > 0:
            x_f32 = x_flat.float()
            lo = torch.quantile(x_f32, clip_quantile, dim=1)
            hi = torch.quantile(x_f32, 1.0 - clip_quantile, dim=1)
            return lo, hi
        else:
            return x_flat.min(dim=1).values, x_flat.max(dim=1).values

    def _quantize_flat(x_flat: torch.Tensor, x_orig_shape, orig_axis, store_shape):
        """Core quantize on (G, N) shaped input.  Returns (q, scale, zp)."""
        x_min, x_max = _compute_range(x_flat)

        if symmetric:
            abs_max = torch.maximum(x_max.abs(), x_min.abs())
            scale = (abs_max / (qmax // 2)).clamp(min=1e-12)  # (G,)
            q = ((x_flat / scale.unsqueeze(1)).round() + qmax // 2).clamp(0, qmax)
            q = q.to(torch.uint8)
            # Reshape q back to original tensor shape
            if orig_axis is not None:
                q = q.reshape(store_shape).movedim(0, orig_axis)
            return q, scale, None
        else:
            rng = (x_max - x_min).clamp(min=1e-12)
            scale = rng / qmax                                   # (G,)
            zp = (-x_min / scale).round().clamp(0, qmax).to(torch.int32)  # (G,)
            q = ((x_flat / scale.unsqueeze(1)) + zp.unsqueeze(1)).round().clamp(0, qmax)
            q = q.to(torch.uint8)
            if orig_axis is not None:
                q = q.reshape(store_shape).movedim(0, orig_axis)
            return q, scale, zp

    if axis is None:
        # ── per-tensor: single group ──
        if clip_quantile > 0:
            lo = torch.quantile(x.float(), clip_quantile)
            hi = torch.quantile(x.float(), 1.0 - clip_quantile)
            x = x.clamp(lo, hi)
        x_min = x.min()
        x_max = x.max()
        if symmetric:
            abs_max = torch.maximum(x_max.abs(), x_min.abs())
            scale = (abs_max / (qmax // 2)).clamp(min=1e-12)
            scale = scale.unsqueeze(0)  # shape (1,)
            q = ((x / scale).round() + qmax // 2).clamp(0, qmax).to(torch.uint8)
            return q, scale, None  # zp is implicit
        else:
            rng = (x_max - x_min).clamp(min=1e-12)
            scale = rng / qmax
            scale = scale.unsqueeze(0)
            zp = (-x_min / scale).round().clamp(0, qmax).to(torch.int32)
            zp = zp.unsqueeze(0)
            q = ((x / scale) + zp).round().clamp(0, qmax).to(torch.uint8)
            return q, scale, zp
    else:
        # ── per-group: move grouping axis to front ──
        x_moved = x.movedim(axis, 0)               # (axis_size, ...)
        axis_size = x_moved.shape[0]
        orig_moved_shape = x_moved.shape             # store for reshape later

        # ── seq_group_size: merge seq_len groups into the grouping axis ──
        # After axis→dim0, the seq_len (original dim 0) is now at dim 1.
        if seq_group_size is not None:
            sg = seq_group_size
            seq_len = x_moved.shape[1]
            n_sg = (seq_len + sg - 1) // sg

            # Pad seq_len to multiple of seq_group_size
            if seq_len % sg != 0:
                pad_n = n_sg * sg - seq_len
                pad_shape = list(x_moved.shape)
                pad_shape[1] = pad_n
                padding = torch.zeros(pad_shape, dtype=x_moved.dtype,
                                      device=x_moved.device)
                x_moved = torch.cat([x_moved, padding], dim=1)

            # x_moved: (axis_size, padded_seq_len, *rest)
            # Reshape: (axis_size, n_sg, sg, *rest)
            x_seq = x_moved.reshape(axis_size, n_sg, sg, *x_moved.shape[2:])
            # Permute seq_group to the grouping-tracking dim 0:
            #   (n_sg, axis_size, sg, *rest)
            x_seq = x_seq.permute(1, 0, 2, *range(3, x_seq.dim()))
            # Flatten: (n_sg * axis_size, sg * product(rest))
            new_axis_size = n_sg * axis_size
            x_flat = x_seq.reshape(new_axis_size, -1)

            q_flat, scale, zp = _quantize_flat(x_flat, x_orig_shape=None,
                                                orig_axis=None, store_shape=None)

            # Reshape back: q_flat (n_sg * axis_size, sg * rest)
            q = q_flat.reshape(n_sg, axis_size, sg, *orig_moved_shape[2:])
            q = q.permute(1, 0, 2, *range(3, q.dim()))  # (axis_size, n_sg, sg, *rest)
            q = q.reshape(axis_size, n_sg * sg, *orig_moved_shape[2:])

            # Trim padding from seq_len
            if seq_len % sg != 0:
                q = q[:, :seq_len, :]

            q = q.movedim(0, axis)
            return q, scale, zp

        if group_size is not None and group_size < axis_size:
            # ── Sub-group: split axis into blocks of group_size ──
            n_full = axis_size // group_size
            remainder = axis_size % group_size

            if remainder > 0:
                # Pad to even multiple of group_size
                pad_shape = list(x_moved.shape)
                pad_size = group_size - remainder
                pad_shape[0] = pad_size
                padding = torch.zeros(pad_shape, dtype=x_moved.dtype, device=x_moved.device)
                x_moved = torch.cat([x_moved, padding], dim=0)
                n_groups = n_full + 1
                axis_size_padded = x_moved.shape[0]
                # Update orig_moved_shape to include padding
                orig_moved_shape = x_moved.shape
            else:
                n_groups = n_full
                axis_size_padded = axis_size

            store_shape = x_moved.shape  # (axis_size_padded, ...)
            # Reshape: (axis_size_padded, ...) -> (n_groups, group_size, ...)
            x_grouped = x_moved.reshape(n_groups, group_size, *x_moved.shape[1:])
            # Flatten: (n_groups, group_size * product(other_dims))
            x_flat = x_grouped.reshape(n_groups, -1)

            q, scale, zp = _quantize_flat(x_flat, x_orig_shape=None, orig_axis=None,
                                          store_shape=None)

            # Reshape q: (n_groups, group_size * ...) -> (n_groups, group_size, ...)
            # -> (axis_size_padded, ...) -> movedim back
            q = q.reshape(n_groups, group_size, *store_shape[1:])
            q = q.reshape(axis_size_padded, *store_shape[1:])

            # Remove padding if we added any
            if remainder > 0:
                q = q[:axis_size]

            q = q.movedim(0, axis)
            return q, scale, zp
        else:
            # ── Original behaviour: one group per axis slice ──
            group_count = axis_size
            x_flat = x_moved.reshape(group_count, -1)  # (G, N)

            q, scale, zp = _quantize_flat(x_flat, x_orig_shape=None, orig_axis=axis,
                                          store_shape=orig_moved_shape)
            return q, scale, zp


def _dequantize_group(
    q: torch.Tensor,
    scale: torch.Tensor,
    zero_point: Optional[torch.Tensor],
    axis: Optional[int] = None,
    bits: int = 8,
    symmetric: bool = False,
    group_size: Optional[int] = None,
    seq_group_size: Optional[int] = None,
) -> torch.Tensor:
    """Dequantise back to float32.

    Args:
        q: Quantised data (uint8).
        scale: Per-group scale factors.
        zero_point: Per-group zero points (or None for symmetric).
        axis: Grouping axis (same as for _quantize_group).
        symmetric: Whether symmetric quantisation was used.
        group_size: Sub-group size along axis.
        seq_group_size: Token sequence group size used during quantisation.

    Returns:
        Dequantised float32 tensor.
    """
    if axis is None:
        if symmetric or zero_point is None:
            qmax = (1 << bits) - 1
            return (q.float() - qmax // 2) * scale[0]
        else:
            return (q.float() - zero_point[0].float()) * scale[0]
    else:
        q_moved = q.movedim(axis, 0)  # (axis_size, ...)
        axis_size = q_moved.shape[0]
        orig_moved_shape = q_moved.shape

        if seq_group_size is not None:
            sg = seq_group_size
            seq_len = q_moved.shape[1]
            n_sg = scale.shape[0] // axis_size  # reverse of compress merge

            # Pad seq_len to n_sg * sg
            if seq_len % sg != 0:
                pad_n = n_sg * sg - seq_len
                pad_shape = list(orig_moved_shape)
                pad_shape[1] = pad_n
                padding = torch.zeros(pad_shape, dtype=q.dtype, device=q.device)
                q_moved = torch.cat([q_moved, padding], dim=1)

            # q_moved: (axis_size, padded_seq_len, *rest)
            # Reshape: (axis_size, n_sg, sg, *rest) -> permute -> flatten
            q_seq = q_moved.reshape(axis_size, n_sg, sg, *orig_moved_shape[2:])
            q_seq = q_seq.permute(1, 0, 2, *range(3, q_seq.dim()))
            new_axis_size = n_sg * axis_size
            q_flat = q_seq.reshape(new_axis_size, -1).float()

            if symmetric or zero_point is None:
                qmax = (1 << bits) - 1
                x_flat = (q_flat - qmax // 2) * scale.unsqueeze(1)
            else:
                x_flat = (q_flat - zero_point.unsqueeze(1).float()) * scale.unsqueeze(1)

            # Reshape back
            x = x_flat.reshape(n_sg, axis_size, sg, *orig_moved_shape[2:])
            x = x.permute(1, 0, 2, *range(3, x.dim()))
            x = x.reshape(axis_size, n_sg * sg, *orig_moved_shape[2:])

            if seq_len % sg != 0:
                x = x[:, :seq_len, :]

            return x.movedim(0, axis)

        if group_size is not None and group_size < axis_size:
            n_groups = scale.shape[0]
            remainder = axis_size % group_size

            # Pad q to even multiple of group_size
            if remainder > 0:
                pad_size = group_size - remainder
                pad_shape = list(orig_moved_shape)
                pad_shape[0] = pad_size
                padding = torch.zeros(pad_shape, dtype=q.dtype, device=q.device)
                q_moved = torch.cat([q_moved, padding], dim=0)
                axis_size_padded = q_moved.shape[0]
            else:
                axis_size_padded = axis_size

            store_shape = q_moved.shape
            # Reshape: (axis_size_padded, ...) -> (n_groups, group_size, ...)
            q_grouped = q_moved.reshape(n_groups, group_size, *store_shape[1:])
            # Flatten: (n_groups, group_size * prod(other))
            q_flat = q_grouped.reshape(n_groups, -1).float()

            if symmetric or zero_point is None:
                qmax = (1 << bits) - 1
                x_flat = (q_flat - qmax // 2) * scale.unsqueeze(1)
            else:
                x_flat = (q_flat - zero_point.unsqueeze(1).float()) * scale.unsqueeze(1)

            # Reshape back: (n_groups, -1) -> (n_groups, group_size, ...) -> (axis_size_padded, ...)
            x = x_flat.reshape(n_groups, group_size, *store_shape[1:])
            x = x.reshape(axis_size_padded, *store_shape[1:])

            # Remove padding
            if remainder > 0:
                x = x[:axis_size]

            return x.movedim(0, axis)
        else:
            # Original behaviour
            group_count = q_moved.shape[0]
            q_flat = q_moved.reshape(group_count, -1).float()
            if symmetric or zero_point is None:
                qmax = (1 << bits) - 1
                x_flat = (q_flat - qmax // 2) * scale.unsqueeze(1)
            else:
                x_flat = (q_flat - zero_point.unsqueeze(1).float()) * scale.unsqueeze(1)
            x = x_flat.reshape(orig_moved_shape).movedim(0, axis)
            return x


# ═══════════════════════════════════════════════════════════════════════
# Per-method compress
# ═══════════════════════════════════════════════════════════════════════


def compress_tensor(
    tensor: torch.Tensor,
    method: str = "per_tensor",
    bits: int = 8,
    symmetric: bool = False,
    group_axis: Optional[int] = None,
    group_size: Optional[int] = None,
    clip_quantile: float = 0.0,
    seq_group_size: Optional[int] = None,
    residual_channels: int = 0,
) -> QuantizedTensor:
    """Compress a single KV tensor.

    Args:
        tensor: Float tensor, shape ``(num_tokens, num_kv_heads, head_dim)``.
        method: Grouping strategy (``"per_tensor"``, ``"per_channel"``,
            ``"per_token"``, ``"kivi_asymmetric"``).
        bits: Target bit-width (4 or 8).
        symmetric: Use symmetric quantisation (no zero_point).
        group_axis: Override grouping axis.  If None, chosen by method:
            per_tensor → None, per_channel → -1, per_token → 0.
        group_size: Sub-group size along grouping axis.  None = full axis.
            e.g. 16 splits head_dim=128 into 8 blocks of 16.
        clip_quantile: Outlier clipping.  0.0 = min/max range.
            e.g. 0.01 clips to [P1, P99].
        seq_group_size: Token sequence group size.  When set and method is
            per_channel, tokens are split into groups of this size and
            each group quantises per-channel independently.
        residual_channels: Number of leading head_dim channels to preserve
            as raw FP16 (unquantised).  Concatenated back on decompression.

    Returns:
        ``QuantizedTensor`` with data, scale, zero_point, and metadata.
    """
    _require_torch()
    if isinstance(method, str):
        method = QuantMethod(method)

    # Resolve grouping axis
    if group_axis is not None:
        axis = group_axis
    elif method == QuantMethod.PER_TENSOR:
        axis = None
    elif method == QuantMethod.PER_CHANNEL:
        axis = -1  # head_dim
    elif method == QuantMethod.PER_TOKEN:
        axis = 0   # tokens
    else:
        raise ValueError(f"Unknown method: {method}")

    # ── Residual channels: preserve as FP16 before quantisation ──
    residual_data = None
    if residual_channels > 0 and axis is not None:
        original_head_dim = tensor.shape[-1]
        residual_data = tensor[:, :, :residual_channels].contiguous().half()
        tensor = tensor[:, :, residual_channels:]  # shape (S, K, H-rc)

    q_data, scale, zp = _quantize_group(
        tensor.float(), bits, axis=axis, symmetric=symmetric,
        group_size=group_size, clip_quantile=clip_quantile,
        seq_group_size=seq_group_size,
    )
    packed_data, data_shape = _pack_quantized(q_data, bits)

    return QuantizedTensor(
        data=packed_data,
        scale=scale,
        zero_point=zp,
        method=method.value,
        bits=bits,
        original_shape=tuple(tensor.shape),
        group_axis=axis,
        group_size=group_size,
        symmetric=symmetric,
        clip_quantile=clip_quantile,
        seq_group_size=seq_group_size,
        residual_channels=residual_channels,
        residual_data=residual_data,
        data_shape=data_shape,
    )


def decompress_tensor(qt: QuantizedTensor) -> torch.Tensor:
    """Decompress a ``QuantizedTensor`` back to float32.

    Returns a tensor with the same shape as the original (including
    any residual channels preserved via ``residual_data``).
    """
    _require_torch()
    axis = qt.group_axis
    q_data = _unpack_quantized(
        qt.data,
        qt.bits,
        qt.data_shape or qt.original_shape,
    )
    x = _dequantize_group(
        q_data, qt.scale, qt.zero_point,
        axis=axis, bits=qt.bits, symmetric=qt.symmetric,
        group_size=qt.group_size,
        seq_group_size=qt.seq_group_size,
    )
    x = x.reshape(qt.original_shape)

    # Re-attach residual channels (preserved FP16) at front of head_dim
    if qt.residual_channels > 0 and qt.residual_data is not None:
        x = torch.cat([qt.residual_data.float(), x], dim=-1)

    return x


def _pack_quantized(q_data: torch.Tensor, bits: int) -> tuple[torch.Tensor, tuple]:
    """Pack 2-bit/4-bit values into bytes while retaining their original shape."""
    shape = tuple(q_data.shape)
    if bits == 8:
        return q_data.contiguous(), shape

    values_per_byte = 8 // bits
    flat = q_data.contiguous().reshape(-1).to(torch.int16)
    pad = (-flat.numel()) % values_per_byte
    if pad:
        flat = torch.cat([
            flat,
            torch.zeros(pad, dtype=flat.dtype, device=flat.device),
        ])
    packed = torch.zeros(
        flat.numel() // values_per_byte,
        dtype=torch.int16,
        device=flat.device,
    )
    mask = (1 << bits) - 1
    for offset in range(values_per_byte):
        packed |= (flat[offset::values_per_byte] & mask) << (offset * bits)
    return packed.to(torch.uint8), shape


def _unpack_quantized(data: torch.Tensor, bits: int, shape: tuple) -> torch.Tensor:
    """Recover the uint8 quantization values expected by dequantization."""
    if bits == 8:
        return data.reshape(shape)

    values_per_byte = 8 // bits
    mask = (1 << bits) - 1
    packed = data.reshape(-1).to(torch.int16)
    values = [((packed >> (offset * bits)) & mask) for offset in range(values_per_byte)]
    flat = torch.stack(values, dim=1).reshape(-1)
    count = 1
    for dim in shape:
        count *= dim
    return flat[:count].to(torch.uint8).reshape(shape)


# ═══════════════════════════════════════════════════════════════════════
# Convenience: compress both K and V for a block
# ═══════════════════════════════════════════════════════════════════════


def compress_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    config: CompressionConfig,
) -> Tuple[QuantizedTensor, QuantizedTensor]:
    """Compress K and V tensors with a single config.

    For ``kivi_asymmetric``, uses per_channel for K and per_token for V
    automatically.  For all other methods, applies the same grouping to
    both K and V.

    Args:
        k: Key tensor, shape ``(num_tokens, num_kv_heads, head_dim)``.
        v: Value tensor, same shape as K.
        config: Compression configuration.

    Returns:
        ``(k_quantized, v_quantized)``
    """
    method = config.method
    sym = config.symmetric
    bits = config.bits
    gs = config.group_size
    cq = config.clip_quantile
    sgs = config.seq_group_size
    rc = config.residual_channels

    if method == QuantMethod.KIVI_ASYMMETRIC:
        k_qt = compress_tensor(k, method="per_channel", bits=bits, symmetric=sym,
                               group_size=gs, clip_quantile=cq,
                               seq_group_size=sgs, residual_channels=rc)
        # V uses per_token — seq_group doesn't apply; residual_channels
        # is passed for headroom (will be handled inside compress_tensor)
        v_qt = compress_tensor(v, method="per_token", bits=bits, symmetric=sym,
                               group_size=gs, clip_quantile=cq,
                               seq_group_size=None, residual_channels=0)
        k_qt.method = "kivi_asymmetric"
        v_qt.method = "kivi_asymmetric"
    else:
        k_qt = compress_tensor(k, method=method.value, bits=bits, symmetric=sym,
                               group_size=gs, clip_quantile=cq,
                               seq_group_size=sgs, residual_channels=rc)
        v_qt = compress_tensor(v, method=method.value, bits=bits, symmetric=sym,
                               group_size=gs, clip_quantile=cq,
                               seq_group_size=sgs, residual_channels=0)

    return k_qt, v_qt


def decompress_kv(
    k_qt: QuantizedTensor,
    v_qt: QuantizedTensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decompress quantised K and V tensors."""
    return decompress_tensor(k_qt), decompress_tensor(v_qt)
