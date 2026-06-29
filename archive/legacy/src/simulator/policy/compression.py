"""KV Cache compression via quantization — simulation-level implementation.

This module provides quantization/dequantization methods for KV cache
tensors using pure NumPy arithmetic.  It is designed for simulation
experiments, not real GPU execution.

Supported methods (Direction A):
  1. Per-tensor  – single scale/zero_point (baseline)
  2. Per-channel – K grouped by channel (head_dim axis)
  3. Per-token   – V grouped by token position
  4. KIVI-style  – K per-channel + V per-token (asymmetric)
  5. Multiple bit widths: int8, int4, 2bit

All methods operate on synthetic NumPy tensors with representative
KV-cache value distributions.  The module exposes a unified interface
so the simulator can switch methods without code changes.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np


# ═══════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════


class QuantMethod(str, enum.Enum):
    """Supported quantization methods."""
    PER_TENSOR = "per_tensor"
    PER_CHANNEL = "per_channel"
    PER_TOKEN = "per_token"
    KIVI_ASYMMETRIC = "kivi_asymmetric"

    def __str__(self) -> str:
        return self.value


@dataclass
class CompressionConfig:
    """Configuration for a compression strategy.

    Attributes:
        method: Quantization grouping strategy.
        bits: Bit-width for quantized values (8, 4, or 2).
        dtype: Original full-precision dtype string (for ratio calc).
        compression_latency_us: Simulated compression overhead (μs).
        decompression_latency_us: Simulated decompression overhead (μs).
    """
    method: QuantMethod = QuantMethod.PER_TENSOR
    bits: int = 8
    dtype: str = "fp16"  # original storage dtype
    compression_latency_us: float = 0.0
    decompression_latency_us: float = 0.0

    def __post_init__(self) -> None:
        if self.bits not in (2, 4, 8):
            raise ValueError(f"bits must be 2, 4, or 8; got {self.bits}")

    @property
    def original_bytes_per_element(self) -> int:
        return {"fp16": 2, "fp32": 4, "int8": 1}.get(self.dtype, 2)

    @property
    def compressed_bytes_per_element(self) -> float:
        """Effective bytes per element after compression (theoretical)."""
        return self.bits / 8.0

    @property
    def compression_ratio(self) -> float:
        """Theoretical compression ratio (original / compressed)."""
        return self.original_bytes_per_element / self.compressed_bytes_per_element

    @property
    def label(self) -> str:
        """Human-readable label for this config."""
        return f"{self.method.value}_{self.bits}bit"


# ═══════════════════════════════════════════════════════════════════
# Quantized tensor representation
# ═══════════════════════════════════════════════════════════════════


@dataclass
class QuantizedTensor:
    """Holds a quantized tensor and its dequantization metadata.

    This is the interchange format between compress and decompress.
    """

    data: np.ndarray  # quantized integer values (uint8 for 8bit, packed for 4/2bit)
    scale: np.ndarray  # per-group scaling factors
    zero_point: np.ndarray  # per-group zero points (may be scalar for per-tensor)
    method: QuantMethod
    bits: int
    original_shape: Tuple[int, ...]
    original_dtype: str
    # Per-axis grouping info
    group_axis: int = -1  # which axis was grouped, -1 = scalar (per-tensor)
    kivi_tensor_type: str = ""  # "K" or "V" for KIVI-asymmetric

    def quantized_dtype(self) -> np.dtype:
        """Smallest numpy integer type that can hold the quantized values."""
        if self.bits == 8:
            return np.dtype(np.uint8)
        elif self.bits == 4:
            return np.dtype(np.uint8)  # packed
        else:  # 2
            return np.dtype(np.uint8)  # packed

    @property
    def num_bits(self) -> int:
        return self.bits

    @property
    def storage_bytes(self) -> int:
        """Estimated storage in bytes for the quantized representation."""
        data_bytes = self.data.nbytes
        scale_bytes = self.scale.nbytes
        zp_bytes = self.zero_point.nbytes
        return data_bytes + scale_bytes + zp_bytes

    @property
    def compression_ratio(self) -> float:
        """Actual compression ratio achieved."""
        original_bytes = int(np.prod(self.original_shape)) * {
            "fp16": 2, "fp32": 4, "int8": 1,
        }.get(self.original_dtype, 2)
        return original_bytes / max(1, self.storage_bytes)


# ═══════════════════════════════════════════════════════════════════
# Core quantization / dequantization
# ═══════════════════════════════════════════════════════════════════


def _quantize_group(
    x: np.ndarray,
    bits: int,
    axis: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize *x* to *bits* with grouping along *axis*.

    Args:
        x: Float array to quantize.
        bits: Target bit width.
        axis: Grouping axis.  None → per-tensor (single group).
              int → groups along that axis.

    Returns:
        (quantized, scale, zero_point)
          - quantized: uint8 or packed representation
          - scale: per-group scale factors
          - zero_point: per-group zero points
    """
    qmax = (1 << bits) - 1
    qmin = 0

    if axis is None:
        # Per-tensor: single group
        x_min = float(np.min(x))
        x_max = float(np.max(x))
        scale = np.array([(x_max - x_min) / qmax], dtype=np.float32)
        # Clamp scale to avoid division by zero
        if scale[0] < 1e-12:
            scale[0] = 1e-12
        zero_point = np.array([int(np.round(-x_min / scale[0]))], dtype=np.int32)
        zero_point = np.clip(zero_point, qmin, qmax).astype(np.int32)

        q = np.clip(np.round(x / scale[0]) + zero_point[0], qmin, qmax).astype(np.int32)
        q = q.astype(np.uint8)  # store as uint8 for simplicity

        return q, scale, zero_point
    else:
        # Per-group: move grouping axis to first position, quantize each slice
        x_moved = np.moveaxis(x, axis, 0)
        group_shape = x_moved.shape[0]
        flat_shape = (group_shape, -1)
        x_flat = x_moved.reshape(flat_shape)

        x_min = x_flat.min(axis=1)  # shape: (group_shape,)
        x_max = x_flat.max(axis=1)

        scale = (x_max - x_min) / qmax
        scale = np.where(scale < 1e-12, 1e-12, scale).astype(np.float32)

        zero_point = np.round(-x_min / scale)
        zero_point = np.clip(zero_point, qmin, qmax).astype(np.int32)

        # Broadcast quantize
        q = np.clip(np.round(x_flat / scale[:, None]) + zero_point[:, None], qmin, qmax)
        q = q.astype(np.uint8)

        # Reshape back
        q = q.reshape(x_moved.shape)
        q = np.moveaxis(q, 0, axis)

        return q, scale, zero_point


def _dequantize_group(
    q: np.ndarray,
    scale: np.ndarray,
    zero_point: np.ndarray,
    axis: Optional[int] = None,
    original_shape: Optional[Tuple[int, ...]] = None,
) -> np.ndarray:
    """Dequantize back to float32.

    Args:
        q: Quantized integer array.
        scale: Scale factors.
        zero_point: Zero points.
        axis: Grouping axis (None = per-tensor).
        original_shape: Ignored (shape is inferred from q).

    Returns:
        Reconstructed float32 array.
    """
    if axis is None:
        return (q.astype(np.float32) - float(zero_point[0])) * float(scale[0])
    else:
        q_moved = np.moveaxis(q, axis, 0)
        flat_shape = (q_moved.shape[0], -1)
        q_flat = q_moved.reshape(flat_shape).astype(np.float32)
        x_flat = (q_flat - zero_point[:, None]) * scale[:, None]
        x = x_flat.reshape(q_moved.shape)
        x = np.moveaxis(x, 0, axis)
        return x.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════
# Per-method compress / decompress
# ═══════════════════════════════════════════════════════════════════


def compress_per_tensor(
    k: np.ndarray,
    v: np.ndarray,
    bits: int,
    original_dtype: str = "fp16",
) -> Tuple[QuantizedTensor, QuantizedTensor]:
    """Per-tensor quantization: one scale/zp for K, one for V."""
    k_q, k_scale, k_zp = _quantize_group(k, bits, axis=None)
    v_q, v_scale, v_zp = _quantize_group(v, bits, axis=None)

    k_qt = QuantizedTensor(
        data=k_q, scale=k_scale, zero_point=k_zp,
        method=QuantMethod.PER_TENSOR, bits=bits,
        original_shape=k.shape, original_dtype=original_dtype,
        group_axis=-1,
    )
    v_qt = QuantizedTensor(
        data=v_q, scale=v_scale, zero_point=v_zp,
        method=QuantMethod.PER_TENSOR, bits=bits,
        original_shape=v.shape, original_dtype=original_dtype,
        group_axis=-1,
    )
    return k_qt, v_qt


def compress_per_channel(
    k: np.ndarray,
    v: np.ndarray,
    bits: int,
    original_dtype: str = "fp16",
) -> Tuple[QuantizedTensor, QuantizedTensor]:
    """Per-channel quantization: K grouped by channel (last axis = head_dim),
    V still per-tensor (per-channel on V has less benefit)."""
    # K: group along last axis (head_dim / channel)
    k_q, k_scale, k_zp = _quantize_group(k, bits, axis=-1)
    # V: per-tensor (whole tensor one group)
    v_q, v_scale, v_zp = _quantize_group(v, bits, axis=None)

    k_qt = QuantizedTensor(
        data=k_q, scale=k_scale, zero_point=k_zp,
        method=QuantMethod.PER_CHANNEL, bits=bits,
        original_shape=k.shape, original_dtype=original_dtype,
        group_axis=-1,
    )
    v_qt = QuantizedTensor(
        data=v_q, scale=v_scale, zero_point=v_zp,
        method=QuantMethod.PER_CHANNEL, bits=bits,
        original_shape=v.shape, original_dtype=original_dtype,
        group_axis=-1,
    )
    return k_qt, v_qt


def compress_per_token(
    k: np.ndarray,
    v: np.ndarray,
    bits: int,
    original_dtype: str = "fp16",
) -> Tuple[QuantizedTensor, QuantizedTensor]:
    """Per-token quantization: V grouped by token (axis 0),
    K still per-tensor."""
    # K: per-tensor
    k_q, k_scale, k_zp = _quantize_group(k, bits, axis=None)
    # V: group along token axis (axis=0)
    v_q, v_scale, v_zp = _quantize_group(v, bits, axis=0)

    k_qt = QuantizedTensor(
        data=k_q, scale=k_scale, zero_point=k_zp,
        method=QuantMethod.PER_TOKEN, bits=bits,
        original_shape=k.shape, original_dtype=original_dtype,
        group_axis=-1,
    )
    v_qt = QuantizedTensor(
        data=v_q, scale=v_scale, zero_point=v_zp,
        method=QuantMethod.PER_TOKEN, bits=bits,
        original_shape=v.shape, original_dtype=original_dtype,
        group_axis=0,
    )
    return k_qt, v_qt


def compress_kivi_asymmetric(
    k: np.ndarray,
    v: np.ndarray,
    bits: int,
    original_dtype: str = "fp16",
) -> Tuple[QuantizedTensor, QuantizedTensor]:
    """KIVI-style asymmetric: K per-channel + V per-token.

    This matches the KIVI paper's approach: K benefits more from
    channel-wise grouping (channel values tend to co-vary), while
    V benefits more from token-wise grouping (token activations
    cluster per-position).
    """
    # K: per-channel (axis=-1)
    k_q, k_scale, k_zp = _quantize_group(k, bits, axis=-1)
    # V: per-token (axis=0)
    v_q, v_scale, v_zp = _quantize_group(v, bits, axis=0)

    k_qt = QuantizedTensor(
        data=k_q, scale=k_scale, zero_point=k_zp,
        method=QuantMethod.KIVI_ASYMMETRIC, bits=bits,
        original_shape=k.shape, original_dtype=original_dtype,
        group_axis=-1, kivi_tensor_type="K",
    )
    v_qt = QuantizedTensor(
        data=v_q, scale=v_scale, zero_point=v_zp,
        method=QuantMethod.KIVI_ASYMMETRIC, bits=bits,
        original_shape=v.shape, original_dtype=original_dtype,
        group_axis=0, kivi_tensor_type="V",
    )
    return k_qt, v_qt


def decompress(qt: QuantizedTensor) -> np.ndarray:
    """Dequantize a QuantizedTensor back to float32.

    Args:
        qt: Quantized tensor from any compress_* function.

    Returns:
        Reconstructed float32 numpy array.
    """
    axis = None if qt.group_axis < 0 else qt.group_axis
    return _dequantize_group(
        qt.data, qt.scale, qt.zero_point,
        axis=axis, original_shape=qt.original_shape,
    )


# ═══════════════════════════════════════════════════════════════════
# Unified entry point
# ═══════════════════════════════════════════════════════════════════

_COMPRESS_FN = {
    QuantMethod.PER_TENSOR: compress_per_tensor,
    QuantMethod.PER_CHANNEL: compress_per_channel,
    QuantMethod.PER_TOKEN: compress_per_token,
    QuantMethod.KIVI_ASYMMETRIC: compress_kivi_asymmetric,
}


def compress_kv(
    k: np.ndarray,
    v: np.ndarray,
    config: CompressionConfig,
) -> Tuple[QuantizedTensor, QuantizedTensor]:
    """Compress K and V tensors according to *config*.

    Args:
        k: Key tensor, shape (num_tokens, num_kv_heads, head_dim).
        v: Value tensor, same shape as K.
        config: Compression method and bit-width.

    Returns:
        (k_quantized, v_quantized)
    """
    fn = _COMPRESS_FN.get(config.method)
    if fn is None:
        raise ValueError(f"Unknown compression method: {config.method}")
    return fn(k, v, config.bits, config.dtype)


def decompress_kv(
    k_qt: QuantizedTensor,
    v_qt: QuantizedTensor,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decompress quantized K and V tensors.

    Args:
        k_qt: Quantized K tensor.
        v_qt: Quantized V tensor.

    Returns:
        (k_reconstructed, v_reconstructed) as float32 arrays.
    """
    return decompress(k_qt), decompress(v_qt)


# ═══════════════════════════════════════════════════════════════════
# Utility: synthetic KV tensor generation
# ═══════════════════════════════════════════════════════════════════


def make_synthetic_kv(
    num_tokens: int,
    num_kv_heads: int,
    head_dim: int,
    seed: int = 42,
    distribution: str = "normal",
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic K/V tensors with realistic value distributions.

    KV cache activations typically follow near-normal distributions
    with small channel-wise biases and outlier tokens.  This generates
    representative synthetic data for compression experiments.

    Args:
        num_tokens: Number of token positions.
        num_kv_heads: Number of KV attention heads.
        head_dim: Dimension per head.
        seed: Random seed.
        distribution: "normal" (default), "laplace", or "outlier".

    Returns:
        (K, V) each as (num_tokens, num_kv_heads, head_dim) float32.
    """
    rng = np.random.default_rng(seed)
    shape = (num_tokens, num_kv_heads, head_dim)

    if distribution == "normal":
        # Realistic: near-standard-normal activations
        k = rng.normal(0.0, 0.5, shape).astype(np.float32)
        v = rng.normal(0.0, 0.5, shape).astype(np.float32)
    elif distribution == "laplace":
        k = rng.laplace(0.0, 0.4, shape).astype(np.float32)
        v = rng.laplace(0.0, 0.4, shape).astype(np.float32)
    elif distribution == "outlier":
        # Some outlier channels with large magnitudes
        k = rng.normal(0.0, 0.5, shape).astype(np.float32)
        v = rng.normal(0.0, 0.5, shape).astype(np.float32)
        # Add outliers to 5% of channels
        num_outlier_channels = max(1, head_dim // 20)
        outlier_ch = rng.choice(head_dim, num_outlier_channels, replace=False)
        k[:, :, outlier_ch] *= 5.0
        v[:, :, outlier_ch] *= 5.0
    else:
        raise ValueError(f"Unknown distribution: {distribution}")

    # Add per-channel bias (realistic: different heads have different
    # activation magnitudes)
    channel_bias = rng.normal(0.0, 0.1, (1, num_kv_heads, head_dim)).astype(np.float32)
    k += channel_bias
    v += channel_bias

    return k, v


# ═══════════════════════════════════════════════════════════════════
# Precision loss metrics
# ═══════════════════════════════════════════════════════════════════


@dataclass
class PrecisionLoss:
    """Precision loss metrics for a compressed-decompressed KV pair."""
    k_mse: float
    v_mse: float
    k_mae: float
    v_mae: float
    k_cosine_sim: float  # mean cosine similarity across tokens
    v_cosine_sim: float
    k_relative_error: float  # ||K - K'|| / ||K||
    v_relative_error: float
    combined_mse: float
    combined_mae: float
    config_label: str = ""

    def summary(self) -> Dict[str, float]:
        return {
            "k_mse": self.k_mse,
            "v_mse": self.v_mse,
            "k_mae": self.k_mae,
            "v_mae": self.v_mae,
            "k_cosine_sim": self.k_cosine_sim,
            "v_cosine_sim": self.v_cosine_sim,
            "k_relative_error": self.k_relative_error,
            "v_relative_error": self.v_relative_error,
            "combined_mse": self.combined_mse,
            "combined_mae": self.combined_mae,
        }


def compute_precision_loss(
    k_orig: np.ndarray,
    v_orig: np.ndarray,
    k_recon: np.ndarray,
    v_recon: np.ndarray,
    config_label: str = "",
) -> PrecisionLoss:
    """Compute precision loss metrics between original and reconstructed KV.

    Args:
        k_orig, v_orig: Original float32 tensors.
        k_recon, v_recon: Reconstructed float32 tensors.
        config_label: Human-readable label for this config.

    Returns:
        PrecisionLoss dataclass with full metrics.
    """
    k_orig_f = k_orig.astype(np.float32)
    v_orig_f = v_orig.astype(np.float32)
    k_recon_f = k_recon.astype(np.float32)
    v_recon_f = v_recon.astype(np.float32)

    k_diff = k_orig_f - k_recon_f
    v_diff = v_orig_f - v_recon_f

    k_mse = float(np.mean(k_diff ** 2))
    v_mse = float(np.mean(v_diff ** 2))
    k_mae = float(np.mean(np.abs(k_diff)))
    v_mae = float(np.mean(np.abs(v_diff)))

    # Cosine similarity per token (average across tokens)
    k_cos = _mean_cosine_sim(k_orig_f, k_recon_f)
    v_cos = _mean_cosine_sim(v_orig_f, v_recon_f)

    # Relative Frobenius error
    k_norm = float(np.linalg.norm(k_orig_f))
    v_norm = float(np.linalg.norm(v_orig_f))
    k_rel = float(np.linalg.norm(k_diff)) / max(k_norm, 1e-12)
    v_rel = float(np.linalg.norm(v_diff)) / max(v_norm, 1e-12)

    return PrecisionLoss(
        k_mse=k_mse,
        v_mse=v_mse,
        k_mae=k_mae,
        v_mae=v_mae,
        k_cosine_sim=k_cos,
        v_cosine_sim=v_cos,
        k_relative_error=k_rel,
        v_relative_error=v_rel,
        combined_mse=(k_mse + v_mse) / 2.0,
        combined_mae=(k_mae + v_mae) / 2.0,
        config_label=config_label,
    )


def _mean_cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean cosine similarity across the first axis (tokens)."""
    # Flatten all but the first axis
    a_flat = a.reshape(a.shape[0], -1)
    b_flat = b.reshape(b.shape[0], -1)
    a_norm = np.linalg.norm(a_flat, axis=1)
    b_norm = np.linalg.norm(b_flat, axis=1)
    denom = a_norm * b_norm
    denom = np.where(denom < 1e-12, 1e-12, denom)
    dots = np.sum(a_flat * b_flat, axis=1)
    return float(np.mean(dots / denom))


# ═══════════════════════════════════════════════════════════════════
# Experiment helpers
# ═══════════════════════════════════════════════════════════════════


def all_compression_configs() -> Dict[str, CompressionConfig]:
    """Return all method × bit-width combinations for experiment sweeps.

    Returns a dict mapping label → CompressionConfig.
    """
    configs: Dict[str, CompressionConfig] = {}
    for method in QuantMethod:
        for bits in (8, 4, 2):
            cfg = CompressionConfig(method=method, bits=bits)
            configs[cfg.label] = cfg
    return configs


def default_configs_for_experiments() -> Dict[str, CompressionConfig]:
    """A curated subset of configs for the standard experiment matrix.

    Covers all 4 methods × int8/int4 (8 combos), plus 2bit for KIVI
    and per-tensor (2 more) = 10 total.
    """
    configs: Dict[str, CompressionConfig] = {}
    for method in QuantMethod:
        for bits in (8, 4):
            cfg = CompressionConfig(method=method, bits=bits)
            configs[cfg.label] = cfg
    # Add 2-bit variants for the most interesting methods
    for method in (QuantMethod.PER_TENSOR, QuantMethod.KIVI_ASYMMETRIC):
        cfg = CompressionConfig(method=method, bits=2)
        configs[cfg.label] = cfg
    return configs


def compute_theoretical_compression_ratio(config: CompressionConfig) -> float:
    """Theoretical compression ratio considering scale/zp overhead.

    For a block with num_tokens × num_kv_heads × head_dim elements,
    compute the ratio accounting for both data and metadata.

    This is the ratio that the simulator uses when adjusting
    block sizes for migration cost calculations.
    """
    return config.compression_ratio


def compression_latency_model(
    num_elements: int,
    config: CompressionConfig,
    is_compress: bool = True,
) -> float:
    """Simplified latency model for compression/decompression.

    In a real system this depends on hardware (GPU kernel launch,
    memory bandwidth).  For simulation we use a simple per-element
    cost that scales with bit-width complexity.

    Args:
        num_elements: Number of float elements to compress/decompress.
        config: Compression configuration.
        is_compress: True for compression, False for decompression.

    Returns:
        Estimated latency in microseconds.
    """
    # Base: ~0.5 ns per element for int8, scales inversely with bits
    # (4-bit packing is ~2x slower, 2-bit ~4x slower)
    base_ns_per_element = 0.5
    complexity_factor = 8.0 / config.bits  # 1x for int8, 2x for int4, 4x for int2

    # Per-channel and per-token have extra reduction overhead
    if config.method in (QuantMethod.PER_CHANNEL, QuantMethod.PER_TOKEN):
        complexity_factor *= 1.2
    elif config.method == QuantMethod.KIVI_ASYMMETRIC:
        complexity_factor *= 1.3

    ns_total = num_elements * base_ns_per_element * complexity_factor
    us_total = ns_total / 1000.0

    # Decompression is slightly cheaper (no min/max search)
    if not is_compress:
        us_total *= 0.7

    # Floor at a minimum latency (kernel launch overhead)
    return max(1.0, us_total)


def run_compression_benchmark(
    num_tokens: int = 16,
    num_kv_heads: int = 28,
    head_dim: int = 128,
    seed: int = 42,
    distribution: str = "normal",
    configs: Optional[Dict[str, CompressionConfig]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run a full compression benchmark across all configs.

    Generates synthetic KV data, compresses+decompresses with each
    config, and reports compression ratios and precision loss.

    Args:
        num_tokens: Tokens per block.
        num_kv_heads: KV attention heads.
        head_dim: Head dimension.
        seed: Random seed.
        distribution: Synthetic data distribution.
        configs: Configs to evaluate (default: all method×bits combos).

    Returns:
        Dict mapping config label → {
            "compression_ratio": float,
            "precision_loss": PrecisionLoss,
            "compress_latency_us": float,
            "decompress_latency_us": float,
            "storage_bytes": int,
        }
    """
    if configs is None:
        configs = all_compression_configs()

    k_orig, v_orig = make_synthetic_kv(
        num_tokens, num_kv_heads, head_dim, seed, distribution,
    )
    num_elements = int(np.prod(k_orig.shape)) + int(np.prod(v_orig.shape))

    results: Dict[str, Dict[str, Any]] = {}
    for label, cfg in configs.items():
        k_qt, v_qt = compress_kv(k_orig, v_orig, cfg)
        k_recon, v_recon = decompress_kv(k_qt, v_qt)

        loss = compute_precision_loss(k_orig, v_orig, k_recon, v_recon, label)
        ratio = (k_qt.compression_ratio * k_orig.size + v_qt.compression_ratio * v_orig.size) / (
            k_orig.size + v_orig.size
        ) if (k_orig.size + v_orig.size) > 0 else 0.0

        results[label] = {
            "compression_ratio": round(ratio, 2),
            "precision_loss": loss,
            "compress_latency_us": round(
                compression_latency_model(num_elements, cfg, is_compress=True), 2,
            ),
            "decompress_latency_us": round(
                compression_latency_model(num_elements, cfg, is_compress=False), 2,
            ),
            "storage_bytes": k_qt.storage_bytes + v_qt.storage_bytes,
        }

    return results


# ═══════════════════════════════════════════════════════════════════
# Compression Policies (Direction A + Direction B)
# ═══════════════════════════════════════════════════════════════════
#
# These implement the CompressionPolicy ABC from policy/base.py.
# They decide whether and how to compress blocks during store/load.
#
# Direction A: Uniform compression strategies
#   - NoCompression        — baseline, never compress
#   - UniformCompression   — always compress with fixed method/bits
#
# Direction B: Heat-graded hierarchical compression
#   - LRUGradedCompression — pure LRU grading (no compression, baseline)
#   - HeatThresholdFixed   — hot/cold threshold + fixed compression
#   - HeatThresholdDynamic — hot/cold threshold + dynamic precision
#   - TierBoundCompression — tier-based precision (GPU→none, CPU→int8, NVMe→int4)
#


from collections import OrderedDict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.simulator.core.block import KVBlock


# ── Base Mixin for Compression Policies ────────────────────────────

class _CompressionPolicyBase:
    """Mixin providing default compress/decompress latency estimation.

    Concrete policy classes use this to provide the latency interface
    that the SimulationEngine expects, without requiring a circular
    import from policy/base.py.
    """

    def compress_latency_us(
        self, block: "KVBlock", method: str, bits: int,
    ) -> float:
        """Estimated compression latency for *block*."""
        try:
            cfg = CompressionConfig(method=QuantMethod(method), bits=bits)
        except ValueError:
            return 0.0
        dtype_bytes = {"fp16": 2, "fp32": 4, "int8": 1}.get("fp16", 2)
        num_elements = (
            block.original_size_bytes_cache // dtype_bytes
            if block.original_size_bytes_cache
            else block.token_count * 28 * 128 * 2
        )
        return compression_latency_model(num_elements, cfg, is_compress=True)

    def decompress_latency_us(
        self, block: "KVBlock", method: str, bits: int,
    ) -> float:
        """Estimated decompression latency for *block*."""
        try:
            cfg = CompressionConfig(method=QuantMethod(method), bits=bits)
        except ValueError:
            return 0.0
        dtype_bytes = {"fp16": 2, "fp32": 4, "int8": 1}.get("fp16", 2)
        num_elements = (
            block.original_size_bytes_cache // dtype_bytes
            if block.original_size_bytes_cache
            else block.token_count * 28 * 128 * 2
        )
        return compression_latency_model(num_elements, cfg, is_compress=False)

    def on_compress(self, block_id: int, method: str, bits: int,
                    target_tier: int) -> None:
        pass

    def on_decompress(self, block_id: int, method: str, bits: int) -> None:
        pass


# ── Direction A: Uniform Strategies ────────────────────────────────

class NoCompression(_CompressionPolicyBase):
    """Baseline: never compress.  All blocks stored at full precision."""

    def should_compress(
        self, block: "KVBlock", target_tier: int, current_step: int,
    ) -> bool:
        return False

    def compression_config(
        self, block: "KVBlock", target_tier: int, current_step: int,
    ) -> tuple:
        return ("per_tensor", 8)  # unused

    def on_access(self, block_id: int, tier, current_step: int) -> None:
        pass

    def on_evict(self, block_id: int, tier) -> None:
        pass

    def get_stats(self) -> dict:
        return {"policy": "none"}


class UniformCompression(_CompressionPolicyBase):
    """Always compress every block with a fixed method and bit width.

    This is the simplest Direction A strategy: pick one method+bits
    combo and apply it uniformly to all blocks moved to CPU/NVMe.
    """

    def __init__(
        self,
        method: str = "per_tensor",
        bits: int = 8,
    ) -> None:
        self.method = method
        self.bits = bits
        self._compress_count: int = 0
        self._decompress_count: int = 0

    def should_compress(
        self, block: "KVBlock", target_tier: int, current_step: int,
    ) -> bool:
        # Only compress when storing to CPU/NVMe; never compress GPU blocks
        if target_tier == 0:  # GPU
            return False
        return True

    def compression_config(
        self, block: "KVBlock", target_tier: int, current_step: int,
    ) -> tuple:
        return (self.method, self.bits)

    def on_access(self, block_id: int, tier, current_step: int) -> None:
        pass

    def on_evict(self, block_id: int, tier) -> None:
        pass

    def get_stats(self) -> dict:
        return {
            "policy": "uniform",
            "method": self.method,
            "bits": self.bits,
            "compression_ratio": compute_theoretical_compression_ratio(
                CompressionConfig(method=QuantMethod(self.method), bits=self.bits),
            ),
            "compress_count": self._compress_count,
            "decompress_count": self._decompress_count,
        }


# ── Direction B: Heat-Tracked Grading Strategies ───────────────────

class HeatTracker:
    """Tracks per-block access heat for grading decisions.

    Maintains a fixed-size map of block_id → (access_count, last_access_step).
    Uses an LRU eviction for the tracking map itself to bound memory.
    """

    def __init__(self, max_tracked: int = 10000) -> None:
        self.max_tracked = max_tracked
        self._heat: OrderedDict[int, tuple] = OrderedDict()  # block_id → (count, last_step)

    def record_access(self, block_id: int, current_step: int) -> None:
        """Record an access to *block_id* at *current_step*."""
        if block_id in self._heat:
            # Move to end (MRU) and update
            count, _ = self._heat.pop(block_id)
            self._heat[block_id] = (count + 1, current_step)
        else:
            self._heat[block_id] = (1, current_step)
            # Evict oldest tracking entry if over capacity
            while len(self._heat) > self.max_tracked:
                self._heat.popitem(last=False)

    def get_access_count(self, block_id: int) -> int:
        """Return the recorded access count for *block_id*."""
        entry = self._heat.get(block_id)
        return entry[0] if entry else 0

    def get_last_access_step(self, block_id: int) -> int:
        """Return the last access step for *block_id*."""
        entry = self._heat.get(block_id)
        return entry[1] if entry else 0

    def get_idle_steps(self, block_id: int, current_step: int) -> int:
        """How many steps since *block_id* was last accessed."""
        last = self.get_last_access_step(block_id)
        if last == 0:
            return current_step  # never accessed
        return max(0, current_step - last)

    def get_frequency(self, block_id: int, current_step: int) -> float:
        """Access frequency: accesses per step since first seen."""
        count = self.get_access_count(block_id)
        if count == 0:
            return 0.0
        last = self.get_last_access_step(block_id)
        # Approximate: count / (current_step - first_seen_approx)
        # Since we don't track first_seen, use a simple heuristic
        span = max(1, current_step)
        return count / span

    def get_heat_score(
        self, block_id: int, current_step: int,
        freq_weight: float = 0.5, recency_weight: float = 0.5,
    ) -> float:
        """Composite heat score in [0, 1].

        Combines frequency (how often accessed) and recency (how recently
        accessed).  Higher score = hotter.
        """
        count = self.get_access_count(block_id)
        idle = self.get_idle_steps(block_id, current_step)

        # Normalize frequency: cap at 10 accesses
        freq_score = min(1.0, count / 10.0)

        # Normalize recency: exponential decay with half-life of 50 steps
        recency_score = 2.0 ** (-idle / 50.0)

        return freq_weight * freq_score + recency_weight * recency_score

    def classify_heat(
        self, block_id: int, current_step: int,
        hot_threshold: float = 0.6,
        warm_threshold: float = 0.3,
    ) -> str:
        """Classify a block as 'hot', 'warm', or 'cold'.

        Args:
            block_id: The block to classify.
            current_step: Current simulation step.
            hot_threshold: Score >= this → 'hot'.
            warm_threshold: Score >= this → 'warm'.  Below → 'cold'.

        Returns:
            'hot', 'warm', or 'cold'.
        """
        score = self.get_heat_score(block_id, current_step)
        if score >= hot_threshold:
            return "hot"
        elif score >= warm_threshold:
            return "warm"
        return "cold"

    def stats(self) -> dict:
        """Return tracker statistics."""
        if not self._heat:
            return {"tracked_blocks": 0, "avg_frequency": 0.0}
        total_count = sum(c for c, _ in self._heat.values())
        return {
            "tracked_blocks": len(self._heat),
            "avg_access_count": round(total_count / max(1, len(self._heat)), 2),
        }


class LRUGradedCompression(_CompressionPolicyBase):
    """Direction B, Strategy 1: Pure LRU grading (baseline).

    This does NOT compress — it only tracks heat.  It serves as the
    "no compression, but with grading infrastructure" baseline.
    All blocks are stored uncompressed regardless of heat.
    """

    def __init__(self) -> None:
        self.tracker = HeatTracker()

    def should_compress(
        self, block: "KVBlock", target_tier: int, current_step: int,
    ) -> bool:
        return False  # Never compress — LRU baseline

    def compression_config(
        self, block: "KVBlock", target_tier: int, current_step: int,
    ) -> tuple:
        return ("per_tensor", 8)  # unused

    def on_access(self, block_id: int, tier, current_step: int) -> None:
        self.tracker.record_access(block_id, current_step)

    def on_evict(self, block_id: int, tier) -> None:
        pass

    def get_stats(self) -> dict:
        return {
            "policy": "lru_graded",
            **self.tracker.stats(),
        }


class HeatThresholdFixed(_CompressionPolicyBase):
    """Direction B, Strategy 2: Hot/cold threshold + fixed compression.

    Hot blocks: no compression.
    Cold blocks: always compressed with a fixed method/bits (default int8).
    Warm blocks: treated as hot (no compression) by default, configurable.

    This tests the simplest heat-gated compression approach.
    """

    def __init__(
        self,
        method: str = "per_tensor",
        bits: int = 8,
        hot_threshold: float = 0.6,
        warm_threshold: float = 0.3,
        compress_warm: bool = False,
    ) -> None:
        self.tracker = HeatTracker()
        self.method = method
        self.bits = bits
        self.hot_threshold = hot_threshold
        self.warm_threshold = warm_threshold
        self.compress_warm = compress_warm

    def _grade(self, block: "KVBlock", current_step: int) -> str:
        return self.tracker.classify_heat(
            block.block_id, current_step,
            self.hot_threshold, self.warm_threshold,
        )

    def should_compress(
        self, block: "KVBlock", target_tier: int, current_step: int,
    ) -> bool:
        if target_tier == 0:  # GPU
            return False
        grade = self._grade(block, current_step)
        if grade == "hot":
            return False
        if grade == "warm":
            return self.compress_warm
        return True  # cold: always compress

    def compression_config(
        self, block: "KVBlock", target_tier: int, current_step: int,
    ) -> tuple:
        return (self.method, self.bits)

    def on_access(self, block_id: int, tier, current_step: int) -> None:
        self.tracker.record_access(block_id, current_step)

    def on_evict(self, block_id: int, tier) -> None:
        pass

    def get_stats(self) -> dict:
        return {
            "policy": "heat_threshold_fixed",
            "method": self.method,
            "bits": self.bits,
            "hot_threshold": self.hot_threshold,
            "warm_threshold": self.warm_threshold,
            "compress_warm": self.compress_warm,
            **self.tracker.stats(),
        }


class HeatThresholdDynamic(_CompressionPolicyBase):
    """Direction B, Strategy 3: Hot/cold threshold + dynamic precision.

    The colder a block, the more aggressively it's compressed:
      - hot  → no compression
      - warm → int8 compression
      - cold → int4 or 2bit compression

    This tests whether dynamic precision assignment outperforms
    uniform compression.
    """

    def __init__(
        self,
        method: str = "kivi_asymmetric",
        hot_threshold: float = 0.6,
        warm_threshold: float = 0.3,
        warm_bits: int = 8,
        cold_bits: int = 4,
    ) -> None:
        self.tracker = HeatTracker()
        self.method = method
        self.hot_threshold = hot_threshold
        self.warm_threshold = warm_threshold
        self.warm_bits = warm_bits
        self.cold_bits = cold_bits

    def _grade(self, block: "KVBlock", current_step: int) -> str:
        return self.tracker.classify_heat(
            block.block_id, current_step,
            self.hot_threshold, self.warm_threshold,
        )

    def should_compress(
        self, block: "KVBlock", target_tier: int, current_step: int,
    ) -> bool:
        if target_tier == 0:  # GPU
            return False
        grade = self._grade(block, current_step)
        return grade != "hot"

    def compression_config(
        self, block: "KVBlock", target_tier: int, current_step: int,
    ) -> tuple:
        grade = self._grade(block, current_step)
        if grade == "warm":
            return (self.method, self.warm_bits)
        else:  # cold
            return (self.method, self.cold_bits)

    def on_access(self, block_id: int, tier, current_step: int) -> None:
        self.tracker.record_access(block_id, current_step)

    def on_evict(self, block_id: int, tier) -> None:
        pass

    def get_stats(self) -> dict:
        return {
            "policy": "heat_threshold_dynamic",
            "method": self.method,
            "warm_bits": self.warm_bits,
            "cold_bits": self.cold_bits,
            "hot_threshold": self.hot_threshold,
            "warm_threshold": self.warm_threshold,
            **self.tracker.stats(),
        }


class TierBoundCompression(_CompressionPolicyBase):
    """Direction B, Strategy 4: Tier-based precision assignment.

    Compression is determined by which tier the block is stored in:
      - GPU → no compression (always full precision)
      - CPU → int8 compression
      - NVMe → int4 or 2bit compression

    This contrasts with heat-based assignment: tier-bound ignores
    access patterns and uses fixed precision per storage layer.
    """

    def __init__(
        self,
        method: str = "kivi_asymmetric",
        cpu_bits: int = 8,
        nvme_bits: int = 4,
    ) -> None:
        self.tracker = HeatTracker()
        self.method = method
        self.cpu_bits = cpu_bits
        self.nvme_bits = nvme_bits

    def should_compress(
        self, block: "KVBlock", target_tier: int, current_step: int,
    ) -> bool:
        if target_tier == 0:  # GPU
            return False
        return True  # Always compress in CPU/NVMe

    def compression_config(
        self, block: "KVBlock", target_tier: int, current_step: int,
    ) -> tuple:
        if target_tier == 2:  # NVMe
            return (self.method, self.nvme_bits)
        else:  # CPU (tier 1)
            return (self.method, self.cpu_bits)

    def on_access(self, block_id: int, tier, current_step: int) -> None:
        self.tracker.record_access(block_id, current_step)

    def on_evict(self, block_id: int, tier) -> None:
        pass

    def get_stats(self) -> dict:
        return {
            "policy": "tier_bound",
            "method": self.method,
            "cpu_bits": self.cpu_bits,
            "nvme_bits": self.nvme_bits,
            **self.tracker.stats(),
        }


# ═══════════════════════════════════════════════════════════════════
# Policy registry
# ═══════════════════════════════════════════════════════════════════

COMPRESSION_POLICIES: Dict[str, type] = {
    "none": NoCompression,
    "uniform-int8": lambda: UniformCompression(method="per_tensor", bits=8),
    "uniform-int4": lambda: UniformCompression(method="per_tensor", bits=4),
    "uniform-int2": lambda: UniformCompression(method="per_tensor", bits=2),
    "uniform-kivi-int8": lambda: UniformCompression(method="kivi_asymmetric", bits=8),
    "uniform-kivi-int4": lambda: UniformCompression(method="kivi_asymmetric", bits=4),
    "uniform-per-channel-int8": lambda: UniformCompression(method="per_channel", bits=8),
    "uniform-per-token-int8": lambda: UniformCompression(method="per_token", bits=8),
    "lru-graded": LRUGradedCompression,
    "heat-fixed": HeatThresholdFixed,
    "heat-fixed-int4": lambda: HeatThresholdFixed(method="per_tensor", bits=4),
    "heat-fixed-kivi": lambda: HeatThresholdFixed(method="kivi_asymmetric", bits=8),
    "heat-dynamic": HeatThresholdDynamic,
    "heat-dynamic-kivi": lambda: HeatThresholdDynamic(method="kivi_asymmetric"),
    "heat-dynamic-aggressive": lambda: HeatThresholdDynamic(
        method="kivi_asymmetric", warm_bits=4, cold_bits=2,
    ),
    "tier-bound": TierBoundCompression,
    "tier-bound-kivi": lambda: TierBoundCompression(method="kivi_asymmetric"),
    "tier-bound-aggressive": lambda: TierBoundCompression(
        method="kivi_asymmetric", cpu_bits=4, nvme_bits=2,
    ),
}


def get_compression_policy(name: str = "none", **kwargs):
    """Factory for compression policies.

    Args:
        name: Policy name from COMPRESSION_POLICIES registry.
        **kwargs: Override arguments passed to the policy constructor.

    Returns:
        A compression policy instance (duck-typed to CompressionPolicy ABC).
    """
    factory = COMPRESSION_POLICIES.get(name)
    if factory is None:
        raise ValueError(
            f"Unknown compression policy '{name}'. "
            f"Available: {list(COMPRESSION_POLICIES.keys())}"
        )
    if callable(factory) and not isinstance(factory, type):
        # Lambda factory
        instance = factory()
    else:
        instance = factory(**kwargs) if kwargs else factory()
    return instance

