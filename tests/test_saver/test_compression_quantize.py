"""Focused regressions for the offline PyTorch KV quantisation engine.

Keep one representative scenario for each quantisation path and safety
feature.  Detailed benchmark sweeps belong to the offline precision tools,
not the unit-test collection.
"""

from __future__ import annotations

import pytest

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

pytestmark = pytest.mark.skipif(not _HAS_TORCH, reason="requires torch")

from src.saver.compression.quantize import (
    CompressionConfig,
    QuantMethod,
    compress_kv,
    compress_tensor,
    decompress_kv,
    decompress_tensor,
)
from src.saver.compression.quality import (
    SAFETY_MARGINAL,
    SAFETY_SAFE,
    SAFETY_UNSAFE,
    cosine_sim_by_position,
    cosine_sim_per_token,
    cosine_sim_stats,
    mse_stats,
    safety_classify,
)


def _make_tensor(
    num_tokens: int = 16,
    num_kv_heads: int = 12,
    head_dim: int = 128,
    distribution: str = "normal",
    seed: int = 42,
):
    """Generate deterministic tensors with the shapes used by KV cache tests."""
    torch.manual_seed(seed)
    shape = (num_tokens, num_kv_heads, head_dim)
    if distribution == "normal":
        tensor = torch.randn(shape) * 0.5
    elif distribution == "outlier":
        tensor = torch.randn(shape) * 0.5
        tensor[:, :, torch.randperm(head_dim)[: max(1, head_dim // 20)]] *= 5.0
    else:
        raise ValueError(f"unknown distribution: {distribution}")
    return tensor + torch.randn(1, num_kv_heads, head_dim) * 0.1


def _mean_cosine(original, reconstructed) -> float:
    scores = cosine_sim_per_token(original, reconstructed)
    return sum(scores) / len(scores)


def test_per_tensor_int8_roundtrip_preserves_shape_metadata_and_quality():
    tensor = _make_tensor()
    quantized = compress_tensor(tensor, method="per_tensor", bits=8)
    reconstructed = decompress_tensor(quantized)

    assert reconstructed.shape == tensor.shape
    assert quantized.data.dtype == torch.uint8
    assert quantized.compression_ratio > 1.9
    assert _mean_cosine(tensor, reconstructed) > 0.999
    assert mse_stats(tensor, reconstructed)["mae"] < 0.01


def test_per_tensor_int4_uses_packed_storage_with_acceptable_quality():
    tensor = _make_tensor()
    quantized = compress_tensor(tensor, method="per_tensor", bits=4)
    reconstructed = decompress_tensor(quantized)

    assert quantized.data.numel() == (tensor.numel() + 1) // 2
    assert quantized.compression_ratio > 3.8
    assert _mean_cosine(tensor, reconstructed) > 0.97


def test_symmetric_per_tensor_omits_zero_point_without_quality_regression():
    tensor = _make_tensor()
    asymmetric = decompress_tensor(compress_tensor(tensor, method="per_tensor", bits=8))
    symmetric_qt = compress_tensor(tensor, method="per_tensor", bits=8, symmetric=True)
    symmetric = decompress_tensor(symmetric_qt)

    assert symmetric_qt.zero_point is None
    assert abs(_mean_cosine(tensor, asymmetric) - _mean_cosine(tensor, symmetric)) < 0.001


def test_per_channel_outlier_regression_keeps_known_quality_floor():
    tensor = _make_tensor(distribution="outlier")
    reconstructed = decompress_tensor(
        compress_tensor(tensor, method="per_channel", bits=8)
    )
    assert _mean_cosine(tensor, reconstructed) > 0.75


def test_per_channel_normal_input_keeps_its_higher_quality_floor():
    tensor = _make_tensor()
    reconstructed = decompress_tensor(
        compress_tensor(tensor, method="per_channel", bits=8)
    )
    assert _mean_cosine(tensor, reconstructed) > 0.94


def test_per_token_v_path_has_high_quality():
    tensor = _make_tensor(seed=99)
    reconstructed = decompress_tensor(compress_tensor(tensor, method="per_token", bits=8))
    assert _mean_cosine(tensor, reconstructed) > 0.999


def test_kivi_routes_k_and_v_through_their_respective_paths():
    key = _make_tensor(distribution="outlier")
    value = _make_tensor(distribution="outlier", seed=99)
    config = CompressionConfig(method=QuantMethod.KIVI_ASYMMETRIC, bits=8)
    key_qt, value_qt = compress_kv(key, value, config)
    key_reconstructed, value_reconstructed = decompress_kv(key_qt, value_qt)

    assert key_reconstructed.shape == key.shape
    assert value_reconstructed.shape == value.shape
    assert _mean_cosine(key, key_reconstructed) > 0.75
    assert _mean_cosine(value, value_reconstructed) > 0.999


def test_quality_stats_and_safety_classification_cover_all_decisions():
    tensor = _make_tensor()
    reconstructed = decompress_tensor(compress_tensor(tensor, method="per_tensor", bits=8))
    stats = cosine_sim_stats(tensor, tensor, reconstructed, reconstructed)

    assert stats["k_cos_mean"] > 0.999
    assert safety_classify(0.9999, 0.9999) == SAFETY_SAFE
    assert safety_classify(0.996, 0.996) == SAFETY_SAFE
    assert safety_classify(0.98, 0.97) == SAFETY_MARGINAL
    assert safety_classify(0.94, 0.93) == SAFETY_UNSAFE
    assert safety_classify(0.92, 0.999) == SAFETY_MARGINAL


def test_position_quality_includes_empty_ranges():
    tensor = _make_tensor(num_tokens=128)
    reconstructed = decompress_tensor(compress_tensor(tensor, method="per_tensor", bits=8))
    by_position = cosine_sim_by_position(
        tensor,
        reconstructed,
        [("prefix", 0, 32), ("body", 32, 96), ("decode", 96, 128), ("empty", 200, 300)],
    )

    assert all(by_position[name] > 0.99 for name in ("prefix", "body", "decode"))
    assert by_position["empty"] == 1.0


def test_config_validates_input_and_exposes_requested_metadata():
    config = CompressionConfig(
        method="per_channel", bits=4, symmetric=True,
        seq_group_size=128, residual_channels=8,
    )

    assert {"4bit", "sym", "seqsg128", "res8"} <= set(config.label.split("_"))
    with pytest.raises(ValueError):
        CompressionConfig(bits=3)
    with pytest.raises(ValueError):
        CompressionConfig(seq_group_size=0)
    with pytest.raises(ValueError):
        CompressionConfig(residual_channels=-1)


def test_seq_group_quantization_tracks_group_metadata_and_quality():
    tensor = _make_tensor(num_tokens=256, num_kv_heads=8)
    quantized = compress_tensor(
        tensor, method="per_channel", bits=8, seq_group_size=128
    )
    reconstructed = decompress_tensor(quantized)

    assert reconstructed.shape == tensor.shape
    assert quantized.seq_group_size == 128
    assert quantized.scale.shape[0] == 256
    assert quantized.scale.dtype == torch.float32
    assert _mean_cosine(tensor, reconstructed) > 0.95


def test_seq_group_symmetric_int4_remains_usable():
    tensor = _make_tensor(num_tokens=256, num_kv_heads=8)
    reconstructed = decompress_tensor(
        compress_tensor(
            tensor, method="per_channel", bits=4, seq_group_size=128, symmetric=True
        )
    )
    assert _mean_cosine(tensor, reconstructed) > 0.90


def test_residual_channels_are_exact_and_counted_in_storage():
    tensor = _make_tensor(num_tokens=64, num_kv_heads=8).half()
    quantized = compress_tensor(
        tensor, method="per_channel", bits=4, residual_channels=8
    )
    reconstructed = decompress_tensor(quantized)

    assert quantized.original_shape[-1] == 120
    assert quantized.residual_data is not None
    assert quantized.residual_data.shape == (64, 8, 8)
    assert torch.equal(tensor[:, :, :8], reconstructed[:, :, :8])
    assert quantized.compression_ratio > 0.5


def test_residual_channels_combine_with_sequence_grouping():
    tensor = _make_tensor(num_tokens=256, distribution="outlier").half()
    quantized = compress_tensor(
        tensor, method="per_channel", bits=8, residual_channels=8, seq_group_size=128
    )
    reconstructed = decompress_tensor(quantized)

    assert reconstructed.shape == tensor.shape
    assert (quantized.residual_channels, quantized.seq_group_size) == (8, 128)
    assert torch.equal(tensor[:, :, :8], reconstructed[:, :, :8])


def test_kivi_applies_residual_channels_to_key_only():
    key = _make_tensor(num_tokens=64, distribution="outlier").half()
    value = _make_tensor(num_tokens=64, distribution="outlier", seed=99).half()
    config = CompressionConfig(
        method="kivi_asymmetric", bits=8, residual_channels=8, seq_group_size=128
    )
    key_qt, value_qt = compress_kv(key, value, config)
    key_reconstructed, value_reconstructed = decompress_kv(key_qt, value_qt)

    assert key_reconstructed.shape == key.shape
    assert value_reconstructed.shape == value.shape
    assert key_qt.residual_data is not None
    assert value_qt.residual_channels == 0
    assert value_qt.residual_data is None
