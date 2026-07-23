"""Cosine similarity tools for KV cache compression quality measurement.

Provides per-token cosine similarity, aggregate statistics, and the
SAFE / MARGINAL / UNSAFE classification used in the simulator.
"""

from __future__ import annotations

from typing import Dict, List, Optional

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    _HAS_TORCH = False


def _require_torch():
    if not _HAS_TORCH:
        raise ImportError(
            "src.saver.compression.quality requires PyTorch for tensor "
            "operations.  The safety_classify() function can be used "
            "without torch (pass cos_sim values directly)."
        )


# ═══════════════════════════════════════════════════════════════════════
# Cosine similarity
# ═══════════════════════════════════════════════════════════════════════


def cosine_sim_per_token(
    original: "torch.Tensor",
    reconstructed: "torch.Tensor",
) -> List[float]:
    """Compute cosine similarity per token (first axis).

    Args:
        original: Float tensor, shape ``(N, ...)`` where N = num_tokens.
        reconstructed: Same shape as *original*.

    Returns:
        List of N cosine similarity values, one per token.
    """
    _require_torch()
    o = original.float().reshape(original.shape[0], -1)
    r = reconstructed.float().reshape(reconstructed.shape[0], -1)

    o_norm = torch.nn.functional.normalize(o, dim=1)
    r_norm = torch.nn.functional.normalize(r, dim=1)

    cos = (o_norm * r_norm).sum(dim=1)  # dot product after normalize = cos_sim
    return cos.tolist()


def cosine_sim_stats(
    k_orig: "torch.Tensor",
    v_orig: "torch.Tensor",
    k_recon: "torch.Tensor",
    v_recon: "torch.Tensor",
) -> Dict[str, float]:
    """Compute aggregate cosine similarity statistics for K and V.

    Args:
        k_orig, v_orig: Original float tensors, ``(N, H, D)``.
        k_recon, v_recon: Reconstructed tensors, same shapes.

    Returns:
        Dict with keys:
          ``k_cos_mean``, ``k_cos_min``, ``k_cos_max``, ``k_cos_std``,
          ``v_cos_mean``, ``v_cos_min``, ``v_cos_max``, ``v_cos_std``,
          ``combined_cos_mean`` (average of k_cos_mean and v_cos_mean).
    """
    _require_torch()
    k_cos = cosine_sim_per_token(k_orig, k_recon)
    v_cos = cosine_sim_per_token(v_orig, v_recon)

    k_t = torch.tensor(k_cos, dtype=torch.float32)
    v_t = torch.tensor(v_cos, dtype=torch.float32)

    return {
        "k_cos_mean": float(k_t.mean()),
        "k_cos_min": float(k_t.min()),
        "k_cos_max": float(k_t.max()),
        "k_cos_std": float(k_t.std()),
        "v_cos_mean": float(v_t.mean()),
        "v_cos_min": float(v_t.min()),
        "v_cos_max": float(v_t.max()),
        "v_cos_std": float(v_t.std()),
        "combined_cos_mean": float((k_t.mean() + v_t.mean()) / 2.0),
    }


# ═══════════════════════════════════════════════════════════════════════
# Safety classification (matching simulator thresholds)
# ═══════════════════════════════════════════════════════════════════════

SAFETY_SAFE = "SAFE"
SAFETY_MARGINAL = "MARGINAL"
SAFETY_UNSAFE = "UNSAFE"


def safety_classify(
    k_cos_mean: float,
    v_cos_mean: float,
    safe_threshold: float = 0.995,
    marginal_threshold: float = 0.95,
) -> str:
    """Classify compression safety based on cosine similarity.

    Thresholds are used by the focused codec microbenchmark in
    ``experiments/bench_compression_speed.py``::

        SAFE     — avg(K_cos, V_cos) > 0.995
        MARGINAL — avg(K_cos, V_cos) > 0.95
        UNSAFE   — avg(K_cos, V_cos) ≤ 0.95

    Args:
        k_cos_mean: Mean cosine similarity for K across all tokens.
        v_cos_mean: Mean cosine similarity for V across all tokens.
        safe_threshold: Upper threshold for SAFE classification.
        marginal_threshold: Lower threshold for MARGINAL classification.

    Returns:
        ``"SAFE"``, ``"MARGINAL"``, or ``"UNSAFE"``.
    """
    avg = (k_cos_mean + v_cos_mean) / 2.0
    if avg > safe_threshold:
        return SAFETY_SAFE
    elif avg > marginal_threshold:
        return SAFETY_MARGINAL
    else:
        return SAFETY_UNSAFE


# ═══════════════════════════════════════════════════════════════════════
# Utilities for per-position analysis
# ═══════════════════════════════════════════════════════════════════════


def cosine_sim_by_position(
    original: "torch.Tensor",
    reconstructed: "torch.Tensor",
    position_boundaries: List[tuple],
) -> Dict[str, float]:
    """Compute mean cosine sim split by token position groups."""
    _require_torch()
    all_cos = cosine_sim_per_token(original, reconstructed)
    result = {}
    for label, start, end in position_boundaries:
        start = max(0, start)
        end = min(len(all_cos), end)
        if start < end:
            result[label] = float(torch.tensor(all_cos[start:end]).mean())
        else:
            result[label] = 1.0  # no tokens in group
    return result


def mse_stats(
    original: "torch.Tensor",
    reconstructed: "torch.Tensor",
) -> Dict[str, float]:
    """Compute MSE and MAE between original and reconstructed."""
    _require_torch()
    diff = original.float() - reconstructed.float()
    return {
        "mse": float((diff ** 2).mean()),
        "mae": float(diff.abs().mean()),
        "max_abs_error": float(diff.abs().max()),
    }
