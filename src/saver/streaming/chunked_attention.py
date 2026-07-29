"""Chunked Exact Attention — online softmax merge over KV chunks.

For active KV streaming, the full KV sequence (GPU persistent + CPU overflow)
is too large to fit on GPU at once.  This module processes KV in chunks and
merges partial attention results via online softmax, producing output that is
**numerically identical** to computing attention over the entire KV sequence.

Algorithm
---------
Each KV chunk is attended independently, producing per-head log-sumexp (LSE)
and partial output.  Chunks are merged via:

    lse_new  = logaddexp(lse_accum, lse_chunk)
    w_accum  = exp(lse_accum - lse_new)
    w_chunk  = exp(lse_chunk  - lse_new)
    out_new  = w_accum * out_accum + w_chunk * out_chunk

All operations are per-head, maintaining correct per-head softmax normalisers.
"""

from __future__ import annotations

import logging
from typing import Callable

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# 256 tokens × 8 KV heads × 128 dim × 2 bytes × 2 (K+V) ≈ 1 MB per chunk.
DEFAULT_CHUNK_SIZE = 256


def online_softmax_merge(
    out_accum: torch.Tensor,
    lse_accum: torch.Tensor,
    chunk_out: torch.Tensor,
    chunk_lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge one chunk into the running per-head accumulator.

    Shapes (per-head, per-query):
        out:     ``[num_heads, num_queries, head_size]``
        lse:     ``[num_heads, num_queries, 1]``
    """
    lse_new = torch.logaddexp(lse_accum, chunk_lse)   # [H, T_q, 1]

    w_accum = torch.exp(lse_accum - lse_new)
    w_chunk = torch.exp(chunk_lse - lse_new)

    out_merged = out_accum * w_accum + chunk_out * w_chunk
    return out_merged, lse_new


def partial_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    num_queries_per_kv: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention over one KV chunk: per-head output and logsumexp.

    Args:
        query: ``[num_queries, num_heads, head_size]``
        key:   ``[chunk_size, num_kv_heads, head_size]``
        value: ``[chunk_size, num_kv_heads, head_size]``

    Returns:
        output: ``[num_heads, num_queries, head_size]`` (per-head, unflattened)
        lse:    ``[num_heads, num_queries, 1]`` (per-head logsumexp)
    """
    num_heads = query.shape[1]
    head_size = query.shape[2]

    # Expand K/V for GQA: repeat_interleave along head dim.
    # SDPA format: [batch, heads, seq_len, dim]
    q_4d = query.unsqueeze(0).transpose(1, 2)          # [1, H, T_q, hd]

    k_4d = key.unsqueeze(0).transpose(1, 2)            # [1, kv, T_k, hd]
    v_4d = value.unsqueeze(0).transpose(1, 2)          # [1, kv, T_k, hd]
    if num_queries_per_kv > 1:
        k_4d = k_4d.repeat_interleave(num_queries_per_kv, dim=1)
        v_4d = v_4d.repeat_interleave(num_queries_per_kv, dim=1)
    # k_4d, v_4d: [1, H, T_k, hd]

    # Scores: [1, H, T_q, T_k]
    scores = torch.matmul(q_4d, k_4d.transpose(-2, -1)) * scale

    # Per-head logsumexp: [1, H, T_q, 1]
    lse = torch.logsumexp(scores, dim=-1, keepdim=True)

    # Softmax: [1, H, T_q, T_k]
    P = torch.exp(scores - lse)

    # Output: [1, H, T_q, hd]
    out = torch.matmul(P, v_4d)

    # Strip batch dim.
    out_h = out.squeeze(0)      # [H, T_q, hd]
    lse_h = lse.squeeze(0)      # [H, T_q, 1]

    return out_h, lse_h


def chunked_attention(
    query: torch.Tensor,
    get_chunk: Callable[[int, int], tuple[torch.Tensor, torch.Tensor]],
    num_kv_tokens: int,
    scale: float,
    num_queries_per_kv: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> torch.Tensor:
    """Exact full attention via online softmax merge over chunks.

    Args:
        query: ``[num_queries, num_heads, head_size]``
        get_chunk: ``(start, end) → (k, v)`` each ``[end-start, kv_heads, hd]``.
        num_kv_tokens: total K/V length.
        scale: ``1 / sqrt(head_size)``.
        num_queries_per_kv: GQA ratio.
        chunk_size: max tokens per chunk.

    Returns:
        output: ``[num_queries, num_heads * head_size]``
    """
    num_queries = query.shape[0]
    num_heads = query.shape[1]
    head_size = query.shape[2]
    device = query.device
    dtype = query.dtype

    # Per-head accumulator.
    out_accum = torch.zeros(num_heads, num_queries, head_size, device=device, dtype=dtype)
    lse_accum = torch.full((num_heads, num_queries, 1), float("-inf"), device=device, dtype=dtype)

    processed = 0
    while processed < num_kv_tokens:
        start = processed
        end = min(processed + chunk_size, num_kv_tokens)

        k_chunk, v_chunk = get_chunk(start, end)

        chunk_out, chunk_lse = partial_attention(
            query, k_chunk, v_chunk, scale, num_queries_per_kv,
        )

        out_accum, lse_accum = online_softmax_merge(
            out_accum, lse_accum, chunk_out, chunk_lse,
        )

        processed = end

    # Flatten per-head → standard format: [T_q, H * hd]
    output = out_accum.permute(1, 0, 2).reshape(num_queries, num_heads * head_size)
    return output


@torch.no_grad()
def verify_chunked_correctness(
    query: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    scale: float,
    num_queries_per_kv: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Compare chunked vs full SDPA attention.  Returns (full_out, chunked_out, max_err)."""
    q_4d = query.unsqueeze(0).transpose(1, 2)   # [1, H, T_q, hd]
    k_4d = k_full.unsqueeze(0).transpose(1, 2)  # [1, kv, T_k, hd]
    v_4d = v_full.unsqueeze(0).transpose(1, 2)  # [1, kv, T_k, hd]
    if num_queries_per_kv > 1:
        k_4d = k_4d.repeat_interleave(num_queries_per_kv, dim=1)
        v_4d = v_4d.repeat_interleave(num_queries_per_kv, dim=1)

    full_out = F.scaled_dot_product_attention(
        q_4d, k_4d, v_4d, scale=scale, is_causal=False,
    )
    full_out_flat = full_out.squeeze(0).transpose(0, 1).reshape(query.shape[0], -1)

    def all_at_once(start, end):
        return k_full[start:end], v_full[start:end]

    chunked_out = chunked_attention(
        query, all_at_once, k_full.shape[0], scale, num_queries_per_kv,
        chunk_size=chunk_size,
    )

    max_err = (full_out_flat - chunked_out).abs().max().item()
    return full_out_flat, chunked_out, max_err
