import math
from pathlib import Path

import pytest
import torch

from vllm.v1.attention.ops.triton_unified_attention import (
    reduce_segments,
    unified_attention,
)
from vllm.v1.kv_cache_interface import KVQuantMode
from vllm.v1.kv_offload.cpu import gpu_worker as cpu_gpu_worker


NUM_QUERY_HEADS = 32
NUM_KV_HEADS = 8
HEAD_SIZE = 128
BLOCK_SIZE = 16
NUM_PARTIALS = 4


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_cpu_attention_matches_triton_per_token_head_semantics() -> None:
    torch.manual_seed(17)
    num_blocks = 192
    num_layers = 3
    layer_index = 1
    query = torch.randn(
        (1, NUM_QUERY_HEADS, HEAD_SIZE), device="cuda", dtype=torch.bfloat16
    )
    key, value, key_scales, value_scales = _make_qwen_cache(num_blocks)
    entry_bytes = HEAD_SIZE + 4
    layer_bytes = 2 * BLOCK_SIZE * entry_bytes
    head_stride = num_layers * layer_bytes
    block_stride = NUM_KV_HEADS * head_stride
    payload = torch.zeros((num_blocks, block_stride), dtype=torch.int8)
    payload_bytes = payload.view(torch.uint8)
    for head in range(NUM_KV_HEADS):
        layer_offset = head * head_stride + layer_index * layer_bytes
        for plane, (data, scales) in enumerate(
            ((key, key_scales), (value, value_scales))
        ):
            plane_offset = layer_offset + plane * BLOCK_SIZE * entry_bytes
            payload_bytes.as_strided(
                (num_blocks, BLOCK_SIZE, HEAD_SIZE),
                (block_stride, entry_bytes, 1),
                plane_offset,
            ).copy_(data[:, :, head].cpu().view(torch.uint8))
            payload_bytes.as_strided(
                (num_blocks, BLOCK_SIZE, 4),
                (block_stride, entry_bytes, 1),
                plane_offset + HEAD_SIZE,
            ).copy_(
                scales[:, :, head]
                .cpu()
                .contiguous()
                .view(torch.uint8)
                .reshape(num_blocks, BLOCK_SIZE, 4)
            )

    library = (
        Path(cpu_gpu_worker.__file__).with_name("active_kv_cpu_attention")
        / "build"
        / "libactive_kv_cpu_attention.so"
    )
    torch.ops.load_library(str(library))
    cpu_output = torch.empty((1, NUM_QUERY_HEADS, HEAD_SIZE), dtype=torch.float32)
    cpu_lse = torch.empty((NUM_QUERY_HEADS, 1), dtype=torch.float32)
    torch.ops.active_kv_cpu_attention.attention(
        query.cpu(),
        payload,
        torch.arange(num_blocks, dtype=torch.int32),
        num_blocks,
        block_stride,
        layer_index * layer_bytes,
        head_stride,
        cpu_output,
        cpu_lse,
        torch.empty((NUM_QUERY_HEADS, HEAD_SIZE), dtype=torch.float32),
        torch.empty((12, 16 * BLOCK_SIZE, NUM_QUERY_HEADS), dtype=torch.float32),
        torch.empty((12, NUM_QUERY_HEADS, HEAD_SIZE), dtype=torch.float32),
        torch.empty((12, NUM_QUERY_HEADS), dtype=torch.float32),
    )
    gpu_output, _, gpu_max, gpu_expsum = _run_attention(
        query,
        key,
        value,
        key_scales,
        value_scales,
        num_blocks * BLOCK_SIZE,
        past_only=True,
        defer_segment_reduce=False,
        num_segments=16,
    )
    global_max = gpu_max.max(dim=-1).values
    gpu_lse = global_max + (
        (gpu_max - global_max[..., None]).exp() * gpu_expsum
    ).sum(dim=-1).log()

    output_error = (cpu_output - gpu_output.cpu().float()).abs()
    lse_error = (cpu_lse[:, 0] - gpu_lse[0].cpu()).abs()
    assert output_error.max().item() <= 2e-3
    assert output_error.mean().item() <= 2e-4
    assert lse_error.max().item() <= 2e-5


def _quantize_per_token_head(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    scales = x.float().abs().amax(dim=-1).clamp_min(1e-6) / fp8_max
    quantized = (x.float() / scales[..., None]).clamp(-fp8_max, fp8_max)
    return quantized.to(torch.float8_e4m3fn), scales.float()


def _make_qwen_cache(
    num_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    shape = (num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE)
    key = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.25
    value = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.25
    key_cache, key_scales = _quantize_per_token_head(key)
    value_cache, value_scales = _quantize_per_token_head(value)
    return key_cache, value_cache, key_scales, value_scales


def _run_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    seq_len: int,
    *,
    past_only: bool,
    defer_segment_reduce: bool,
    num_segments: int = 1,
    ordered_softmax_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | None = None,
    ordered_softmax_stage: int = 0,
    segment_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ordered_segment_global_seq_len: int = 0,
    ordered_segment_chunk_start: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    query_len = query.shape[0]
    output = torch.empty_like(query)
    if segment_state is None:
        segment_output = torch.empty(
            query_len,
            NUM_QUERY_HEADS,
            num_segments,
            HEAD_SIZE,
            dtype=torch.float32,
            device="cuda",
        )
        segment_max = torch.empty(
            query_len,
            NUM_QUERY_HEADS,
            num_segments,
            dtype=torch.float32,
            device="cuda",
        )
        segment_expsum = torch.empty_like(segment_max)
    else:
        segment_output, segment_max, segment_expsum = segment_state
    cu_seqlens_q = torch.tensor([0, query_len], dtype=torch.int32, device="cuda")
    seqused_k = torch.tensor([seq_len], dtype=torch.int32, device="cuda")
    block_table = torch.arange(
        math.ceil(seq_len / BLOCK_SIZE), dtype=torch.int32, device="cuda"
    )[None, :]
    one = torch.ones(1, dtype=torch.float32, device="cuda")

    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=query_len,
        seqused_k=seqused_k,
        max_seqlen_k=seq_len,
        softmax_scale=HEAD_SIZE**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table,
        softcap=0.0,
        q_descale=one,
        k_descale=one,
        v_descale=one,
        seq_threshold_3D=32,
        num_par_softmax_segments=num_segments,
        softmax_segm_output=segment_output,
        softmax_segm_max=segment_max,
        softmax_segm_expsum=segment_expsum,
        kv_quant_mode=KVQuantMode.FP8_PER_TOKEN_HEAD,
        k_scale_cache=key_scales,
        v_scale_cache=value_scales,
        past_only=past_only,
        defer_segment_reduce=defer_segment_reduce,
        ordered_softmax_state=ordered_softmax_state,
        ordered_softmax_stage=ordered_softmax_stage,
        ordered_segment_global_seq_len=ordered_segment_global_seq_len,
        ordered_segment_chunk_start=ordered_segment_chunk_start,
    )
    return output, segment_output, segment_max, segment_expsum


def _reduce_partials(
    partials: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    query_len: int,
    full_seq_len: int,
) -> torch.Tensor:
    segment_output = torch.cat([partial[0] for partial in partials], dim=2)
    segment_max = torch.cat([partial[1] for partial in partials], dim=2)
    segment_expsum = torch.cat([partial[2] for partial in partials], dim=2)
    output = torch.empty(
        query_len,
        NUM_QUERY_HEADS,
        HEAD_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    cu_seqlens_q = torch.tensor([0, query_len], dtype=torch.int32, device="cuda")
    seqused_k = torch.tensor([full_seq_len], dtype=torch.int32, device="cuda")
    one = torch.ones(1, dtype=torch.float32, device="cuda")

    reduce_segments[(query_len, NUM_QUERY_HEADS)](
        output_ptr=output,
        segm_output_ptr=segment_output,
        segm_max_ptr=segment_max,
        segm_expsum_ptr=segment_expsum,
        seq_lens_ptr=seqused_k,
        num_seqs=1,
        num_query_heads=NUM_QUERY_HEADS,
        out_scale_inv=one,
        output_stride_0=output.stride(0),
        output_stride_1=output.stride(1),
        block_table_stride=math.ceil(full_seq_len / BLOCK_SIZE),
        TILE_SIZE=16,
        HEAD_SIZE=HEAD_SIZE,
        HEAD_SIZE_PADDED=HEAD_SIZE,
        query_start_len_ptr=cu_seqlens_q,
        BLOCK_Q=4,
        NUM_SEGMENTS_PER_SEQ=NUM_PARTIALS,
        USE_FP8=False,
    )
    return output


def _assert_streaming_error(streamed: torch.Tensor, dense: torch.Tensor) -> None:
    error = (streamed.float() - dense.float()).abs()
    assert error.max().item() <= 2e-2
    assert error.mean().item() <= 2e-3


def _run_streamed(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    external_blocks: tuple[int, ...],
    local_blocks: int,
    local_seq_len: int,
) -> torch.Tensor:
    block_starts = tuple(
        sum(external_blocks[:index]) for index in range(len(external_blocks))
    ) + (sum(external_blocks),)
    block_counts = (*external_blocks, local_blocks)
    seq_lens = tuple(count * BLOCK_SIZE for count in external_blocks) + (
        local_seq_len,
    )
    partials = []
    for index, (start, count, seq_len) in enumerate(
        zip(block_starts, block_counts, seq_lens, strict=True)
    ):
        _, segment_output, segment_max, segment_expsum = _run_attention(
            query,
            key_cache[start : start + count],
            value_cache[start : start + count],
            key_scales[start : start + count],
            value_scales[start : start + count],
            seq_len,
            past_only=index < len(external_blocks),
            defer_segment_reduce=True,
        )
        partials.append((segment_output, segment_max, segment_expsum))

    full_seq_len = sum(seq_lens)
    return _reduce_partials(partials, query.shape[0], full_seq_len)


def _run_dense(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    seq_len: int,
    *,
    num_segments: int = 1,
) -> torch.Tensor:
    output, _, _, _ = _run_attention(
        query,
        key_cache,
        value_cache,
        key_scales,
        value_scales,
        seq_len,
        past_only=False,
        defer_segment_reduce=False,
        num_segments=num_segments,
    )
    return output


def _run_ordered(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    external_blocks: tuple[int, ...],
    local_blocks: int,
    local_seq_len: int,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    query_len = query.shape[0]
    num_segments = 1 if query_len > 1 else 16
    accumulator_shape = (
        (query_len, NUM_QUERY_HEADS, HEAD_SIZE)
        if num_segments == 1
        else (query_len, NUM_QUERY_HEADS, num_segments, HEAD_SIZE)
    )
    scalar_shape = (
        (query_len, NUM_QUERY_HEADS)
        if num_segments == 1
        else (query_len, NUM_QUERY_HEADS, num_segments)
    )
    state = (
        torch.empty(accumulator_shape, dtype=torch.float32, device="cuda"),
        torch.empty(scalar_shape, dtype=torch.float32, device="cuda"),
        torch.empty(scalar_shape, dtype=torch.float32, device="cuda"),
    )
    block_starts = tuple(
        sum(external_blocks[:index]) for index in range(len(external_blocks))
    ) + (sum(external_blocks),)
    block_counts = (*external_blocks, local_blocks)
    seq_lens = tuple(count * BLOCK_SIZE for count in external_blocks) + (
        local_seq_len,
    )
    full_seq_len = sum(seq_lens)
    output = torch.empty_like(query)
    chunk_start = 0
    for index, (start, count, seq_len) in enumerate(
        zip(block_starts, block_counts, seq_lens, strict=True)
    ):
        output, _, _, _ = _run_attention(
            query,
            key_cache[start : start + count],
            value_cache[start : start + count],
            key_scales[start : start + count],
            value_scales[start : start + count],
            seq_len,
            past_only=index < len(external_blocks),
            defer_segment_reduce=query_len == 1,
            num_segments=num_segments,
            segment_state=state if query_len == 1 else None,
            ordered_softmax_state=state if query_len > 1 else None,
            ordered_softmax_stage=(
                1 if index == 0 else 3 if index == len(block_counts) - 1 else 2
            ),
            ordered_segment_global_seq_len=(
                full_seq_len if query_len == 1 else 0
            ),
            ordered_segment_chunk_start=chunk_start,
        )
        chunk_start += seq_len
    if query_len == 1:
        output = _reduce_segment_state(state, full_seq_len)
    return output, state


def _reduce_segment_state(
    state: tuple[torch.Tensor, torch.Tensor, torch.Tensor], full_seq_len: int
) -> torch.Tensor:
    segment_output, segment_max, segment_expsum = state
    num_segments = segment_output.shape[2]
    output = torch.empty(
        segment_output.shape[0],
        NUM_QUERY_HEADS,
        HEAD_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    query_start = torch.tensor(
        [0, segment_output.shape[0]], dtype=torch.int32, device="cuda"
    )
    seq_len = torch.tensor([full_seq_len], dtype=torch.int32, device="cuda")
    one = torch.ones(1, dtype=torch.float32, device="cuda")
    reduce_segments[(segment_output.shape[0], NUM_QUERY_HEADS)](
        output_ptr=output,
        segm_output_ptr=segment_output,
        segm_max_ptr=segment_max,
        segm_expsum_ptr=segment_expsum,
        seq_lens_ptr=seq_len,
        num_seqs=1,
        num_query_heads=NUM_QUERY_HEADS,
        out_scale_inv=one,
        output_stride_0=output.stride(0),
        output_stride_1=output.stride(1),
        block_table_stride=math.ceil(full_seq_len / BLOCK_SIZE),
        TILE_SIZE=16,
        HEAD_SIZE=HEAD_SIZE,
        HEAD_SIZE_PADDED=HEAD_SIZE,
        query_start_len_ptr=query_start,
        BLOCK_Q=4,
        NUM_SEGMENTS_PER_SEQ=num_segments,
        USE_FP8=False,
    )
    return output


def test_multitoken_external_partials_match_dense_and_preserve_local_causality():
    torch.manual_seed(7)
    query_len = 16
    external_blocks = (2, 1, 1)
    local_blocks = 3
    local_seq_len = 32 + query_len
    total_blocks = sum(external_blocks) + local_blocks
    full_seq_len = sum(external_blocks) * BLOCK_SIZE + local_seq_len
    query = torch.randn(
        query_len,
        NUM_QUERY_HEADS,
        HEAD_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    key_cache, value_cache, key_scales, value_scales = _make_qwen_cache(
        total_blocks
    )

    streamed = _run_streamed(
        query,
        key_cache,
        value_cache,
        key_scales,
        value_scales,
        external_blocks,
        local_blocks,
        local_seq_len,
    )
    dense = _run_dense(
        query,
        key_cache,
        value_cache,
        key_scales,
        value_scales,
        full_seq_len,
    )
    _assert_streaming_error(streamed, dense)

    mutated_key = key_cache.clone()
    mutated_value = value_cache.clone()
    local_start = sum(external_blocks)
    mutated_key[local_start + 2, 8:] = (
        -mutated_key[local_start + 2, 8:].float()
    ).to(mutated_key.dtype)
    mutated_value[local_start + 2, 8:] = (
        -mutated_value[local_start + 2, 8:].float()
    ).to(mutated_value.dtype)
    mutated = _run_streamed(
        query,
        mutated_key,
        mutated_value,
        key_scales,
        value_scales,
        external_blocks,
        local_blocks,
        local_seq_len,
    )
    torch.testing.assert_close(mutated[:8], streamed[:8], atol=0, rtol=0)
    assert (mutated[8:].float() - streamed[8:].float()).abs().max().item() > 1e-3


def test_decode_external_partials_match_dense():
    torch.manual_seed(11)
    query_len = 1
    external_blocks = (2, 1, 1)
    local_blocks = 3
    local_seq_len = 32 + query_len
    total_blocks = sum(external_blocks) + local_blocks
    full_seq_len = sum(external_blocks) * BLOCK_SIZE + local_seq_len
    query = torch.randn(
        query_len,
        NUM_QUERY_HEADS,
        HEAD_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    key_cache, value_cache, key_scales, value_scales = _make_qwen_cache(
        total_blocks
    )

    streamed = _run_streamed(
        query,
        key_cache,
        value_cache,
        key_scales,
        value_scales,
        external_blocks,
        local_blocks,
        local_seq_len,
    )
    dense = _run_dense(
        query,
        key_cache,
        value_cache,
        key_scales,
        value_scales,
        full_seq_len,
    )
    _assert_streaming_error(streamed, dense)


def test_ordered_state_matches_dense_at_boundary_prefill_geometry():
    torch.manual_seed(23)
    query_len = 1217
    external_blocks = (64, 16)
    local_blocks = 77
    local_seq_len = query_len
    full_seq_len = sum(external_blocks) * BLOCK_SIZE + local_seq_len
    query = torch.randn(
        query_len,
        NUM_QUERY_HEADS,
        HEAD_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    key_cache, value_cache, key_scales, value_scales = _make_qwen_cache(
        sum(external_blocks) + local_blocks
    )

    ordered, state = _run_ordered(
        query,
        key_cache,
        value_cache,
        key_scales,
        value_scales,
        external_blocks,
        local_blocks,
        local_seq_len,
    )
    dense = _run_dense(
        query,
        key_cache,
        value_cache,
        key_scales,
        value_scales,
        full_seq_len,
    )

    torch.testing.assert_close(ordered, dense, atol=0, rtol=0)
    old_workspace_bytes = query_len * NUM_QUERY_HEADS * 4 * (HEAD_SIZE + 2) * 4
    ordered_workspace_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in state
    )
    assert ordered_workspace_bytes * 4 == old_workspace_bytes


def test_ordered_state_preserves_dense_decode_segments():
    torch.manual_seed(29)
    query_len = 1
    external_blocks = (64, 16)
    local_blocks = 77
    local_seq_len = 1218
    full_seq_len = sum(external_blocks) * BLOCK_SIZE + local_seq_len
    query = torch.randn(
        query_len,
        NUM_QUERY_HEADS,
        HEAD_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    key_cache, value_cache, key_scales, value_scales = _make_qwen_cache(
        sum(external_blocks) + local_blocks
    )

    ordered, _ = _run_ordered(
        query,
        key_cache,
        value_cache,
        key_scales,
        value_scales,
        external_blocks,
        local_blocks,
        local_seq_len,
    )
    dense = _run_dense(
        query,
        key_cache,
        value_cache,
        key_scales,
        value_scales,
        full_seq_len,
        num_segments=16,
    )

    torch.testing.assert_close(ordered, dense, atol=0, rtol=0)
