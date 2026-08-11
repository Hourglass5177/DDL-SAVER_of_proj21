import math

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    ActiveKVCohort,
    ActiveKVLease,
)
from vllm.v1.attention.backends import triton_attn
from vllm.v1.attention.ops.triton_unified_attention import (
    reduce_segments,
    unified_attention,
)
from vllm.v1.kv_cache_interface import KVQuantMode

NUM_QUERY_HEADS = 32
NUM_KV_HEADS = 8
HEAD_SIZE = 128
BLOCK_SIZE = 16
NUM_PARTIALS = 4


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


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


@pytest.mark.parametrize("query_len", (1, 33))
def test_production_active_cohort_matches_two_dense_siblings(
    monkeypatch: pytest.MonkeyPatch, query_len: int
) -> None:
    external_blocks = 4
    local_blocks = 3
    local_seq_len = 33
    generated = _make_qwen_cache(external_blocks + 2 * local_blocks)
    key_cache = torch.empty_like(generated[0])
    value_cache = torch.empty_like(generated[1])
    key_scales = torch.empty_like(generated[2])
    value_scales = torch.empty_like(generated[3])
    for destination, source in zip(
        (key_cache, value_cache, key_scales, value_scales), generated, strict=True
    ):
        destination[external_blocks:].copy_(source[external_blocks:])
    host_external = tuple(
        torch.empty_like(tensor[:external_blocks], device="cpu", pin_memory=True)
        for tensor in generated
    )
    for destination, source in zip(host_external, generated, strict=True):
        destination.copy_(source[:external_blocks], non_blocking=True)
    torch.cuda.synchronize()

    keys = tuple(range(external_blocks))
    leases = tuple(
        ActiveKVLease(
            req_id=f"child-{index}",
            keys=keys,
            cpu_block_ids=keys,
            external_block_count=external_blocks,
            scratch_block_ids=keys,
            row_index=index,
            query_start=index * query_len,
            query_len=query_len,
            sequence_len=external_blocks * BLOCK_SIZE + local_seq_len,
        )
        for index in range(2)
    )
    cohort = ActiveKVCohort(leases)
    block_table = torch.tensor(
        [
            [0] * external_blocks + list(range(4, 7)),
            [0] * external_blocks + list(range(7, 10)),
        ],
        dtype=torch.int32,
        device="cuda",
    )
    metadata = type("Metadata", (), {})()
    metadata.active_kv_plan = cohort
    metadata.seq_threshold_3D = 32
    metadata.block_table = block_table
    metadata.softmax_segm_output = torch.empty(
        (1, NUM_QUERY_HEADS, 16, HEAD_SIZE), device="cuda"
    )
    metadata.active_kv_workspace = (
        triton_attn.TritonAttentionMetadata.create_active_kv_cohort_workspace(
            metadata, cohort
        )
    )

    caches = (key_cache, value_cache, key_scales, value_scales)

    class Connector:
        def __init__(self) -> None:
            self.calls = []

        def load_active_kv_layer_chunk(self, start: int, count: int) -> None:
            self.calls.append((start, count))
            for destination, source in zip(caches, host_external, strict=True):
                destination[:count].copy_(
                    source[start : start + count], non_blocking=True
                )

    connector = Connector()
    monkeypatch.setattr(triton_attn, "get_kv_transfer_group", lambda: connector)
    impl = object.__new__(triton_attn.TritonAttentionImpl)
    impl.num_heads = NUM_QUERY_HEADS
    impl.num_kv_heads = NUM_KV_HEADS
    impl.head_size = HEAD_SIZE
    impl.scale = HEAD_SIZE**-0.5
    impl.alibi_slopes = None
    impl.use_alibi_sqrt = False
    impl.sliding_window = (-1, -1)
    impl.logits_soft_cap = 0.0
    impl.sinks = None
    impl._kv_quant_mode = KVQuantMode.FP8_PER_TOKEN_HEAD
    impl.chunk_lookback = -1
    impl.use_td = False
    torch.manual_seed(3100 + query_len)
    query = torch.randn(
        2 * query_len,
        NUM_QUERY_HEADS,
        HEAD_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    output = torch.empty_like(query)
    one = torch.ones(1, dtype=torch.float32, device="cuda")

    impl._forward_active_kv_streaming(
        query,
        output,
        key_cache,
        value_cache,
        metadata,
        one,
        one,
        one,
        key_scales,
        value_scales,
        None,
    )
    dense_outputs = []
    for sibling in range(2):
        start = external_blocks + sibling * local_blocks
        dense_cache = tuple(
            torch.cat((generated[index][:external_blocks], generated[index][start : start + local_blocks]))
            for index in range(4)
        )
        dense_outputs.append(
            _run_dense(
                query[sibling * query_len : (sibling + 1) * query_len],
                *dense_cache,
                external_blocks * BLOCK_SIZE + local_seq_len,
                num_segments=16 if query_len == 1 else 1,
            )
        )
    dense = torch.cat(dense_outputs)
    torch.cuda.synchronize()

    assert connector.calls == [(0, external_blocks)]
    torch.testing.assert_close(output, dense, atol=0, rtol=0)
