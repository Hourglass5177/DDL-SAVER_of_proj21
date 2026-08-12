"""Verify vLLM offload copies inline per-token-head scales."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    KVQuantMode,
)


def _captured_ref_size(mode: KVQuantMode) -> tuple[int, int, int]:
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=8,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        kv_quant_mode=mode,
        page_size_padded=33_792 if mode == KVQuantMode.NONE else None,
    )
    config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[
            KVCacheTensor(size=spec.page_size_bytes, shared_by=["layer"])
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=["layer"], kv_cache_spec=spec)
        ],
    )
    worker = object.__new__(OffloadingConnectorWorker)
    worker.spec = SimpleNamespace(kv_cache_config=config)
    captured = []
    worker._register_handlers = captured.append
    worker.register_kv_caches(
        {"layer": torch.empty(spec.page_size_bytes, dtype=torch.uint8)}
    )
    ref = captured[0].group_data_refs[0][0]
    return ref.page_size_bytes, spec.page_size_bytes, spec.real_page_size_bytes


def test_per_token_head_offload_copies_the_complete_raw_page() -> None:
    ref_size, page_size, real_size = _captured_ref_size(
        KVQuantMode.FP8_PER_TOKEN_HEAD
    )

    assert (ref_size, page_size, real_size) == (33_792, 33_792, 32_768)


def test_unquantized_offload_keeps_the_unpadded_page_size() -> None:
    ref_size, page_size, real_size = _captured_ref_size(KVQuantMode.NONE)

    assert ref_size == real_size == 32_768
    assert page_size == 33_792
