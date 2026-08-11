from __future__ import annotations

import ctypes
import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm import _custom_ops as ops
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    ActiveKVCohort,
    ActiveKVLease,
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.v1.attention.backends import triton_attn
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.kv_offload.cpu import gpu_worker as cpu_gpu_worker
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu import model_runner as gpu_v2_model_runner

from src.integration.vllm.offloading.connector import SAVEROffloadingConnector
from src.integration.vllm.offloading.manager import SAVERTieringOffloadingManager
from src.integration.vllm.offloading.metrics import aggregate_metrics
from src.integration.vllm.offloading.policy import SAVERPolicyCoordinator


def _install_active_stream_harness(monkeypatch, handler):
    events = []
    current = {"stream": None}

    class FakeStream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            events.append(("wait", self.name, other.name))

    class StreamContext:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            current["stream"] = self.stream
            events.append(("enter", self.stream.name))

        def __exit__(self, *args):
            events.append(("exit", self.stream.name))
            current["stream"] = None

    compute_stream = FakeStream("compute")
    active_stream = FakeStream("active")
    platform = SimpleNamespace(
        current_stream=lambda: compute_stream,
        Stream=lambda: events.append(("create", "active")) or active_stream,
        stream=lambda stream: StreamContext(stream),
        is_xpu=lambda: False,
    )
    monkeypatch.setattr(cpu_gpu_worker, "current_platform", platform)
    monkeypatch.setattr(cpu_gpu_worker, "is_pin_memory_available", lambda: False)
    handler._active_kv_stream = None
    return events, current


def test_active_allocator_reserves_scratch_and_uses_null_prefix() -> None:
    pool = BlockPool(num_gpu_blocks=160, enable_caching=True, hash_block_size=16)
    scratch_ids = pool.reserve_active_kv_scratch(64)

    assert len(scratch_ids) == 64
    assert 0 not in scratch_ids
    assert pool.get_num_free_blocks() == 95
    assert all(pool.blocks[block_id].ref_cnt == 1 for block_id in scratch_ids)

    manager = FullAttentionManager(
        kv_cache_spec=FullAttentionSpec(
            block_size=16,
            num_kv_heads=4,
            head_size=128,
            dtype=torch.bfloat16,
        ),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=16,
    )
    assert (
        manager.get_num_blocks_to_allocate(
            "target",
            num_tokens=1281,
            new_computed_blocks=(),
            total_computed_tokens=1280,
            num_tokens_main_model=1281,
            active_kv_external_tokens=1280,
        )
        == 1
    )
    manager.allocate_new_computed_blocks(
        "target",
        (),
        num_local_computed_tokens=0,
        num_external_computed_tokens=1280,
        active_kv_use_null_blocks=True,
    )
    assert len(manager.req_to_blocks["target"]) == 80
    assert all(block.is_null for block in manager.req_to_blocks["target"])
    suffix = manager.allocate_new_blocks("target", 1281, 1281)
    assert len(suffix) == 1
    assert not suffix[0].is_null
    assert pool.get_num_free_blocks() == 94


def test_active_scratch_returns_to_allocator_and_can_be_reserved_again() -> None:
    pool = BlockPool(num_gpu_blocks=160, enable_caching=True, hash_block_size=16)
    original = pool.reserve_active_kv_scratch(64)

    assert pool.get_num_active_kv_resident_blocks() == 159
    assert pool.release_active_kv_scratch() == original
    assert pool.get_num_free_blocks() == 159
    assert all(pool.blocks[block_id].ref_cnt == 0 for block_id in original)

    reserved = pool.reserve_active_kv_scratch(64)
    assert reserved == original
    assert pool.get_num_free_blocks() == 95


def test_active_block_pool_usage_counts_only_95_hot_slots() -> None:
    pool = BlockPool(num_gpu_blocks=160, enable_caching=True, hash_block_size=16)
    pool.reserve_active_kv_scratch(64)
    assert pool.get_usage() == 0.0

    pool.get_new_blocks(95)
    assert pool.get_usage() == 1.0


def test_active_primary_lease_bypasses_tiering() -> None:
    calls: list[tuple[str, object]] = []
    spec = SimpleNamespace(block_ids=np.array([7, 9], dtype=np.int64))
    primary = SimpleNamespace(
        lookup=lambda key, context: calls.append(("lookup", key)) or True,
        prepare_load=lambda keys, context: calls.append(("prepare", tuple(keys)))
        or spec,
        complete_load=lambda keys, context: calls.append(("complete", tuple(keys))),
    )
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager.primary_tier = primary
    manager._active_kv_scratch_block_ids = (21, 22)
    context = SimpleNamespace(req_id="target")

    assert manager.lookup_active_kv_primary(b"a", context) is True
    assert manager.prepare_active_kv_load((b"a", b"b"), context) is spec
    manager.complete_active_kv_load((b"a", b"b"), context)

    assert calls == [
        ("lookup", b"a"),
        ("prepare", (b"a", b"b")),
        ("complete", (b"a", b"b")),
    ]


def test_active_scheduler_prepares_only_one_primary_lease() -> None:
    manager = SimpleNamespace(
        calls=0,
        active_kv_scratch_block_ids=(21, 22),
    )

    def prepare(keys, context):
        manager.calls += 1
        return CPULoadStoreSpec([7, 9])

    manager.prepare_active_kv_load = prepare
    group_state = SimpleNamespace(
        offload_keys=[b"a", b"b"],
        next_stored_block_idx=0,
    )
    request_status = SimpleNamespace(
        active_kv_lease=None,
        num_locally_computed_tokens=0,
        group_states=(group_state,),
        req_context=SimpleNamespace(req_id="target"),
    )
    scheduler = object.__new__(OffloadingConnectorScheduler)
    scheduler.active_kv_streaming = True
    scheduler.manager = manager
    scheduler.config = SimpleNamespace(
        kv_group_configs=(
            SimpleNamespace(offloaded_block_size=16, gpu_block_size=16),
        )
    )
    scheduler._req_status = {"target": request_status}
    scheduler._current_batch_allocated_block_ids = set()
    request = SimpleNamespace(request_id="target", active_kv_streaming=True)
    blocks = SimpleNamespace(
        blocks=([SimpleNamespace(block_id=0), SimpleNamespace(block_id=31)],)
    )

    scheduler.update_state_after_alloc(request, blocks, 32)
    scheduler.update_state_after_alloc(request, blocks, 32)

    lease = request_status.active_kv_lease
    assert manager.calls == 1
    assert lease.keys == (b"a", b"b")
    assert lease.cpu_block_ids == (7, 9)
    assert lease.scratch_block_ids == (21, 22)
    assert scheduler._current_batch_allocated_block_ids == {31}


def test_active_connector_uses_resident_path_only_when_full_output_fits() -> None:
    pool = BlockPool(num_gpu_blocks=160, enable_caching=True, hash_block_size=16)
    pool.reserve_active_kv_scratch(64)
    scratch_updates = []
    manager = SimpleNamespace(
        set_external_lookup_position_base=lambda *args: None,
        set_active_kv_scratch_block_ids=lambda ids: scratch_updates.append(
            tuple(ids)
        ),
    )
    scratch_use = iter((True, False, False))
    scheduler = SimpleNamespace(
        active_kv_streaming=True,
        active_kv_scratch_blocks=64,
        manager=manager,
        config=SimpleNamespace(
            kv_group_configs=(
                SimpleNamespace(offloaded_block_size=16, gpu_block_size=16),
            )
        ),
        get_num_new_matched_tokens=lambda request, computed: (
            1280,
            not request.active_kv_streaming,
        ),
        active_kv_scratch_in_use=lambda: next(scratch_use),
    )
    connector = object.__new__(SAVEROffloadingConnector)
    connector.connector_scheduler = scheduler
    connector._gpu_block_pool = pool
    boundary = SimpleNamespace(
        request_id="boundary",
        num_prompt_tokens=2497,
        max_tokens=32,
        active_kv_streaming=True,
    )

    assert connector.get_num_new_matched_tokens(boundary, 0) == (None, False)
    assert len(pool.active_kv_scratch_blocks) == 64
    assert connector.get_num_new_matched_tokens(boundary, 0) == (1280, True)
    assert boundary.active_kv_streaming is False
    assert pool.get_num_free_blocks() == 159
    assert scratch_updates == [()]

    larger_output = SimpleNamespace(
        request_id="larger-output",
        num_prompt_tokens=2497,
        max_tokens=48,
        active_kv_streaming=True,
    )
    assert connector.get_num_new_matched_tokens(larger_output, 0) == (
        1280,
        False,
    )
    assert larger_output.active_kv_streaming is True
    assert len(pool.active_kv_scratch_blocks) == 64
    assert scratch_updates[-1] == tuple(
        block.block_id for block in pool.active_kv_scratch_blocks
    )


@pytest.mark.parametrize(
    ("active_kv_streaming", "allowed"),
    ((True, True), (False, False)),
    ids=("active-allows", "inactive-rejects"),
)
def test_startup_capacity_check_depends_on_active_mode(
    monkeypatch, active_kv_streaming, allowed
) -> None:
    group = SimpleNamespace(layer_names=["layer"])
    result = SimpleNamespace(
        num_blocks=160,
        kv_cache_tensors=[],
        kv_cache_groups=[],
    )
    monkeypatch.setattr(
        kv_cache_utils.KVCacheSpecRegistry,
        "check_kv_cache_spec_registry",
        lambda specs: None,
    )
    monkeypatch.setattr(
        kv_cache_utils,
        "get_kv_cache_groups",
        lambda config, specs: [group],
    )
    monkeypatch.setattr(
        kv_cache_utils,
        "_project_kv_cache_groups_to_worker",
        lambda groups, specs: groups,
    )
    monkeypatch.setattr(
        kv_cache_utils,
        "_max_memory_usage_bytes_from_groups",
        lambda config, groups: 4096,
    )
    monkeypatch.setattr(
        kv_cache_utils,
        "_estimate_max_model_len_from_groups",
        lambda config, groups, available: 2560,
    )
    monkeypatch.setattr(
        kv_cache_utils,
        "get_kv_cache_config_from_groups",
        lambda config, groups, available: result,
    )

    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=4096,
            original_max_model_len=4096,
        ),
        cache_config=SimpleNamespace(num_gpu_blocks_override=None),
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={
                "active_kv_streaming": active_kv_streaming
            }
        ),
    )

    if allowed:
        assert kv_cache_utils.get_kv_cache_configs(
            config, [{"layer": object()}], [2560]
        ) == [result]
    else:
        with pytest.raises(
            ValueError, match="estimated maximum model length is 2560"
        ):
            kv_cache_utils.get_kv_cache_configs(
                config, [{"layer": object()}], [2560]
            )


def test_store_admission_all_root80_reaches_child1280_plan80() -> None:
    root_keys = tuple(
        block_index.to_bytes(16, "big") + (0).to_bytes(4, "big")
        for block_index in range(80)
    )
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        store_admission_mode="all",
        policy_mode="lru",
    )
    coordinator.observe_request(root_keys, "root", 16)
    decisions = coordinator.decide_store_prefix(root_keys, req_id="root")
    assert len(decisions) == 80
    assert all(decision.admit for decision in decisions.values())

    manager = SimpleNamespace(
        active_kv_scratch_block_ids=tuple(range(96, 160)),
        prepare_active_kv_load=lambda keys, context: CPULoadStoreSpec(range(80)),
    )
    group_state = SimpleNamespace(
        offload_keys=list(root_keys),
        next_stored_block_idx=0,
    )
    request_status = SimpleNamespace(
        active_kv_lease=None,
        num_locally_computed_tokens=0,
        group_states=(group_state,),
        req_context=SimpleNamespace(req_id="child"),
    )
    scheduler = object.__new__(OffloadingConnectorScheduler)
    scheduler.active_kv_streaming = True
    scheduler.manager = manager
    scheduler.config = SimpleNamespace(
        kv_group_configs=(
            SimpleNamespace(offloaded_block_size=16, gpu_block_size=16),
        )
    )
    scheduler._req_status = {"child": request_status}
    scheduler._current_batch_allocated_block_ids = set()

    scheduler.update_state_after_alloc(
        SimpleNamespace(request_id="child", active_kv_streaming=True),
        SimpleNamespace(blocks=((),)),
        1280,
    )

    plan = request_status.active_kv_lease
    assert plan.keys == root_keys
    assert plan.external_block_count == 80
    assert len(plan.cpu_block_ids) == 80


def test_active_row_bridge_does_not_assume_row_zero() -> None:
    lease = ActiveKVLease(
        req_id="target",
        keys=(b"a",),
        cpu_block_ids=(5,),
        external_block_count=1,
        scratch_block_ids=(17,),
    )
    metadata = OffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={},
        active_kv_leases={"target": lease},
    )
    worker = object.__new__(OffloadingConnectorWorker)

    bound = worker.bind_active_kv_request_rows(
        metadata,
        {"first": 0, "second": 1, "target": 2},
        {"first": 3, "second": 5, "target": 7},
        np.array([10, 20, 1280], dtype=np.int32),
    )

    assert bound is not None
    assert bound.row_index == 2
    assert bound.query_start == 8
    assert bound.query_len == 7
    assert bound.sequence_len == 1287
    assert metadata.active_kv_leases["target"] == bound


def test_cross_layer_register_initializes_hnd_copy_path() -> None:
    copied = []

    class Handler:
        def copy_active_kv_layer_to_gpu(self, cpu_ids, gpu_ids, **kwargs):
            copied.append((cpu_ids, gpu_ids, kwargs))
            return 123

    class Backend:
        @staticmethod
        def get_kv_cache_shape(**kwargs):
            return (
                kwargs["num_blocks"],
                2,
                kwargs["block_size"],
                kwargs["num_kv_heads"],
                kwargs["head_size"],
            )

        @staticmethod
        def get_kv_cache_stride_order(include_num_layers_dimension=False):
            assert include_num_layers_dimension
            return (1, 4, 0, 2, 3, 5)

    layer_names = ["layer.0", "layer.1", "layer.2"]
    group = SimpleNamespace(
        layer_names=layer_names,
        kv_cache_spec=SimpleNamespace(page_size_bytes=2 * 16 * 4 * 5),
    )
    handler = Handler()
    spec = SimpleNamespace(
        active_kv_streaming=True,
        kv_cache_config=SimpleNamespace(kv_cache_groups=[group]),
        _worker_handlers=SimpleNamespace(cpu_to_gpu_handler=handler),
        get_handlers=lambda canonical: (),
    )
    worker = OffloadingConnectorWorker(spec)
    kv_cache = torch.empty((6, 4, 3, 2, 16, 5), dtype=torch.int8)

    worker.register_cross_layers_kv_cache(kv_cache, Backend)

    assert worker._active_kv_layer_indices == {
        "layer.0": 0,
        "layer.1": 1,
        "layer.2": 2,
    }
    assert worker._active_kv_num_layers == 3
    assert worker._active_kv_num_heads == 4
    assert worker._active_kv_handler is handler

    lease = ActiveKVLease(
        req_id="target",
        keys=(b"a", b"b"),
        cpu_block_ids=(7, 9),
        external_block_count=2,
        scratch_block_ids=(21, 22),
    )
    worker._active_kv_leases = {"target": lease}
    worker.set_active_kv_layer("layer.1")
    assert worker.load_active_kv_layer_chunk(0, 2) == 123
    assert copied == [
        (
            (7, 9),
            (21, 22),
            {"layer_index": 1, "num_layers": 3, "num_kv_heads": 4},
        )
    ]


def test_v2_per_layer_register_and_copy_selects_complete_layer_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    num_blocks = 6
    num_heads = 4
    block_size = 16
    padded_head_size = 12
    page_size = 2 * block_size * num_heads * padded_head_size
    layer_names = ["layer.0", "layer.1", "layer.2"]
    tensor_order = ["layer.2", "layer.0", "layer.1"]
    cpu_layers = {
        name: torch.empty(
            (num_blocks, 2, block_size, num_heads, padded_head_size),
            dtype=torch.int8,
        )
        for name in layer_names
    }
    gpu_layers = {
        name: torch.full(
            (num_blocks, 2, block_size, num_heads, padded_head_size),
            -1,
            dtype=torch.int8,
        )
        for name in layer_names
    }
    for layer_index, name in enumerate(layer_names):
        for block_index in range(num_blocks):
            cpu_layers[name][block_index].fill_(layer_index * 10 + block_index)

    handler = object.__new__(SingleDirectionOffloadingHandler)
    handler.src_tensors = [
        cpu_layers[name].view(num_blocks, page_size) for name in tensor_order
    ]
    handler._active_kv_buffers = None
    stream_events, current = _install_active_stream_harness(monkeypatch, handler)
    copied = {}

    def copy(src, dst, sizes, *, is_src_access_order_any):
        stream_events.append(("copy", current["stream"].name))
        copied["src"] = src.clone()
        copied["dst"] = dst.clone()
        copied["sizes"] = sizes.clone()
        copied["any"] = is_src_access_order_any
        for src_ptr, dst_ptr, size in zip(
            src.tolist(), dst.tolist(), sizes.tolist()
        ):
            ctypes.memmove(dst_ptr, src_ptr, size)

    handler._swap_blocks_batch = copy
    attention_spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_heads,
        head_size=padded_head_size,
        dtype=torch.int8,
    )
    group = SimpleNamespace(
        layer_names=layer_names,
        kv_cache_spec=attention_spec,
    )
    canonical_seen = []

    def get_handlers(canonical):
        canonical_seen.append(canonical)
        handler.dst_tensors = [tensor.tensor for tensor in canonical.tensors]
        handler.kv_cache_groups_data_refs = canonical.group_data_refs
        return ()

    spec = SimpleNamespace(
        active_kv_streaming=True,
        kv_cache_config=SimpleNamespace(
            num_blocks=num_blocks,
            kv_cache_groups=[group],
            kv_cache_tensors=[
                SimpleNamespace(shared_by=[name]) for name in tensor_order
            ],
        ),
        _worker_handlers=SimpleNamespace(cpu_to_gpu_handler=handler),
        get_handlers=get_handlers,
    )
    worker = OffloadingConnectorWorker(spec)
    worker.register_kv_caches(gpu_layers)

    assert worker._active_kv_layer_indices == {
        "layer.0": 0,
        "layer.1": 1,
        "layer.2": 2,
    }
    assert worker._active_kv_num_layers == 3
    assert worker._active_kv_num_heads == 4
    assert worker._active_kv_handler is handler
    assert [ref.tensor_idx for ref in canonical_seen[0].group_data_refs[0]] == [1, 2, 0]

    worker._active_kv_leases = {
        "target": ActiveKVLease(
            req_id="target",
            keys=(b"a", b"b"),
            cpu_block_ids=(1, 3),
            external_block_count=2,
            scratch_block_ids=(2, 4),
        )
    }
    worker.set_active_kv_layer("layer.1")
    assert worker.load_active_kv_layer_chunk(0, 2) == 3072

    layer_tensor_index = 2
    expected_src = handler.src_tensors[layer_tensor_index].data_ptr() + np.array(
        [1, 3]
    ) * handler.src_tensors[layer_tensor_index].stride(0)
    expected_dst = handler.dst_tensors[layer_tensor_index].data_ptr() + np.array(
        [2, 4]
    ) * handler.dst_tensors[layer_tensor_index].stride(0)
    np.testing.assert_array_equal(copied["src"].numpy(), expected_src)
    np.testing.assert_array_equal(copied["dst"].numpy(), expected_dst)
    assert copied["sizes"].tolist() == [page_size, page_size]
    assert copied["any"] is True
    assert stream_events == [
        ("create", "active"),
        ("wait", "active", "compute"),
        ("enter", "active"),
        ("copy", "active"),
        ("exit", "active"),
        ("wait", "compute", "active"),
    ]
    assert torch.equal(gpu_layers["layer.1"][2], cpu_layers["layer.1"][1])
    assert torch.equal(gpu_layers["layer.1"][4], cpu_layers["layer.1"][3])
    assert torch.all(gpu_layers["layer.1"][[0, 1, 3, 5]] == -1)
    assert torch.all(gpu_layers["layer.0"] == -1)
    assert torch.all(gpu_layers["layer.2"] == -1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_active_cuda_copy_uses_non_default_stream_for_33792_byte_page() -> None:
    page_size = 33792
    num_blocks = 4
    handler = object.__new__(SingleDirectionOffloadingHandler)
    handler.src_tensors = [
        torch.zeros(
            (num_blocks, page_size),
            dtype=torch.int8,
            pin_memory=True,
        )
        for _ in range(3)
    ]
    handler.dst_tensors = [
        torch.full(
            (num_blocks, page_size),
            -1,
            dtype=torch.int8,
            device="cuda",
        )
        for _ in range(3)
    ]
    source_page = torch.arange(page_size, dtype=torch.int32).remainder_(127).to(
        torch.int8
    )
    handler.src_tensors[1][1].copy_(source_page)
    handler.kv_cache_groups_data_refs = [
        [
            SimpleNamespace(tensor_idx=layer_index, page_size_bytes=page_size)
            for layer_index in range(3)
        ]
    ]
    handler._active_kv_buffers = None
    handler._active_kv_stream = torch.cuda.Stream()
    handler._swap_blocks_batch = ops.swap_blocks_batch

    copied = handler.copy_active_kv_layer_to_gpu(
        (1,),
        (2,),
        layer_index=1,
        num_layers=3,
        num_kv_heads=4,
    )
    torch.cuda.current_stream().synchronize()

    assert copied == page_size
    assert torch.equal(handler.dst_tensors[1][2].cpu(), source_page)
    assert torch.all(handler.dst_tensors[1][[0, 1, 3]] == -1)
    assert torch.all(handler.dst_tensors[0] == -1)
    assert torch.all(handler.dst_tensors[2] == -1)


def test_hnd_copy_descriptors_select_only_one_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = object.__new__(SingleDirectionOffloadingHandler)
    handler.src_tensors = [torch.empty((6, 60), dtype=torch.int8)]
    handler.dst_tensors = [torch.empty((6, 60), dtype=torch.int8)]
    handler._active_kv_buffers = None
    stream_events, current = _install_active_stream_harness(monkeypatch, handler)
    captured = {}

    def copy(src, dst, sizes, *, is_src_access_order_any):
        stream_events.append(("copy", current["stream"].name))
        captured["src"] = src.clone()
        captured["dst"] = dst.clone()
        captured["sizes"] = sizes.clone()
        captured["any"] = is_src_access_order_any

    handler._swap_blocks_batch = copy
    copied = handler.copy_active_kv_layer_to_gpu(
        (1, 3),
        (2, 4),
        layer_index=1,
        num_layers=3,
        num_kv_heads=4,
    )

    head_offsets = np.array([5, 20, 35, 50], dtype=np.int64)
    expected_src = (
        handler.src_tensors[0].data_ptr()
        + np.array([1, 3])[:, None] * 60
        + head_offsets[None, :]
    ).ravel()
    expected_dst = (
        handler.dst_tensors[0].data_ptr()
        + np.array([2, 4])[:, None] * 60
        + head_offsets[None, :]
    ).ravel()
    np.testing.assert_array_equal(captured["src"].numpy(), expected_src)
    np.testing.assert_array_equal(captured["dst"].numpy(), expected_dst)
    assert captured["sizes"].tolist() == [5] * 8
    assert captured["any"] is True
    assert copied == 40
    assert stream_events == [
        ("create", "active"),
        ("wait", "active", "compute"),
        ("enter", "active"),
        ("copy", "active"),
        ("exit", "active"),
        ("wait", "compute", "active"),
    ]


def test_hnd_cross_layer_scale_views_preserve_layer_and_kv_half() -> None:
    num_blocks = 2
    num_heads = 4
    num_layers = 3
    block_size = 16
    head_size = 8
    padded_head_size = head_size + 4
    physical = torch.zeros(
        (
            num_blocks,
            num_heads,
            num_layers,
            2,
            block_size,
            padded_head_size,
        ),
        dtype=torch.uint8,
    )

    for layer_index in range(num_layers):
        layer_cache = torch.as_strided(
            physical,
            size=(num_blocks, 2, block_size, num_heads, padded_head_size),
            stride=(
                physical.stride(0),
                physical.stride(3),
                physical.stride(4),
                physical.stride(1),
                physical.stride(5),
            ),
            storage_offset=layer_index * physical.stride(2),
        )
        impl = object.__new__(triton_attn.TritonAttentionImpl)
        impl._k_scale_cache = None
        impl._v_scale_cache = None
        impl._ensure_scale_caches(layer_cache)
        assert impl._k_scale_cache.stride() == tuple(
            layer_cache.stride(dim) // 4 for dim in (0, 2, 3)
        )
        assert impl._v_scale_cache.stride() == impl._k_scale_cache.stride()
        impl._k_scale_cache.fill_(10.0 + layer_index)
        impl._v_scale_cache.fill_(20.0 + layer_index)

    physical_f32 = torch.tensor([], dtype=torch.float32).set_(
        physical.untyped_storage()
    )
    scale_values = torch.as_strided(
        physical_f32,
        size=(num_blocks, num_heads, num_layers, 2, block_size),
        stride=tuple(physical.stride(dim) // 4 for dim in range(5)),
        storage_offset=head_size // 4,
    )
    for layer_index in range(num_layers):
        assert torch.all(scale_values[:, :, layer_index, 0] == 10.0 + layer_index)
        assert torch.all(scale_values[:, :, layer_index, 1] == 20.0 + layer_index)
    assert torch.count_nonzero(physical[..., :head_size]) == 0


def test_active_worker_real_layer_lifecycle_reports_36_layers_and_bytes() -> None:
    class Handler:
        def __init__(self) -> None:
            self.calls = []

        def copy_active_kv_layer_to_gpu(self, cpu_ids, gpu_ids, **kwargs):
            self.calls.append((cpu_ids, gpu_ids, kwargs))
            return len(cpu_ids) * 128

    worker = OffloadingConnectorWorker(SimpleNamespace())
    handler = Handler()
    layer_names = tuple(f"layer.{index}" for index in range(36))
    worker._active_kv_layer_indices = {
        layer_name: index for index, layer_name in enumerate(layer_names)
    }
    worker._active_kv_num_layers = 36
    worker._active_kv_num_heads = 8
    worker._active_kv_handler = handler
    lease = ActiveKVLease(
        req_id="target",
        keys=tuple(range(80)),
        cpu_block_ids=tuple(range(80)),
        external_block_count=80,
        scratch_block_ids=tuple(range(96, 160)),
    )
    metadata = OffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={},
        active_kv_leases={"target": lease},
    )

    bound = worker.bind_active_kv_request_rows(
        metadata,
        {"other": 0, "target": 1},
        {"other": 3, "target": 17},
        np.array([8, 1280], dtype=np.int32),
    )
    worker.start_kv_transfers(metadata)
    for layer_name in layer_names:
        worker.set_active_kv_layer(layer_name)
        worker.load_active_kv_layer_chunk(0, 64)
        worker.load_active_kv_layer_chunk(64, 16)
        worker.finish_active_kv_layer(layer_name)
    worker_meta = worker.build_connector_worker_meta()

    assert bound is not None
    assert bound.row_index == 1
    assert bound.external_block_count == 80
    assert len(handler.calls) == 72
    assert worker_meta is not None
    assert worker_meta.active_kv_telemetry == {
        "target": (36, 36 * 80 * 128, 36 * 80 * 128, 72)
    }
    assert worker.build_connector_worker_meta() is None


def test_active_same_parent_cohort_binds_two_rows_and_counts_one_physical_load() -> None:
    class Handler:
        def __init__(self) -> None:
            self.calls = []

        def copy_active_kv_layer_to_gpu(self, cpu_ids, gpu_ids, **kwargs):
            self.calls.append((cpu_ids, gpu_ids, kwargs))
            return len(cpu_ids) * 128

    worker = OffloadingConnectorWorker(SimpleNamespace())
    worker._active_kv_layer_indices = {"layer.0": 0}
    worker._active_kv_num_layers = 1
    worker._active_kv_num_heads = 8
    worker._active_kv_handler = Handler()
    keys = tuple(range(80))
    leases = {
        "child-a": ActiveKVLease(
            req_id="child-a",
            keys=keys,
            cpu_block_ids=tuple(range(80)),
            external_block_count=80,
            scratch_block_ids=tuple(range(96, 160)),
        ),
        "child-b": ActiveKVLease(
            req_id="child-b",
            keys=keys,
            cpu_block_ids=tuple(range(100, 180)),
            external_block_count=80,
            scratch_block_ids=tuple(range(96, 160)),
        ),
    }
    metadata = OffloadingConnectorMetadata(
        load_jobs={}, store_jobs={}, active_kv_leases=leases
    )
    cohort = worker.bind_active_kv_request_rows(
        metadata,
        {"child-a": 0, "child-b": 1},
        {"child-a": 17, "child-b": 17},
        np.array([1280, 1280], dtype=np.int32),
    )
    worker.start_kv_transfers(metadata)

    assert isinstance(cohort, ActiveKVCohort)
    assert worker.get_active_kv_plan() == cohort
    assert [lease.row_index for lease in cohort.leases] == [0, 1]
    assert [lease.query_start for lease in cohort.leases] == [0, 17]
    assert cohort.leases[0].cpu_block_ids != cohort.leases[1].cpu_block_ids

    worker.set_active_kv_layer("layer.0")
    worker.load_active_kv_layer_chunk(0, 64)
    worker.load_active_kv_layer_chunk(64, 16)
    worker.finish_active_kv_layer("layer.0")
    telemetry = worker.build_connector_worker_meta().active_kv_telemetry

    assert [call[0] for call in worker._active_kv_handler.calls] == [
        tuple(range(64)),
        tuple(range(64, 80)),
    ]
    assert telemetry == {
        "child-a": (1, 80 * 128, 80 * 128, 2),
        "child-b": (1, 80 * 128, 0, 0),
    }


def test_active_cohort_releases_both_cpu_read_leases() -> None:
    completed = []
    manager = SimpleNamespace(
        complete_active_kv_load=lambda keys, context: completed.append(
            (keys, context.req_id)
        ),
        on_request_finished=lambda context: None,
    )
    keys = (b"parent-0", b"parent-1")
    statuses = {}
    requests = []
    for req_id in ("child-a", "child-b"):
        request = SimpleNamespace(
            request_id=req_id,
            status=RequestStatus.FINISHED_STOPPED,
            is_finished=lambda: True,
        )
        requests.append(request)
        statuses[req_id] = SimpleNamespace(
            active_kv_lease=ActiveKVLease(
                req_id=req_id,
                keys=keys,
                cpu_block_ids=(1, 2),
                external_block_count=2,
                scratch_block_ids=(10, 11),
            ),
            active_kv_terminal_fields=None,
            req_context=SimpleNamespace(req_id=req_id),
            req=request,
            transfer_jobs=set(),
        )
    scheduler = object.__new__(OffloadingConnectorScheduler)
    scheduler.manager = manager
    scheduler._req_status = statuses
    scheduler._active_kv_telemetry = {
        "child-a": (36, 4096, 4096, 36),
        "child-b": (36, 4096, 0, 0),
    }

    fields = [scheduler.request_finished(request)[1] for request in requests]

    assert completed == [(keys, "child-a"), (keys, "child-b")]
    assert [field["active_kv_h2d_bytes"] for field in fields] == [4096, 4096]
    assert [field["active_kv_physical_h2d_bytes"] for field in fields] == [
        4096,
        0,
    ]


def test_v2_model_runner_binds_active_row_forces_eager_and_shares_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lease = ActiveKVLease(
        req_id="target",
        keys=tuple(range(80)),
        cpu_block_ids=tuple(range(80)),
        external_block_count=80,
        scratch_block_ids=tuple(range(96, 160)),
    )
    connector_metadata = OffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={},
        active_kv_leases={"target": lease},
    )
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=20,
        num_scheduled_tokens={"other": 3, "target": 17},
        scheduled_encoder_inputs={},
        kv_connector_metadata=connector_metadata,
        finished_req_ids=set(),
    )
    input_batch = SimpleNamespace(
        req_ids=["other", "target"],
        num_scheduled_tokens=np.array([3, 17], dtype=np.int32),
        num_computed_tokens_np=np.array([8, 1280], dtype=np.int32),
        num_tokens_after_padding=20,
        input_ids=torch.zeros(20, dtype=torch.int32),
        positions=torch.zeros(20, dtype=torch.int64),
    )

    class LayerMetadata:
        def __init__(self) -> None:
            self.active_kv_plan = None
            self.active_kv_workspace = None

        def create_active_kv_workspace(self, plan):
            workspace_creations.append(plan)
            return workspace

    workspace = object()
    workspace_creations = []
    layer_metadata = {
        f"layer.{layer_index}": LayerMetadata() for layer_index in range(36)
    }
    worker = OffloadingConnectorWorker(SimpleNamespace())
    dispatch_calls = []
    monkeypatch.setattr(
        gpu_v2_model_runner,
        "get_kv_transfer_group",
        lambda: worker,
    )

    def dispatch(*args, **kwargs):
        dispatch_calls.append(kwargs)
        return (
            gpu_v2_model_runner.BatchExecutionDescriptor(
                cg_mode=gpu_v2_model_runner.CUDAGraphMode.NONE,
                num_tokens=20,
                num_reqs=2,
            ),
            None,
        )

    monkeypatch.setattr(gpu_v2_model_runner, "dispatch_cg_and_sync_dp", dispatch)
    monkeypatch.setattr(
        gpu_v2_model_runner,
        "build_slot_mappings_by_layer",
        lambda slot_mappings, kv_cache_config: {},
    )
    monkeypatch.setattr(
        gpu_v2_model_runner,
        "set_forward_context",
        lambda *args, **kwargs: nullcontext(),
    )

    runner = object.__new__(gpu_v2_model_runner.GPUModelRunner)
    runner.update_pp_decode_requests = lambda: None
    runner.finish_requests = lambda output: None
    runner.free_states = lambda output: None
    runner.add_requests = lambda output: None
    runner.update_requests = lambda output: None
    runner.block_tables = SimpleNamespace(apply_staged_writes=lambda: None)
    runner.kv_connector = SimpleNamespace(
        no_forward=lambda output: None,
        pre_forward=lambda output: None,
    )
    runner.is_encoder_decoder = False
    runner.cudagraph_manager = object()
    runner.dp_size = 1
    runner.dp_rank = 0
    runner.prepare_inputs = lambda output, batch_desc: input_batch
    runner.prepare_attn = lambda batch: ((torch.empty(1),), torch.empty(1))
    runner.lora_config = None
    runner.model_state = SimpleNamespace(
        prepare_attn=lambda *args: layer_metadata,
        prepare_inputs=lambda *args: {},
    )
    runner.kv_cache_config = SimpleNamespace()
    runner.attn_groups = []
    runner.supports_mm_inputs = False
    runner.is_first_pp_rank = True
    runner.is_last_pp_rank = True
    runner.use_aux_hidden_state_outputs = False
    runner.req_states = SimpleNamespace()
    runner.vllm_config = SimpleNamespace()
    runner.model = lambda **kwargs: torch.zeros((20, 4))
    runner.execute_model_state = None

    assert runner.execute_model(scheduler_output) is None

    bound = connector_metadata.active_kv_leases["target"]
    assert bound.row_index == 1
    assert bound.query_start == 3
    assert bound.query_len == 17
    assert bound.sequence_len == 1297
    assert dispatch_calls == [{"need_eager": True}]
    assert workspace_creations == [bound]
    assert all(
        metadata.active_kv_plan == bound
        and metadata.active_kv_workspace is workspace
        for metadata in layer_metadata.values()
    )


def test_active_terminal_event_reduces_to_request_signature(tmp_path) -> None:
    event = {
        "run_id": "active",
        "role": "scheduler",
        "pid": 1,
        "event": "active_kv_streaming_completed",
        "request_id": "target",
        "source_blocks": 80,
        "completed_layers": 28,
        "h2d_bytes": 4096,
        "physical_h2d_bytes": 2048,
        "physical_loads": 14,
        "success": True,
    }
    (tmp_path / "active.scheduler.p1.jsonl").write_text(
        json.dumps(event) + "\n", encoding="utf-8"
    )

    summary = aggregate_metrics(tmp_path, "active")["active_kv_streaming"]

    assert summary == {
        "available": True,
        "valid": True,
        "invalid_reasons": [],
        "completed_request_count": 1,
        "completed_request_signatures": [
            {
                "request_id": "target",
                "source_blocks": 80,
                "completed_layers": 28,
                "h2d_bytes": 4096,
                "physical_h2d_bytes": 2048,
                "physical_loads": 14,
                "success": True,
            }
        ],
        "physical_h2d_bytes": 2048,
        "physical_loads": 14,
    }


def _terminal_scheduler(
    status: RequestStatus,
    telemetry: tuple[int, int, int, int] | None = None,
):
    events = []
    manager = SimpleNamespace(
        complete_active_kv_load=lambda keys, context: None,
        on_request_finished=lambda context: None,
        record_active_kv_completed=lambda req_id, **fields: events.append(
            (req_id, fields)
        ),
    )
    request = SimpleNamespace(
        request_id="target",
        status=status,
        is_finished=lambda: True,
        kv_transfer_params=None,
    )
    lease = ActiveKVLease(
        req_id="target",
        keys=(b"a",),
        cpu_block_ids=(7,),
        external_block_count=80,
        scratch_block_ids=tuple(range(64)),
    )
    req_status = SimpleNamespace(
        active_kv_lease=lease,
        active_kv_terminal_fields=None,
        req_context=SimpleNamespace(req_id="target"),
        req=request,
        transfer_jobs=set(),
    )
    scheduler = object.__new__(OffloadingConnectorScheduler)
    scheduler.manager = manager
    scheduler._req_status = {"target": req_status}
    scheduler._active_kv_telemetry = (
        {} if telemetry is None else {"target": telemetry}
    )
    scheduler._stale_job_threshold = 0
    scheduler._jobs = {}
    scheduler._block_id_to_pending_jobs = {}
    scheduler._blocks_being_loaded = None
    return scheduler, request, events


def test_active_clean_terminal_includes_late_last_layer_and_clears_state() -> None:
    scheduler, request, events = _terminal_scheduler(
        RequestStatus.FINISHED_STOPPED
    )

    _delay, fields = scheduler.request_finished(request)
    assert fields == {
        "active_kv_source_blocks": 80,
        "active_kv_completed_layers": 0,
        "active_kv_h2d_bytes": 0,
        "active_kv_physical_h2d_bytes": 0,
        "active_kv_physical_loads": 0,
    }
    assert events == []
    assert "target" in scheduler._req_status

    scheduler.update_connector_output(
        SimpleNamespace(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                active_kv_telemetry={"target": (36, 360, 360, 72)}
            )
        )
    )

    assert fields == {
        "active_kv_source_blocks": 80,
        "active_kv_completed_layers": 36,
        "active_kv_h2d_bytes": 360,
        "active_kv_physical_h2d_bytes": 360,
        "active_kv_physical_loads": 72,
    }
    assert events == [
        (
            "target",
            {
                    "source_blocks": 80,
                    "completed_layers": 36,
                    "h2d_bytes": 360,
                    "physical_h2d_bytes": 360,
                    "physical_loads": 72,
            },
        )
    ]
    assert scheduler._active_kv_telemetry == {}
    assert scheduler._req_status == {}

    scheduler.update_connector_output(
        SimpleNamespace(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                active_kv_telemetry={"target": (36, 360, 360, 72)}
            )
        )
    )
    assert len(events) == 1
    assert scheduler._active_kv_telemetry == {}


def test_active_terminal_merges_history_with_same_step_meta_once() -> None:
    scheduler, request, events = _terminal_scheduler(
        RequestStatus.FINISHED_STOPPED,
        telemetry=(31 * 36, 31 * 360, 31 * 360, 31 * 72),
    )

    _delay, fields = scheduler.request_finished(request)

    assert fields == {
        "active_kv_source_blocks": 80,
        "active_kv_completed_layers": 31 * 36,
        "active_kv_h2d_bytes": 31 * 360,
        "active_kv_physical_h2d_bytes": 31 * 360,
        "active_kv_physical_loads": 31 * 72,
    }
    assert events == []
    assert "target" in scheduler._req_status

    scheduler.update_connector_output(
        SimpleNamespace(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                active_kv_telemetry={"target": (36, 360, 360, 72)}
            )
        )
    )
    assert fields == {
        "active_kv_source_blocks": 80,
        "active_kv_completed_layers": 32 * 36,
        "active_kv_h2d_bytes": 32 * 360,
        "active_kv_physical_h2d_bytes": 32 * 360,
        "active_kv_physical_loads": 32 * 72,
    }
    assert events == [
        (
            "target",
            {
                    "source_blocks": 80,
                    "completed_layers": 32 * 36,
                    "h2d_bytes": 32 * 360,
                    "physical_h2d_bytes": 32 * 360,
                    "physical_loads": 32 * 72,
            },
        )
    ]
    assert scheduler._active_kv_telemetry == {}
    assert scheduler._req_status == {}


def test_active_abort_drops_late_telemetry_without_success() -> None:
    scheduler, request, events = _terminal_scheduler(
        RequestStatus.FINISHED_ABORTED
    )

    _delay, fields = scheduler.request_finished(request)
    assert fields is None
    assert scheduler._active_kv_telemetry == {}
    assert scheduler._req_status == {}

    scheduler.update_connector_output(
        SimpleNamespace(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                active_kv_telemetry={"target": (1, 10, 10, 1)}
            )
        )
    )

    assert events == []
    assert scheduler._active_kv_telemetry == {}


@pytest.mark.parametrize("query_len", (1, 16))
def test_active_attention_80_blocks_uses_ordered_state_contract(
    monkeypatch: pytest.MonkeyPatch, query_len: int
) -> None:
    plan = SimpleNamespace(
        query_start=2,
        query_len=query_len,
        sequence_len=80 * 16 + query_len,
        external_block_count=80,
        scratch_block_ids=tuple(range(64)),
        block_size=16,
        row_index=2,
    )
    metadata = SimpleNamespace(
        active_kv_plan=plan,
        seq_threshold_3D=32,
        block_table=torch.arange(300, dtype=torch.int32).view(3, 100),
        softmax_segm_output=torch.empty((1, 32, 16, 128)),
    )
    workspace = triton_attn.TritonAttentionMetadata.create_active_kv_workspace(
        metadata, plan
    )
    metadata.active_kv_workspace = workspace
    connector = SimpleNamespace(calls=[])
    connector.load_active_kv_layer_chunk = (
        lambda start, count: connector.calls.append((start, count))
    )
    monkeypatch.setattr(triton_attn, "get_kv_transfer_group", lambda: connector)

    attention_calls = []

    def fake_unified_attention(**kwargs):
        ordered_state = kwargs["ordered_softmax_state"]
        attention_calls.append(
            (
                kwargs["ordered_softmax_stage"],
                kwargs["past_only"],
                int(kwargs["seqused_k"][0]),
                kwargs["num_par_softmax_segments"],
                kwargs["defer_segment_reduce"],
                (
                    None
                    if ordered_state is None
                    else tuple(tensor.data_ptr() for tensor in ordered_state)
                ),
                kwargs["ordered_segment_global_seq_len"],
                kwargs["ordered_segment_chunk_start"],
            )
        )
        assert kwargs["softmax_segm_output"] is workspace.ordered_acc
        assert kwargs["softmax_segm_max"] is workspace.ordered_max
        assert kwargs["softmax_segm_expsum"] is workspace.ordered_expsum

    monkeypatch.setattr(triton_attn, "unified_attention", fake_unified_attention)

    reduce_calls = []

    class FakeReduce:
        def __getitem__(self, grid):
            def launch(**kwargs):
                reduce_calls.append(
                    (
                        grid,
                        kwargs["segm_output_ptr"].data_ptr(),
                        kwargs["segm_max_ptr"].data_ptr(),
                        kwargs["segm_expsum_ptr"].data_ptr(),
                        int(kwargs["seq_lens_ptr"][0]),
                        kwargs["NUM_SEGMENTS_PER_SEQ"],
                    )
                )

            return launch

    monkeypatch.setattr(triton_attn, "reduce_segments", FakeReduce())

    impl = object.__new__(triton_attn.TritonAttentionImpl)
    impl.num_heads = 32
    impl.num_kv_heads = 8
    impl.head_size = 128
    impl.scale = 128**-0.5
    impl.alibi_slopes = None
    impl.use_alibi_sqrt = False
    impl.sliding_window = (-1, -1)
    impl.logits_soft_cap = 0.0
    impl.sinks = None
    impl._kv_quant_mode = triton_attn.KVQuantMode.FP8_PER_TOKEN_HEAD
    impl.chunk_lookback = -1
    impl.use_td = False
    query = torch.empty((query_len + 2, 32, 128), dtype=torch.bfloat16)
    output = torch.empty_like(query)
    key = torch.empty((100, 16, 8, 128), dtype=torch.float8_e4m3fn)
    value = torch.empty_like(key)

    workspace_ptrs = (
        workspace.ordered_acc.data_ptr(),
        workspace.ordered_max.data_ptr(),
        workspace.ordered_expsum.data_ptr(),
        workspace.query_start_loc.data_ptr(),
        *(table.data_ptr() for table in workspace.scratch_block_tables),
        *(seq.data_ptr() for seq in workspace.external_seq_lens),
        workspace.local_block_table.data_ptr(),
        workspace.local_seq_lens.data_ptr(),
        workspace.reduce_seq_lens.data_ptr(),
    )
    for _ in range(2):
        impl._forward_active_kv_streaming(
            query,
            output,
            key,
            value,
            metadata,
            None,
            None,
            None,
            torch.empty((100, 16, 8), dtype=torch.float32),
            torch.empty((100, 16, 8), dtype=torch.float32),
            None,
        )

    assert connector.calls == [(0, 64), (64, 16)] * 2
    state_ptrs = tuple(
        tensor.data_ptr()
        for tensor in (
            workspace.ordered_acc,
            workspace.ordered_max,
            workspace.ordered_expsum,
        )
    )
    ordered_state = None if query_len == 1 else state_ptrs
    num_segments = 16 if query_len == 1 else 1
    global_seq_len = plan.sequence_len if query_len == 1 else 0
    ordered_segments = (
        (1, True, 64 * 16, 0),
        (2, True, 16 * 16, 64 * 16),
        (3, False, query_len, 80 * 16),
    )
    assert attention_calls == [
        (
            stage,
            past_only,
            seq_len,
            num_segments,
            query_len == 1,
            ordered_state,
            global_seq_len,
            chunk_start,
        )
        for stage, past_only, seq_len, chunk_start in ordered_segments
    ] * 2
    assert reduce_calls == (
        [
            (
                (query_len, 32),
                workspace.ordered_acc.data_ptr(),
                workspace.ordered_max.data_ptr(),
                workspace.ordered_expsum.data_ptr(),
                plan.sequence_len,
                16,
            )
        ]
        * 2
        if query_len == 1
        else []
    )
    assert workspace_ptrs == (
        workspace.ordered_acc.data_ptr(),
        workspace.ordered_max.data_ptr(),
        workspace.ordered_expsum.data_ptr(),
        workspace.query_start_loc.data_ptr(),
        *(table.data_ptr() for table in workspace.scratch_block_tables),
        *(seq.data_ptr() for seq in workspace.external_seq_lens),
        workspace.local_block_table.data_ptr(),
        workspace.local_seq_lens.data_ptr(),
        workspace.reduce_seq_lens.data_ptr(),
    )


@pytest.mark.parametrize("query_len", (1, 16))
def test_active_cohort_uses_shared_scratch_and_two_local_rows(
    monkeypatch: pytest.MonkeyPatch, query_len: int
) -> None:
    keys = tuple(range(80))
    cohort = ActiveKVCohort(
        (
            ActiveKVLease(
                req_id="child-a",
                keys=keys,
                cpu_block_ids=keys,
                external_block_count=80,
                scratch_block_ids=tuple(range(64)),
                row_index=0,
                query_start=0,
                query_len=query_len,
                sequence_len=80 * 16 + query_len,
            ),
            ActiveKVLease(
                req_id="child-b",
                keys=keys,
                cpu_block_ids=tuple(range(100, 180)),
                external_block_count=80,
                scratch_block_ids=tuple(range(64)),
                row_index=1,
                query_start=query_len,
                query_len=query_len,
                sequence_len=80 * 16 + query_len,
            ),
        )
    )
    metadata = SimpleNamespace(
        active_kv_plan=cohort,
        seq_threshold_3D=32,
        block_table=torch.arange(240, dtype=torch.int32).view(2, 120),
        softmax_segm_output=torch.empty((1, 32, 16, 128)),
    )
    workspace = (
        triton_attn.TritonAttentionMetadata.create_active_kv_cohort_workspace(
            metadata, cohort
        )
    )
    metadata.active_kv_workspace = workspace

    assert workspace.query_start_loc.tolist() == [0, query_len, 2 * query_len]
    assert all(table.shape[0] == 2 for table in workspace.scratch_block_tables)
    assert all(torch.equal(table[0], table[1]) for table in workspace.scratch_block_tables)
    assert torch.equal(workspace.local_block_table[0], metadata.block_table[0, 80:])
    assert torch.equal(workspace.local_block_table[1], metadata.block_table[1, 80:])

    connector = SimpleNamespace(calls=[])
    connector.load_active_kv_layer_chunk = (
        lambda start, count: connector.calls.append((start, count))
    )
    monkeypatch.setattr(triton_attn, "get_kv_transfer_group", lambda: connector)
    attention_calls = []

    def fake_unified_attention(**kwargs):
        attention_calls.append(
            (
                kwargs["ordered_softmax_stage"],
                kwargs["past_only"],
                kwargs["seqused_k"].tolist(),
                kwargs["block_table"].clone(),
                kwargs["q"].shape[0],
            )
        )

    monkeypatch.setattr(triton_attn, "unified_attention", fake_unified_attention)
    reduce_calls = []

    class FakeReduce:
        def __getitem__(self, grid):
            def launch(**kwargs):
                reduce_calls.append(
                    (
                        grid,
                        kwargs["num_seqs"],
                        kwargs["query_start_len_ptr"].tolist(),
                        kwargs["seq_lens_ptr"].tolist(),
                    )
                )

            return launch

    monkeypatch.setattr(triton_attn, "reduce_segments", FakeReduce())
    impl = object.__new__(triton_attn.TritonAttentionImpl)
    impl.num_heads = 32
    impl.num_kv_heads = 8
    impl.head_size = 128
    impl.scale = 128**-0.5
    impl.alibi_slopes = None
    impl.use_alibi_sqrt = False
    impl.sliding_window = (-1, -1)
    impl.logits_soft_cap = 0.0
    impl.sinks = None
    impl._kv_quant_mode = triton_attn.KVQuantMode.FP8_PER_TOKEN_HEAD
    impl.chunk_lookback = -1
    impl.use_td = False
    query = torch.empty((2 * query_len, 32, 128), dtype=torch.bfloat16)
    output = torch.empty_like(query)
    key = torch.empty((300, 16, 8, 128), dtype=torch.float8_e4m3fn)
    value = torch.empty_like(key)

    impl._forward_active_kv_streaming(
        query,
        output,
        key,
        value,
        metadata,
        None,
        None,
        None,
        torch.empty((300, 16, 8), dtype=torch.float32),
        torch.empty((300, 16, 8), dtype=torch.float32),
        None,
    )

    assert connector.calls == [(0, 64), (64, 16)]
    assert [(stage, past, seqs, tokens) for stage, past, seqs, _, tokens in attention_calls] == [
        (1, True, [1024, 1024], 2 * query_len),
        (2, True, [256, 256], 2 * query_len),
        (3, False, [query_len, query_len], 2 * query_len),
    ]
    assert torch.equal(attention_calls[0][3][0], attention_calls[0][3][1])
    assert torch.equal(attention_calls[-1][3], workspace.local_block_table)
    assert reduce_calls == (
        [
            (
                (2 * query_len, 32),
                2,
                [0, query_len, 2 * query_len],
                [80 * 16 + query_len] * 2,
            )
        ]
        if query_len == 1
        else []
    )
