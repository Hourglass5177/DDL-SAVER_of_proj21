from types import SimpleNamespace

import torch

from src.saver.storage import Tier


def _cfg(tmp_path):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={
                "cpu_capacity_bytes": 1024 * 1024,
                "enable_ssd": False,
                "model_id": "test-model",
                "tokenizer_hash": "test-tokenizer",
                "block_size": 16,
                "payload_store_path": str(tmp_path / "payload-store"),
                "ssd_data_path": str(tmp_path / "saver-ssd" / "data.bin"),
                "ssd_index_path": str(tmp_path / "saver-ssd" / "index.json"),
            }
        )
    )


def _cfg_with_extra(tmp_path, **extra):
    cfg = _cfg(tmp_path)
    cfg.kv_transfer_config.kv_connector_extra_config.update(extra)
    return cfg


def test_connector_fails_fast_when_vllm_multiprocessing_is_enabled(
    tmp_path, monkeypatch
):
    import pytest

    from src.integration.vllm.connector import SAVERConnector
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")

    with pytest.raises(RuntimeError, match="requires VLLM_ENABLE_V1_MULTIPROCESSING=0"):
        SAVERConnector(_cfg(tmp_path), KVConnectorRole.WORKER)


def test_saver_connector_stores_sealed_blocks_on_cpu(tmp_path):
    from src.integration.vllm.connector import SAVERConnector
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    connector = SAVERConnector(_cfg(tmp_path), KVConnectorRole.WORKER)
    request = SimpleNamespace(request_id="r0", prompt_token_ids=list(range(64)))
    kv_layer = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)

    assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
    connector.update_state_after_alloc(request, [0, 1, 2, 3], 0)
    connector.save_kv_layer(
        "layer.0",
        kv_layer,
        SimpleNamespace(request_id="r0"),
        block_ids=[0, 1, 2, 3],
    )
    connector.wait_for_save()

    assert connector._stored_payload_count == 3
    assert connector._eviction._eviction_counter == 0
    assert connector._runtime.lookup_prefix(connector._stored_block_keys).complete_blocks == 3
    ledgers = connector._storage._ledger
    assert len(ledgers) == 3
    assert {ledger.current_tier for ledger in ledgers.values()} == {Tier.CPU}

    connector.start_load_kv(
        SimpleNamespace(request_id="r0"),
        block_ids=[0, 1, 2, 3],
        num_external_tokens=64,
        num_computed_tokens=0,
    )
    assert connector._load_plan_count == 3


def test_saver_connector_positive_hit_requires_complete_file_payload(tmp_path):
    from src.integration.vllm.connector import SAVERConnector
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    writer = SAVERConnector(_cfg(tmp_path), KVConnectorRole.WORKER)
    writer.register_kv_caches({"layer.0": torch.empty(4, 2, 3)})
    request = SimpleNamespace(request_id="r0", prompt_token_ids=list(range(64)))
    writer.update_state_after_alloc(request, [0, 1, 2, 3], 0)
    writer.save_kv_layer(
        "layer.0",
        torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3),
        SimpleNamespace(request_id="r0"),
        block_ids=[0, 1, 2, 3],
    )
    writer.wait_for_save()

    scheduler = SAVERConnector(_cfg(tmp_path), KVConnectorRole.SCHEDULER)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (48, False)
    assert scheduler.get_num_new_matched_tokens(request, 16) == (32, False)


def test_request_finished_keeps_complete_external_blocks_loadable(tmp_path):
    from src.integration.vllm.connector import SAVERConnector
    from src.saver.runtime.catalog import SAVERCatalog
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    SAVERCatalog.clear_global_state()
    connector = SAVERConnector(_cfg(tmp_path), KVConnectorRole.WORKER)
    connector.register_kv_caches({"layer.0": torch.empty(4, 2, 3)})
    request = SimpleNamespace(request_id="r0", prompt_token_ids=list(range(64)))
    connector.update_state_after_alloc(request, [0, 1, 2, 3], 0)
    connector.save_kv_layer(
        "layer.0",
        torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3),
        SimpleNamespace(request_id="r0"),
        block_ids=[0, 1, 2, 3],
    )
    connector.wait_for_save()

    assert connector.get_num_new_matched_tokens(request, 0) == (48, False)
    connector.request_finished(request, [0, 1, 2, 3])
    connector._last_hit_cache.clear()

    assert connector.get_num_new_matched_tokens(request, 0) == (48, False)


def test_saver_connector_loads_file_payload_into_registered_kv_cache(tmp_path):
    from src.integration.vllm.connector import (
        SAVERConnector,
        SAVERConnectorMetadata,
        SAVERRequestMeta,
    )
    from src.saver.telemetry.metrics_collector import SAVERMetrics
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    connector = SAVERConnector(_cfg(tmp_path), KVConnectorRole.WORKER)
    source = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
    target = torch.zeros_like(source)
    connector.register_kv_caches({"layer.0": target})

    request = SimpleNamespace(request_id="r0", prompt_token_ids=list(range(64)))
    connector.update_state_after_alloc(request, [0, 1, 2, 3], 0)
    connector.save_kv_layer(
        "layer.0",
        source,
        SimpleNamespace(request_id="r0"),
        block_ids=[0, 1, 2, 3],
    )
    connector.wait_for_save()
    storage_keys = [
        connector._request_block_id_to_key["r0"][block_id].storage_key()
        for block_id in [0, 1, 2]
    ]

    target.zero_()
    connector.bind_connector_metadata(SAVERConnectorMetadata(requests=[
        SAVERRequestMeta(
            req_id="r0",
            block_ids=[0, 1, 2],
            storage_keys=storage_keys,
            is_store=False,
            num_external_tokens=48,
        )
    ]))
    SAVERMetrics.reset()
    connector.start_load_kv(SimpleNamespace())

    assert torch.equal(target[:3], source[:3])
    assert torch.equal(target[3], torch.zeros_like(target[3]))
    assert connector._loaded_payload_count == 3
    metrics = SAVERMetrics.dump()
    assert metrics["load_handler_call_count"] == 1
    assert metrics["load_block_attempt_count"] == 3
    assert metrics["load_count"] == 3
    assert metrics["load_hit_count"] == 3
    assert metrics["external_hit_tokens"] == 48


def test_saver_connector_v1_partial_payload_records_miss_without_external_hit(tmp_path):
    from src.integration.vllm.connector import (
        SAVERConnector,
        SAVERConnectorMetadata,
        SAVERRequestMeta,
    )
    from src.saver.telemetry.metrics_collector import SAVERMetrics
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    connector = SAVERConnector(_cfg(tmp_path), KVConnectorRole.WORKER)
    target0 = torch.zeros(2, 2, 3)
    target1 = torch.zeros_like(target0)
    connector.register_kv_caches({"layer.0": target0, "layer.1": target1})
    storage_key = "partial"
    assert connector._payload_store.save_block_layer(
        storage_key, "layer.0", torch.ones_like(target0[0]),
    )
    connector.bind_connector_metadata(SAVERConnectorMetadata(requests=[
        SAVERRequestMeta("r0", [0], [storage_key], False, 16),
    ]))

    SAVERMetrics.reset()
    connector.start_load_kv(SimpleNamespace())

    assert torch.equal(target0[0], torch.ones_like(target0[0]))
    assert torch.equal(target1, torch.zeros_like(target1))
    metrics = SAVERMetrics.dump()
    assert metrics["load_handler_call_count"] == 1
    assert metrics["load_block_attempt_count"] == 1
    assert metrics["load_count"] == 1
    assert metrics["load_hit_count"] == 0
    assert metrics["load_miss_count"] == 1
    assert metrics["external_hit_tokens"] == 0


def test_saver_connector_v2_partial_payload_is_not_copied_or_counted(tmp_path):
    from src.integration.vllm.connector import SAVERConnectorMetadata, SAVERRequestMeta
    from src.integration.vllm.connector_v2 import SAVERConnectorV2
    from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore
    from src.saver.telemetry.metrics_collector import SAVERMetrics
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    CpuTensorPayloadStore.clear_global_state()
    connector = SAVERConnectorV2(
        _cfg_with_extra(
            tmp_path,
            enable_multi_layer_transfer=False,
            enable_packed_payload=False,
        ),
        KVConnectorRole.WORKER,
    )
    target0 = torch.zeros(2, 2, 3)
    target1 = torch.zeros_like(target0)
    connector.register_kv_caches({"layer.0": target0, "layer.1": target1})
    assert connector._payload_store.save_block_layer(
        "partial-v2", "layer.0", torch.ones_like(target0[0])
    )
    connector.bind_connector_metadata(SAVERConnectorMetadata(requests=[
        SAVERRequestMeta("r0", [0], ["partial-v2"], False, 16),
    ]))

    SAVERMetrics.reset()
    connector.start_load_kv(SimpleNamespace())

    assert torch.equal(target0, torch.zeros_like(target0))
    assert torch.equal(target1, torch.zeros_like(target1))
    metrics = SAVERMetrics.dump()
    assert metrics["load_count"] == 1
    assert metrics["load_hit_count"] == 0
    assert metrics["load_miss_count"] == 1
    assert metrics["external_hit_tokens"] == 0


def test_saver_connector_v2_rejects_retired_runtime_compression(tmp_path):
    import pytest

    from src.integration.vllm.connector_v2 import SAVERConnectorV2
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    config = _cfg_with_extra(
        tmp_path,
        compression={"method": "per_tensor", "bits": 8},
    )

    with pytest.raises(RuntimeError, match="runtime compression is retired"):
        SAVERConnectorV2(config, KVConnectorRole.WORKER)


def test_async_persist_callbacks_serialize_control_plane_updates(tmp_path):
    import threading
    import time

    from src.integration.vllm.connector import SAVERConnector
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    connector = SAVERConnector(_cfg(tmp_path), KVConnectorRole.WORKER)
    connector.register_kv_caches({"layer.0": torch.empty(2, 2, 3),
                                  "layer.1": torch.empty(2, 2, 3)})
    start = threading.Barrier(3)
    state_lock = threading.Lock()
    active = 0
    max_active = 0

    def observe_demotion(_storage_key):
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.02)
        with state_lock:
            active -= 1

    connector._maybe_demote_to_ssd = observe_demotion

    def persist(storage_key, layer_name):
        start.wait()
        connector._record_async_persist_success(storage_key, layer_name, 0)

    workers = [
        threading.Thread(target=persist, args=("k0", "layer.0")),
        threading.Thread(target=persist, args=("k1", "layer.1")),
    ]
    for worker in workers:
        worker.start()
    start.wait()
    for worker in workers:
        worker.join(timeout=2)

    assert all(not worker.is_alive() for worker in workers)
    assert max_active == 1


def test_saver_connector_v2_loads_memory_payload_without_pt_files(tmp_path):
    from src.integration.vllm.connector import (
        SAVERConnectorMetadata,
        SAVERRequestMeta,
    )
    from src.integration.vllm.connector_v2 import SAVERConnectorV2
    from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore
    from src.saver.runtime.catalog import SAVERCatalog
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    CpuTensorPayloadStore.clear_global_state()
    SAVERCatalog.clear_global_state()
    connector = SAVERConnectorV2(_cfg(tmp_path), KVConnectorRole.WORKER)
    source = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
    target = torch.zeros_like(source)
    connector.register_kv_caches({"layer.0": target})

    request = SimpleNamespace(request_id="r0", prompt_token_ids=list(range(64)))
    connector.update_state_after_alloc(request, [0, 1, 2, 3], 0)
    connector.save_kv_layer(
        "layer.0",
        source,
        SimpleNamespace(request_id="r0"),
        block_ids=[0, 1, 2, 3],
    )
    connector.wait_for_save()
    storage_keys = [
        connector._request_block_id_to_key["r0"][block_id].storage_key()
        for block_id in [0, 1, 2]
    ]

    target.zero_()
    connector.bind_connector_metadata(SAVERConnectorMetadata(requests=[
        SAVERRequestMeta(
            req_id="r0",
            block_ids=[0, 1, 2],
            storage_keys=storage_keys,
            is_store=False,
            num_external_tokens=48,
        )
    ]))
    connector.start_load_kv(SimpleNamespace())

    assert torch.equal(target[:3], source[:3])
    assert torch.equal(target[3], torch.zeros_like(target[3]))
    assert connector._loaded_payload_count == 3
    assert list((tmp_path / "payload-store").glob("**/*.pt")) == []


def test_saver_connector_v2_packs_by_default_when_allocator_available(tmp_path):
    from src.integration.vllm.connector_v2 import SAVERConnectorV2
    from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    CpuTensorPayloadStore.clear_global_state()
    connector = SAVERConnectorV2(_cfg(tmp_path), KVConnectorRole.WORKER)
    connector.register_kv_caches({"layer.0": torch.empty(4, 2, 16, 1, 3)})
    request = SimpleNamespace(request_id="r0", prompt_token_ids=list(range(64)))
    connector.update_state_after_alloc(request, [0, 1, 2, 3], 0)
    connector.save_kv_layer(
        "layer.0",
        torch.arange(4 * 2 * 16 * 1 * 3, dtype=torch.float32).reshape(4, 2, 16, 1, 3),
        SimpleNamespace(request_id="r0"),
        block_ids=[0, 1, 2, 3],
    )
    connector.wait_for_save()
    storage_key = connector._request_block_id_to_key["r0"][0].storage_key()

    if connector._payload_store.load_packed_block(storage_key) is None:
        assert connector._payload_store.has_complete_block(storage_key)
    else:
        packed = connector._payload_store.load_packed_block(storage_key)
        assert packed is not None
        assert tuple(packed.shape[:3]) == (2, 1, 16)


def test_saver_connector_v2_can_disable_packed_payload(tmp_path):
    from src.integration.vllm.connector_v2 import SAVERConnectorV2
    from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    CpuTensorPayloadStore.clear_global_state()
    connector = SAVERConnectorV2(
        _cfg_with_extra(tmp_path, enable_packed_payload=False),
        KVConnectorRole.WORKER,
    )
    connector.register_kv_caches({"layer.0": torch.empty(4, 2, 3)})
    request = SimpleNamespace(request_id="r0", prompt_token_ids=list(range(64)))
    connector.update_state_after_alloc(request, [0, 1, 2, 3], 0)
    connector.save_kv_layer(
        "layer.0",
        torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3),
        SimpleNamespace(request_id="r0"),
        block_ids=[0, 1, 2, 3],
    )
    connector.wait_for_save()
    storage_key = connector._request_block_id_to_key["r0"][0].storage_key()

    connector.request_finished(request, [0, 1, 2, 3])

    assert connector._payload_store.load_packed_block(storage_key) is None
    assert connector._payload_store.has_complete_block(storage_key)


def test_saver_connector_v2_persists_all_layers_before_marking_block_complete(tmp_path):
    from src.integration.vllm.connector import SAVERConnectorMetadata, SAVERRequestMeta
    from src.integration.vllm.connector_v2 import SAVERConnectorV2
    from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore
    from src.saver.runtime.catalog import SAVERCatalog
    from src.saver.telemetry.metrics_collector import SAVERMetrics
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    CpuTensorPayloadStore.clear_global_state()
    SAVERCatalog.clear_global_state()
    SAVERMetrics.reset()
    connector = SAVERConnectorV2(
        _cfg_with_extra(tmp_path, enable_mlt_save=False, enable_packed_payload=False),
        KVConnectorRole.WORKER,
    )
    source0 = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
    source1 = source0 + 100
    target0 = torch.zeros_like(source0)
    target1 = torch.zeros_like(source1)
    connector.register_kv_caches({"layer.0": target0, "layer.1": target1})

    request = SimpleNamespace(request_id="r0", prompt_token_ids=list(range(64)))
    connector.update_state_after_alloc(request, [0, 1, 2, 3], 0)
    connector.save_kv_layer("layer.0", source0, SimpleNamespace(request_id="r0"),
                            block_ids=[0, 1, 2, 3])
    connector.save_kv_layer("layer.1", source1, SimpleNamespace(request_id="r0"),
                            block_ids=[0, 1, 2, 3])
    connector.wait_for_save()

    storage_keys = [
        connector._request_block_id_to_key["r0"][block_id].storage_key()
        for block_id in [0, 1, 2]
    ]
    assert set(storage_keys).issubset(connector._stored_block_keys)
    assert all(connector._payload_store.has_complete_block(key) for key in storage_keys)
    assert SAVERMetrics.dump()["save_count"] == 6

    connector.bind_connector_metadata(SAVERConnectorMetadata(requests=[
        SAVERRequestMeta("r0", [0, 1, 2], storage_keys, False, 48),
    ]))
    connector.start_load_kv(SimpleNamespace())

    assert torch.equal(target0[:3], source0[:3])
    assert torch.equal(target1[:3], source1[:3])


def test_saver_connector_v2_manifest_does_not_claim_payload_only_hit(tmp_path):
    from src.integration.vllm.connector_v2 import SAVERConnectorV2
    from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore
    from src.saver.runtime.catalog import SAVERCatalog
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    manifest_root = tmp_path / "manifest"
    cfg = _cfg_with_extra(
        tmp_path,
        v2_manifest_root=str(manifest_root),
        enable_mlt_save=False,
        enable_packed_payload=False,
    )
    CpuTensorPayloadStore.clear_global_state()
    SAVERCatalog.clear_global_state()
    writer = SAVERConnectorV2(cfg, KVConnectorRole.WORKER)
    writer.register_kv_caches({"layer.0": torch.empty(4, 2, 3)})
    request = SimpleNamespace(request_id="r0", prompt_token_ids=list(range(64)))
    writer.update_state_after_alloc(request, [0, 1, 2, 3], 0)
    writer.save_kv_layer(
        "layer.0",
        torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3),
        SimpleNamespace(request_id="r0"),
        block_ids=[0, 1, 2, 3],
    )
    writer.wait_for_save()
    writer._shared_manifest.set_stored_token_ids(list(range(64)))

    # Simulate a scheduler process: no class-level payloads or catalog survive.
    CpuTensorPayloadStore.clear_global_state()
    SAVERCatalog.clear_global_state()
    scheduler = SAVERConnectorV2(cfg, KVConnectorRole.SCHEDULER)

    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)


def test_compatibility_keys_never_reuse_another_requests_tokens(tmp_path):
    from src.integration.vllm.block_planner import block_keys_for_request
    from src.integration.vllm.connector_v2 import SAVERConnectorV2
    from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore
    from src.saver.runtime.catalog import SAVERCatalog
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    CpuTensorPayloadStore.clear_global_state()
    SAVERCatalog.clear_global_state()
    connector = SAVERConnectorV2(
        _cfg_with_extra(tmp_path, enable_packed_payload=False),
        KVConnectorRole.SCHEDULER,
    )
    connector.register_kv_caches({"layer.0": torch.empty(4, 2, 3)})
    other_tokens = list(range(100, 132))
    other_request = SimpleNamespace(prompt_token_ids=other_tokens)
    other_keys = block_keys_for_request(other_request, connector._geometry)
    for key in other_keys:
        assert connector._payload_store.save_block_layer(
            key.storage_key(), "layer.0", torch.ones(2, 3)
        )
    connector._payload_store.set_stored_token_ids(other_tokens)

    current = SimpleNamespace(
        request_id="current",
        prompt_token_ids=list(range(32)),
        num_tokens=32,
    )

    assert connector.get_num_new_matched_tokens(current, 0) == (0, False)


def test_saver_connector_builds_load_metadata_after_external_allocation(tmp_path):
    from src.integration.vllm.connector import SAVERConnectorMetadata
    from src.integration.vllm.connector_v2 import SAVERConnectorV2
    from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore
    from src.saver.runtime.catalog import SAVERCatalog
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    manifest_root = tmp_path / "manifest"
    cfg = _cfg_with_extra(tmp_path, v2_manifest_root=str(manifest_root))
    source = SAVERConnectorV2(cfg, KVConnectorRole.WORKER)
    source.register_kv_caches({"layer.0": torch.empty(4, 2, 3)})
    request = SimpleNamespace(request_id="r0", prompt_token_ids=list(range(64)))
    source.update_state_after_alloc(request, [0, 1, 2, 3], 0)
    source.save_kv_layer(
        "layer.0",
        torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3),
        SimpleNamespace(request_id="r0"),
        block_ids=[0, 1, 2, 3],
    )
    source.wait_for_save()
    source._shared_manifest.set_stored_token_ids(list(range(64)))

    CpuTensorPayloadStore.clear_global_state()
    SAVERCatalog.clear_global_state()
    scheduler = SAVERConnectorV2(cfg, KVConnectorRole.SCHEDULER)
    scheduler.update_state_after_alloc(request, [10, 11, 12, 13], 48)
    meta = scheduler.build_connector_meta(SimpleNamespace(scheduled_new_reqs=[]))

    assert isinstance(meta, SAVERConnectorMetadata)
    assert len(meta.requests) == 1
    load_request = meta.requests[0]
    assert not load_request.is_store
    assert load_request.block_ids == [10, 11, 12]
    assert len(load_request.storage_keys) == 3


def test_saver_connector_v2_ssd_demote_and_promote_moves_payload(tmp_path):
    from src.integration.vllm.connector_v2 import SAVERConnectorV2
    from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore
    from src.saver.runtime.catalog import SAVERCatalog, SAVERObjectState
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    CpuTensorPayloadStore.clear_global_state()
    SAVERCatalog.clear_global_state()
    connector = SAVERConnectorV2(_cfg_with_extra(tmp_path, enable_ssd=True),
                                 KVConnectorRole.WORKER)
    source0 = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
    source1 = source0 + 100
    connector.register_kv_caches({"layer.0": torch.zeros_like(source0),
                                  "layer.1": torch.zeros_like(source1)})
    request = SimpleNamespace(request_id="r0", prompt_token_ids=list(range(64)))
    connector.update_state_after_alloc(request, [0, 1, 2, 3], 0)
    connector.save_kv_layer("layer.0", source0, SimpleNamespace(request_id="r0"),
                            block_ids=[0, 1, 2, 3])
    connector.save_kv_layer("layer.1", source1, SimpleNamespace(request_id="r0"),
                            block_ids=[0, 1, 2, 3])
    connector.wait_for_save()

    storage_key = connector._request_block_id_to_key["r0"][0].storage_key()
    assert connector._storage.get_ledger(f"{storage_key}|layer.0") is None
    assert connector._storage.get_ledger(f"{storage_key}|layer.1") is None
    assert connector._demote_payload_block_to_ssd(storage_key) > 0
    assert connector._runtime.catalog.get(storage_key).state == SAVERObjectState.SSD_READY
    assert not connector._payload_store.has_complete_block(storage_key)
    assert connector._has_complete_ssd_block(storage_key)

    restored = connector._load_from_ssd(storage_key, ["layer.0", "layer.1"])
    assert torch.equal(restored["layer.0"], source0[0])
    assert torch.equal(restored["layer.1"], source1[0])
    assert connector._payload_store.has_complete_block(storage_key)
    assert connector._runtime.catalog.get(storage_key).state == SAVERObjectState.CPU_READY


def test_saver_connector_v2_ssd_corruption_is_not_published_as_hit(tmp_path):
    from src.integration.vllm.connector_v2 import SAVERConnectorV2
    from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore
    from src.saver.runtime.catalog import SAVERCatalog, SAVERObjectState
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    CpuTensorPayloadStore.clear_global_state()
    SAVERCatalog.clear_global_state()
    connector = SAVERConnectorV2(
        _cfg_with_extra(tmp_path, enable_ssd=True), KVConnectorRole.WORKER,
    )
    source = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
    connector.register_kv_caches({"layer.0": torch.zeros_like(source)})
    request = SimpleNamespace(request_id="r0", prompt_token_ids=list(range(64)))
    connector.update_state_after_alloc(request, [0, 1, 2, 3], 0)
    connector.save_kv_layer(
        "layer.0", source, SimpleNamespace(request_id="r0"),
        block_ids=[0, 1, 2, 3],
    )
    connector.wait_for_save()

    storage_key = connector._request_block_id_to_key["r0"][0].storage_key()
    assert connector._demote_payload_block_to_ssd(storage_key) > 0
    ledger = connector._storage.get_ledger(f"{storage_key}|layer.0")
    assert ledger is not None
    allocation = connector._ssd_tier._allocations[ledger.alloc_id]
    with connector._ssd_tier._data_path.open("r+b") as data_file:
        data_file.seek(allocation.offset + connector._ssd_tier._HEADER_SIZE)
        original = data_file.read(1)
        data_file.seek(allocation.offset + connector._ssd_tier._HEADER_SIZE)
        data_file.write(bytes([original[0] ^ 0xFF]))

    assert not connector._has_complete_payload(storage_key)
    assert not connector._payload_store.has_complete_block(storage_key)
    assert connector._runtime.catalog.get(storage_key).state == SAVERObjectState.SSD_READY


def test_serialized_ssd_payload_rejects_corruption(tmp_path):
    from src.integration.vllm.connector import SAVERConnector
    from src.integration.vllm.connector_v2 import _deserialize_kv_block
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    connector = SAVERConnector(_cfg(tmp_path), KVConnectorRole.WORKER)
    source = torch.arange(24, dtype=torch.float32).reshape(2, 2, 2, 3)
    payload = connector._serialize_kv_block("layer.0", source)

    restored = _deserialize_kv_block(payload)
    assert restored is not None
    assert torch.equal(restored, source)

    corrupted = payload[:-1] + bytes([payload[-1] ^ 0xFF])
    assert _deserialize_kv_block(corrupted) is None


def test_mlt_save_failure_falls_back_immediately(tmp_path):
    from src.integration.vllm.connector_v2 import SAVERConnectorV2
    from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    CpuTensorPayloadStore.clear_global_state()
    connector = SAVERConnectorV2(
        _cfg_with_extra(tmp_path, enable_multi_layer_transfer=True),
        KVConnectorRole.WORKER,
    )
    layer0 = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3)
    layer1 = layer0 + 100
    connector.register_kv_caches({"layer.0": layer0, "layer.1": layer1})
    connector._deferred_saves["fallback"] = {
        "block_ids": {1},
        "token_start": 16,
    }
    connector._dirty_pack_keys.add("fallback")

    connector._fallback_deferred_block_to_per_layer("fallback")
    connector._async_saver.wait_all()

    assert connector._payload_store.has_complete_block("fallback")
    assert torch.equal(
        connector._payload_store.load_block_layer("fallback", "layer.0"),
        layer0[1],
    )


def test_saver_connector_v2_unpack_skips_out_of_range_packed_block(tmp_path):
    from src.integration.vllm.connector import SAVERRequestMeta
    from src.integration.vllm.connector_v2 import SAVERConnectorV2
    from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore, _PackedPayload
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    CpuTensorPayloadStore.clear_global_state()
    connector = SAVERConnectorV2(
        _cfg_with_extra(tmp_path, enable_multi_layer_transfer=False),
        KVConnectorRole.WORKER,
    )
    target = torch.zeros(4, 2, 16, 1, 3)
    connector.register_kv_caches({"layer.0": target})
    packed = torch.ones(2, 1, 16, 3)
    storage_key = "packed-block"
    with CpuTensorPayloadStore._lock:
        CpuTensorPayloadStore._payloads[storage_key]["_packed"] = _PackedPayload(
            memory_obj=packed,
            layer_order=("layer.0",),
            layer_shapes={"layer.0": (2, 16, 1, 3)},
        )

    loaded_keys: set[str] = set()
    loaded = connector._load_packed_blocks_unpack(
        SAVERRequestMeta(
            req_id="r0",
            block_ids=[4],
            storage_keys=[storage_key],
            is_store=False,
            num_external_tokens=16,
        ),
        loaded_keys,
    )

    assert loaded == 0
    assert loaded_keys == set()
    assert torch.equal(target, torch.zeros_like(target))


def test_saver_connector_v2_unpack_records_real_external_load(tmp_path):
    from src.integration.vllm.connector import SAVERRequestMeta
    from src.integration.vllm.connector_v2 import SAVERConnectorV2
    from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore, _PackedPayload
    from src.saver.telemetry.metrics_collector import SAVERMetrics
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    CpuTensorPayloadStore.clear_global_state()
    SAVERMetrics.reset()
    connector = SAVERConnectorV2(
        _cfg_with_extra(tmp_path, enable_multi_layer_transfer=False),
        KVConnectorRole.WORKER,
    )
    target = torch.zeros(4, 2, 16, 1, 3)
    connector.register_kv_caches({"layer.0": target})
    storage_key = "packed-block"
    with CpuTensorPayloadStore._lock:
        CpuTensorPayloadStore._payloads[storage_key]["_packed"] = _PackedPayload(
            memory_obj=torch.ones(2, 1, 16, 3),
            layer_order=("layer.0",),
            layer_shapes={"layer.0": (2, 16, 1, 3)},
        )

    loaded_keys: set[str] = set()
    loaded = connector._load_packed_blocks_unpack(
        SAVERRequestMeta("r0", [0], [storage_key], False, 16),
        loaded_keys,
    )

    assert loaded == 1
    assert loaded_keys == {storage_key}
    assert torch.equal(target[0], torch.ones_like(target[0]))
    metrics = SAVERMetrics.dump()
    assert metrics["load_count"] == 1
    assert metrics["load_hit_count"] == 1
    assert metrics["external_hit_tokens"] == 16


def test_ssd_demote_moves_layer_keys_and_updates_logical_catalog(tmp_path):
    from src.integration.vllm.connector import SAVERConnector
    from src.saver.runtime.catalog import SAVERCatalog, SAVERObjectState
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    SAVERCatalog.clear_global_state()
    connector = SAVERConnector(
        _cfg_with_extra(
            tmp_path,
            enable_ssd=True,
            cpu_capacity_bytes=64,
            ssd_capacity_bytes=1024,
        ),
        KVConnectorRole.WORKER,
    )
    connector.register_kv_caches({
        "layer.0": torch.empty(1, 2, 3),
        "layer.1": torch.empty(1, 2, 3),
    })
    base_key = "logical-block"
    payload = b"x" * 32
    for layer_name in ["layer.0", "layer.1"]:
        layer_key = f"{base_key}|{layer_name}"
        assert connector._storage.register_block(layer_key, len(payload), preferred_tier=Tier.CPU)
        assert connector._storage.write_payload(layer_key, payload)
        connector._runtime.record_layer_saved(base_key, layer_name, tier=Tier.CPU, byte_size=len(payload))

    connector._maybe_demote_to_ssd(base_key)
    assert connector._runtime.movement.stats()["queued"] == 1

    connector._drain_movement_queue()

    assert connector._storage.get_tier(f"{base_key}|layer.0") == Tier.SSD
    assert connector._storage.get_tier(f"{base_key}|layer.1") == Tier.SSD
    assert connector._runtime.catalog.get(base_key).state == SAVERObjectState.SSD_READY


def test_stale_demote_generation_rolls_physical_layers_back(tmp_path):
    from src.integration.vllm.connector import SAVERConnector
    from src.saver.runtime.catalog import SAVERCatalog, SAVERObjectState
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    SAVERCatalog.clear_global_state()
    connector = SAVERConnector(
        _cfg_with_extra(
            tmp_path,
            enable_ssd=True,
            cpu_capacity_bytes=64,
            ssd_capacity_bytes=1024,
        ),
        KVConnectorRole.WORKER,
    )
    connector.register_kv_caches({"layer.0": torch.empty(1, 2, 3)})
    base_key = "stale-block"
    layer_key = f"{base_key}|layer.0"
    payload = b"x" * 32
    assert connector._storage.register_block(layer_key, len(payload), preferred_tier=Tier.CPU)
    assert connector._storage.write_payload(layer_key, payload)
    connector._runtime.record_layer_saved(
        base_key, "layer.0", tier=Tier.CPU, byte_size=len(payload)
    )
    connector._maybe_demote_to_ssd(base_key)
    connector._runtime.catalog.begin_transition(
        base_key, SAVERObjectState.STAGING_TO_CPU
    )

    connector._drain_movement_queue()

    assert connector._storage.get_tier(layer_key) == Tier.CPU
    assert connector._runtime.catalog.get(base_key).state == SAVERObjectState.STAGING_TO_CPU


def test_explicit_load_rejection_does_not_use_compatibility_fallback(
    tmp_path, monkeypatch
):
    from src.integration.vllm.connector import SAVERConnector
    from src.saver.runtime.policy_engine import SAVERDecision
    from src.saver.runtime.runtime import RuntimeLookup
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    connector = SAVERConnector(_cfg(tmp_path), KVConnectorRole.SCHEDULER)
    request = SimpleNamespace(request_id="rejected", prompt_token_ids=list(range(32)))
    rejected = SAVERDecision("load", False, None, -1.0, "apc_already_better")
    monkeypatch.setattr(
        connector._runtime,
        "evaluate_load",
        lambda *_args, **_kwargs: (RuntimeLookup(0, 0, ()), rejected),
    )
    monkeypatch.setattr(
        connector,
        "_alt_block_keys_from_stored",
        lambda: (_ for _ in ()).throw(AssertionError("fallback must not run")),
    )

    connector.update_state_after_alloc(request, [0, 1], 16)

    assert "rejected" not in connector._pending_loads
