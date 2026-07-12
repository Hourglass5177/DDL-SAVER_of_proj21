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
    assert connector._eviction._eviction_counter == 3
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
    connector.start_load_kv(SimpleNamespace())

    assert torch.equal(target[:3], source[:3])
    assert torch.equal(target[3], torch.zeros_like(target[3]))
    assert connector._loaded_payload_count == 3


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
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    CpuTensorPayloadStore.clear_global_state()
    SAVERCatalog.clear_global_state()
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

    connector.bind_connector_metadata(SAVERConnectorMetadata(requests=[
        SAVERRequestMeta("r0", [0, 1, 2], storage_keys, False, 48),
    ]))
    connector.start_load_kv(SimpleNamespace())

    assert torch.equal(target0[:3], source0[:3])
    assert torch.equal(target1[:3], source1[:3])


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
    assert connector._demote_payload_block_to_ssd(storage_key) > 0
    assert connector._runtime.catalog.get(storage_key).state == SAVERObjectState.SSD_READY
    assert not connector._payload_store.has_complete_block(storage_key)
    assert connector._has_complete_ssd_block(storage_key)

    restored = connector._load_from_ssd(storage_key, ["layer.0", "layer.1"])
    assert torch.equal(restored["layer.0"], source0[0])
    assert torch.equal(restored["layer.1"], source1[0])
    assert connector._payload_store.has_complete_block(storage_key)
    assert connector._runtime.catalog.get(storage_key).state == SAVERObjectState.CPU_READY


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
