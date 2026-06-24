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
            }
        )
    )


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
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    CpuTensorPayloadStore.clear_global_state()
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
