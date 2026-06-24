import torch

from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore


def test_memory_payload_store_round_trip_without_files(tmp_path):
    CpuTensorPayloadStore.clear_global_state()
    store = CpuTensorPayloadStore(str(tmp_path))
    store.set_known_layers(["layer.0", "layer.1"])

    source = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    assert store.save_block_layer("k0", "layer.0", source)
    assert not store.has_complete_block("k0")

    assert store.save_block_layer("k0", "layer.1", source + 1)
    assert store.has_complete_block("k0")
    loaded = store.load_block_layer("k0", "layer.1")

    assert torch.equal(loaded, source + 1)
    assert list(tmp_path.glob("**/*.pt")) == []


def test_memory_payload_store_shares_state_across_instances():
    CpuTensorPayloadStore.clear_global_state()
    writer = CpuTensorPayloadStore()
    reader = CpuTensorPayloadStore()
    writer.set_known_layers(["layer.0"])
    writer.set_stored_token_ids([1, 2, 3])

    assert writer.save_block_layer("k0", "layer.0", torch.ones(1))

    assert reader.has_complete_block("k0")
    assert torch.equal(reader.load_block_layer("k0", "layer.0"), torch.ones(1))
    assert reader.get_stored_token_ids() == [1, 2, 3]


def test_memory_payload_store_invalidates_negative_cache_across_instances():
    CpuTensorPayloadStore.clear_global_state()
    scheduler = CpuTensorPayloadStore()
    worker = CpuTensorPayloadStore()
    worker.set_known_layers(["layer.0"])

    assert not scheduler.has_complete_block("k0")
    assert worker.save_block_layer("k0", "layer.0", torch.ones(1))

    assert scheduler.has_complete_block("k0")


def test_memory_payload_store_evicts_lru_blocks_to_capacity():
    CpuTensorPayloadStore.clear_global_state()
    store = CpuTensorPayloadStore(capacity_bytes=8)
    store.set_known_layers(["layer.0"])

    assert store.save_block_layer("k0", "layer.0", torch.ones(1, dtype=torch.float32))
    assert store.save_block_layer("k1", "layer.0", torch.ones(1, dtype=torch.float32))
    assert store.has_complete_block("k0")
    assert store.has_complete_block("k1")

    assert store.save_block_layer("k2", "layer.0", torch.ones(1, dtype=torch.float32))

    assert not store.has_complete_block("k0")
    assert store.has_complete_block("k1")
    assert store.has_complete_block("k2")
    assert CpuTensorPayloadStore.stats()["used_bytes"] <= 8


def test_memory_payload_store_loads_many_layers_in_one_lookup():
    CpuTensorPayloadStore.clear_global_state()
    store = CpuTensorPayloadStore()
    store.set_known_layers(["layer.0", "layer.1"])

    assert store.save_block_layer("k0", "layer.0", torch.ones(1))
    assert store.save_block_layer("k0", "layer.1", torch.ones(1) * 2)

    loaded = store.load_block_layers("k0", ["layer.0", "layer.1", "missing"])

    assert set(loaded) == {"layer.0", "layer.1"}
    assert torch.equal(loaded["layer.0"], torch.ones(1))
    assert torch.equal(loaded["layer.1"], torch.ones(1) * 2)
