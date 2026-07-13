import torch

from src.saver.dataplane.memory_payload_store import (
    CpuTensorPayloadStore,
    SharedPayloadManifest,
)


class _FakeMemoryObj:
    def __init__(self, tensor):
        self.tensor = tensor

    def get_size(self):
        return self.tensor.numel() * self.tensor.element_size()


class _FakeAllocator:
    def __init__(self):
        self.freed = []
        self.allocated = []

    def allocate(self, shape, dtype, *_args):
        obj = _FakeMemoryObj(torch.empty(tuple(shape), dtype=dtype))
        self.allocated.append(obj)
        return obj

    def free(self, obj):
        self.freed.append(obj)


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


def test_shared_payload_manifest_exposes_only_complete_blocks(tmp_path):
    writer = SharedPayloadManifest(tmp_path / "manifest")
    reader = SharedPayloadManifest(tmp_path / "manifest")

    writer.set_stored_token_ids([1, 2, 3])
    writer.mark_complete("block-0")

    assert reader.get_stored_token_ids() == [1, 2, 3]
    assert reader.has_complete_block("block-0")
    assert not reader.has_complete_block("block-1")

    writer.remove("block-0")
    assert not reader.has_complete_block("block-0")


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


def test_memory_payload_store_packed_block_remains_complete_and_loadable():
    CpuTensorPayloadStore.clear_global_state()
    store = CpuTensorPayloadStore(allocator=_FakeAllocator())
    store.set_known_layers(["layer.0", "layer.1"])
    layer0 = torch.arange(2 * 3 * 2 * 4, dtype=torch.float32).reshape(2, 3, 2, 4)
    layer1 = layer0 + 100

    assert store.save_block_layer("k0", "layer.0", layer0)
    assert store.save_block_layer("k0", "layer.1", layer1)
    assert store.try_pack_contiguous("k0")

    assert store.has_complete_block("k0")
    packed = store.load_packed_block("k0")
    loaded = store.load_block_layers("k0", ["layer.0", "layer.1"], keep_cpu=True)

    assert packed is not None
    assert packed.shape == (2, 2, 3, 8)
    assert torch.equal(loaded["layer.0"], layer0)
    assert torch.equal(loaded["layer.1"], layer1)


def test_memory_payload_store_direct_packed_waits_for_all_layers():
    CpuTensorPayloadStore.clear_global_state()
    allocator = _FakeAllocator()
    store = CpuTensorPayloadStore(allocator=allocator)
    store.set_known_layers(["layer.0", "layer.1"])
    layer0 = torch.arange(2 * 3 * 2 * 4, dtype=torch.float32).reshape(2, 3, 2, 4)
    layer1 = layer0 + 100

    assert store.save_block_layer("k0", "layer.0", layer0)
    assert store.load_packed_block("k0") is None
    assert not store.has_complete_block("k0")

    assert store.save_block_layer("k0", "layer.1", layer1)

    packed = store.load_packed_block("k0")
    loaded = store.load_block_layers("k0", ["layer.0", "layer.1"], keep_cpu=True)

    assert packed is not None
    assert packed.shape == (2, 2, 3, 8)
    assert len(allocator.allocated) == 1
    assert store.has_complete_block("k0")
    assert torch.equal(loaded["layer.0"], layer0)
    assert torch.equal(loaded["layer.1"], layer1)


def test_memory_payload_store_new_layer_updates_direct_packed_layout():
    CpuTensorPayloadStore.clear_global_state()
    allocator = _FakeAllocator()
    store = CpuTensorPayloadStore(allocator=allocator)
    store.set_known_layers(["layer.0"])
    original = torch.zeros(2, 3, 2, 4)
    replacement = torch.ones(2, 3, 2, 4)

    assert store.save_block_layer("k0", "layer.0", original)
    assert store.try_pack_contiguous("k0")
    assert store.save_block_layer("k0", "layer.0", replacement)

    assert store.load_packed_block("k0") is not None
    assert torch.equal(store.load_block_layer("k0", "layer.0"), replacement)


def test_save_packed_block_enforces_capacity_and_updates_version():
    CpuTensorPayloadStore.clear_global_state()
    store = CpuTensorPayloadStore(capacity_bytes=16, allocator=_FakeAllocator())
    store.set_known_layers(["layer.0"])
    packed = torch.ones(2, 1, 1, 1)

    assert CpuTensorPayloadStore.save_packed_block("k0", packed, ["layer.0"])
    assert CpuTensorPayloadStore.save_packed_block("k1", packed, ["layer.0"])
    version = CpuTensorPayloadStore.stats()["version"]
    assert CpuTensorPayloadStore.save_packed_block("k2", packed, ["layer.0"])

    assert not store.has_complete_block("k0")
    assert store.has_complete_block("k1")
    assert store.has_complete_block("k2")
    stats = CpuTensorPayloadStore.stats()
    assert stats["used_bytes"] <= stats["capacity_bytes"]
    assert stats["version"] > version


def test_save_packed_block_rejects_oversize_without_losing_old_value():
    CpuTensorPayloadStore.clear_global_state()
    store = CpuTensorPayloadStore(capacity_bytes=8, allocator=_FakeAllocator())
    store.set_known_layers(["layer.0"])
    original = torch.ones(2, 1, 1, 1)
    oversized = torch.zeros(2, 1, 2, 1)

    assert CpuTensorPayloadStore.save_packed_block("k0", original, ["layer.0"])
    assert not CpuTensorPayloadStore.save_packed_block(
        "k0", oversized, ["layer.0"]
    )

    assert torch.equal(store.load_packed_block("k0"), original)
    assert CpuTensorPayloadStore.stats()["used_bytes"] == 8


def test_capacity_rejection_preserves_old_blocks_when_demotion_fails():
    CpuTensorPayloadStore.clear_global_state()
    store = CpuTensorPayloadStore(capacity_bytes=16, allocator=_FakeAllocator())
    store.set_known_layers(["layer.0"])
    packed = torch.ones(2, 1, 1, 1)
    attempted = []
    CpuTensorPayloadStore.set_eviction_callback(
        lambda key: attempted.append(key) or False
    )

    assert CpuTensorPayloadStore.save_packed_block("k0", packed, ["layer.0"])
    assert CpuTensorPayloadStore.save_packed_block("k1", packed, ["layer.0"])
    assert not CpuTensorPayloadStore.save_packed_block("k2", packed, ["layer.0"])

    assert attempted == ["k0", "k1"]
    assert store.has_complete_block("k0")
    assert store.has_complete_block("k1")
    assert not store.has_complete_block("k2")


def test_capacity_evicts_only_after_pre_drop_handoff_succeeds():
    CpuTensorPayloadStore.clear_global_state()
    store = CpuTensorPayloadStore(capacity_bytes=8, allocator=_FakeAllocator())
    store.set_known_layers(["layer.0"])
    packed = torch.ones(2, 1, 1, 1)
    events = []
    CpuTensorPayloadStore.set_eviction_callback(
        lambda key: events.append(("handoff", key, store.has_complete_block(key))) or True
    )
    CpuTensorPayloadStore.set_drop_callback(
        lambda key: events.append(("drop", key, store.has_complete_block(key)))
    )

    assert CpuTensorPayloadStore.save_packed_block("k0", packed, ["layer.0"])
    assert CpuTensorPayloadStore.save_packed_block("k1", packed, ["layer.0"])

    assert events == [("handoff", "k0", True), ("drop", "k0", False)]
    assert not store.has_complete_block("k0")
    assert store.has_complete_block("k1")


def test_compressed_admission_preserves_old_block_when_demotion_fails():
    from src.saver.compression.quantize import CompressionConfig

    CpuTensorPayloadStore.clear_global_state()
    store = CpuTensorPayloadStore(
        capacity_bytes=1024,
        compression_config=CompressionConfig(method="per_tensor", bits=8),
        enable_packed_payload=False,
    )
    store.set_known_layers(["layer.0"])
    tensor = torch.ones(2, 1, 1, 4)
    assert store.save_block_layer("k0", "layer.0", tensor)
    used = CpuTensorPayloadStore.stats()["used_bytes"]
    CpuTensorPayloadStore(capacity_bytes=used)
    CpuTensorPayloadStore.set_eviction_callback(lambda _key: False)

    assert not store.save_block_layer("k1", "layer.0", tensor)
    assert store.has_complete_block("k0")
    assert not store.has_complete_block("k1")
    assert CpuTensorPayloadStore.stats()["used_bytes"] == used
