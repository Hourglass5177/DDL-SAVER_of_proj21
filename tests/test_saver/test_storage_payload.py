from src.saver.storage import (
    BlockResidencyState,
    CpuTier,
    GpuTier,
    SsdTier,
    Tier,
    TieredStorageManager,
)


def make_manager(tmp_path, *, gpu=128, cpu=128, ssd=512):
    return TieredStorageManager(
        GpuTier(gpu),
        CpuTier(cpu),
        SsdTier(ssd, str(tmp_path / "saver.bin"), str(tmp_path / "saver.idx")),
    )


def test_gpu_cpu_gpu_payload_round_trip(tmp_path):
    manager = make_manager(tmp_path)
    payload = b"a" * 32

    assert manager.register_block("b0", len(payload))
    assert manager.write_payload("b0", payload)
    assert manager.migrate_block("b0", Tier.CPU)

    ledger = manager.get_ledger("b0")
    assert ledger is not None
    assert ledger.current_tier == Tier.CPU
    assert ledger.residency_state == BlockResidencyState.RESIDENT
    assert manager.read_payload("b0") == payload

    assert manager.migrate_block("b0", Tier.GPU)
    assert manager.get_tier("b0") == Tier.GPU
    assert manager.read_payload("b0") == payload


def test_cpu_ssd_cpu_payload_round_trip(tmp_path):
    manager = make_manager(tmp_path, gpu=32, cpu=128, ssd=512)
    payload = b"b" * 48

    assert manager.register_block("b0", 32)
    assert manager.register_block("b1", len(payload))
    assert manager.get_tier("b1") == Tier.CPU
    assert manager.write_payload("b1", payload)

    assert manager.migrate_block("b1", Tier.SSD)
    assert manager.get_tier("b1") == Tier.SSD
    assert manager.read_payload("b1") == payload

    assert manager.migrate_block("b1", Tier.CPU)
    assert manager.get_tier("b1") == Tier.CPU
    assert manager.read_payload("b1") == payload


def test_failed_migration_rolls_back_source_and_payload(tmp_path):
    manager = make_manager(tmp_path, gpu=64, cpu=8, ssd=512)
    payload = b"c" * 32

    assert manager.register_block("b0", len(payload))
    assert manager.write_payload("b0", payload)
    assert not manager.migrate_block("b0", Tier.CPU)

    ledger = manager.get_ledger("b0")
    assert ledger is not None
    assert ledger.current_tier == Tier.GPU
    assert ledger.residency_state == BlockResidencyState.RESIDENT
    assert ledger.pending_transfer_id is None
    assert manager.read_payload("b0") == payload


def test_open_tail_block_is_not_migratable(tmp_path):
    manager = make_manager(tmp_path)
    assert manager.register_block("tail", 16)
    assert manager.mark_tail_block("tail")

    assert not manager.is_migratable("tail")
    assert not manager.migrate_block("tail", Tier.CPU)
    assert manager.get_tier("tail") == Tier.GPU

    assert manager.seal_block("tail")
    assert manager.is_migratable("tail")
    assert manager.migrate_block("tail", Tier.CPU)


def test_preferred_cpu_registration_does_not_use_gpu(tmp_path):
    manager = make_manager(tmp_path, gpu=64, cpu=64, ssd=512)

    assert manager.register_block("external", 32, preferred_tier=Tier.CPU)

    assert manager.get_tier("external") == Tier.CPU
    assert manager.gpu.used_bytes == 0
    assert manager.cpu.used_bytes == 32


def test_reserved_capacity_is_released_after_migration(tmp_path):
    manager = make_manager(tmp_path, gpu=128, cpu=64, ssd=512)
    payload = b"d" * 32

    assert manager.register_block("b0", len(payload))
    assert manager.write_payload("b0", payload)
    assert manager.cpu.reserved_bytes == 0

    assert manager.migrate_block("b0", Tier.CPU)
    assert manager.cpu.reserved_bytes == 0
    assert manager.cpu.used_bytes == len(payload)
    assert manager.read_payload("b0") == payload


def test_ssd_allocations_and_manager_ledger_survive_restart(tmp_path):
    data_path = tmp_path / "restart.bin"
    index_path = tmp_path / "restart.idx"
    first = TieredStorageManager(
        GpuTier(32),
        CpuTier(32),
        SsdTier(512, str(data_path), str(index_path)),
    )
    payload = b"restart-safe" * 3
    assert first.register_block("ssd-block", len(payload), preferred_tier=Tier.SSD)
    assert first.write_payload("ssd-block", payload)

    restored = TieredStorageManager(
        GpuTier(32),
        CpuTier(32),
        SsdTier(512, str(data_path), str(index_path)),
    )

    assert restored.get_tier("ssd-block") == Tier.SSD
    assert restored.read_payload("ssd-block") == payload


def test_incomplete_ssd_allocation_is_not_restored(tmp_path):
    data_path = tmp_path / "incomplete.bin"
    index_path = tmp_path / "incomplete.idx"
    first = SsdTier(512, str(data_path), str(index_path))

    assert first.allocate(32, "partial") is not None

    restored = SsdTier(512, str(data_path), str(index_path))
    assert restored.list_allocations() == ()


def test_ssd_checksum_mismatch_fails_closed(tmp_path):
    data_path = tmp_path / "corrupt.bin"
    tier = SsdTier(512, str(data_path), str(tmp_path / "corrupt.idx"))
    alloc = tier.allocate(32, "corrupt")
    assert alloc is not None
    assert tier.write_data(alloc.alloc_id, b"a" * 32)

    with data_path.open("r+b") as data_file:
        data_file.seek(alloc.offset + tier._HEADER_SIZE)
        data_file.write(b"b")

    assert tier.read_data(alloc.alloc_id) is None


def test_ssd_compaction_reclaims_space_for_new_allocation(tmp_path):
    data_path = tmp_path / "compact.bin"
    tier = SsdTier(96, str(data_path), str(tmp_path / "compact.idx"))
    first = tier.allocate(32, "first")
    second = tier.allocate(32, "second")
    assert first is not None and second is not None
    assert tier.write_data(second.alloc_id, b"b" * 32)
    assert tier.free(first.alloc_id)

    third = tier.allocate(32, "third")

    assert third is not None
    assert tier.write_data(third.alloc_id, b"c" * 32)
    assert data_path.stat().st_size == 96
    assert tier.read_data(second.alloc_id) == b"b" * 32
    assert tier.read_data(third.alloc_id) == b"c" * 32


def test_ssd_write_failure_fails_closed_without_ram_fallback(tmp_path, monkeypatch):
    import builtins

    data_path = tmp_path / "failed.bin"
    tier = SsdTier(128, str(data_path), str(tmp_path / "failed.idx"))
    real_open = builtins.open

    def failing_open(path, mode="r", *args, **kwargs):
        if str(path) == str(data_path) and mode == "ab":
            raise OSError("simulated SSD failure")
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", failing_open)

    assert tier.allocate(32, "must-not-fallback") is None
    assert not tier.is_available
    assert tier.used_bytes == 0
