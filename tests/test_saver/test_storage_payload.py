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
