import torch

from src.saver.dataplane.memory_payload_store import CpuTensorPayloadStore
from src.saver.engine.coordinator import SAVERCoordinator
from src.saver.engine.eviction import SAVEREvictionEngine
from src.saver.runtime.catalog import SAVERCatalog
from src.saver.storage import Tier
from src.saver.telemetry.metrics_collector import SAVERMetrics


def test_pinned_candidate_does_not_create_false_eviction_evidence():
    SAVERCatalog.clear_global_state()
    CpuTensorPayloadStore.clear_global_state()
    SAVERMetrics.reset()
    engine = SAVEREvictionEngine(exploration_rate=0.0, update_interval=100)
    engine.ghosts.clear()
    coordinator = SAVERCoordinator(
        engine,
        cpu_pressure_blocks=1,
        force_eviction_ratio=1.0,
        protection_steps=0,
    )
    catalog = SAVERCatalog()
    catalog.set_known_layers(["layer.0"])
    catalog.mark_layer_ready("k0", "layer.0", tier=Tier.CPU)
    store = CpuTensorPayloadStore(capacity_bytes=1024)
    store.set_known_layers(["layer.0"])
    assert store.save_block_layer("k0", "layer.0", torch.ones(1))
    coordinator.on_block_created("k0", metadata={"token_start": 1024})
    assert catalog.pin("k0")

    assert coordinator._evict_tier(Tier.CPU, forced=True) == 0
    assert engine.ghosts.total_evictions == 0
    assert SAVERMetrics.dump()["eviction_count"] == 0
    assert store.has_complete_block("k0")

    catalog.unpin("k0")
    assert coordinator._evict_tier(Tier.CPU, forced=True) == 1
    assert engine.ghosts.total_evictions == 1
    assert "k0" in engine.ghosts.evicted_registry
    assert SAVERMetrics.dump()["eviction_count"] == 1
    assert not store.has_complete_block("k0")


def test_coordinator_updates_real_access_metadata():
    engine = SAVEREvictionEngine(exploration_rate=0.0)
    coordinator = SAVERCoordinator(engine)
    coordinator.on_block_created("k0", metadata={"token_start": 256})

    coordinator.on_block_accessed("k0")
    coordinator.on_block_accessed("k0")

    metadata = coordinator.block_meta["k0"]
    assert metadata["access_count"] == 2
    assert metadata["last_access_step"] == 2
