import numpy as np

from src.saver.engine.eviction import SAVEREvictionEngine
from src.saver.storage import Tier
from src.saver.telemetry.metrics_collector import SAVERMetrics


def test_disabling_ftrl_blocks_periodic_and_ghost_triggered_updates():
    SAVERMetrics.reset()
    engine = SAVEREvictionEngine(update_interval=1)
    before = [weights.copy() for weights in engine.ftrl.weights]

    engine.disable_ftrl_updates()
    engine.increment_eviction_counter()
    engine.ghosts.record_eviction("disabled-ghost")
    engine.on_access("disabled-ghost")

    for previous, current in zip(before, engine.ftrl.weights):
        np.testing.assert_array_equal(previous, current)
    assert SAVERMetrics.dump()["ftrl_updates"] == 0


def test_empty_ghost_feedback_does_not_report_a_ftrl_update():
    SAVERMetrics.reset()
    engine = SAVEREvictionEngine(update_interval=1)
    engine.ghosts.clear()
    before = [weights.copy() for weights in engine.ftrl.weights]

    engine.increment_eviction_counter()

    for previous, current in zip(before, engine.ftrl.weights):
        np.testing.assert_array_equal(previous, current)
    assert engine.get_stats()["eviction_counter"] == 0
    assert SAVERMetrics.dump()["ftrl_updates"] == 0


def test_selecting_candidate_does_not_record_eviction_before_commit():
    engine = SAVEREvictionEngine(exploration_rate=0.0)
    engine.ghosts.clear()
    metadata = {"token_start": 1024, "token_count": 16}

    assert engine.select_victims([("k0", metadata)], 1, Tier.CPU) == ["k0"]
    assert engine.ghosts.total_evictions == 0

    engine.record_eviction("k0", metadata)
    assert engine.ghosts.total_evictions == 1
    assert "k0" in engine.ghosts.evicted_registry
