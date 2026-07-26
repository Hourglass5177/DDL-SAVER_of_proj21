"""Focused regressions for ghost-hit tracking and FTRL feedback."""

from src.saver.scoring.features import SAVER_DIMS
from src.saver.scoring.ghost_tracker import GhostTracker


def test_initialization_supports_defaults_and_custom_limits():
    default = GhostTracker()
    custom = GhostTracker(max_registry=100, blame_top_k=5)

    assert (default.max_registry, default.blame_top_k, default.total_evictions) == (512, 3, 0)
    assert set(default.ghosts) == set(SAVER_DIMS)
    assert all(not entries for entries in default.ghosts.values())
    assert (custom.max_registry, custom.blame_top_k) == (100, 5)


def test_scored_eviction_records_metadata_and_top_contributors():
    tracker = GhostTracker(blame_top_k=3)
    tracker.record_eviction(
        "block", layer=2, token_start=2000,
        dimension_scores={"shared": 0.1, "recency": 0.9, "cost": 0.5, "phase": 0.3},
    )

    record = tracker.evicted_registry["block"]
    assert record["blame_dims"] == ["recency", "cost", "phase"]
    assert (record["layer"], record["token_start"], tracker.total_evictions) == (2, 2000, 1)


def test_unscored_eviction_uses_conservative_recency_default():
    tracker = GhostTracker()
    tracker.record_eviction("block")
    assert tracker.evicted_registry["block"]["blame_dims"] == ["recency"]


def test_registry_has_a_bounded_fifo_history():
    tracker = GhostTracker(max_registry=3)
    for block in ("a", "b", "c", "d"):
        tracker.record_eviction(block)
    assert list(tracker.evicted_registry) == ["b", "c", "d"]


def test_unknown_block_is_not_a_ghost_hit():
    assert GhostTracker().check_ghost("unknown") == (False, 0)


def test_ghost_hit_returns_layer_and_is_consumed_once():
    tracker = GhostTracker()
    tracker.record_eviction("block", layer=1)
    assert tracker.check_ghost("block") == (True, 1)
    assert tracker.check_ghost("block") == (False, 0)
    assert "block" not in tracker.evicted_registry


def test_ghost_hit_selectively_blames_and_consumes_pending_once():
    tracker = GhostTracker(blame_top_k=2)
    tracker.record_eviction(
        "body", layer=1,
        dimension_scores={"recency": 0.9, "cost": 0.8, "phase": 0.1},
    )
    assert tracker.check_ghost("body") == (True, 1)

    counts = tracker.get_ghost_counts()
    assert counts["recency"] == counts["cost"] == 1
    assert counts["phase"] == 0
    assert tracker.consume_pending(1)["recency"] == 1
    assert tracker.consume_pending(1) == {dimension: 0 for dimension in SAVER_DIMS}


def test_ghost_history_decays_when_it_exceeds_its_bound():
    tracker = GhostTracker()
    for index in range(600):
        block = f"block-{index}"
        tracker.record_eviction(block)
        tracker.check_ghost(block)
    assert len(tracker.ghosts["recency"]) <= 512


def test_clear_resets_every_mutable_state():
    tracker = GhostTracker()
    tracker.record_eviction("a")
    tracker.record_eviction("b")
    tracker.check_ghost("a")
    tracker.clear()

    assert tracker.total_evictions == 0
    assert not tracker.evicted_registry
    assert all(not entries for entries in tracker.ghosts.values())
    assert tracker.consume_pending(0) == {dimension: 0 for dimension in SAVER_DIMS}
