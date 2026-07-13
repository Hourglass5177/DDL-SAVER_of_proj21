"""Unit tests for GhostTracker — eviction recording, ghost-hit detection, and FTRL feedback."""

import pytest
from src.saver.scoring.ghost_tracker import GhostTracker
from src.saver.scoring.features import SAVER_DIMS


class TestGhostTrackerInit:
    def test_default_init(self):
        gt = GhostTracker()
        assert gt.max_registry == 512
        assert gt.blame_top_k == 3
        assert gt.total_evictions == 0
        assert len(gt.evicted_registry) == 0
        assert set(gt.ghosts.keys()) == set(SAVER_DIMS)
        assert all(len(v) == 0 for v in gt.ghosts.values())

    def test_custom_params(self):
        gt = GhostTracker(max_registry=100, blame_top_k=5)
        assert gt.max_registry == 100
        assert gt.blame_top_k == 5


class TestRecordEviction:
    def test_record_with_dimension_scores_selects_top_k(self):
        gt = GhostTracker(blame_top_k=3)
        scores = {"shared": 0.1, "recency": 0.9, "cost": 0.5, "phase": 0.3,
                  "complete": 0.0, "chain": 0.2, "frequency": 0.05, "size": 0.0}
        gt.record_eviction("block_1", layer=0, token_start=0, dimension_scores=scores)
        assert "block_1" in gt.evicted_registry
        record = gt.evicted_registry["block_1"]
        # top 3 by score: recency=0.9, cost=0.5, phase=0.3
        assert record["blame_dims"] == ["recency", "cost", "phase"]
        assert record["layer"] == 0
        assert record["token_start"] == 0
        assert gt.total_evictions == 1

    def test_record_without_dimension_scores_defaults_to_recency(self):
        gt = GhostTracker()
        gt.record_eviction("block_2", layer=1, token_start=300)
        record = gt.evicted_registry["block_2"]
        assert record["blame_dims"] == ["recency"]
        assert record["layer"] == 1

    def test_record_with_fewer_dims_than_k(self):
        gt = GhostTracker(blame_top_k=5)
        scores = {"shared": 0.5, "recency": 0.8}
        gt.record_eviction("block_3", dimension_scores=scores)
        record = gt.evicted_registry["block_3"]
        # fewer dims than k → pick all available, highest first
        assert record["blame_dims"] == ["recency", "shared"]

    def test_record_increments_total_evictions(self):
        gt = GhostTracker()
        for i in range(5):
            gt.record_eviction(f"block_{i}")
        assert gt.total_evictions == 5


class TestRegistryOverflow:
    def test_fifo_eviction_when_registry_full(self):
        gt = GhostTracker(max_registry=3)
        gt.record_eviction("a")
        gt.record_eviction("b")
        gt.record_eviction("c")
        assert len(gt.evicted_registry) == 3
        # 4th should evict oldest (FIFO)
        gt.record_eviction("d")
        assert len(gt.evicted_registry) == 3
        assert "a" not in gt.evicted_registry  # oldest removed
        assert "b" in gt.evicted_registry
        assert "c" in gt.evicted_registry
        assert "d" in gt.evicted_registry


class TestCheckGhost:
    def test_miss_returns_false(self):
        gt = GhostTracker()
        is_ghost, layer = gt.check_ghost("nonexistent")
        assert is_ghost is False
        assert layer == 0

    def test_hit_returns_true_and_layer(self):
        gt = GhostTracker()
        scores = {"shared": 0.1, "recency": 0.9, "phase": 0.5}
        gt.record_eviction("block_x", layer=2, token_start=2000, dimension_scores=scores)
        is_ghost, layer = gt.check_ghost("block_x")
        assert is_ghost is True
        assert layer == 2

    def test_hit_pop_once_second_call_misses(self):
        gt = GhostTracker()
        gt.record_eviction("block_y", dimension_scores={"recency": 0.7, "cost": 0.5})
        # first access = hit
        assert gt.check_ghost("block_y")[0] is True
        # second access = miss (pop-once)
        assert gt.check_ghost("block_y")[0] is False
        assert "block_y" not in gt.evicted_registry

    def test_hit_adds_to_ghost_sets_for_blame_dims_only(self):
        gt = GhostTracker(blame_top_k=2)
        scores = {"recency": 0.9, "cost": 0.8, "phase": 0.7, "shared": 0.1}
        gt.record_eviction("block_z", dimension_scores=scores)
        gt.check_ghost("block_z")
        # only "recency" and "cost" should get ghost entries
        assert "block_z" in gt.ghosts["recency"]
        assert "block_z" in gt.ghosts["cost"]
        assert "block_z" not in gt.ghosts["phase"]
        assert "block_z" not in gt.ghosts["shared"]

    def test_hit_without_dimension_scores_blames_recency(self):
        gt = GhostTracker()
        gt.record_eviction("block_w")
        gt.check_ghost("block_w")
        assert "block_w" in gt.ghosts["recency"]
        assert "block_w" not in gt.ghosts["cost"]


class TestGhostSetDecay:
    def test_ghost_set_halved_when_exceeding_512(self):
        gt = GhostTracker()
        # Record and ghost-hit 600 unique blocks with recency-only blame
        for i in range(600):
            gt.record_eviction(f"block_{i}")
            gt.check_ghost(f"block_{i}")
        # recency should have triggered decay (halved from 600 → ~256 oldest removed)
        assert len(gt.ghosts["recency"]) <= 512


class TestGetGhostCounts:
    def test_returns_zero_for_all_dims_initially(self):
        gt = GhostTracker()
        counts = gt.get_ghost_counts()
        assert set(counts.keys()) == set(SAVER_DIMS)
        assert all(v == 0 for v in counts.values())

    def test_reflects_actual_ghost_counts(self):
        gt = GhostTracker()
        for i in range(5):
            gt.record_eviction(f"block_{i}")
            gt.check_ghost(f"block_{i}")
        counts = gt.get_ghost_counts()
        assert counts["recency"] == 5

    def test_pending_events_are_grouped_and_consumed_once(self):
        gt = GhostTracker(blame_top_k=2)
        gt.record_eviction(
            "body-block",
            layer=1,
            dimension_scores={"recency": 0.9, "cost": 0.8, "phase": 0.1},
        )
        assert gt.check_ghost("body-block") == (True, 1)

        pending = gt.consume_pending(1)
        assert pending["recency"] == 1
        assert pending["cost"] == 1
        assert not any(gt.consume_pending(1).values())
        assert not any(gt.consume_pending(0).values())


class TestClear:
    def test_clear_resets_all_state(self):
        gt = GhostTracker()
        gt.record_eviction("a")
        gt.record_eviction("b")
        gt.check_ghost("a")
        assert gt.total_evictions == 2
        assert len(gt.evicted_registry) > 0
        assert len(gt.ghosts["recency"]) > 0

        gt.clear()
        assert gt.total_evictions == 0
        assert len(gt.evicted_registry) == 0
        assert all(len(v) == 0 for v in gt.ghosts.values())
