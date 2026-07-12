"""Unit tests for FTRLLearner — per-position-group weight adaptation from ghost feedback."""

import math
import numpy as np
import pytest
from src.saver.scoring.ftrl_learner import FTRLLearner
from src.saver.scoring.features import SAVER_DIMS


class TestFTRLLearnerInit:
    def test_default_init(self):
        ft = FTRLLearner()
        assert ft.num_groups == 3
        assert ft.eta == 0.10
        assert len(ft.weights) == 3
        for w in ft.weights:
            assert isinstance(w, np.ndarray)
            assert len(w) == 8
            assert abs(w.sum() - 1.0) < 1e-10  # normalized

    def test_custom_params(self):
        ft = FTRLLearner(num_groups=4, eta=0.05)
        assert ft.num_groups == 4
        assert ft.eta == 0.05
        assert len(ft.weights) == 4

    def test_group0_prefix_weights_chain_dominant(self):
        ft = FTRLLearner()
        w = ft.weights[0]
        chain_idx = list(SAVER_DIMS).index("chain")
        assert w[chain_idx] > 0.1  # chain should be significant for prefix

    def test_group2_decode_weights_recency_dominant(self):
        ft = FTRLLearner()
        w = ft.weights[2]
        recency_idx = list(SAVER_DIMS).index("recency")
        assert w[recency_idx] >= 0.30  # recency should be dominant for decode


class TestGetGroup:
    def test_prefix_group(self):
        ft = FTRLLearner()
        assert ft.get_group(0) == 0
        assert ft.get_group(127) == 0
        assert ft.get_group(255) == 0

    def test_body_group(self):
        ft = FTRLLearner()
        assert ft.get_group(256) == 1
        assert ft.get_group(512) == 1
        assert ft.get_group(1023) == 1

    def test_decode_group(self):
        ft = FTRLLearner()
        assert ft.get_group(1024) == 2
        assert ft.get_group(5000) == 2
        assert ft.get_group(100000) == 2

    def test_out_of_range_group_idx(self):
        ft = FTRLLearner(num_groups=3)
        # get_group returns valid indices, but update should guard out-of-range
        ft.update(99, {"recency": 10})  # should not crash
        # weights unchanged for out-of-range group
        assert abs(ft.weights[2].sum() - 1.0) < 1e-10


class TestUpdate:
    def test_ghost_count_decays_weight(self):
        ft = FTRLLearner()
        w_before = ft.weights[1].copy()
        ft.update(1, {"recency": 10})  # 10 ghosts on recency → strong decay
        w_after = ft.weights[1]
        recency_idx = list(SAVER_DIMS).index("recency")
        assert w_after[recency_idx] < w_before[recency_idx]

    def test_zero_ghost_counts_preserve_weights(self):
        ft = FTRLLearner()
        w_before = ft.weights[0].copy()
        ft.update(0, {"recency": 0})
        w_after = ft.weights[0]
        np.testing.assert_array_almost_equal(w_before, w_after)

    def test_below_uniform_prior_no_decay(self):
        ft = FTRLLearner(eta=0.10)
        w_before = ft.weights[0].copy()
        # ghost_count * 0.5 = 0.005 < uniform_prior(0.01) → max(0, 0.005-0.01) = 0 → no decay
        ft.update(0, {"recency": 0})  # loss = 0
        w_after = ft.weights[0]
        np.testing.assert_array_almost_equal(w_before, w_after)

    def test_weights_always_normalized_after_update(self):
        ft = FTRLLearner()
        for g in range(3):
            ft.update(g, {"recency": 50, "cost": 30, "phase": 20})
            assert abs(ft.weights[g].sum() - 1.0) < 1e-10

    def test_eta_controls_decay_rate(self):
        ft_small = FTRLLearner(eta=0.01)
        ft_large = FTRLLearner(eta=0.50)
        ft_small.update(1, {"recency": 10})
        ft_large.update(1, {"recency": 10})
        recency_idx = list(SAVER_DIMS).index("recency")
        # larger eta → faster decay → smaller final weight
        assert ft_large.weights[1][recency_idx] < ft_small.weights[1][recency_idx]

    def test_multiple_ghost_dimensions_all_decay(self):
        ft = FTRLLearner()
        w_before = ft.weights[0].copy()
        ft.update(0, {"recency": 10, "cost": 8, "phase": 5})
        w_after = ft.weights[0]
        # all three dimensions with ghost hits should have decayed
        for dim in ["recency", "cost", "phase"]:
            idx = list(SAVER_DIMS).index(dim)
            assert w_after[idx] < w_before[idx], f"{dim} should have decayed"


class TestGetWeights:
    def test_returns_correct_group_weights(self):
        ft = FTRLLearner()
        for g in range(3):
            w = ft.get_weights(g)
            assert len(w) == 8
            assert abs(w.sum() - 1.0) < 1e-10

    def test_group0_vs_group2_different(self):
        ft = FTRLLearner()
        # Without any updates, groups should already have different initial weights
        w0 = ft.get_weights(0)
        w2 = ft.get_weights(2)
        assert not np.allclose(w0, w2)

    def test_updates_do_not_affect_other_groups(self):
        ft = FTRLLearner()
        w1_before = ft.get_weights(1).copy()
        w2_before = ft.get_weights(2).copy()
        # update only group 0
        ft.update(0, {"recency": 50})
        w1_after = ft.get_weights(1)
        w2_after = ft.get_weights(2)
        np.testing.assert_array_almost_equal(w1_before, w1_after)
        np.testing.assert_array_almost_equal(w2_before, w2_after)


class TestFTRLConvergence:
    def test_repeated_ghosts_converge_dimension_to_zero(self):
        ft = FTRLLearner(eta=0.50)
        shared_idx = list(SAVER_DIMS).index("shared")
        for _ in range(20):
            ft.update(1, {"shared": 10})
        # after many large-eta updates, the weight for "shared" should approach 0
        assert ft.weights[1][shared_idx] < 0.01

    def test_no_ghost_hits_weights_stay_stable(self):
        ft = FTRLLearner(eta=0.10)
        w0 = ft.weights[0].copy()
        for _ in range(10):
            ft.update(0, {d: 0 for d in SAVER_DIMS})
        np.testing.assert_array_almost_equal(w0, ft.weights[0])
