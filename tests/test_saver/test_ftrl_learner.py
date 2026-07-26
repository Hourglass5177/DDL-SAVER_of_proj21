"""Focused regressions for FTRL feedback adaptation."""

import numpy as np

from src.saver.scoring.features import SAVER_DIMS
from src.saver.scoring.ftrl_learner import FTRLLearner


def test_default_profiles_are_normalized_and_position_specific():
    learner = FTRLLearner()
    chain = list(SAVER_DIMS).index("chain")
    recency = list(SAVER_DIMS).index("recency")

    assert learner.num_groups == 3
    assert all(len(weights) == len(SAVER_DIMS) and abs(weights.sum() - 1.0) < 1e-10
               for weights in learner.weights)
    assert learner.weights[0][chain] > 0.1
    assert learner.weights[2][recency] >= 0.30


def test_custom_group_count_and_learning_rate_are_retained():
    learner = FTRLLearner(num_groups=4, eta=0.05)
    assert learner.num_groups == 4
    assert learner.eta == 0.05
    assert len(learner.weights) == 4


def test_position_boundaries_map_to_prefix_body_and_decode():
    learner = FTRLLearner()
    assert [learner.get_group(token) for token in (0, 255, 256, 1023, 1024, 100000)] == [
        0, 0, 1, 1, 2, 2,
    ]


def test_update_rejects_invalid_group_without_mutation():
    learner = FTRLLearner()
    before = learner.weights[2].copy()
    assert learner.update(99, {"recency": 10}) is False
    np.testing.assert_array_equal(before, learner.weights[2])


def test_ghost_feedback_decays_its_dimension():
    learner = FTRLLearner()
    recency = list(SAVER_DIMS).index("recency")
    before = learner.weights[1][recency]
    assert learner.update(1, {"recency": 10}) is True
    assert learner.weights[1][recency] < before


def test_zero_feedback_is_a_noop():
    learner = FTRLLearner()
    before = learner.weights[0].copy()
    assert learner.update(0, {dimension: 0 for dimension in SAVER_DIMS}) is False
    np.testing.assert_array_equal(before, learner.weights[0])


def test_multi_dimension_feedback_keeps_simplex_normalized():
    learner = FTRLLearner()
    before = learner.weights[0].copy()
    assert learner.update(0, {"recency": 10, "cost": 8, "phase": 5}) is True

    assert abs(learner.weights[0].sum() - 1.0) < 1e-10
    for dimension in ("recency", "cost", "phase"):
        index = list(SAVER_DIMS).index(dimension)
        assert learner.weights[0][index] < before[index]


def test_learning_rate_controls_feedback_strength():
    slow = FTRLLearner(eta=0.01)
    fast = FTRLLearner(eta=0.50)
    recency = list(SAVER_DIMS).index("recency")
    slow.update(1, {"recency": 10})
    fast.update(1, {"recency": 10})
    assert fast.weights[1][recency] < slow.weights[1][recency]


def test_update_is_isolated_to_its_position_group():
    learner = FTRLLearner()
    untouched = [learner.get_weights(group).copy() for group in (1, 2)]
    learner.update(0, {"recency": 50})
    for before, group in zip(untouched, (1, 2)):
        np.testing.assert_array_equal(before, learner.get_weights(group))


def test_repeated_feedback_converges_target_dimension_toward_zero():
    learner = FTRLLearner(eta=0.50)
    shared = list(SAVER_DIMS).index("shared")
    for _ in range(20):
        learner.update(1, {"shared": 10})
    assert learner.weights[1][shared] < 0.01
