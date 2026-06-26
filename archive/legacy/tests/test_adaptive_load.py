"""Test AdaptiveLoadPolicy EG learning logic (post 2026-06-23 fix)."""

from __future__ import annotations

import math
import sys

import pytest

sys.path.insert(0, "/home/hourglass5177/proj21")

from src.runtime.proj21_policy import AdaptiveLoadPolicy


class TestAdaptiveLoadFeedback:
    """Verify symmetric EG feedback and regret accumulation."""

    def test_initial_margin_is_neutral(self):
        policy = AdaptiveLoadPolicy()
        assert policy.safety_margin == 1.0  # neutral equilibrium

    def test_should_load_with_neutral_margin(self):
        """At margin=1.0, accept load iff cheaper than recompute."""
        policy = AdaptiveLoadPolicy()
        assert policy.should_load(256, 1024, load_cost_us=100, recompute_cost_us=200)
        assert not policy.should_load(256, 1024, load_cost_us=200, recompute_cost_us=100)

    def test_should_load_with_margin_above_1(self):
        """margin=1.5 accepts loads up to 1.5× more expensive."""
        policy = AdaptiveLoadPolicy()
        policy.safety_margin = 1.5
        assert policy.should_load(256, 1024, load_cost_us=140, recompute_cost_us=100)

    def test_should_load_no_costs_defaults_true(self):
        policy = AdaptiveLoadPolicy()
        assert policy.should_load(256, 1024)  # no cost info → default to load

    def test_load_regret_decreases_margin(self):
        """When loading is consistently wrong, margin should decrease."""
        policy = AdaptiveLoadPolicy()
        assert policy.safety_margin == 1.0

        # Simulate 20 LOAD decisions that were all WRONG (load_cost > recompute_cost)
        for i in range(20):
            policy.on_load_result(f"req-{i}", latency_us=5.0, was_worth_it=False)

        # After 20 wrong loads: load_regret=20.0, recompute_regret=0.0
        # margin = exp(-0.1*20) / exp(0) = exp(-2) ≈ 0.135 -> clamped to 0.5
        assert policy.safety_margin == 0.5  # clamped minimum

    def test_recompute_regret_increases_margin(self):
        """When recompute is consistently wrong, margin should increase."""
        policy = AdaptiveLoadPolicy()
        assert policy.safety_margin == 1.0

        # Simulate 20 RECOMPUTE decisions where loading would have been better
        for i in range(20):
            policy.on_recompute_result(f"req-{i}", latency_us=5.0, was_worth_it=True)

        # After 20 wrong recomputes: load_regret=0.0, recompute_regret=20.0
        # margin = exp(0) / exp(-0.1*20) = 1 / exp(-2) = exp(2) ≈ 7.4 -> clamped to 5.0
        assert policy.safety_margin == 5.0  # clamped maximum

    def test_mixed_feedback_converges_near_neutral(self):
        """Equal regret on both sides → margin near 1.0."""
        policy = AdaptiveLoadPolicy()
        for i in range(10):
            policy.on_load_result(f"load-{i}", 5.0, was_worth_it=False)
        for i in range(10):
            policy.on_recompute_result(f"recomp-{i}", 5.0, was_worth_it=True)
        # load_regret=10, recompute_regret=10
        # margin = exp(-1) / exp(-1) = 1.0
        assert policy.safety_margin == 1.0

    def test_no_feedback_keeps_margin(self):
        """With no regret, margin stays at neutral."""
        policy = AdaptiveLoadPolicy()
        # 20 calls but all correct → no regret accumulated
        for i in range(20):
            policy.on_load_result(f"req-{i}", 5.0, was_worth_it=True)
        assert policy.safety_margin == 1.0

    def test_update_only_after_20_events(self):
        """EG update triggers at batch size 20."""
        policy = AdaptiveLoadPolicy()
        # 19 calls → no update yet
        for i in range(19):
            policy.on_load_result(f"req-{i}", 5.0, was_worth_it=False)
        assert policy.safety_margin == 1.0  # unchanged
        # 20th call triggers update
        policy.on_load_result("req-19", 5.0, was_worth_it=False)
        assert policy.safety_margin == 0.5  # updated

    def test_decision_log_bounded(self):
        """Decision log FIFO capped at 256 entries."""
        policy = AdaptiveLoadPolicy()
        for i in range(300):
            policy.on_load_result(f"req-{i}", 5.0, was_worth_it=True)
        assert len(policy._decision_log) == 256
        assert "req-0" not in policy._decision_log  # oldest evicted
        assert "req-299" in policy._decision_log

    def test_get_config(self):
        policy = AdaptiveLoadPolicy()
        cfg = policy.get_config()
        assert cfg["type"] == "AdaptiveLoad"
        assert cfg["eta"] == 0.1
        assert 0.9 <= cfg["safety_margin"] <= 1.1
