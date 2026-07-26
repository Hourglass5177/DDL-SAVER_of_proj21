import pytest

from src.integration.vllm.offloading.spec import (
    _validate_persistence_config,
    _validate_promotion_queue_config,
)


def test_persistence_modes_preserve_only_stable_restart_identity():
    assert _validate_persistence_config("run", None) == ("run", "random-process")
    assert _validate_persistence_config("restart", "42") == ("restart", "42")
    for invalid_seed in (None, "random"):
        with pytest.raises(ValueError, match="PYTHONHASHSEED"):
            _validate_persistence_config("restart", invalid_seed)


def test_promotion_queue_defaults_are_positive_and_distinct_from_io_watchdog():
    assert _validate_promotion_queue_config(1.0, 2.0, 64) == (1.0, 2.0, 64)


def test_promotion_queue_config_rejects_unbounded_or_invalid_values():
    for hard_timeout_s, safety_factor, max_waiters, message in (
        (0.0, 2.0, 64, "hard_timeout"),
        (1.0, 0.0, 64, "safety_factor"),
        (1.0, 2.0, 0, "max_waiters"),
    ):
        with pytest.raises(ValueError, match=message):
            _validate_promotion_queue_config(
                hard_timeout_s,
                safety_factor,
                max_waiters,
            )
