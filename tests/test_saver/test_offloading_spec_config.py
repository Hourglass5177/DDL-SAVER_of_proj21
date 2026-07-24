import pytest

from src.integration.vllm.offloading.spec import (
    _validate_persistence_config,
    _validate_promotion_queue_config,
)


def test_restart_persistence_requires_stable_hash_seed():
    with pytest.raises(ValueError, match="PYTHONHASHSEED"):
        _validate_persistence_config("restart", None)
    with pytest.raises(ValueError, match="PYTHONHASHSEED"):
        _validate_persistence_config("restart", "random")


def test_run_scoped_persistence_allows_process_random_hash():
    assert _validate_persistence_config("run", None) == ("run", "random-process")


def test_restart_persistence_preserves_seed_identity():
    assert _validate_persistence_config("restart", "42") == ("restart", "42")


def test_promotion_queue_defaults_are_positive_and_distinct_from_io_watchdog():
    assert _validate_promotion_queue_config(1.0, 2.0, 64) == (1.0, 2.0, 64)


@pytest.mark.parametrize(
    ("hard_timeout_s", "safety_factor", "max_waiters", "message"),
    [
        (0.0, 2.0, 64, "hard_timeout"),
        (1.0, 0.0, 64, "safety_factor"),
        (1.0, 2.0, 0, "max_waiters"),
    ],
)
def test_promotion_queue_config_rejects_unbounded_or_invalid_values(
    hard_timeout_s,
    safety_factor,
    max_waiters,
    message,
):
    with pytest.raises(ValueError, match=message):
        _validate_promotion_queue_config(
            hard_timeout_s,
            safety_factor,
            max_waiters,
        )
