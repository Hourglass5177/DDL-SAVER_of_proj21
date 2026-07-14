import pytest

from src.integration.vllm.offloading.spec import _validate_persistence_config


def test_restart_persistence_requires_stable_hash_seed():
    with pytest.raises(ValueError, match="PYTHONHASHSEED"):
        _validate_persistence_config("restart", None)
    with pytest.raises(ValueError, match="PYTHONHASHSEED"):
        _validate_persistence_config("restart", "random")


def test_run_scoped_persistence_allows_process_random_hash():
    assert _validate_persistence_config("run", None) == ("run", "random-process")


def test_restart_persistence_preserves_seed_identity():
    assert _validate_persistence_config("restart", "42") == ("restart", "42")
