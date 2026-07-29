"""Conftest for saver tests — skip CUDA tests when no GPU available."""
from __future__ import annotations

import pytest
import torch


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "needs_cuda: mark test that requires CUDA GPU",
    )


def pytest_collection_modifyitems(config, items):
    """Skip ``needs_cuda`` tests if CUDA is not available."""
    if torch.cuda.is_available():
        return  # GPU present — run all tests
    for item in items:
        if item.get_closest_marker("needs_cuda"):
            item.add_marker(
                pytest.mark.skip(reason="CUDA not available on this system")
            )
