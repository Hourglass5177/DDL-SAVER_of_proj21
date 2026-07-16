#!/usr/bin/env python3
"""Prebuild SAVER's optional ABI-independent CPU page operations."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.saver.dataplane.native_cpu_ops import build_native_cpu_ops


if __name__ == "__main__":
    print(build_native_cpu_ops())
