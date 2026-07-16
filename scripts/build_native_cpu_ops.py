#!/usr/bin/env python3
"""Prebuild SAVER's optional ABI-independent CPU page operations."""

from src.saver.dataplane.native_cpu_ops import build_native_cpu_ops


if __name__ == "__main__":
    print(build_native_cpu_ops())
