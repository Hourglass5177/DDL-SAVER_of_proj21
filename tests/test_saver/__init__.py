"""Tests for SAVER storage and scoring system."""
import os


# Production fails closed unless the runner explicitly selects the supported
# single-process vLLM mode. Unit tests exercise that supported configuration.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
