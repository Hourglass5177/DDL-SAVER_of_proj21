"""SAVER configuration — YAML-driven config for multi-tier storage system."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SAVERConfig:
    """Master configuration for the SAVER multi-tier storage system."""

    # ── Storage tiers ──
    cpu_capacity_bytes: int = 256 * 1024 * 1024        # 256 MB default
    ssd_capacity_bytes: int = 1024 * 1024 * 1024       # 1 GB default
    ssd_data_path: str = "tmp/saver_ssd/data.bin"
    ssd_index_path: str = "tmp/saver_ssd/index.json"

    # ── GPU (via vLLM BlockPool bind) ──
    gpu_memory_fraction: float = 0.85

    # ── Eviction ──
    eviction_sample_size: int = 64
    eviction_update_interval: int = 5
    eviction_cold_start_steps: int = 50
    eviction_exploration_rate: float = 0.05

    # ── Watermarks (hysteresis) ──
    gpu_high_watermark: float = 0.90
    gpu_low_watermark: float = 0.70
    cpu_high_watermark: float = 0.90
    cpu_low_watermark: float = 0.70

    # ── Migration ──
    enable_ssd: bool = True
    enable_prefetch: bool = False
    prefetch_ahead_steps: int = 3

    @classmethod
    def from_dict(cls, d: dict) -> SAVERConfig:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
