#!/usr/bin/env python3
"""Lightweight three-tier KV Cache simulator baseline."""

from __future__ import annotations

import argparse
import json
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Tier:
    """A fixed-capacity LRU tier."""

    name: str
    capacity_blocks: int
    latency_us: float
    blocks: "OrderedDict[str, None]" = field(default_factory=OrderedDict)

    def remove(self, block_id: str) -> None:
        self.blocks.pop(block_id, None)

    def insert(self, block_id: str) -> Optional[str]:
        if self.capacity_blocks == 0:
            return block_id

        self.remove(block_id)
        self.blocks[block_id] = None
        if len(self.blocks) <= self.capacity_blocks:
            return None

        evicted_block, _ = self.blocks.popitem(last=False)
        return evicted_block


class CacheSimulator:
    """Promote accessed blocks to GPU and demote evicted blocks by LRU."""

    def __init__(self, gpu_blocks: int, cpu_blocks: int, storage_blocks: int) -> None:
        self.tiers = [
            Tier("gpu", gpu_blocks, 1.0),
            Tier("cpu", cpu_blocks, 20.0),
            Tier("storage", storage_blocks, 200.0),
        ]
        self.access_counts: Counter[str] = Counter()
        self.migrations = 0
        self.total_latency_us = 0.0

    def access(self, block_id: str) -> None:
        source_index = self._find_tier(block_id)
        source_name = "uncached"
        latency_us = 1000.0

        if source_index is not None:
            source_tier = self.tiers[source_index]
            source_name = source_tier.name
            latency_us = source_tier.latency_us
            source_tier.remove(block_id)

        self.access_counts[source_name] += 1
        self.total_latency_us += latency_us
        self._insert_at(0, block_id)

        if source_index is not None and source_index > 0:
            self.migrations += 1

    def _find_tier(self, block_id: str) -> Optional[int]:
        for index, tier in enumerate(self.tiers):
            if block_id in tier.blocks:
                return index
        return None

    def _insert_at(self, tier_index: int, block_id: str) -> None:
        if tier_index >= len(self.tiers):
            return

        evicted_block = self.tiers[tier_index].insert(block_id)
        if evicted_block is not None:
            self.migrations += 1
            self._insert_at(tier_index + 1, evicted_block)

    def summary(self) -> Dict[str, object]:
        total_accesses = sum(self.access_counts.values())
        hit_counts = {
            name: self.access_counts[name]
            for name in ("gpu", "cpu", "storage", "uncached")
        }
        return {
            "total_accesses": total_accesses,
            "hit_counts": hit_counts,
            "hit_rates": {
                name: round(count / total_accesses, 4) if total_accesses else 0.0
                for name, count in hit_counts.items()
            },
            "average_latency_us": (
                round(self.total_latency_us / total_accesses, 4)
                if total_accesses
                else 0.0
            ),
            "migrations": self.migrations,
            "resident_blocks": {
                tier.name: list(tier.blocks.keys()) for tier in self.tiers
            },
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a lightweight three-tier KV Cache LRU simulation."
    )
    parser.add_argument("--gpu-blocks", type=int, default=4)
    parser.add_argument("--cpu-blocks", type=int, default=8)
    parser.add_argument("--storage-blocks", type=int, default=16)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--working-set", type=int, default=12)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    capacities: List[int] = [
        args.gpu_blocks,
        args.cpu_blocks,
        args.storage_blocks,
    ]
    if any(capacity < 0 for capacity in capacities):
        raise SystemExit("tier capacities must be non-negative")
    if args.steps < 0:
        raise SystemExit("steps must be non-negative")
    if args.working_set <= 0:
        raise SystemExit("working-set must be positive")


def main() -> None:
    args = parse_args()
    validate_args(args)
    simulator = CacheSimulator(
        gpu_blocks=args.gpu_blocks,
        cpu_blocks=args.cpu_blocks,
        storage_blocks=args.storage_blocks,
    )

    for step in range(args.steps):
        simulator.access(f"kv-block-{step % args.working_set}")

    print(json.dumps(simulator.summary(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
