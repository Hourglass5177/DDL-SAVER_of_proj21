"""Bounded movement scheduler for SAVER-native v2.

This scheduler owns transfer intent and lifecycle. Actual tensor or byte
movement is performed by connector/data-plane workers, which report completion
back through generation-checked catalog updates.
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.saver.storage.base import Tier


class MovementDirection(str, Enum):
    GPU_TO_CPU = "gpu_to_cpu"
    CPU_TO_GPU = "cpu_to_gpu"
    CPU_TO_SSD = "cpu_to_ssd"
    SSD_TO_CPU = "ssd_to_cpu"

    @classmethod
    def from_tiers(cls, source: Tier, target: Tier) -> "MovementDirection":
        mapping = {
            (Tier.GPU, Tier.CPU): cls.GPU_TO_CPU,
            (Tier.CPU, Tier.GPU): cls.CPU_TO_GPU,
            (Tier.CPU, Tier.SSD): cls.CPU_TO_SSD,
            (Tier.SSD, Tier.CPU): cls.SSD_TO_CPU,
        }
        return mapping[(source, target)]


@dataclass(order=True)
class MovementJob:
    """One queued movement request."""

    sort_key: tuple[float, int] = field(init=False, repr=False)
    key: str
    source_tier: Tier
    target_tier: Tier
    generation: int
    priority: float = 0.0
    deadline_ns: int | None = None
    byte_size: int = 0
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict, compare=False)
    created_ns: int = field(default_factory=time.monotonic_ns, compare=False)
    job_id: int = field(default=0, compare=False)

    def __post_init__(self) -> None:
        deadline = self.deadline_ns if self.deadline_ns is not None else 2**63 - 1
        self.sort_key = (-float(self.priority), deadline)

    @property
    def direction(self) -> MovementDirection:
        return MovementDirection.from_tiers(self.source_tier, self.target_tier)

    def is_expired(self, now_ns: int | None = None) -> bool:
        if self.deadline_ns is None:
            return False
        return (now_ns if now_ns is not None else time.monotonic_ns()) > self.deadline_ns


class MovementScheduler:
    """Priority queue for async KV movement jobs."""

    def __init__(self, *, max_pending: int = 256) -> None:
        self.max_pending = max_pending
        self._queue: list[MovementJob] = []
        self._inflight: dict[int, MovementJob] = {}
        self._expired_jobs: list[MovementJob] = []
        self._counter = 0
        self.submitted = 0
        self.completed = 0
        self.failed = 0
        self.rejected = 0
        self.expired = 0

    def submit(self, job: MovementJob) -> int | None:
        if self.pending_count >= self.max_pending:
            self.rejected += 1
            return None
        self._counter += 1
        job.job_id = self._counter
        heapq.heappush(self._queue, job)
        self.submitted += 1
        return job.job_id

    def pop_ready(self, *, now_ns: int | None = None) -> MovementJob | None:
        now = now_ns or time.monotonic_ns()
        while self._queue:
            job = heapq.heappop(self._queue)
            if job.is_expired(now):
                self.expired += 1
                self._expired_jobs.append(job)
                continue
            self._inflight[job.job_id] = job
            return job
        return None

    def take_expired(self) -> tuple[MovementJob, ...]:
        """Return newly expired jobs so the catalog can roll them back."""
        jobs = tuple(self._expired_jobs)
        self._expired_jobs.clear()
        return jobs

    def complete(self, job_id: int) -> MovementJob | None:
        job = self._inflight.pop(job_id, None)
        if job is not None:
            self.completed += 1
        return job

    def fail(self, job_id: int) -> MovementJob | None:
        job = self._inflight.pop(job_id, None)
        if job is not None:
            self.failed += 1
        return job

    @property
    def pending_count(self) -> int:
        return len(self._queue) + len(self._inflight)

    def stats(self) -> dict[str, int]:
        return {
            "queued": len(self._queue),
            "inflight": len(self._inflight),
            "submitted": self.submitted,
            "completed": self.completed,
            "failed": self.failed,
            "rejected": self.rejected,
            "expired": self.expired,
        }
