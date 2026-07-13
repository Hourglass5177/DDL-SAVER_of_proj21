"""Scheduler-owned advisory cache policy for SAVER offloading."""

from __future__ import annotations

from collections import OrderedDict
from typing import Iterable

from vllm.v1.kv_offload.base import OffloadKey
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus, CachePolicy

from src.saver.engine.eviction import SAVEREvictionEngine
from src.saver.storage.base import Tier


class SAVERAdvisoryCachePolicy(CachePolicy):
    """Ghost/FTRL ranking with deterministic LRU as the safety fallback."""

    def __init__(self, cache_capacity: int) -> None:
        self.blocks: OrderedDict[OffloadKey, BlockStatus] = OrderedDict()
        self.meta: dict[OffloadKey, dict] = {}
        self._step = 0
        self._engine = SAVEREvictionEngine(
            exploration_rate=0.0,
            shared_state=False,
        )

    def observe_request(self, keys: Iterable[OffloadKey], block_tokens: int) -> None:
        key_list = list(keys)
        for index, key in enumerate(key_list):
            meta = self.meta.setdefault(key, {})
            meta.setdefault("token_start", index * block_tokens)
            meta.setdefault("token_count", block_tokens)
            meta.setdefault("created_at_step", self._step)
            meta.setdefault("last_access_step", self._step)
            meta.setdefault("access_count", 0)
            meta.setdefault("ref_count", 0)
            meta.setdefault("dependent_count", max(0, len(key_list) - index - 1))

    def get(self, key: OffloadKey) -> BlockStatus | None:
        return self.blocks.get(key)

    def insert(self, key: OffloadKey, block: BlockStatus) -> None:
        self.blocks[key] = block
        self.meta.setdefault(
            key,
            {
                "token_start": 0,
                "token_count": 1,
                "created_at_step": self._step,
                "last_access_step": self._step,
                "access_count": 0,
                "ref_count": 0,
                "dependent_count": 0,
            },
        )
        self._engine.on_access(key, self.meta[key])

    def remove(self, key: OffloadKey) -> None:
        del self.blocks[key]
        self.meta.pop(key, None)

    def touch(self, keys: Iterable[OffloadKey]) -> None:
        self._step += 1
        for key in reversed(list(keys)):
            if key not in self.blocks:
                continue
            self.blocks.move_to_end(key)
            meta = self.meta.setdefault(key, {})
            meta["last_access_step"] = self._step
            meta["access_count"] = int(meta.get("access_count", 0)) + 1
            self._engine.on_access(key, meta)

    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, BlockStatus]] | None:
        if n == 0:
            return []
        candidates = [
            (key, self.meta.setdefault(key, {}))
            for key, block in self.blocks.items()
            if block.ref_cnt == 0 and key not in protected
        ]
        if len(candidates) < n:
            return None
        try:
            selected = self._engine.select_victims(candidates, n, Tier.CPU)
        except Exception:
            selected = []
        if len(selected) != n or len(set(selected)) != n:
            selected = [key for key, _ in candidates[:n]]
        victims = [(key, self.blocks[key]) for key in selected]
        for key, _ in victims:
            del self.blocks[key]
            self._engine.record_eviction(key, self.meta.get(key, {}))
            self.meta.pop(key, None)
        return victims

    def clear(self) -> None:
        self.blocks.clear()
        self.meta.clear()
        self._engine.ghosts.clear()
