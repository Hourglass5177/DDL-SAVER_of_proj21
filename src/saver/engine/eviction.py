"""SAVER eviction engine — framework-agnostic multi-tier eviction with FTRL learning.

Delegates scoring to src.saver.scoring, manages per-tier eviction decisions.
"""

from __future__ import annotations

import random
import threading
from typing import Any

from src.saver.scoring.features import extract_features
from src.saver.scoring.ghost_tracker import GhostTracker
from src.saver.scoring.ftrl_learner import FTRLLearner
from src.saver.storage.base import Tier


class SAVEREvictionEngine:
    """Multi-tier eviction engine with SAVER 8-dim scoring + online learning.

    Coordinates eviction across GPU/CPU/SSD tiers using a unified scoring
    framework. Ghost-tracked regret drives FTRL weight adaptation.

    GhostTracker is a **class-level shared singleton** because vLLM
    creates separate connector instances for the scheduler and worker
    roles.  Evictions are recorded by the scheduler-side instance while
    ghost-hit checks happen in the worker-side instance — they MUST
    share the same registry or ghost hits are never detected.
    """

    # Shared across all instances (scheduler + worker connectors)
    _shared_ghosts: GhostTracker | None = None
    _shared_ftrl: FTRLLearner | None = None
    _shared_state_lock = threading.RLock()

    def __init__(self, sample_size: int = 64, update_interval: int = 5,
                 cold_start_steps: int = 100, exploration_rate: float = 0.15,
                 *,
                 ftrl_eta: float = 0.10,
                 ftrl_num_groups: int = 3,
                 ghost_max_registry: int = 512,
                 ghost_blame_top_k: int = 3,
                 ghost_feedback_half_life_steps: float = 64.0,
                 ghost_min_feedback_weight: float = 0.01,
                 shared_state: bool = True,
                 random_seed: int | None = None):
        if sample_size <= 0:
            raise ValueError("sample_size must be positive")
        if update_interval <= 0:
            raise ValueError("update_interval must be positive")
        if cold_start_steps < 0:
            raise ValueError("cold_start_steps must be non-negative")
        if not 0.0 <= exploration_rate <= 1.0:
            raise ValueError("exploration_rate must be between zero and one")
        self.sample_size = int(sample_size)
        self.update_interval = int(update_interval)
        self.cold_start_steps = int(cold_start_steps)
        self.exploration_rate = float(exploration_rate)
        self._random = random.Random(random_seed)

        # Share GhostTracker and FTRLLearner across all instances so
        # scheduler-recorded evictions are visible to worker ghost checks.
        if not shared_state:
            self.ghosts = GhostTracker(
                max_registry=ghost_max_registry,
                blame_top_k=ghost_blame_top_k,
                feedback_half_life_steps=ghost_feedback_half_life_steps,
                min_feedback_weight=ghost_min_feedback_weight,
            )
            self.ftrl = FTRLLearner(num_groups=ftrl_num_groups, eta=ftrl_eta)
            self._counter_lock = threading.RLock()
        else:
            if SAVEREvictionEngine._shared_ghosts is None:
                SAVEREvictionEngine._shared_ghosts = GhostTracker(
                    max_registry=ghost_max_registry,
                    blame_top_k=ghost_blame_top_k,
                    feedback_half_life_steps=ghost_feedback_half_life_steps,
                    min_feedback_weight=ghost_min_feedback_weight,
                )
            if SAVEREvictionEngine._shared_ftrl is None:
                SAVEREvictionEngine._shared_ftrl = FTRLLearner(
                    num_groups=ftrl_num_groups, eta=ftrl_eta,
                )
            self.ghosts = SAVEREvictionEngine._shared_ghosts
            self.ftrl = SAVEREvictionEngine._shared_ftrl
            self._counter_lock = SAVEREvictionEngine._shared_state_lock
        self._eviction_counter: int = 0
        self._current_step: int = 0
        self._ftrl_updates_enabled = True

    def select_victims(self, candidates: list[tuple[Any, dict]],
                       n: int, tier: Tier,
                       finished_ids: set = None, *,
                       current_step: int | None = None) -> list[Any]:
        """Select n victims from candidates using SAVER scoring.

        Args:
            candidates: List of (block_id, metadata_dict) pairs.
            n: Number of victims to select.
            tier: Current tier (affects scoring weights).
            finished_ids: Set of finished request IDs.

        Returns:
            List of selected victim block_ids (length <= n).
        """
        if not candidates or n <= 0:
            return []

        with self._counter_lock:
            # Score each candidate
            scored = []
            for block_id, meta in candidates:
                score = self._score(
                    block_id,
                    meta,
                    finished_ids,
                    current_step=current_step,
                )
                scored.append((block_id, score))

            # Sort: higher score = more evictable
            scored.sort(key=lambda x: x[1], reverse=True)

            # Exploration is restricted to the best bounded candidate window,
            # starts only after cold-start observation, and is reproducible
            # when the caller supplies a seed.  The production adapter keeps
            # exploration disabled unless a dedicated experiment opts in.
            effective_step = (
                self._current_step
                if current_step is None
                else max(0, int(current_step))
            )
            explore_pool = scored[: max(n, min(self.sample_size, len(scored)))]
            if (
                self.exploration_rate > 0
                and effective_step >= self.cold_start_steps
                and len(explore_pool) > 1
                and self._random.random() < self.exploration_rate
            ):
                selected = self._random.sample(
                    [item[0] for item in explore_pool],
                    min(n, len(explore_pool)),
                )
            else:
                selected = [s[0] for s in scored[:n]]

            # The selection belongs to the coordinator's scheduler step, not
            # to this engine's local access counter.  Keep that step on the
            # selected metadata so the later *successful* physical eviction
            # can consume it.  Storing it on the candidate avoids a separate
            # pending map: failed selections never become ghost observations.
            selected_ids = set(selected)
            for block_id, meta in candidates:
                if block_id in selected_ids:
                    meta["_saver_observation_step"] = effective_step
            return selected

    def record_eviction(self, block_id: Any, metadata: dict | None = None) -> None:
        """Commit one successful physical eviction to online learning state."""
        meta = metadata or {}
        with self._counter_lock:
            try:
                observation_step = max(
                    0,
                    int(meta.get("_saver_observation_step", self._current_step)),
                )
            except (TypeError, ValueError, OverflowError):
                # Direct callers from the pre-scheduler-step API remain
                # compatible, and malformed optional metadata must not make a
                # physical eviction fail.
                observation_step = self._current_step
            group = self.ftrl.get_group(meta.get("token_start", 0))
            self.ghosts.record_eviction(
                block_id,
                layer=group,
                token_start=meta.get("token_start", 0),
                dimension_scores=meta.get("_saver_dim_scores"),
                observation_step=observation_step,
            )
            self.increment_eviction_counter()

    def on_access(
        self,
        block_id: Any,
        metadata: dict = None,
        *,
        current_step: int | None = None,
    ) -> bool:
        """Record block access — triggers ghost hit detection and FTRL update.

        When a ghost hit is detected (a previously-evicted block is
        re-accessed), the responsible dimensions are immediately penalised
        via FTRL weight update.  This closes the online learning loop:
        evict → ghost detect → weight update → better future evictions.

        ``current_step`` is the coordinator scheduler clock.  Supplying it
        keeps ghost age on the same clock as ``select_victims``; direct legacy
        callers retain the local access-counter fallback.
        """
        with self._counter_lock:
            self._current_step += 1
            if current_step is None:
                ghost_step = self._current_step
            else:
                try:
                    ghost_step = max(0, int(current_step))
                except (TypeError, ValueError, OverflowError):
                    ghost_step = self._current_step
            is_ghost, layer = self.ghosts.check_ghost(
                block_id,
                current_step=ghost_step,
            )
            if not is_ghost:
                return False
            event_counts = self.ghosts.consume_pending(layer)
            if self._ftrl_updates_enabled:
                # Immediate ghost penalty — close the learning loop.
                updated = self.ftrl.update(layer, event_counts)
            else:
                updated = False
            # Record ghost hits for observability.
            try:
                from src.saver.telemetry.metrics_collector import SAVERMetrics
                for dim, count in event_counts.items():
                    # Metrics count physical ghost-hit events, while the
                    # learner consumes a fractional, age-decayed blame weight.
                    if count > 0.0:
                        SAVERMetrics.record_ghost_hit(dim)
                if updated:
                    SAVERMetrics.record_ftrl_update()
            except Exception:
                pass
            return True

    def _score(self, block_id: Any, meta: dict,
               finished_ids: set = None, *,
               current_step: int | None = None) -> float:
        """Compute SAVER score for a single block."""
        # Build a duck-typed block from metadata
        class _Block:
            pass
        b = _Block()
        for k, v in (meta or {}).items():
            setattr(b, k, v)
        if not hasattr(b, 'last_access_step'):
            b.last_access_step = 0
        if not hasattr(b, 'dependent_count'):
            b.dependent_count = 0

        group = self.ftrl.get_group(meta.get('token_start', 0) if meta else 0)
        weights = self.ftrl.get_weights(group)
        dims, total = extract_features(
            b,
            self._current_step if current_step is None else max(0, current_step),
            finished_ids,
            weights=list(weights), return_dimensions=True,
        )
        meta["_saver_dim_scores"] = dims
        return total

    def get_stats(self) -> dict:
        with self._counter_lock:
            return dict(
                total_evictions=self.ghosts.total_evictions,
                ghost_counts=self.ghosts.get_ghost_counts(),
                eviction_counter=self._eviction_counter,
            )

    # ── Counter management ──────────────────────────────────────────

    def increment_eviction_counter(self, n: int = 1) -> None:
        """Increment the eviction counter and trigger FTRL update if needed.

        This is the **single entry point** for all counter modifications.
        connector.py must route through here instead of touching
        ``_eviction_counter`` directly.
        """
        with self._counter_lock:
            self._eviction_counter += n
            self._maybe_update_ftrl_locked()

    def maybe_update_ftrl(self) -> None:
        """Check counter and run FTRL update if threshold reached.

        Called from ``request_finished`` to ensure accumulated ghost hits
        trigger a weight update even when no eviction has occurred.
        """
        with self._counter_lock:
            self._maybe_update_ftrl_locked()

    def disable_ftrl_updates(self) -> None:
        """Disable both periodic and ghost-triggered FTRL adaptation."""
        with self._counter_lock:
            self._ftrl_updates_enabled = False
            self._eviction_counter = 0

    def _maybe_update_ftrl_locked(self) -> None:
        """Run FTRL weight update if counter >= interval.  Caller holds lock."""
        if not self._ftrl_updates_enabled:
            return
        if self._eviction_counter < self.update_interval:
            return
        updated = False
        for g in range(self.ftrl.num_groups):
            updated = self.ftrl.update(g, self.ghosts.consume_pending(g)) or updated
        self._eviction_counter = 0
        if updated:
            try:
                from src.saver.telemetry.metrics_collector import SAVERMetrics
                SAVERMetrics.record_ftrl_update()
            except Exception:
                pass
