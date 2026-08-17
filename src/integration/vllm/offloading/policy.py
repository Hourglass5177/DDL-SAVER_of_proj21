"""Small scheduler-side policy adapter for LRU and chain replacement."""

from __future__ import annotations

import math
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from itertools import islice
from typing import Any, cast

from vllm.v1.kv_offload.base import (
    OffloadKey,
    get_offload_block_hash,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus, CachePolicy

from src.saver.engine.chain_survival import (
    CHAIN_SURVIVAL_CANDIDATE_WINDOW,
    ChainSurvivalCandidate,
    ChainSurvivalEvictionGroup,
    EvidenceGatedChainSurvivalEngine,
)
from src.saver.engine.expected_recovery import (
    CandidateSnapshot,
    ExpectedRecoveryPlan,
    ExpectedRecoveryPlanner,
)
from src.saver.engine.regret2 import (
    REGRET2_EXPERTS,
    Regret2Engine,
    Regret2Plan,
)
from src.saver.engine.resident_index import (
    ResidentCandidate,
    ResidentCandidateIndex,
    ResidentCandidatePlan,
    ResidentRecoveryMetadata,
    ResidentValue,
)

from .prefix_closure_adapter import PrefixClosureAdapter


class Tier(IntEnum):
    GPU = 0
    CPU = 1
    SSD = 2


_EXPECTED_RECOVERY_ACTIVE_MODES = frozenset(
    {"plan_only", "online", "direct"}
)
_ONLINE_REGRET2_EXPERTS = (*REGRET2_EXPERTS, "expected_recovery_cost")
_EXPECTED_RECOVERY_DIRECT_TIERS = frozenset({"gpu", "cpu", "ssd"})
_EXPECTED_RECOVERY_PARETO_ABS_TOL = 1e-12
_EXPECTED_RECOVERY_PARETO_REL_TOL = 1e-9
_EXPECTED_RECOVERY_SHADOW_SAMPLE_INTERVAL = 16


@dataclass(frozen=True)
class SAVERDecision:
    action: str
    admit: bool
    target_tier: Tier | None
    score: float
    reason: str
    backing_tier: Tier | None = None


@dataclass(frozen=True)
class PolicySignals:
    tier: Tier
    pressure: float | None
    required_units: int
    request_id: str | None = None


@dataclass(frozen=True)
class PolicySnapshot:
    token_start: int
    token_count: int
    access_count: int
    reuse_count: int
    request_seen_count: int
    ref_count: int
    gpu_resident: bool
    cpu_resident: bool
    ssd_resident: bool


@dataclass(frozen=True)
class PromotionSourceSlotOffer:
    """One exact LRU victim set offered after promotion backing shortfall."""

    victim_keys: tuple[OffloadKey, ...]
    exchange_keys: tuple[OffloadKey, ...]
    initial_safe_blocks: int

    @property
    def required_victims(self) -> int:
        return len(self.victim_keys)


@dataclass
class _SignalState:
    token_start: int = 0
    token_count: int = 0
    access_count: int = 0
    reuse_count: int = 0
    last_access_step: int = 0
    logical_position_known: bool = False
    request_positions: dict[str, int] = field(default_factory=dict)
    active_requests: set[str] = field(default_factory=set)
    finished_owners: int = 0
    latest_request_id: str = ""
    cpu_resident: bool = False
    ssd_resident: bool = False
    ssd_backing_state: str = "unavailable"
    ssd_backing_attempts: int = 0


@dataclass(frozen=True)
class _RecomputeProfile:
    total_cost_us: float
    token_count: int


@dataclass(frozen=True)
class _Regret2CandidateGroup:
    content_id: bytes
    keys: tuple[OffloadKey, ...]
    release_units: int
    lru_order: int


@dataclass(frozen=True)
class _PhysicalRegret2Plan:
    """A caller-owned physical plan used as the LRU baseline."""

    expert: str
    candidates: tuple[_Regret2CandidateGroup, ...]

    @property
    def release_units(self) -> int:
        return sum(group.release_units for group in self.candidates)

    @property
    def logical_content_ids(self) -> tuple[bytes, ...]:
        return tuple(group.content_id for group in self.candidates)

    @property
    def physical_keys(self) -> tuple[OffloadKey, ...]:
        return tuple(key for group in self.candidates for key in group.keys)


@dataclass
class _RiskBudgetPlanCacheEntry:
    key: tuple[str, str, int, int, int, float, str]
    lru_content_ids: tuple[Any, ...]
    reuse_content_ids: tuple[Any, ...]
    recovery: ResidentCandidatePlan
    participating: bool
    fallback_cache: dict[bytes, tuple[str, float | None]]
    diagnostics: dict[str, Any]


def _accumulate_hot_path(
    profile: dict[str, int | float], field: str, value: float
) -> None:
    profile[field] = profile.get(field, 0) + value


def _expected_recovery_pareto_tolerance(
    left: float,
    right: float,
    *,
    abs_tol: float,
    rel_tol: float,
) -> float:
    return max(abs_tol, rel_tol * max(abs(left), abs(right)))


def _score_expected_recovery_plan(
    plan: ResidentCandidatePlan,
    *,
    current_clean_serial: int,
) -> tuple[tuple[float, float] | None, str | None]:
    reuse_risk = 0.0
    recovery_loss = 0.0
    for candidate in plan.candidates:
        recovery = candidate.recovery
        if recovery is None:
            return None, "missing_recovery_metadata"
        if recovery.fallback_cost is None:
            return None, "missing_fallback_cost"
        clean_age = current_clean_serial - recovery.last_clean_serial
        if clean_age < 0:
            return None, "clean_serial_regression"
        probability = (
            (recovery.reuse_count + 1.0)
            / (recovery.clean_seen_count + 2.0)
            * 2.0 ** (-clean_age / 64.0)
        )
        units = float(candidate.release_units)
        reuse_risk += probability * units
        recovery_loss += probability * recovery.fallback_cost * units
    if not math.isfinite(reuse_risk) or not math.isfinite(recovery_loss):
        return None, "non_finite_score"
    return (reuse_risk, recovery_loss), None


def _gate_expected_recovery_direct_pareto(
    *,
    current_clean_serial: int,
    lru: ResidentCandidatePlan,
    reuse: ResidentCandidatePlan,
    recovery: ResidentCandidatePlan,
    strict_new: bool,
    abs_tol: float = _EXPECTED_RECOVERY_PARETO_ABS_TOL,
    rel_tol: float = _EXPECTED_RECOVERY_PARETO_REL_TOL,
) -> tuple[bool, str, dict[str, dict[str, float]]]:
    """Pure physical-hit-first Pareto gate for diagnostic direct plans."""

    if not strict_new:
        return False, "not_strict_new", {}

    scores: dict[str, dict[str, float]] = {}
    for plan in (lru, reuse, recovery):
        score, error = _score_expected_recovery_plan(
            plan, current_clean_serial=current_clean_serial
        )
        if score is None:
            return False, cast(str, error), scores
        scores[plan.expert] = {
            "expected_reuse_risk": score[0],
            "expected_recovery_loss": score[1],
        }

    candidate = scores[recovery.expert]
    baselines = (scores[lru.expert], scores[reuse.expert])

    def no_worse(field: str, baseline: dict[str, float]) -> bool:
        candidate_value = candidate[field]
        baseline_value = baseline[field]
        return candidate_value <= baseline_value + (
            _expected_recovery_pareto_tolerance(
                candidate_value,
                baseline_value,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
            )
        )

    if not all(
        no_worse("expected_reuse_risk", baseline)
        for baseline in baselines
    ):
        return False, "expected_reuse_risk_regression", scores
    if not all(
        no_worse("expected_recovery_loss", baseline)
        for baseline in baselines
    ):
        return False, "expected_recovery_loss_regression", scores

    candidate_loss = candidate["expected_recovery_loss"]
    strict_loss_improvement = any(
        candidate_loss
        < baseline["expected_recovery_loss"]
        - _expected_recovery_pareto_tolerance(
            candidate_loss,
            baseline["expected_recovery_loss"],
            abs_tol=abs_tol,
            rel_tol=rel_tol,
        )
        for baseline in baselines
    )
    if not strict_loss_improvement:
        return False, "no_strict_recovery_loss_improvement", scores
    return True, "eligible", scores


class SAVERPolicyCoordinator:
    """Own request observations, SSD staging state and chain feedback."""

    admission_enabled = False

    def __init__(
        self,
        *,
        block_tokens: int,
        metrics: Any | None = None,
        ssd_enabled: bool = False,
        backing_mode: str = "eager",
        backing_retry_limit: int = 2,
        store_admission_mode: str = "all",
        store_probation_tokens: int | None = None,
        store_frontier_growth_factor: int | None = None,
        expected_kv_groups: int = 1,
        max_entries: int = 64_000,
        policy_mode: str = "chain",
        regret2_selection_semantics: str = "v2",
        regret2_loss_semantics: str = "recovery_cost_v2",
        regret2_third_expert_prior: float = 0.0,
        regret2_experts: Collection[str] | None = None,
        regret2_hot_path_profiling: bool = False,
        expected_recovery_mode: str | None = None,
        expected_recovery_shadow: bool = False,
        expected_recovery_direct_tiers: Collection[str] | None = None,
        expected_recovery_direct_pareto: bool = False,
        expected_recovery_online_risk_budget: float = 0.0,
        expected_recovery_online_planner: str = "exact",
        prefix_closure_mode: str = "off",
        logical_group_bytes: int | None = None,
    ) -> None:
        self.block_tokens = max(1, int(block_tokens))
        self.metrics = metrics
        self.ssd_enabled = bool(ssd_enabled)
        self.backing_mode = str(backing_mode).lower()
        self.backing_retry_limit = max(1, int(backing_retry_limit))
        self.store_admission_mode = str(store_admission_mode).lower()
        self.store_probation_tokens = max(
            self.block_tokens,
            int(store_probation_tokens or self.block_tokens * 16),
        )
        self.store_frontier_growth_factor = int(
            store_frontier_growth_factor or 1
        )
        self.store_frontier_mode = (
            "all"
            if self.store_admission_mode == "all"
            else (
                "linear"
                if self.store_frontier_growth_factor == 1
                else "geometric"
            )
        )
        self.expected_kv_groups = max(1, int(expected_kv_groups))
        self.max_entries = max(1, int(max_entries))
        self.prefix_closure_mode = str(prefix_closure_mode).lower()
        if self.prefix_closure_mode not in {"off", "shadow", "online"}:
            raise ValueError("prefix_closure_mode must be off, shadow or online")
        self.prefix_closure_enabled = self.prefix_closure_mode != "off"
        if self.prefix_closure_enabled:
            if (
                isinstance(logical_group_bytes, bool)
                or not isinstance(logical_group_bytes, int)
                or logical_group_bytes <= 0
            ):
                raise ValueError(
                    "logical_group_bytes must be positive in prefix closure shadow mode"
                )
            self.logical_group_bytes = logical_group_bytes
        else:
            self.logical_group_bytes = None
        self.policy_mode = str(policy_mode).lower()
        if self.policy_mode not in {"lru", "chain", "regret2"}:
            raise ValueError("policy_mode must be lru, chain or regret2")
        if self.backing_mode not in {"eager", "deferred"}:
            raise ValueError("backing_mode must be eager or deferred")
        if self.store_admission_mode not in {"all", "adaptive"}:
            raise ValueError("store_admission_mode must be all or adaptive")
        if self.store_frontier_growth_factor < 1:
            raise ValueError("store_frontier_growth_factor must be positive")
        regret2_loss_semantics = str(regret2_loss_semantics).lower()
        if regret2_loss_semantics not in {
            "recovery_cost_v2",
            "physical_hit_cost_v3",
            "continuous_prefix_v1",
        }:
            raise ValueError(
                "regret2_loss_semantics must be recovery_cost_v2, "
                "physical_hit_cost_v3 or continuous_prefix_v1"
            )
        if (
            regret2_loss_semantics == "physical_hit_cost_v3"
            and str(regret2_selection_semantics).lower() != "v2"
        ):
            raise ValueError(
                "physical_hit_cost_v3 requires regret2 selection semantics v2"
            )
        if isinstance(regret2_third_expert_prior, bool) or not isinstance(
            regret2_third_expert_prior, (int, float)
        ):
            raise TypeError("regret2_third_expert_prior must be numeric")
        self.regret2_third_expert_prior = float(regret2_third_expert_prior)
        if (
            not math.isfinite(self.regret2_third_expert_prior)
            or not 0.0 <= self.regret2_third_expert_prior <= 8.0
        ):
            raise ValueError("regret2_third_expert_prior must be in [0, 8]")
        self.expected_recovery_mode = str(
            expected_recovery_mode
            if expected_recovery_mode is not None
            else "shadow" if expected_recovery_shadow else "off"
        ).lower()
        if self.expected_recovery_mode not in {
            "off",
            "shadow",
            "plan_only",
            "online",
            "direct",
        }:
            raise ValueError(
                "expected_recovery_mode must be off, shadow, plan_only, online or direct"
            )
        if expected_recovery_shadow and self.expected_recovery_mode != "shadow":
            raise ValueError(
                "expected_recovery_shadow conflicts with expected_recovery_mode"
            )
        if isinstance(expected_recovery_direct_tiers, str):
            raise TypeError("expected_recovery_direct_tiers must be a collection")
        self.expected_recovery_direct_tiers = frozenset(
            str(tier).lower()
            for tier in (expected_recovery_direct_tiers or ())
        )
        if not self.expected_recovery_direct_tiers.issubset(
            _EXPECTED_RECOVERY_DIRECT_TIERS
        ):
            raise ValueError(
                "expected_recovery_direct_tiers must contain only gpu, cpu or ssd"
            )
        if (
            self.expected_recovery_direct_tiers
            and self.expected_recovery_mode != "direct"
        ):
            raise ValueError(
                "expected_recovery_direct_tiers requires expected_recovery_mode=direct"
            )
        self.expected_recovery_direct_pareto = bool(
            expected_recovery_direct_pareto
        )
        if (
            self.expected_recovery_direct_pareto
            and self.expected_recovery_mode != "direct"
        ):
            raise ValueError(
                "expected_recovery_direct_pareto requires "
                "expected_recovery_mode=direct"
            )
        if (
            self.expected_recovery_direct_pareto
            and "gpu" in self.expected_recovery_direct_tiers
        ):
            raise ValueError(
                "expected_recovery_direct_pareto does not support an explicit "
                "gpu direct tier"
            )
        if self.expected_recovery_mode in _EXPECTED_RECOVERY_ACTIVE_MODES and (
            self.policy_mode != "regret2"
            or str(regret2_selection_semantics).lower() != "v2"
        ):
            raise ValueError(
                "expected recovery active modes require regret2 v2"
            )
        self.expected_recovery_shadow = self.expected_recovery_mode == "shadow"
        if isinstance(expected_recovery_online_risk_budget, bool) or not isinstance(
            expected_recovery_online_risk_budget, (int, float)
        ):
            raise TypeError(
                "expected_recovery_online_risk_budget must be numeric"
            )
        self.expected_recovery_online_risk_budget = float(
            expected_recovery_online_risk_budget
        )
        if (
            not math.isfinite(self.expected_recovery_online_risk_budget)
            or not 0.0 <= self.expected_recovery_online_risk_budget <= 0.25
        ):
            raise ValueError(
                "expected_recovery_online_risk_budget must be in [0, 0.25]"
            )
        if (
            self.expected_recovery_online_risk_budget != 0.0
            and self.expected_recovery_mode != "online"
        ):
            raise ValueError(
                "expected_recovery_online_risk_budget requires "
                "expected_recovery_mode=online"
            )
        self.expected_recovery_online_planner = str(
            expected_recovery_online_planner
        ).lower()
        if self.expected_recovery_online_planner not in {"exact", "greedy"}:
            raise ValueError(
                "expected_recovery_online_planner must be exact or greedy"
            )
        if (
            self.expected_recovery_online_planner != "exact"
            and self.expected_recovery_online_risk_budget <= 0.0
        ):
            raise ValueError(
                "expected_recovery_online_planner=greedy requires a positive "
                "expected_recovery_online_risk_budget"
            )
        self.expected_recovery_tracking_enabled = (
            self.expected_recovery_mode != "off"
        )
        # Production online selection uses the already-maintained physical
        # access state.  Full clean/abort transaction accounting remains for
        # shadow evaluation and diagnostic active modes, where it is needed
        # to produce trustworthy counterfactual reports.
        self._expected_recovery_transaction_tracking = (
            self.expected_recovery_mode not in {"off", "online"}
        )
        self.regret2_experts = tuple(
            regret2_experts
            if regret2_experts is not None
            else (
                _ONLINE_REGRET2_EXPERTS
                if self.expected_recovery_mode == "online"
                else REGRET2_EXPERTS
            )
        )
        self._expected_recovery_lock = (
            threading.RLock()
            if self.expected_recovery_mode in {"plan_only", "direct"}
            else None
        )
        self.eviction_engine = (
            EvidenceGatedChainSurvivalEngine()
            if self.policy_mode == "chain"
            else None
        )
        self.regret2_engine = (
            Regret2Engine(
                selection_semantics=regret2_selection_semantics,
                loss_semantics=regret2_loss_semantics,
                third_expert_prior=self.regret2_third_expert_prior,
                experts=self.regret2_experts,
                block_tokens=self.block_tokens,
            )
            if self.policy_mode == "regret2"
            else None
        )
        self._regret2_hot_path_profiles: (
            dict[str, dict[str, int | float]] | None
        ) = {} if regret2_hot_path_profiling else None
        self._expected_recovery_segment_id = 0
        self._expected_recovery_snapshot_sequence = 0
        self._expected_recovery_action_sequence = 0
        self._expected_recovery_mutation_sequence = 0
        self._expected_recovery_observation_sequence = 0
        self._expected_recovery_clean_serial = 0
        self._expected_recovery_clean_seen: dict[bytes, int] = {}
        self._expected_recovery_clean_reuse: dict[bytes, int] = {}
        self._expected_recovery_last_clean_access_serial: dict[bytes, int] = {}
        self._expected_recovery_request_complete_contents: dict[
            str, set[bytes]
        ] = {}
        self._expected_recovery_request_external_contents: dict[
            str, set[bytes]
        ] = {}
        self._expected_recovery_pending_snapshots: dict[
            tuple[str, str, tuple[bytes, ...]], int
        ] = {}
        self._expected_recovery_plan_stats: dict[
            tuple[str, str], dict[str, int]
        ] = {}
        self._expected_recovery_decision_sequence = 0
        self._expected_recovery_pending_decisions: dict[
            tuple[str, str, tuple[bytes, ...]], int
        ] = {}
        self._erc_decision_counts = {
            "opportunities": 0,
            "eligible": 0,
            "source_safe": 0,
            "backing_safe": 0,
            "strict_new": 0,
            "selected": 0,
            "application_join_required": 0,
            "joined_applications": 0,
            "exact_applied": 0,
            "missing_applications": 0,
        }
        self._erc_eligibility_reasons: Counter[str] = Counter()
        self._erc_shadow_sample_opportunities: Counter[str] = Counter()
        self._erc_risk_budget = (
            {
                "opportunities": 0,
                "cache_hits": 0,
                "frontier_nodes_total": 0,
                "frontier_nodes_max": 0,
                "planner_invocations": 0,
                "takeover_deferred": 0,
                "shadow_samples": 0,
                "eligibility_evaluated": 0,
                "risk_violations": 0,
                "fail_reasons": Counter(),
            }
            if self.expected_recovery_online_risk_budget > 0.0
            else None
        )
        self._expected_recovery_risk_plan_cache: dict[
            str, _RiskBudgetPlanCacheEntry
        ] = {}
        self._expected_recovery_cost_epoch = 0
        self._expected_recovery_ssd_share_ewma: float | None = None
        self._expected_recovery_source_samples = 0
        self._expected_recovery_deep_guard_active = False
        self.resident_candidates = ResidentCandidateIndex(
            ("cpu", "ssd"),
            enable_expected_recovery=self.expected_recovery_mode
            in {"plan_only", "direct"},
        )
        self._states: OrderedDict[OffloadKey, _SignalState] = OrderedDict()
        self._cpu_blocks: dict[OffloadKey, BlockStatus] = {}
        self._keys_by_text: dict[str, OffloadKey] = {}
        self._keys_by_content: dict[bytes, set[OffloadKey]] = {}
        self._request_keys: dict[str, set[OffloadKey]] = {}
        self._request_order: dict[str, list[bytes]] = {}
        self._request_positions: dict[str, dict[bytes, int]] = {}
        self._request_authoritative_positions: dict[
            str, dict[bytes, int]
        ] = {}
        self._active_request_ids: set[str] = set()
        self._initial_gpu_prefix_blocks: dict[str, int] = {}
        self._ready_keys: dict[str, set[OffloadKey]] = {}
        self._ready_groups: dict[str, dict[bytes, set[int]]] = {}
        self._request_reused: dict[str, dict[bytes, bool]] = {}
        self._request_physical_reuse_positions: dict[str, set[int]] = {}
        self._chain_generations: dict[str, int] = {}
        self._chain_generation_seq = 0
        self._urgent_backing: OrderedDict[OffloadKey, None] = OrderedDict()
        self._inflight_backing: set[OffloadKey] = set()
        self._recompute_profiles: dict[str, _RecomputeProfile] = {}
        self._step = 0
        self._cpu_pressure: float | None = None
        self._ssd_load_cost_us: float | None = None
        self._ssd_store_cost_us: float | None = None
        self._cpu_load_cost_us: float | None = None
        self._recompute_cost_us: float | None = None
        self._recompute_started_ns: dict[str, int] = {}
        self._content_epochs: dict[bytes, int] = {}
        self._content_epoch_sequence = 0
        self._gpu_residency_probe: Callable[[OffloadKey], bool] | None = None
        self._gpu_access_staged: dict[
            str, OrderedDict[OffloadKey, tuple[int, bool]]
        ] = {}
        self._recompute_feedback_epochs: dict[
            str, dict[bytes, int | None]
        ] = {}
        self._prefix_closure = (
            PrefixClosureAdapter(
                block_tokens=self.block_tokens,
                logical_group_bytes=cast(int, self.logical_group_bytes),
                expected_group_count=self.expected_kv_groups,
                metrics=self.metrics,
            )
            if self.prefix_closure_enabled
            else None
        )
        self.prefix_closure_index = (
            self._prefix_closure.index
            if self._prefix_closure is not None
            else None
        )

    @staticmethod
    def content_id(key: OffloadKey) -> bytes:
        """Return vLLM's native content identity as an opaque value."""

        return bytes(get_offload_block_hash(key))

    @staticmethod
    def _key_text(key: OffloadKey) -> str:
        return (
            f"{get_offload_block_hash(key).hex()}:"
            f"g{int(get_offload_group_idx(key))}"
        )

    def begin_gpu_apc_reset(self) -> None:
        if self._prefix_closure is not None:
            self._prefix_closure.begin_gpu_reset()

    def complete_gpu_apc_reset(self) -> None:
        if self._prefix_closure is not None:
            self._prefix_closure.complete_gpu_reset()

    def evict_gpu_apc(self, key: OffloadKey) -> None:
        if self._prefix_closure is not None:
            self._prefix_closure.publish_physical(
                "gpu", key, ready=False, state="not_ready"
            )

    def censor_native_victims(
        self,
        request_id: str,
        candidate_count: int,
        reason: str,
    ) -> None:
        if self._prefix_closure is not None:
            self._prefix_closure.censor_gpu_candidates(
                request_id,
                candidate_count=candidate_count,
                reason=reason,
            )

    def censor_prefix_request(
        self,
        request_id: str,
        *,
        reason: str,
        source: str,
    ) -> None:
        if self._prefix_closure is not None:
            self._prefix_closure.censor_request(
                request_id,
                reason=reason,
                source=source,
            )

    def _publish_prefix_physical_event(
        self,
        tier: str,
        key: OffloadKey,
        *,
        ready: bool,
        state: str,
    ) -> None:
        if self._prefix_closure is not None:
            self._prefix_closure.publish_physical(
                tier,
                key,
                ready=ready,
                state=state,
            )

    def _publish_prefix_physical_events(
        self,
        tier: str,
        keys: Iterable[OffloadKey],
        *,
        ready: bool,
        state: str,
    ) -> None:
        if self._prefix_closure is not None:
            self._prefix_closure.publish_many(
                tier,
                keys,
                ready=ready,
                state=state,
            )

    def _expected_recovery_direct_enabled(self, tier: Tier | str) -> bool:
        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )
        return self.expected_recovery_mode == "direct" and (
            not self.expected_recovery_direct_tiers
            or tier_name in self.expected_recovery_direct_tiers
        )

    def _state(self, key: OffloadKey) -> _SignalState:
        state = self._states.get(key)
        if state is None:
            state = _SignalState(
                token_count=self.block_tokens,
                ssd_backing_state=(
                    "not_requested" if self.ssd_enabled else "unavailable"
                ),
            )
            self._states[key] = state
            self._keys_by_text[self._key_text(key)] = key
            self._keys_by_content.setdefault(self.content_id(key), set()).add(key)
            self._trim_states(key)
        else:
            self._states.move_to_end(key)
        return state

    def _trim_states(self, protected: OffloadKey | None = None) -> None:
        while len(self._states) > self.max_entries:
            victim = next(
                (
                    key
                    for key, state in self._states.items()
                    if key != protected
                    and not state.active_requests
                    and not state.cpu_resident
                    and not state.ssd_resident
                    and key not in self._inflight_backing
                ),
                None,
            )
            if victim is None:
                return
            self._states.pop(victim)
            self._cpu_blocks.pop(victim, None)
            self._urgent_backing.pop(victim, None)
            self._inflight_backing.discard(victim)
            self._keys_by_text.pop(self._key_text(victim), None)
            content = self.content_id(victim)
            keys = self._keys_by_content.get(content)
            if keys is not None:
                keys.discard(victim)
                if not keys:
                    self._keys_by_content.pop(content)

    @property
    def victim_selection_enabled(self) -> bool:
        return self.expected_kv_groups == 1

    @property
    def victim_observation_enabled(self) -> bool:
        return self.prefix_closure_enabled

    @property
    def access_tracking_enabled(self) -> bool:
        return self.regret2_engine is not None

    @property
    def prefix_closure_tracking_enabled(self) -> bool:
        return self.prefix_closure_enabled

    def _complete_regret2_groups(
        self, keys: Iterable[OffloadKey]
    ) -> tuple[_Regret2CandidateGroup, ...]:
        grouped: OrderedDict[bytes, list[OffloadKey]] = OrderedDict()
        for key in keys:
            grouped.setdefault(self.content_id(key), []).append(key)
        expected = set(range(self.expected_kv_groups))
        groups: list[_Regret2CandidateGroup] = []
        for order, (content_id, group_keys) in enumerate(grouped.items()):
            ordered = tuple(sorted(group_keys, key=get_offload_group_idx))
            if (
                len(ordered) != self.expected_kv_groups
                or {int(get_offload_group_idx(key)) for key in ordered}
                != expected
            ):
                continue
            groups.append(
                _Regret2CandidateGroup(
                    content_id,
                    ordered,
                    len(ordered),
                    order,
                )
            )
        return tuple(groups)

    def make_regret2_baseline_plan(
        self,
        expert: str,
        keys: Iterable[OffloadKey],
    ) -> _PhysicalRegret2Plan | None:
        """Wrap one caller-native, executable victim order for arbitration."""

        physical_keys = tuple(keys)
        if len(physical_keys) != len(set(physical_keys)):
            return None
        groups = self._complete_regret2_groups(physical_keys)
        if sum(group.release_units for group in groups) != len(physical_keys):
            return None
        return _PhysicalRegret2Plan(str(expert), groups)

    def make_regret2_reuse_plan(
        self,
        tier: Tier | str,
        required_units: int,
        legal: Callable[[ResidentCandidate], bool],
        *,
        expert: str | None = None,
    ) -> ResidentCandidatePlan | None:
        expert_name = (
            expert
            if expert is not None
            else self.regret2_experts[1]
        )
        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )

        def build() -> ResidentCandidatePlan | None:
            if self.prefix_closure_mode == "online":
                return self._indexed_closure_value_plan(
                    tier_name,
                    required_units,
                    self.resident_candidates.snapshot_legal(tier_name, legal),
                )
            return self.resident_candidates.reuse_plan(
                tier_name, expert_name, required_units, legal
            )

        lock = self._expected_recovery_lock
        if lock is None:
            return build()
        with lock:
            return build()

    @staticmethod
    def _resident_regret2_plan(
        plan: ResidentCandidatePlan,
    ) -> _PhysicalRegret2Plan:
        return _PhysicalRegret2Plan(
            plan.expert,
            tuple(
                _Regret2CandidateGroup(
                    cast(bytes, candidate.logical_content_id),
                    cast(tuple[OffloadKey, ...], candidate.physical_keys),
                    candidate.release_units,
                    candidate.lru_event,
                )
                for candidate in plan.candidates
            ),
        )

    def _resident_value(self, key: OffloadKey) -> ResidentValue:
        state = self._state(key)
        return ResidentValue(
            reuse_count=state.reuse_count,
            request_seen_count=(
                state.finished_owners + len(state.active_requests)
            ),
            token_start=state.token_start,
            last_access_step=state.last_access_step,
        )

    def publish_resident(self, tier: Tier | str, key: OffloadKey) -> None:
        lock = self._expected_recovery_lock
        if lock is not None:
            with lock:
                self._publish_resident_unlocked(tier, key)
            return
        self._publish_resident_unlocked(tier, key)

    def _publish_resident_unlocked(
        self, tier: Tier | str, key: OffloadKey
    ) -> None:
        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )
        self.resident_candidates.publish_member(
            tier_name,
            self.content_id(key),
            int(get_offload_group_idx(key)),
            key,
            self.expected_kv_groups,
            self._resident_value(key),
        )
        self._refresh_expected_recovery_content_unlocked(
            self.content_id(key), self._state(key).latest_request_id
        )

    def retire_resident(self, tier: Tier | str, key: OffloadKey) -> None:
        lock = self._expected_recovery_lock
        if lock is not None:
            with lock:
                self._retire_resident_unlocked(tier, key)
            return
        self._retire_resident_unlocked(tier, key)

    def _retire_resident_unlocked(
        self, tier: Tier | str, key: OffloadKey
    ) -> None:
        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )
        self.resident_candidates.retire_member(
            tier_name,
            self.content_id(key),
            int(get_offload_group_idx(key)),
            key,
        )
        self._refresh_expected_recovery_content_unlocked(
            self.content_id(key), self._state(key).latest_request_id
        )

    def refresh_resident(self, tier: Tier | str, key: OffloadKey) -> None:
        lock = self._expected_recovery_lock
        if lock is not None:
            with lock:
                self._refresh_resident_unlocked(tier, key)
            return
        self._refresh_resident_unlocked(tier, key)

    def _refresh_resident_unlocked(
        self, tier: Tier | str, key: OffloadKey
    ) -> None:
        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )
        self.resident_candidates.refresh_member(
            tier_name,
            self.content_id(key),
            int(get_offload_group_idx(key)),
            self._resident_value(key),
        )

    def touch_resident(
        self, tier: Tier | str, keys: Iterable[OffloadKey]
    ) -> None:
        key_values = tuple(keys)
        lock = self._expected_recovery_lock
        if lock is not None:
            with lock:
                self._touch_resident_unlocked(tier, key_values)
            return
        self._touch_resident_unlocked(tier, key_values)

    def _touch_resident_unlocked(
        self, tier: Tier | str, keys: Iterable[OffloadKey]
    ) -> None:
        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )
        contents: OrderedDict[bytes, None] = OrderedDict()
        for key in keys:
            self._refresh_resident_unlocked(tier_name, key)
            contents.setdefault(self.content_id(key), None)
        for content_id in contents:
            self.resident_candidates.touch(tier_name, content_id)

    def resident_epoch(self, tier: str, key: OffloadKey) -> int | None:
        del tier
        return self._content_epochs.get(self.content_id(key))

    def _normalized_recovery_cost(
        self, source: str, release_units: int, request_id: str
    ) -> float | None:
        if source in {"gpu", "gpu_primary"}:
            return 0.0
        if source == "recompute":
            return 1.0
        recompute_us = self._recompute_cost_us
        if recompute_us is None:
            recompute_us = self.estimate_recompute_cost_us(
                request_id, self.block_tokens
            )
        if recompute_us is None:
            return None
        if source == "cpu_primary":
            recovery_us = self._cpu_load_cost_us
        else:
            recovery_us = (
                None
                if self._ssd_load_cost_us is None
                else self._ssd_load_cost_us
                + (self._cpu_load_cost_us or 0.0)
            )
        if recovery_us is None:
            return None
        return min(1.0, recovery_us * release_units / recompute_us)

    def _normalized_expected_recovery_ssd_cost(
        self, release_units: int, request_id: str
    ) -> float | None:
        """Return the full SSD-promotion path cost for the shadow sidecar."""

        if self._ssd_load_cost_us is None or self._cpu_load_cost_us is None:
            return None
        recompute_us = self._recompute_cost_us
        if recompute_us is None:
            recompute_us = self.estimate_recompute_cost_us(
                request_id, self.block_tokens
            )
        if recompute_us is None:
            return None
        return min(
            1.0,
            (self._ssd_load_cost_us + self._cpu_load_cost_us)
            * release_units
            / recompute_us,
        )

    def _fallback_snapshot(
        self,
        tier: str,
        keys: tuple[OffloadKey, ...],
        request_id: str,
    ) -> tuple[str, float | None]:
        if tier == "gpu":
            source = (
                "cpu_primary"
                if all(self.cpu_is_ready(key) for key in keys)
                else (
                    "ssd_promotion"
                    if all(self.ssd_is_ready(key) for key in keys)
                    else "recompute"
                )
            )
        elif tier == "cpu":
            source = (
                "gpu_primary"
                if all(self.gpu_is_ready(key) for key in keys)
                else (
                    "ssd_promotion"
                    if all(self.ssd_is_ready(key) for key in keys)
                    else "recompute"
                )
            )
        else:
            source = (
                "gpu_primary"
                if all(self.gpu_is_ready(key) for key in keys)
                else (
                    "cpu_primary"
                    if all(self.cpu_is_ready(key) for key in keys)
                    else "recompute"
                )
            )
        return source, self._normalized_recovery_cost(
            source, len(keys), request_id
        )

    def _refresh_expected_recovery_content(
        self, content_id: bytes, request_id: str
    ) -> None:
        self._refresh_expected_recovery_contents((content_id,), request_id)

    def _refresh_expected_recovery_contents(
        self, content_ids: Iterable[bytes], request_id: str
    ) -> None:
        values = tuple(dict.fromkeys(content_ids))
        lock = self._expected_recovery_lock
        if lock is not None:
            with lock:
                for content_id in values:
                    self._refresh_expected_recovery_content_unlocked(
                        content_id, request_id
                    )
            return
        for content_id in values:
            self._refresh_expected_recovery_content_unlocked(
                content_id, request_id
            )

    def _refresh_expected_recovery_content_unlocked(
        self, content_id: bytes, request_id: str
    ) -> None:
        if self.expected_recovery_mode not in {"plan_only", "direct"}:
            return
        keys = tuple(
            sorted(
                self._keys_by_content.get(content_id, ()),
                key=get_offload_group_idx,
            )
        )
        if (
            len(keys) != self.expected_kv_groups
            or {int(get_offload_group_idx(key)) for key in keys}
            != set(range(self.expected_kv_groups))
        ):
            return
        request_id = str(request_id or "__expected_recovery_index__")
        for tier_name, resident in (
            (
                "cpu",
                all(
                    (state := self._states.get(key)) is not None
                    and state.cpu_resident
                    for key in keys
                ),
            ),
            (
                "ssd",
                all(
                    (state := self._states.get(key)) is not None
                    and state.ssd_resident
                    for key in keys
                ),
            ),
        ):
            if not resident:
                continue
            source, cost = self._fallback_snapshot(
                tier_name, keys, request_id
            )
            if source == "ssd_promotion":
                cost = self._normalized_expected_recovery_ssd_cost(
                    len(keys), request_id
                )
            if source != "recompute" and cost is not None and cost >= 1.0:
                cost = None
            self.resident_candidates.update_recovery_metadata(
                tier_name,
                content_id,
                ResidentRecoveryMetadata(
                    reuse_count=self._expected_recovery_clean_reuse.get(
                        content_id, 0
                    ),
                    clean_seen_count=self._expected_recovery_clean_seen.get(
                        content_id, 0
                    ),
                    last_clean_serial=self._expected_recovery_last_clean_access_serial.get(
                        content_id, 0
                    ),
                    fallback_source=source,
                    fallback_cost=cost,
                ),
            )

    def _expected_recovery_candidate(
        self,
        *,
        content_id: bytes,
        keys: tuple[OffloadKey, ...],
        release_units: int,
        lru_event: int,
        tier: str,
        request_id: str,
        fallback_cache: dict[bytes, tuple[str, float | None]],
        feature_mode: str | None = None,
    ) -> dict[str, Any]:
        candidate = self._expected_recovery_candidate_snapshot(
            content_id=content_id,
            keys=keys,
            release_units=release_units,
            lru_event=lru_event,
            tier=tier,
            request_id=request_id,
            fallback_cache=fallback_cache,
            feature_mode=feature_mode,
        )
        return {
            "content_id_hex": bytes(candidate.content_id).hex(),
            "release_units": candidate.release_units,
            "reuse_count": candidate.reuse_count,
            "clean_seen_count": candidate.clean_seen_count,
            "clean_age": candidate.clean_age,
            "lru_event": candidate.lru_event,
            "token_start": candidate.token_start,
            "epoch": candidate.epoch,
            "fallback_source": candidate.fallback_source,
            "cost": candidate.fallback_cost,
        }

    def _expected_recovery_candidate_snapshot(
        self,
        *,
        content_id: bytes,
        keys: tuple[OffloadKey, ...],
        release_units: int,
        lru_event: int,
        tier: str,
        request_id: str,
        fallback_cache: dict[bytes, tuple[str, float | None]],
        feature_mode: str | None = None,
    ) -> CandidateSnapshot:
        states = tuple(
            state
            for key in keys
            if (state := self._states.get(key)) is not None
        )
        fallback = fallback_cache.get(content_id)
        if fallback is None:
            fallback = self._fallback_snapshot(tier, keys, request_id)
            fallback_cache[content_id] = fallback
        if fallback[0] == "ssd_promotion":
            fallback = (
                fallback[0],
                self._normalized_expected_recovery_ssd_cost(
                    release_units, request_id
                ),
            )
            fallback_cache[content_id] = fallback
        use_online_features = (
            self.expected_recovery_mode == "online"
            if feature_mode is None
            else feature_mode == "online"
        )
        if use_online_features:
            reuse_count = max(
                (state.reuse_count for state in states), default=0
            )
            clean_seen_count = max(
                (
                    state.finished_owners + len(state.active_requests)
                    for state in states
                ),
                default=0,
            )
            clean_seen_count = max(clean_seen_count, reuse_count)
            last_access_step = max(
                (state.last_access_step for state in states), default=0
            )
            clean_age = max(0, self._step - last_access_step)
        else:
            reuse_count = self._expected_recovery_clean_reuse.get(
                content_id, 0
            )
            clean_seen_count = self._expected_recovery_clean_seen.get(
                content_id, 0
            )
            last_clean = self._expected_recovery_last_clean_access_serial.get(
                content_id
            )
            clean_age = (
                self._expected_recovery_clean_serial
                if last_clean is None
                else self._expected_recovery_clean_serial - last_clean
            )
        return CandidateSnapshot(
            content_id=content_id,
            release_units=release_units,
            # Clean request statistics are owned transactionally by the
            # sidecar; physical KV-group members only supply position state.
            reuse_count=reuse_count,
            clean_seen_count=clean_seen_count,
            clean_age=clean_age,
            lru_event=lru_event,
            token_start=max(
                (state.token_start for state in states), default=0
            ),
            epoch=self._content_epochs.get(content_id),
            fallback_source=fallback[0],
            fallback_cost=fallback[1],
        )

    @staticmethod
    def _expected_recovery_plan_relationship(
        *,
        available: bool,
        baseline_content_ids: Iterable[bytes],
        reuse_content_ids: Iterable[bytes],
        recovery_content_ids: Iterable[bytes],
    ) -> tuple[bool, bool, bool]:
        baseline = frozenset(baseline_content_ids)
        reuse = frozenset(reuse_content_ids)
        recovery = frozenset(recovery_content_ids)
        same_as_lru = available and recovery == baseline
        same_as_reuse = available and recovery == reuse
        return (
            same_as_lru,
            same_as_reuse,
            available and not same_as_lru and not same_as_reuse,
        )

    def _record_expected_recovery_plan_status(
        self,
        *,
        request_id: str,
        tier: str,
        path: str,
        available: bool,
        baseline_content_ids: Iterable[bytes],
        reuse_content_ids: Iterable[bytes] = (),
        recovery_content_ids: Iterable[bytes] = (),
        recovery_fallback_sources: Iterable[str] = (),
        selected_direct: bool = False,
        selected_recovery: bool = False,
        recovery_participating: bool = False,
        pareto_eligible: bool | None = None,
        pareto_reason: str = "not_applicable",
        pareto_scores: dict[str, dict[str, float]] | None = None,
        risk_budget_details: dict[str, Any] | None = None,
    ) -> int | None:
        if self.expected_recovery_mode not in _EXPECTED_RECOVERY_ACTIVE_MODES:
            return None
        baseline_ids = tuple(baseline_content_ids)
        reuse_ids = tuple(reuse_content_ids)
        recovery_ids = tuple(recovery_content_ids)
        fallback_sources = tuple(str(value) for value in recovery_fallback_sources)
        stats = self._expected_recovery_plan_stats.setdefault(
            (tier, path),
            {
                "plans": 0,
                "available": 0,
                "same_as_lru": 0,
                "same_as_reuse": 0,
                "strict_new": 0,
                "selected_strict_new": 0,
            },
        )
        same_as_lru, same_as_reuse, strict_new = (
            self._expected_recovery_plan_relationship(
                available=available,
                baseline_content_ids=baseline_ids,
                reuse_content_ids=reuse_ids,
                recovery_content_ids=recovery_ids,
            )
        )
        risk_details = risk_budget_details or {}
        takeover_deferred = bool(
            risk_details.get("fail_reason") == "takeover_deferred"
            and not risk_details.get("eligibility_evaluated", False)
        )
        source_safe = bool(fallback_sources) and all(
            source == "cpu_primary" for source in fallback_sources
        )
        backing_safe = bool(fallback_sources) and all(
            source in {"cpu_primary", "ssd_promotion"}
            for source in fallback_sources
        )
        online_ready = self._expected_recovery_online_ready()
        if pareto_eligible is not None:
            eligibility_reason = pareto_reason
        elif self.expected_recovery_mode != "online":
            eligibility_reason = "mode_not_online"
        elif tier == "gpu" and not online_ready:
            eligibility_reason = "source_guard_not_ready"
        elif takeover_deferred:
            eligibility_reason = "takeover_deferred"
        elif not available:
            eligibility_reason = "plan_unavailable"
        elif not strict_new:
            eligibility_reason = "not_strict_new"
        elif tier == "gpu" and not source_safe:
            eligibility_reason = "fallback_not_cpu_primary"
        elif not recovery_participating:
            eligibility_reason = "plan_not_participating"
        else:
            eligibility_reason = "eligible"
        if self.expected_recovery_mode == "online":
            selected_direct = bool(
                selected_direct and eligibility_reason == "eligible"
            )
        selected_expected_recovery = selected_direct or selected_recovery
        if takeover_deferred:
            stats.setdefault("takeover_deferred", 0)
            stats["takeover_deferred"] += 1
        else:
            stats["plans"] += 1
            stats["available"] += int(available)
            stats["same_as_lru"] += int(same_as_lru)
            stats["same_as_reuse"] += int(same_as_reuse)
            stats["strict_new"] += int(strict_new)
            stats["selected_strict_new"] += int(
                selected_expected_recovery and strict_new
            )
        if self.expected_recovery_online_risk_budget > 0.0:
            details = risk_details
            cache_hit = bool(details.get("cache_hit", False))
            frontier_nodes = int(details.get("frontier_nodes", 0) or 0)
            fail_reason = details.get(
                "fail_reason",
                "plan_unavailable" if tier == "gpu" else None,
            )
            stats.setdefault("risk_budget_plans", 0)
            stats.setdefault("risk_budget_cache_hits", 0)
            stats.setdefault("risk_budget_frontier_nodes", 0)
            stats["risk_budget_plans"] += 1
            stats["risk_budget_cache_hits"] += int(cache_hit)
            stats["risk_budget_frontier_nodes"] += frontier_nodes
            if fail_reason:
                fail_field = f"risk_budget_fail_{fail_reason}"
                stats.setdefault(fail_field, 0)
                stats[fail_field] += 1
            risk_summary = cast(dict[str, Any], self._erc_risk_budget)
            risk_summary["opportunities"] += 1
            risk_summary["cache_hits"] += int(cache_hit)
            risk_summary["frontier_nodes_total"] += frontier_nodes
            risk_summary["frontier_nodes_max"] = max(
                risk_summary["frontier_nodes_max"], frontier_nodes
            )
            planner_invoked = bool(details.get("planner_invoked", False))
            shadow_sample = bool(details.get("shadow_sample", False))
            eligibility_evaluated = bool(
                details.get("eligibility_evaluated", False)
            )
            risk_summary["planner_invocations"] += int(planner_invoked)
            risk_summary["takeover_deferred"] += int(
                fail_reason == "takeover_deferred"
            )
            risk_summary["shadow_samples"] += int(shadow_sample)
            risk_summary["eligibility_evaluated"] += int(
                eligibility_evaluated
            )
            budget = details.get("budget")
            risk = details.get("risk")
            risk_summary["risk_violations"] += int(
                isinstance(budget, (int, float))
                and not isinstance(budget, bool)
                and isinstance(risk, (int, float))
                and not isinstance(risk, bool)
                and risk > budget
            )
            if fail_reason:
                risk_summary["fail_reasons"][str(fail_reason)] += 1
        if pareto_eligible is not None:
            stats.setdefault("pareto_eligible", 0)
            stats.setdefault("pareto_rejected", 0)
            stats["pareto_eligible"] += int(pareto_eligible)
            stats["pareto_rejected"] += int(not pareto_eligible)
            if not pareto_eligible:
                reason_field = f"pareto_reject_{pareto_reason}"
                stats.setdefault(reason_field, 0)
                stats[reason_field] += 1
        self._expected_recovery_decision_sequence += 1
        decision_id = self._expected_recovery_decision_sequence
        selected_for_funnel = bool(
            strict_new and selected_expected_recovery
        )
        application_join_required = bool(
            selected_for_funnel
            and self.expected_recovery_mode == "online"
            and tier == "gpu"
        )
        self._erc_decision_counts["opportunities"] += 1
        self._erc_decision_counts["eligible"] += int(
            eligibility_reason == "eligible"
        )
        self._erc_decision_counts["source_safe"] += int(source_safe)
        self._erc_decision_counts["backing_safe"] += int(backing_safe)
        self._erc_decision_counts["strict_new"] += int(strict_new)
        self._erc_decision_counts["selected"] += int(
            selected_for_funnel
        )
        self._erc_decision_counts["application_join_required"] += int(
            application_join_required
        )
        self._erc_eligibility_reasons[str(eligibility_reason)] += 1
        if selected_expected_recovery and tier == "gpu":
            pending_key = (request_id, tier, recovery_ids)
            if (
                pending_key in self._expected_recovery_pending_decisions
                and self.expected_recovery_mode == "online"
            ):
                self._erc_decision_counts["missing_applications"] += 1
            self._expected_recovery_pending_decisions[pending_key] = decision_id
        return decision_id

    def _observe_expected_recovery_source_mix(
        self, *, ssd_groups: int, total_groups: int
    ) -> None:
        if self.expected_recovery_mode != "online" or total_groups <= 0:
            return
        self._expected_recovery_source_samples += 1
        share = ssd_groups / total_groups
        current = self._expected_recovery_ssd_share_ewma
        self._expected_recovery_ssd_share_ewma = (
            share if current is None else 0.9 * current + 0.1 * share
        )
        if self._expected_recovery_deep_guard_active:
            if self._expected_recovery_ssd_share_ewma <= 0.35:
                self._expected_recovery_deep_guard_active = False
        elif self._expected_recovery_ssd_share_ewma >= 0.5:
            self._expected_recovery_deep_guard_active = True

    def _expected_recovery_online_ready(self) -> bool:
        return bool(
            self._expected_recovery_source_samples >= 48
            and not self._expected_recovery_deep_guard_active
        )

    def _record_expected_recovery_event(
        self, event: str, **fields: Any
    ) -> None:
        if self.metrics is not None:
            self.metrics.record(
                event,
                segment_id=self._expected_recovery_segment_id,
                **fields,
            )

    @staticmethod
    def _expected_recovery_plan_fields(plan: Regret2Plan) -> dict[str, Any]:
        return {
            "expert": str(plan.expert),
            "content_ids_hex": [
                bytes(content_id).hex()
                for content_id in plan.logical_content_ids
            ],
            "release_units": [int(units) for units in plan.release_units],
        }

    def _record_expected_recovery_snapshot(
        self,
        *,
        request_id: str,
        tier: str,
        path: str,
        required_units: int,
        plans: tuple[Regret2Plan, Regret2Plan],
        baseline_expert: str,
        selected_content_ids: tuple[bytes, ...],
        candidates: list[dict[str, Any]],
        online_candidates: list[dict[str, Any]] | None = None,
    ) -> None:
        if not self.expected_recovery_shadow:
            return
        self._expected_recovery_snapshot_sequence += 1
        snapshot_id = self._expected_recovery_snapshot_sequence
        pending_key = (request_id, tier, selected_content_ids)
        replaced = self._expected_recovery_pending_snapshots.get(pending_key)
        if replaced is not None:
            self._record_expected_recovery_event(
                "expected_recovery_discard",
                success=True,
                request_id=request_id,
                tier=tier,
                path=path,
                reason="selection_replaced",
                snapshot_ids=[int(replaced)],
            )
        self._expected_recovery_pending_snapshots[pending_key] = snapshot_id
        experts_agree = frozenset(plans[0].logical_content_ids) == frozenset(
            plans[1].logical_content_ids
        )
        fields: dict[str, Any] = {
            "success": True,
            "snapshot_id": snapshot_id,
            "clean_serial": self._expected_recovery_clean_serial,
            "request_id": request_id,
            "tier": tier,
            "path": path,
            "required_units": int(required_units),
            "current_plans": [
                self._expected_recovery_plan_fields(plan) for plan in plans
            ],
            "baseline_expert": str(baseline_expert),
            "experts_agree": experts_agree,
            "candidates": candidates,
        }
        if online_candidates is not None:
            fields["online_candidates"] = online_candidates
        self._record_expected_recovery_event(
            "expected_recovery_snapshot",
            **fields,
        )

    def _discard_expected_recovery_pending(
        self,
        request_id: str,
        tier: str,
        *,
        path: str,
        reason: str,
        selected_content_ids: tuple[bytes, ...] | None = None,
    ) -> None:
        if not self.expected_recovery_shadow:
            return
        if selected_content_ids is None:
            matched = tuple(
                key
                for key in self._expected_recovery_pending_snapshots
                if key[0] == request_id and key[1] == tier
            )
        else:
            key = (request_id, tier, selected_content_ids)
            matched = (
                (key,)
                if key in self._expected_recovery_pending_snapshots
                else ()
            )
        snapshot_ids = [
            self._expected_recovery_pending_snapshots.pop(key)
            for key in matched
        ]
        if snapshot_ids:
            self._record_expected_recovery_event(
                "expected_recovery_discard",
                success=True,
                request_id=request_id,
                tier=tier,
                path=path,
                reason=reason,
                snapshot_ids=[int(snapshot_id) for snapshot_id in snapshot_ids],
            )

    def _record_expected_recovery_access(
        self,
        *,
        request_id: str,
        content_id: bytes,
        source: str,
        cost: float | None,
        epoch: int | None,
        access_tier: str,
    ) -> None:
        if not self._expected_recovery_transaction_tracking:
            return
        self._expected_recovery_request_complete_contents.setdefault(
            request_id, set()
        ).add(content_id)
        if not self.expected_recovery_shadow:
            return
        self._expected_recovery_observation_sequence += 1
        self._record_expected_recovery_event(
            "expected_recovery_access",
            success=True,
            observation_sequence=(
                self._expected_recovery_observation_sequence
            ),
            clean_serial=self._expected_recovery_clean_serial,
            request_id=request_id,
            content_id_hex=content_id.hex(),
            source=source,
            cost=cost,
            epoch=epoch,
            access_tier=access_tier,
        )

    def _finish_expected_recovery_request(
        self, request_id: str, *, commit_allowed: bool
    ) -> tuple[bytes, ...]:
        if not self._expected_recovery_transaction_tracking:
            return ()
        self._expected_recovery_request_external_contents.pop(
            request_id, None
        )
        complete_contents = (
            self._expected_recovery_request_complete_contents.pop(
                request_id, set()
            )
        )
        if commit_allowed:
            self._expected_recovery_clean_serial += 1
            for content_id in complete_contents:
                seen = self._expected_recovery_clean_seen.get(content_id, 0)
                self._expected_recovery_clean_seen[content_id] = seen + 1
                if seen:
                    self._expected_recovery_clean_reuse[content_id] = (
                        self._expected_recovery_clean_reuse.get(content_id, 0)
                        + 1
                    )
                self._expected_recovery_last_clean_access_serial[content_id] = (
                    self._expected_recovery_clean_serial
                )
        if not self.expected_recovery_shadow:
            return tuple(complete_contents)
        self._expected_recovery_observation_sequence += 1
        self._record_expected_recovery_event(
            "expected_recovery_request_terminal",
            success=True,
            observation_sequence=(
                self._expected_recovery_observation_sequence
            ),
            request_id=request_id,
            commit_allowed=bool(commit_allowed),
            clean_serial=self._expected_recovery_clean_serial,
            complete_content_ids_hex=sorted(
                content_id.hex() for content_id in complete_contents
            ),
        )
        pending_keys = tuple(
            key
            for key in self._expected_recovery_pending_snapshots
            if key[0] == request_id
        )
        snapshot_ids = [
            self._expected_recovery_pending_snapshots.pop(key)
            for key in pending_keys
        ]
        if snapshot_ids:
            self._record_expected_recovery_event(
                "expected_recovery_discard",
                success=True,
                request_id=request_id,
                tier="all",
                path="request_terminal",
                reason="request_terminal_unapplied",
                snapshot_ids=[int(snapshot_id) for snapshot_id in snapshot_ids],
            )
        return tuple(complete_contents)

    def _regret2_plan(
        self,
        expert: str,
        tier: str,
        request_id: str,
        candidates: Iterable[tuple[bytes, tuple[OffloadKey, ...], int, int | None]],
        fallback_cache: dict[bytes, tuple[str, float | None]],
    ) -> Regret2Plan:
        items = tuple(candidates)
        if (
            self.regret2_engine is not None
            and not self.regret2_engine.cost_feedback_enabled
        ):
            return Regret2Plan(
                expert,
                tuple(content for content, _keys, _units, _epoch in items),
                tuple(units for _content, _keys, units, _epoch in items),
            )
        fallback_list: list[tuple[str, float | None]] = []
        for content, keys, _units, _epoch in items:
            fallback = fallback_cache.get(content)
            if fallback is None:
                fallback = self._fallback_snapshot(tier, keys, request_id)
                fallback_cache[content] = fallback
            fallback_list.append(fallback)
        fallbacks = tuple(fallback_list)
        return Regret2Plan(
            expert,
            tuple(content for content, _keys, _units, _epoch in items),
            tuple(units for _content, _keys, units, _epoch in items),
            tuple(epoch for _content, _keys, _units, epoch in items),
            tuple(source for source, _cost in fallbacks),
            tuple(cost for _source, cost in fallbacks),
        )

    def _online_risk_budget_plan(
        self,
        *,
        tier: str,
        request_id: str,
        required_units: int,
        legal: Callable[[ResidentCandidate], bool],
        lru: ResidentCandidatePlan,
        reuse: ResidentCandidatePlan,
    ) -> tuple[
        ResidentCandidatePlan | None,
        dict[bytes, tuple[str, float | None]],
        bool,
        dict[str, Any],
    ]:
        """Build or reuse one bounded CPU/SSD online risk-budget plan."""

        epsilon = self.expected_recovery_online_risk_budget
        diagnostics: dict[str, Any] = {
            "epsilon": epsilon,
            "cache_hit": False,
        }
        key = (
            str(request_id),
            tier,
            int(required_units),
            self.resident_candidates.event_sequence,
            self._expected_recovery_cost_epoch,
            epsilon,
            self.expected_recovery_online_planner,
        )
        cached = self._expected_recovery_risk_plan_cache.get(str(request_id))
        if (
            cached is not None
            and cached.key == key
            and cached.lru_content_ids == lru.logical_content_ids
            and cached.reuse_content_ids == reuse.logical_content_ids
            and all(legal(candidate) for candidate in cached.recovery.candidates)
        ):
            diagnostics = dict(cached.diagnostics)
            diagnostics["cache_hit"] = True
            return (
                cached.recovery,
                dict(cached.fallback_cache),
                cached.participating,
                diagnostics,
            )

        selection_count = len(lru.candidates)
        if (
            selection_count < 1
            or lru.release_units != required_units
            or reuse.release_units != required_units
        ):
            diagnostics["fail_reason"] = "invalid_baseline"
            return None, {}, False, diagnostics

        frontier_bounds = (
            {"min_nodes": 16, "max_nodes": 32}
            if self.expected_recovery_online_planner == "greedy"
            else {}
        )
        frontier = self.resident_candidates.online_recovery_frontier(
            tier, selection_count, legal, **frontier_bounds
        )
        diagnostics["online_frontier_nodes"] = len(frontier)
        # The bounded probability-first frontier is an optimization search
        # window, not permission to drop the two trusted feasible plans.  In
        # large capacity actions either baseline can extend beyond the first
        # 64 probability nodes; omitting those candidates made the risk-budget
        # problem spuriously infeasible.  Add both baselines to the planner
        # universe while preserving frontier order and de-duplicating by
        # logical content.  The pure planner retains its hard candidate cap.
        planner_candidates: dict[Any, ResidentCandidate] = {}
        for candidate in (*frontier, *lru.candidates, *reuse.candidates):
            planner_candidates.setdefault(
                candidate.logical_content_id, candidate
            )
        frontier = tuple(planner_candidates.values())
        diagnostics["planner_candidate_nodes"] = len(frontier)
        fallback_cache: dict[bytes, tuple[str, float | None]] = {}
        snapshots: dict[bytes, CandidateSnapshot] = {}

        def snapshot(candidate: ResidentCandidate) -> CandidateSnapshot:
            content_id = cast(bytes, candidate.logical_content_id)
            value = snapshots.get(content_id)
            if value is None:
                value = self._expected_recovery_candidate_snapshot(
                    content_id=content_id,
                    keys=cast(
                        tuple[OffloadKey, ...], candidate.physical_keys
                    ),
                    release_units=candidate.release_units,
                    lru_event=candidate.lru_event,
                    tier=tier,
                    request_id=request_id,
                    fallback_cache=fallback_cache,
                    feature_mode="online",
                )
                snapshots[content_id] = value
            return value

        try:
            frontier_snapshots = tuple(
                snapshot(candidate) for candidate in frontier
            )
            lru_snapshot_plan = ExpectedRecoveryPlan(
                "lru",
                tuple(snapshot(candidate) for candidate in lru.candidates),
            )
            reuse_snapshot_plan = ExpectedRecoveryPlan(
                "reuse_recency",
                tuple(snapshot(candidate) for candidate in reuse.candidates),
            )
        except (TypeError, ValueError):
            diagnostics["fail_reason"] = "invalid_snapshot"
            return None, fallback_cache, False, diagnostics

        planner_diagnostics: dict[str, Any] = {}
        planner = ExpectedRecoveryPlanner()
        if self.expected_recovery_online_planner == "greedy":
            planned = planner.plan_risk_budget_greedy(
                frontier_snapshots,
                required_units,
                lru_snapshot_plan,
                reuse_snapshot_plan,
                epsilon,
                diagnostics=planner_diagnostics,
            )
        else:
            planned = planner.plan_risk_budget(
                frontier_snapshots,
                required_units,
                lru_snapshot_plan,
                reuse_snapshot_plan,
                epsilon,
                diagnostics=planner_diagnostics,
            )
        diagnostics.update(planner_diagnostics)
        if planned is None:
            return None, fallback_cache, False, diagnostics

        residents = {
            candidate.logical_content_id: candidate for candidate in frontier
        }
        try:
            recovery = ResidentCandidatePlan(
                "expected_recovery_cost",
                tuple(
                    residents[content_id] for content_id in planned.content_ids
                ),
            )
        except KeyError:
            diagnostics["fail_reason"] = "frontier_mapping_failed"
            return None, fallback_cache, False, diagnostics

        _, _, strict_new = self._expected_recovery_plan_relationship(
            available=True,
            baseline_content_ids=lru.logical_content_ids,
            reuse_content_ids=reuse.logical_content_ids,
            recovery_content_ids=recovery.logical_content_ids,
        )
        recovery_loss = diagnostics.get("loss")
        baseline_losses = (
            diagnostics.get("lru_loss"),
            diagnostics.get("reuse_loss"),
        )
        strict_loss_improvement = bool(
            isinstance(recovery_loss, (int, float))
            and any(
                isinstance(loss, (int, float)) and recovery_loss < loss
                for loss in baseline_losses
            )
        )
        participating = strict_new and strict_loss_improvement
        diagnostics["strict_new"] = strict_new
        diagnostics["strict_loss_improvement"] = strict_loss_improvement
        diagnostics["fail_reason"] = (
            None
            if participating
            else "not_strict_new"
            if not strict_new
            else "no_strict_loss_improvement"
        )
        if (
            self.resident_candidates.event_sequence != key[3]
            or self._expected_recovery_cost_epoch != key[4]
        ):
            diagnostics["fail_reason"] = "concurrent_state_change"
            return None, fallback_cache, False, diagnostics

        used_ids = {
            *cast(tuple[bytes, ...], lru.logical_content_ids),
            *cast(tuple[bytes, ...], reuse.logical_content_ids),
            *cast(tuple[bytes, ...], recovery.logical_content_ids),
        }
        cached_fallbacks = {
            content_id: fallback_cache[content_id]
            for content_id in used_ids
            if content_id in fallback_cache
        }
        self._expected_recovery_risk_plan_cache[str(request_id)] = (
            _RiskBudgetPlanCacheEntry(
                key=key,
                lru_content_ids=lru.logical_content_ids,
                reuse_content_ids=reuse.logical_content_ids,
                recovery=recovery,
                participating=participating,
                fallback_cache=cached_fallbacks,
                diagnostics=dict(diagnostics),
            )
        )
        return recovery, fallback_cache, participating, diagnostics

    def _expected_recovery_planner_admission(
        self, tier: str
    ) -> tuple[bool, bool]:
        """Admit every actionable ERC plan and sparsely sample its shadow."""

        engine = self.regret2_engine
        if (
            engine is not None
            and engine.third_expert_can_take_over(tier)
        ):
            return True, False
        opportunity = self._erc_shadow_sample_opportunities[tier]
        self._erc_shadow_sample_opportunities[tier] += 1
        sample = (
            opportunity % _EXPECTED_RECOVERY_SHADOW_SAMPLE_INTERVAL == 0
        )
        return sample, sample

    def select_indexed_regret2_eviction(
        self,
        baseline: _PhysicalRegret2Plan,
        reuse_plan: ResidentCandidatePlan | None,
        *,
        tier: Tier | str,
        request_id: str,
        legal: Callable[[ResidentCandidate], bool],
    ) -> tuple[tuple[OffloadKey, ...], int | None, str] | None:
        profiles = self._regret2_hot_path_profiles
        profile = (
            profiles.setdefault(request_id, {})
            if profiles is not None
            else None
        )
        started_ns = time.perf_counter_ns() if profile is not None else 0
        engine = self.regret2_engine
        if engine is None:
            return None
        required_units = baseline.release_units
        if not baseline.candidates:
            return None
        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )
        first_expert, second_expert = self.regret2_experts[:2]
        risk_budget_applies = bool(
            self.expected_recovery_mode == "online"
            and self.expected_recovery_online_risk_budget > 0.0
            and tier_name in {"cpu", "ssd"}
        )
        risk_budget_details: dict[str, Any] | None = None
        risk_budget_participating = False
        recovery: ResidentCandidatePlan | None = None
        reuse_resident = reuse_plan
        if (
            reuse_resident is not None
            and self.expected_recovery_mode == "online"
            and not risk_budget_applies
        ):
            recovery = self.resident_candidates.online_recovery_plan(
                tier_name, required_units, legal
            )
        elif reuse_resident is not None and self._expected_recovery_lock is not None:
            with self._expected_recovery_lock:
                recovery = self.resident_candidates.recovery_plan(
                    tier_name, required_units, legal
                )
        indexed_done_ns = time.perf_counter_ns() if profile is not None else 0
        prefix = f"indexed_{tier_name}"
        if profile is not None:
            _accumulate_hot_path(profile, f"{prefix}_calls", 1)
            _accumulate_hot_path(
                profile, f"{prefix}_required_units", required_units
            )
            _accumulate_hot_path(
                profile,
                f"{prefix}_candidate_plan_us",
                (indexed_done_ns - started_ns) / 1_000.0,
            )
        if reuse_resident is None:
            # A failed two-expert baseline is not a third-expert decision
            # opportunity.  CPU pressure can retry this path thousands of
            # times before enough legal groups exist; emitting a structured
            # event for every retry previously put diagnostic JSON work back
            # on the scheduler hot path.  Keep the same fail-closed return and
            # only profile it when explicit hot-path profiling is enabled.
            if profile is not None:
                _accumulate_hot_path(
                    profile,
                    f"{prefix}_total_us",
                    (indexed_done_ns - started_ns) / 1_000.0,
                )
            return None
        lru = baseline
        value = self._resident_regret2_plan(reuse_resident)
        fallback_cache: dict[bytes, tuple[str, float | None]] = {}
        if risk_budget_applies:
            planner_admitted, shadow_sample = (
                self._expected_recovery_planner_admission(tier_name)
            )
            if planner_admitted:
                residents = {
                    candidate.logical_content_id: candidate
                    for candidate in self.resident_candidates.snapshot_legal(
                        tier_name, legal
                    )
                }
                risk_lru = ResidentCandidatePlan(
                    lru.expert,
                    tuple(
                        residents[group.content_id]
                        for group in lru.candidates
                        if group.content_id in residents
                    ),
                )
                risk_value = ResidentCandidatePlan(
                    value.expert,
                    tuple(
                        residents[group.content_id]
                        for group in value.candidates
                        if group.content_id in residents
                    ),
                )
                (
                    recovery,
                    fallback_cache,
                    risk_budget_participating,
                    risk_budget_details,
                ) = self._online_risk_budget_plan(
                    tier=tier_name,
                    request_id=request_id,
                    required_units=required_units,
                    legal=legal,
                    lru=risk_lru,
                    reuse=risk_value,
                )
                risk_budget_details.update(
                    planner_invoked=not risk_budget_details.get(
                        "cache_hit", False
                    ),
                    shadow_sample=shadow_sample,
                    eligibility_evaluated=True,
                )
            else:
                risk_budget_details = {
                    "epsilon": self.expected_recovery_online_risk_budget,
                    "cache_hit": False,
                    "fail_reason": "takeover_deferred",
                    "planner_invoked": False,
                    "shadow_sample": False,
                    "eligibility_evaluated": False,
                }
        base_experts_agree = frozenset(lru.logical_content_ids) == frozenset(
            value.logical_content_ids
        )
        if (
            base_experts_agree
            and not self.expected_recovery_shadow
            and self.expected_recovery_mode == "off"
        ):
            if profile is not None:
                _accumulate_hot_path(
                    profile,
                    f"{prefix}_total_us",
                    (time.perf_counter_ns() - started_ns) / 1_000.0,
                )
            return (
                cast(tuple[OffloadKey, ...], lru.physical_keys),
                None,
                "regret2_experts_agree",
            )
        base_plans = (
            self._regret2_plan(
                first_expert,
                tier_name,
                request_id,
                (
                    (
                        candidate.content_id,
                        candidate.keys,
                        candidate.release_units,
                        self._content_epochs.get(
                            candidate.content_id
                        ),
                    )
                    for candidate in lru.candidates
                ),
                fallback_cache,
            ),
            self._regret2_plan(
                second_expert,
                tier_name,
                request_id,
                (
                    (
                        candidate.content_id,
                        candidate.keys,
                        candidate.release_units,
                        self._content_epochs.get(
                            candidate.content_id
                        ),
                    )
                    for candidate in value.candidates
                ),
                fallback_cache,
            ),
        )
        recovery_strict_new = False
        if recovery is not None:
            _, _, recovery_strict_new = (
                self._expected_recovery_plan_relationship(
                    available=True,
                    baseline_content_ids=lru.logical_content_ids,
                    reuse_content_ids=value.logical_content_ids,
                    recovery_content_ids=recovery.logical_content_ids,
                )
            )
        recovery_plan = (
            self._regret2_plan(
                "expected_recovery_cost",
                tier_name,
                request_id,
                (
                    (
                        cast(bytes, candidate.logical_content_id),
                        cast(tuple[OffloadKey, ...], candidate.physical_keys),
                        candidate.release_units,
                        self._content_epochs.get(
                            cast(bytes, candidate.logical_content_id)
                        ),
                    )
                    for candidate in recovery.candidates
                ),
                fallback_cache,
            )
            if recovery is not None
            and (
                self.expected_recovery_mode != "online"
                or (
                    risk_budget_participating
                    if risk_budget_applies
                    else recovery_strict_new
                )
            )
            else None
        )
        online_recovery = bool(
            self.expected_recovery_mode == "online"
            and (
                risk_budget_participating
                if risk_budget_applies
                else recovery_strict_new
            )
            and recovery_plan is not None
        )
        erc_live = bool(
            online_recovery
            and engine.third_expert_can_take_over(tier_name)
        )
        active_plans = (
            (*base_plans, recovery_plan)
            if erc_live and recovery_plan is not None
            else base_plans
        )
        erc_shadow_plans = (
            (*base_plans, recovery_plan)
            if online_recovery
            and not erc_live
            and recovery_plan is not None
            else None
        )
        experts_agree = all(
            frozenset(plan.logical_content_ids)
            == frozenset(active_plans[0].logical_content_ids)
            for plan in active_plans[1:]
        )
        direct_enabled = self._expected_recovery_direct_enabled(tier_name)
        pareto_applies = bool(
            self.expected_recovery_direct_pareto
            and tier_name in {"cpu", "ssd"}
            and direct_enabled
        )
        pareto_eligible: bool | None = None
        pareto_reason = "not_applicable"
        pareto_scores: dict[str, dict[str, float]] = {}
        if pareto_applies:
            if recovery is None:
                pareto_eligible = False
                pareto_reason = "plan_unavailable"
            else:
                pareto_eligible, pareto_reason, pareto_scores = (
                    _gate_expected_recovery_direct_pareto(
                        current_clean_serial=(
                            self._expected_recovery_clean_serial
                        ),
                        lru=lru,
                        reuse=value,
                        recovery=recovery,
                        strict_new=recovery_strict_new,
                    )
                )
        direct_recovery = bool(
            recovery is not None
            and direct_enabled
            and (
                not pareto_applies or pareto_eligible is True
            )
        )
        recovery_reason = f"expected_recovery_{self.expected_recovery_mode}"
        snapshot_done_ns = time.perf_counter_ns() if profile is not None else 0
        if profile is not None:
            _accumulate_hot_path(
                profile,
                f"{prefix}_snapshot_us",
                (snapshot_done_ns - indexed_done_ns) / 1_000.0,
            )
        decision = (
            None
            if (experts_agree and erc_shadow_plans is None)
            or direct_recovery
            else engine.select(
                tier_name,
                request_id,
                active_plans,
                erc_shadow_plans=erc_shadow_plans,
            )
        )
        selection_done_ns = time.perf_counter_ns() if profile is not None else 0
        if profile is not None:
            _accumulate_hot_path(
                profile,
                f"{prefix}_selection_us",
                (selection_done_ns - snapshot_done_ns) / 1_000.0,
            )
        if not experts_agree and not direct_recovery and decision is None:
            if profile is not None:
                _accumulate_hot_path(
                    profile,
                    f"{prefix}_total_us",
                    (selection_done_ns - started_ns) / 1_000.0,
                )
            return None
        plans_by_expert = {
            first_expert: lru,
            second_expert: value,
        }
        if recovery is not None:
            plans_by_expert["expected_recovery_cost"] = recovery
        selected = (
            recovery
            if direct_recovery
            else lru if experts_agree else plans_by_expert[decision.expert]
        )
        selected_expert = (
            "expected_recovery_cost"
            if direct_recovery
            else first_expert if experts_agree else decision.expert
        )
        baseline_expert = (
            first_expert if experts_agree else selected_expert
        )
        self._record_expected_recovery_plan_status(
            request_id=request_id,
            tier=tier_name,
            path=f"{tier_name}_indexed",
            available=recovery is not None,
            baseline_content_ids=lru.logical_content_ids,
            reuse_content_ids=value.logical_content_ids,
            recovery_content_ids=(
                recovery.logical_content_ids if recovery is not None else ()
            ),
            recovery_fallback_sources=(
                recovery_plan.fallback_sources
                if recovery_plan is not None
                else ()
            ),
            selected_direct=direct_recovery,
            selected_recovery=(
                not direct_recovery
                and not experts_agree
                and selected_expert == "expected_recovery_cost"
            ),
            recovery_participating=online_recovery,
            pareto_eligible=pareto_eligible,
            pareto_reason=pareto_reason,
            pareto_scores=pareto_scores,
            risk_budget_details=risk_budget_details,
        )
        if self.expected_recovery_shadow:
            legal_candidates = self.resident_candidates.snapshot_legal(
                tier_name, legal
            )
            self._record_expected_recovery_snapshot(
                request_id=request_id,
                tier=tier_name,
                path=f"{tier_name}_indexed",
                required_units=required_units,
                plans=base_plans,
                baseline_expert=baseline_expert,
                selected_content_ids=tuple(
                    cast(bytes, content_id)
                    for content_id in selected.logical_content_ids
                ),
                candidates=[
                    self._expected_recovery_candidate(
                        content_id=cast(bytes, candidate.logical_content_id),
                        keys=cast(
                            tuple[OffloadKey, ...], candidate.physical_keys
                        ),
                        release_units=candidate.release_units,
                        lru_event=candidate.lru_event,
                        tier=tier_name,
                        request_id=request_id,
                        fallback_cache=fallback_cache,
                    )
                    for candidate in legal_candidates
                ],
                online_candidates=(
                    [
                        self._expected_recovery_candidate(
                            content_id=cast(
                                bytes, candidate.logical_content_id
                            ),
                            keys=cast(
                                tuple[OffloadKey, ...],
                                candidate.physical_keys,
                            ),
                            release_units=candidate.release_units,
                            lru_event=candidate.lru_event,
                            tier=tier_name,
                            request_id=request_id,
                            fallback_cache=fallback_cache,
                            feature_mode="online",
                        )
                        for candidate in legal_candidates
                    ]
                    if tier_name == "gpu"
                    else None
                ),
            )
        if (not experts_agree or direct_recovery) and self.metrics is not None:
            self.metrics.record(
                "regret2_plan_selected",
                success=True,
                request_id=request_id,
                tier=tier_name,
                expert=selected_expert,
                release_units=selected.release_units,
                disagreement=True,
                candidate_source="resident_index",
            )
        if profile is not None:
            _accumulate_hot_path(
                profile,
                f"{prefix}_total_us",
                (time.perf_counter_ns() - started_ns) / 1_000.0,
            )
        return (
            cast(tuple[OffloadKey, ...], selected.physical_keys),
            (
                None
                if direct_recovery or decision is None
                else decision.token
            ),
            (
                recovery_reason
                if direct_recovery
                else "regret2_experts_agree"
                if experts_agree
                else "regret2_indexed_expert"
            ),
        )

    def select_indexed_cold_last_copy(
        self,
        required_units: int,
        *,
        tier: Tier | str,
        legal: Callable[[ResidentCandidate], bool],
    ) -> tuple[OffloadKey, ...] | None:
        """Select exact, globally cold one-shot groups for irreversible loss."""

        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )

        def cold_one_shot(candidate: ResidentCandidate) -> bool:
            return bool(
                legal(candidate)
                and candidate.value.reuse_count == 0
                and candidate.value.request_seen_count
                <= candidate.release_units
            )

        plan = self.resident_candidates.reuse_plan(
            tier_name,
            "reuse_prefix",
            required_units,
            cold_one_shot,
        )
        if plan is None:
            return None
        return cast(tuple[OffloadKey, ...], plan.physical_keys)

    @staticmethod
    def _take_regret2_groups(
        groups: Iterable[_Regret2CandidateGroup], required_units: int
    ) -> tuple[_Regret2CandidateGroup, ...] | None:
        selected: list[_Regret2CandidateGroup] = []
        released = 0
        for group in groups:
            if released + group.release_units > required_units:
                continue
            selected.append(group)
            released += group.release_units
            if released == required_units:
                return tuple(selected)
        return None

    def _regret2_value_priority(
        self, group: _Regret2CandidateGroup
    ) -> tuple[int, int, int, int, int]:
        states = [self._state(key) for key in group.keys]
        return (
            sum(state.reuse_count for state in states),
            sum(state.finished_owners for state in states),
            -max(state.token_start for state in states),
            max(state.last_access_step for state in states),
            group.lru_order,
        )

    def _regret2_closure_priorities(
        self,
        groups: tuple[_Regret2CandidateGroup, ...],
        tier: str,
    ) -> dict[bytes, tuple[float, int, int, int, int, int]] | None:
        index = self.prefix_closure_index
        if self.prefix_closure_mode != "online" or index is None:
            return None

        def has_other_copy(key: OffloadKey) -> bool:
            if tier == "gpu":
                return self.cpu_is_ready(key) or self.ssd_is_ready(key)
            if tier == "cpu":
                return self.gpu_is_ready(key) or self.ssd_is_ready(key)
            return self.gpu_is_ready(key) or self.cpu_is_ready(key)

        priorities: dict[
            bytes, tuple[float, int, int, int, int, int]
        ] = {}
        for group in groups:
            externality = index.closure_externality(group.content_id, tier)
            if not externality.available:
                return None
            states = [self._state(key) for key in group.keys]
            reuse_count = max(state.reuse_count for state in states)
            owner_count = max(state.finished_owners for state in states)
            direct_tokens = (
                0
                if all(has_other_copy(key) for key in group.keys)
                else self.block_tokens
            )
            effective_tokens = direct_tokens + externality.successor_tokens
            reuse_probability = (reuse_count + 1.0) / (owner_count + 2.0)
            priorities[group.content_id] = (
                reuse_probability * effective_tokens,
                effective_tokens,
                reuse_count,
                owner_count,
                max(state.last_access_step for state in states),
                group.lru_order,
            )
        return priorities

    def _indexed_closure_value_plan(
        self,
        tier: str,
        required_units: int,
        candidates: tuple[ResidentCandidate, ...],
    ) -> ResidentCandidatePlan | None:
        index = self.prefix_closure_index
        if self.prefix_closure_mode != "online" or index is None:
            return None

        def has_other_copy(key: OffloadKey) -> bool:
            if tier == "cpu":
                return self.gpu_is_ready(key) or self.ssd_is_ready(key)
            return self.gpu_is_ready(key) or self.cpu_is_ready(key)

        ranked: list[
            tuple[tuple[float, int, int, int, int], ResidentCandidate]
        ] = []
        unique_candidates = {
            candidate.logical_content_id: candidate for candidate in candidates
        }
        for candidate in unique_candidates.values():
            content_id = cast(bytes, candidate.logical_content_id)
            externality = index.closure_externality(content_id, tier)
            if not externality.available:
                return None
            direct_tokens = (
                0
                if all(
                    has_other_copy(key)
                    for key in cast(
                        tuple[OffloadKey, ...], candidate.physical_keys
                    )
                )
                else self.block_tokens
            )
            effective_tokens = direct_tokens + externality.successor_tokens
            value = candidate.value
            reuse_probability = (value.reuse_count + 1.0) / (
                value.request_seen_count + 2.0
            )
            ranked.append(
                (
                    (
                        reuse_probability * effective_tokens,
                        effective_tokens,
                        value.reuse_count,
                        value.last_access_step,
                        candidate.lru_event,
                    ),
                    candidate,
                )
            )

        selected: list[ResidentCandidate] = []
        released = 0
        for _priority, candidate in sorted(ranked, key=lambda item: item[0]):
            if released + candidate.release_units > required_units:
                continue
            selected.append(candidate)
            released += candidate.release_units
            if released == required_units:
                return ResidentCandidatePlan("reuse_prefix", tuple(selected))
        return None

    def _expected_recovery_group_plan(
        self,
        groups: tuple[_Regret2CandidateGroup, ...],
        required_units: int,
        *,
        tier: str,
        request_id: str,
        fallback_cache: dict[bytes, tuple[str, float | None]],
    ) -> tuple[_Regret2CandidateGroup, ...] | None:
        if required_units == 0:
            return ()
        candidates = tuple(
            self._expected_recovery_candidate_snapshot(
                content_id=group.content_id,
                keys=group.keys,
                release_units=group.release_units,
                lru_event=group.lru_order,
                tier=tier,
                request_id=request_id,
                fallback_cache=fallback_cache,
            )
            for group in groups
        )
        plan = ExpectedRecoveryPlanner().plan(
            "expected_recovery_cost", candidates, required_units
        )
        if plan is None:
            return None
        by_content = {group.content_id: group for group in groups}
        return tuple(by_content[cast(bytes, content_id)] for content_id in plan.content_ids)

    def _gpu_online_risk_budget_group_plan(
        self,
        groups: tuple[_Regret2CandidateGroup, ...],
        required_units: int,
        *,
        lru_groups: tuple[_Regret2CandidateGroup, ...],
        reuse_groups: tuple[_Regret2CandidateGroup, ...],
        copied_groups: tuple[_Regret2CandidateGroup, ...],
        copied_units: int | None,
        unique_groups: tuple[_Regret2CandidateGroup, ...],
        unique_units: int | None,
        request_id: str,
        fallback_cache: dict[bytes, tuple[str, float | None]],
    ) -> tuple[
        tuple[_Regret2CandidateGroup, ...] | None,
        bool,
        dict[str, Any],
    ]:
        """Build one bounded action-time GPU risk-budget plan.

        The caller supplies the complete bounded hook window.  This path must
        not consult the resident index: GPU eviction cannot create a CPU copy,
        so only groups whose CPU fallback is already ready and fully costed
        may enter the ERC search universe.
        """

        epsilon = self.expected_recovery_online_risk_budget
        diagnostics: dict[str, Any] = {
            "epsilon": epsilon,
            "planner": "greedy_swap",
            "cache_hit": False,
            "online_frontier_nodes": len(groups),
            "planner_candidate_nodes": 0,
            "frontier_nodes": 0,
            "partitions": (),
        }

        def fail(reason: str) -> tuple[
            None, bool, dict[str, Any]
        ]:
            diagnostics["fail_reason"] = reason
            return None, False, diagnostics

        if (
            epsilon <= 0.0
            or required_units <= 0
            or not self._expected_recovery_online_ready()
        ):
            return fail(
                "source_guard_not_ready"
                if epsilon > 0.0
                else "risk_budget_not_positive"
            )
        if self.expected_kv_groups != 1:
            return fail("unsupported_kv_groups")
        if len(groups) > 64:
            return fail("candidate_window_exceeded")
        if (
            sum(group.release_units for group in lru_groups)
            != required_units
            or sum(group.release_units for group in reuse_groups)
            != required_units
        ):
            return fail("invalid_baseline")

        if copied_units is None:
            partitions = (
                ("all", groups, required_units),
            )
        else:
            if unique_units is None:
                return fail("invalid_partition_quota")
            partitions = tuple(
                partition
                for partition in (
                    ("copied", copied_groups, copied_units),
                    ("unique", unique_groups, unique_units),
                )
                if partition[2] > 0
            )

        planner = ExpectedRecoveryPlanner()
        group_by_content = {group.content_id: group for group in groups}
        snapshots: dict[bytes, CandidateSnapshot] = {}

        def snapshot(group: _Regret2CandidateGroup) -> CandidateSnapshot:
            value = snapshots.get(group.content_id)
            if value is None:
                value = self._expected_recovery_candidate_snapshot(
                    content_id=group.content_id,
                    keys=group.keys,
                    release_units=group.release_units,
                    lru_event=group.lru_order,
                    tier="gpu",
                    request_id=request_id,
                    fallback_cache=fallback_cache,
                    feature_mode="online",
                )
                snapshots[group.content_id] = value
            return value

        selected_parts: list[_Regret2CandidateGroup] = []
        partition_details: list[dict[str, Any]] = []
        try:
            for name, partition_groups, partition_units in partitions:
                partition_ids = {
                    group.content_id for group in partition_groups
                }
                partition_lru = tuple(
                    group
                    for group in lru_groups
                    if group.content_id in partition_ids
                )
                partition_reuse = tuple(
                    group
                    for group in reuse_groups
                    if group.content_id in partition_ids
                )
                if (
                    sum(group.release_units for group in partition_lru)
                    != partition_units
                    or sum(
                        group.release_units for group in partition_reuse
                    )
                    != partition_units
                ):
                    return fail(f"{name}_invalid_baseline")

                eligible: list[CandidateSnapshot] = []
                for group in partition_groups:
                    if not all(self.cpu_is_ready(key) for key in group.keys):
                        continue
                    fallback = self._fallback_snapshot(
                        "gpu", group.keys, request_id
                    )
                    source, cost = fallback
                    if (
                        source != "cpu_primary"
                        or isinstance(cost, bool)
                        or not isinstance(cost, (int, float))
                        or not math.isfinite(float(cost))
                        or not 0.0 <= float(cost) <= 1.0
                    ):
                        continue
                    fallback_cache[group.content_id] = (
                        source,
                        float(cost),
                    )
                    eligible.append(snapshot(group))

                diagnostics["planner_candidate_nodes"] += len(eligible)
                if sum(
                    candidate.release_units for candidate in eligible
                ) < partition_units:
                    partition_details.append(
                        {
                            "partition": name,
                            "units": partition_units,
                            "candidate_count": len(partition_groups),
                            "costed_candidate_count": len(eligible),
                            "fail_reason": (
                                f"{name}_insufficient_cpu_ready"
                            ),
                        }
                    )
                    diagnostics["partitions"] = tuple(partition_details)
                    return fail("all_insufficient_cpu_ready")

                lru_plan = ExpectedRecoveryPlan(
                    "lru", tuple(snapshot(group) for group in partition_lru)
                )
                reuse_plan = ExpectedRecoveryPlan(
                    "reuse_recency",
                    tuple(snapshot(group) for group in partition_reuse),
                )
                part_diagnostics: dict[str, Any] = {}
                planned = planner.plan_risk_budget_greedy(
                    eligible,
                    partition_units,
                    lru_plan,
                    reuse_plan,
                    epsilon,
                    diagnostics=part_diagnostics,
                )
                if planned is None:
                    reason = str(
                        part_diagnostics.get("fail_reason")
                        or "plan_unavailable"
                    )
                    return fail(f"{name}_{reason}")

                selected = tuple(
                    group_by_content[cast(bytes, content_id)]
                    for content_id in planned.content_ids
                )
                if (
                    len({group.content_id for group in selected})
                    != len(selected)
                    or sum(group.release_units for group in selected)
                    != partition_units
                    or any(
                        group.content_id not in partition_ids
                        for group in selected
                    )
                ):
                    return fail(f"{name}_inexact_release")

                part_risk = planner.risk(planned.candidates)
                part_budget = min(
                    planner.risk(lru_plan.candidates),
                    planner.risk(reuse_plan.candidates),
                ) + epsilon * partition_units
                if not math.isfinite(part_risk) or part_risk > part_budget:
                    return fail(f"{name}_risk_budget_exceeded")
                selected_parts.extend(selected)
                partition_details.append(
                    {
                        "partition": name,
                        "units": partition_units,
                        "budget": part_budget,
                        "risk": part_risk,
                        "loss": planner.loss(planned.candidates),
                        "lru_risk": planner.risk(lru_plan.candidates),
                        "reuse_risk": planner.risk(
                            reuse_plan.candidates
                        ),
                        "lru_loss": planner.loss(lru_plan.candidates),
                        "reuse_loss": planner.loss(
                            reuse_plan.candidates
                        ),
                        "candidate_count": len(partition_groups),
                        "costed_candidate_count": len(eligible),
                        "swaps": int(part_diagnostics.get("swaps", 0)),
                        "evaluated_pairs": int(
                            part_diagnostics.get("evaluated_pairs", 0)
                        ),
                    }
                )
                diagnostics["frontier_nodes"] += int(
                    part_diagnostics.get("frontier_nodes", 0)
                )
                diagnostics["swaps"] = int(
                    diagnostics.get("swaps", 0)
                ) + int(part_diagnostics.get("swaps", 0))
                diagnostics["evaluated_pairs"] = int(
                    diagnostics.get("evaluated_pairs", 0)
                ) + int(part_diagnostics.get("evaluated_pairs", 0))
        except (AssertionError, KeyError, TypeError, ValueError):
            return fail("invalid_snapshot")

        recovery_groups = tuple(selected_parts)
        if (
            len({group.content_id for group in recovery_groups})
            != len(recovery_groups)
            or sum(group.release_units for group in recovery_groups)
            != required_units
        ):
            return fail("merged_inexact_release")

        try:
            recovery_snapshots = tuple(
                snapshot(group) for group in recovery_groups
            )
            lru_snapshots = tuple(snapshot(group) for group in lru_groups)
            reuse_snapshots = tuple(
                snapshot(group) for group in reuse_groups
            )
        except (TypeError, ValueError):
            return fail("invalid_merged_snapshot")

        risk = planner.risk(recovery_snapshots)
        lru_risk = planner.risk(lru_snapshots)
        reuse_risk = planner.risk(reuse_snapshots)
        budget = min(lru_risk, reuse_risk) + epsilon * required_units
        loss = planner.loss(recovery_snapshots)
        lru_loss = planner.loss(lru_snapshots)
        reuse_loss = planner.loss(reuse_snapshots)
        diagnostics.update(
            {
                "partitions": tuple(partition_details),
                "budget": budget,
                "risk": risk,
                "loss": loss,
                "lru_risk": lru_risk,
                "reuse_risk": reuse_risk,
                "lru_loss": lru_loss,
                "reuse_loss": reuse_loss,
            }
        )
        if not math.isfinite(risk) or risk > budget:
            diagnostics["fail_reason"] = "merged_risk_budget_exceeded"
            return recovery_groups, False, diagnostics

        _, _, strict_new = self._expected_recovery_plan_relationship(
            available=True,
            baseline_content_ids=(
                group.content_id for group in lru_groups
            ),
            reuse_content_ids=(
                group.content_id for group in reuse_groups
            ),
            recovery_content_ids=(
                group.content_id for group in recovery_groups
            ),
        )
        strict_loss_improvement = bool(
            isinstance(loss, (int, float))
            and math.isfinite(float(loss))
            and isinstance(lru_loss, (int, float))
            and math.isfinite(float(lru_loss))
            and isinstance(reuse_loss, (int, float))
            and math.isfinite(float(reuse_loss))
            and float(loss) < min(float(lru_loss), float(reuse_loss))
        )
        participating = strict_new and strict_loss_improvement
        diagnostics["strict_new"] = strict_new
        diagnostics["strict_loss_improvement"] = strict_loss_improvement
        diagnostics["fail_reason"] = (
            None
            if participating
            else "not_strict_new"
            if not strict_new
            else "no_strict_loss_improvement"
        )
        return recovery_groups, participating, diagnostics

    def select_regret2_eviction(
        self,
        baseline: _PhysicalRegret2Plan,
        keys: Iterable[OffloadKey],
        *,
        tier: Tier | str,
        request_id: str,
    ) -> tuple[tuple[OffloadKey, ...], int | None, str] | None:
        engine = self.regret2_engine
        if engine is None:
            return None
        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )
        candidate_keys = tuple(keys)
        if len(candidate_keys) != len(set(candidate_keys)):
            return None
        required_units = baseline.release_units
        groups = self._complete_regret2_groups(candidate_keys)
        if sum(group.release_units for group in groups) != len(candidate_keys):
            return None
        lru_groups = baseline.candidates
        if (
            sum(group.release_units for group in lru_groups) != required_units
            or any(key not in candidate_keys for key in baseline.physical_keys)
        ):
            return None

        value_groups: tuple[_Regret2CandidateGroup, ...] | None = None
        closure_priorities = self._regret2_closure_priorities(
            groups, tier_name
        )
        if self.prefix_closure_mode == "online" and closure_priorities is None:
            value_groups = lru_groups

        def value_priority(group: _Regret2CandidateGroup) -> tuple[Any, ...]:
            if closure_priorities is not None:
                return closure_priorities[group.content_id]
            return self._regret2_value_priority(group)

        copied_groups: tuple[_Regret2CandidateGroup, ...] = ()
        unique_groups: tuple[_Regret2CandidateGroup, ...] = ()
        copied_units: int | None = None
        unique_units: int | None = None
        if tier_name == "gpu":

            def has_other_copy(key: OffloadKey) -> bool:
                if tier_name == "gpu":
                    return self.cpu_is_ready(key) or self.ssd_is_ready(key)
                if tier_name == "cpu":
                    return self.gpu_is_ready(key) or self.ssd_is_ready(key)
                return self.gpu_is_ready(key) or self.cpu_is_ready(key)

            copied_groups = tuple(
                group
                for group in groups
                if all(has_other_copy(key) for key in group.keys)
            )
            unique_groups = tuple(
                group for group in groups if group not in copied_groups
            )
            copied_content_ids = {
                group.content_id for group in copied_groups
            }
            copied_units = sum(
                group.release_units
                for group in lru_groups
                if group.content_id in copied_content_ids
            )
            unique_units = required_units - copied_units
            if value_groups is None:
                value_parts: list[_Regret2CandidateGroup] = []
                if copied_units:
                    copied_value = self._take_regret2_groups(
                        sorted(copied_groups, key=value_priority),
                        copied_units,
                    )
                    if copied_value is None:
                        return None
                    value_parts.extend(copied_value)
                if unique_units:
                    unique_value = self._take_regret2_groups(
                        sorted(unique_groups, key=value_priority),
                        unique_units,
                    )
                    if unique_value is None:
                        return None
                    value_parts.extend(unique_value)
                value_groups = tuple(value_parts)
        if value_groups is None:
            value_groups = self._take_regret2_groups(
                sorted(groups, key=value_priority),
                required_units,
            )
        if value_groups is None:
            return None
        fallback_cache: dict[bytes, tuple[str, float | None]] = {}
        recovery_groups: tuple[_Regret2CandidateGroup, ...] | None = None
        risk_budget_gpu_applies = bool(
            self.expected_recovery_mode == "online"
            and self.expected_recovery_online_risk_budget > 0.0
            and tier_name == "gpu"
        )
        risk_budget_participating = False
        risk_budget_details: dict[str, Any] | None = None
        recovery_enabled = bool(
            self.expected_recovery_mode in _EXPECTED_RECOVERY_ACTIVE_MODES
            and (
                self.expected_recovery_mode != "online"
                or (
                    tier_name == "gpu"
                    and self._expected_recovery_online_ready()
                )
            )
        )
        if recovery_enabled:
            if risk_budget_gpu_applies:
                planner_admitted, shadow_sample = (
                    self._expected_recovery_planner_admission(tier_name)
                )
                if planner_admitted:
                    (
                        recovery_groups,
                        risk_budget_participating,
                        risk_budget_details,
                    ) = self._gpu_online_risk_budget_group_plan(
                        groups,
                        required_units,
                        lru_groups=lru_groups,
                        reuse_groups=value_groups,
                        copied_groups=copied_groups,
                        copied_units=copied_units,
                        unique_groups=unique_groups,
                        unique_units=unique_units,
                        request_id=request_id,
                        fallback_cache=fallback_cache,
                    )
                    risk_budget_details.update(
                        planner_invoked=not risk_budget_details.get(
                            "cache_hit", False
                        ),
                        shadow_sample=shadow_sample,
                        eligibility_evaluated=True,
                    )
                else:
                    risk_budget_details = {
                        "epsilon": self.expected_recovery_online_risk_budget,
                        "planner": "greedy_swap",
                        "cache_hit": False,
                        "fail_reason": "takeover_deferred",
                        "planner_invoked": False,
                        "shadow_sample": False,
                        "eligibility_evaluated": False,
                    }
            elif tier_name == "gpu" and copied_units is not None:
                copied_recovery = self._expected_recovery_group_plan(
                    copied_groups,
                    copied_units,
                    tier=tier_name,
                    request_id=request_id,
                    fallback_cache=fallback_cache,
                )
                unique_recovery = self._expected_recovery_group_plan(
                    unique_groups,
                    cast(int, unique_units),
                    tier=tier_name,
                    request_id=request_id,
                    fallback_cache=fallback_cache,
                )
                if copied_recovery is not None and unique_recovery is not None:
                    recovery_groups = (*copied_recovery, *unique_recovery)
            else:
                recovery_groups = self._expected_recovery_group_plan(
                    groups,
                    required_units,
                    tier=tier_name,
                    request_id=request_id,
                    fallback_cache=fallback_cache,
                )
        elif risk_budget_gpu_applies:
            risk_budget_details = {
                "epsilon": self.expected_recovery_online_risk_budget,
                "planner": "greedy_swap",
                "cache_hit": False,
                "fail_reason": "source_guard_not_ready",
            }
        base_plans = (
            self._regret2_plan(
                self.regret2_experts[0],
                tier_name,
                request_id,
                (
                    (
                        group.content_id,
                        group.keys,
                        group.release_units,
                        self._content_epochs.get(group.content_id),
                    )
                    for group in lru_groups
                ),
                fallback_cache,
            ),
            self._regret2_plan(
                self.regret2_experts[1],
                tier_name,
                request_id,
                (
                    (
                        group.content_id,
                        group.keys,
                        group.release_units,
                        self._content_epochs.get(group.content_id),
                    )
                    for group in value_groups
                ),
                fallback_cache,
            ),
        )
        recovery_plan = (
            self._regret2_plan(
                "expected_recovery_cost",
                tier_name,
                request_id,
                (
                    (
                        group.content_id,
                        group.keys,
                        group.release_units,
                        self._content_epochs.get(group.content_id),
                    )
                    for group in recovery_groups
                ),
                fallback_cache,
            )
            if recovery_groups is not None
            else None
        )
        recovery_strict_new = False
        if recovery_groups is not None:
            _, _, recovery_strict_new = (
                self._expected_recovery_plan_relationship(
                    available=True,
                    baseline_content_ids=(
                        group.content_id for group in lru_groups
                    ),
                    reuse_content_ids=(
                        group.content_id for group in value_groups
                    ),
                    recovery_content_ids=(
                        group.content_id for group in recovery_groups
                    ),
                )
            )
        direct_recovery = bool(
            recovery_groups is not None
            and self._expected_recovery_direct_enabled("gpu")
        )
        online_recovery = bool(
            self.expected_recovery_mode == "online"
            and recovery_strict_new
            and recovery_plan is not None
            and (
                risk_budget_participating
                if risk_budget_gpu_applies
                else True
            )
            and all(
                source == "cpu_primary"
                for source in recovery_plan.fallback_sources
            )
        )
        erc_live = bool(
            online_recovery
            and engine.third_expert_can_take_over(tier_name)
        )
        active_plans = (
            (*base_plans, recovery_plan)
            if erc_live and recovery_plan is not None
            else base_plans
        )
        erc_shadow_plans = (
            (*base_plans, recovery_plan)
            if online_recovery
            and not erc_live
            and recovery_plan is not None
            else None
        )
        experts_agree = all(
            frozenset(plan.logical_content_ids)
            == frozenset(active_plans[0].logical_content_ids)
            for plan in active_plans[1:]
        )
        if (
            experts_agree
            and erc_shadow_plans is None
            and not direct_recovery
        ):
            self._record_expected_recovery_plan_status(
                request_id=request_id,
                tier=tier_name,
                path="gpu_native",
                available=recovery_groups is not None,
                baseline_content_ids=(
                    group.content_id for group in lru_groups
                ),
                reuse_content_ids=(
                    group.content_id for group in value_groups
                ),
                recovery_content_ids=(
                    (group.content_id for group in recovery_groups)
                    if recovery_groups is not None
                    else ()
                ),
                recovery_fallback_sources=(
                    recovery_plan.fallback_sources
                    if recovery_plan is not None
                    else ()
                ),
                recovery_participating=online_recovery,
                risk_budget_details=risk_budget_details,
            )
            if self.expected_recovery_shadow:
                self._record_expected_recovery_snapshot(
                    request_id=request_id,
                    tier=tier_name,
                    path="gpu_native",
                    required_units=required_units,
                    plans=base_plans,
                    baseline_expert=self.regret2_experts[0],
                    selected_content_ids=tuple(
                        group.content_id for group in lru_groups
                    ),
                    candidates=[
                        self._expected_recovery_candidate(
                            content_id=group.content_id,
                            keys=group.keys,
                            release_units=group.release_units,
                            lru_event=group.lru_order,
                            tier=tier_name,
                            request_id=request_id,
                            fallback_cache=fallback_cache,
                        )
                        for group in groups
                    ],
                    online_candidates=[
                        self._expected_recovery_candidate(
                            content_id=group.content_id,
                            keys=group.keys,
                            release_units=group.release_units,
                            lru_event=group.lru_order,
                            tier=tier_name,
                            request_id=request_id,
                            fallback_cache=fallback_cache,
                            feature_mode="online",
                        )
                        for group in groups
                    ],
                )
            return (
                tuple(key for group in lru_groups for key in group.keys),
                None,
                "regret2_experts_agree",
            )
        if direct_recovery:
            selected = tuple(
                key for group in recovery_groups for key in group.keys
            )
            self._record_expected_recovery_plan_status(
                request_id=request_id,
                tier=tier_name,
                path="gpu_native",
                available=True,
                baseline_content_ids=(
                    group.content_id for group in lru_groups
                ),
                reuse_content_ids=(
                    group.content_id for group in value_groups
                ),
                recovery_content_ids=(
                    group.content_id for group in recovery_groups
                ),
                recovery_fallback_sources=(
                    recovery_plan.fallback_sources
                    if recovery_plan is not None
                    else ()
                ),
                selected_direct=True,
            )
            if self.metrics is not None:
                self.metrics.record(
                    "regret2_plan_selected",
                    success=True,
                    request_id=request_id,
                    tier=tier_name,
                    expert="expected_recovery_cost",
                    release_units=required_units,
                    disagreement=True,
                    candidate_source=(
                        f"expected_recovery_{self.expected_recovery_mode}"
                    ),
                )
            return (
                selected,
                None,
                f"expected_recovery_{self.expected_recovery_mode}",
            )
        decision = engine.select(
            tier_name,
            request_id,
            active_plans,
            erc_shadow_plans=erc_shadow_plans,
        )
        if decision is None:
            return None
        selected_groups = {group.content_id: group for group in groups}
        selected = tuple(
            key
            for content_id in decision.plan.logical_content_ids
            for key in selected_groups[content_id].keys
        )
        self._record_expected_recovery_plan_status(
            request_id=request_id,
            tier=tier_name,
            path="gpu_native",
            available=recovery_groups is not None,
            baseline_content_ids=(
                group.content_id for group in lru_groups
            ),
            reuse_content_ids=(
                group.content_id for group in value_groups
            ),
            recovery_content_ids=(
                (group.content_id for group in recovery_groups)
                if recovery_groups is not None
                else ()
            ),
            recovery_fallback_sources=(
                recovery_plan.fallback_sources
                if recovery_plan is not None
                else ()
            ),
            selected_recovery=(
                erc_live
                and decision.expert == "expected_recovery_cost"
            ),
            recovery_participating=online_recovery,
            risk_budget_details=risk_budget_details,
        )
        if self.expected_recovery_shadow:
            self._record_expected_recovery_snapshot(
                request_id=request_id,
                tier=tier_name,
                path="gpu_native",
                required_units=required_units,
                plans=base_plans,
                baseline_expert=(
                    self.regret2_experts[0]
                    if experts_agree
                    else decision.expert
                ),
                selected_content_ids=tuple(decision.plan.logical_content_ids),
                candidates=[
                    self._expected_recovery_candidate(
                        content_id=group.content_id,
                        keys=group.keys,
                        release_units=group.release_units,
                        lru_event=group.lru_order,
                        tier=tier_name,
                        request_id=request_id,
                        fallback_cache=fallback_cache,
                    )
                    for group in groups
                ],
                online_candidates=[
                    self._expected_recovery_candidate(
                        content_id=group.content_id,
                        keys=group.keys,
                        release_units=group.release_units,
                        lru_event=group.lru_order,
                        tier=tier_name,
                        request_id=request_id,
                        fallback_cache=fallback_cache,
                        feature_mode="online",
                    )
                    for group in groups
                ],
            )
        if not experts_agree and self.metrics is not None:
            self.metrics.record(
                "regret2_plan_selected",
                success=True,
                request_id=request_id,
                tier=tier_name,
                expert=decision.expert,
                release_units=decision.plan.total_release_units,
                disagreement=decision.disagreement,
            )
        return selected, decision.token, "regret2_expert"

    def close_expected_recovery_action(
        self,
        request_id: str,
        tier: Tier | str,
        selected: Iterable[OffloadKey],
        applied: Iterable[OffloadKey],
        path: str,
    ) -> bool:
        if not self.expected_recovery_shadow:
            return False
        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )
        selected_keys = tuple(selected)
        applied_keys = tuple(applied)
        selected_groups = self._complete_regret2_groups(selected_keys)
        applied_groups = self._complete_regret2_groups(applied_keys)
        selected_complete = (
            sum(group.release_units for group in selected_groups)
            == len(selected_keys)
        )
        selected_content_ids = (
            tuple(group.content_id for group in selected_groups)
            if selected_complete
            else None
        )
        exact_application = selected_keys == applied_keys and selected_complete
        if not exact_application:
            self._discard_expected_recovery_pending(
                request_id,
                tier_name,
                path=path,
                reason=(
                    "selected_applied_mismatch"
                    if selected_keys != applied_keys
                    else "selected_incomplete_group"
                ),
                selected_content_ids=selected_content_ids,
            )
        snapshot_id = None
        if exact_application:
            assert selected_content_ids is not None
            pending_key = (request_id, tier_name, selected_content_ids)
            snapshot_id = self._expected_recovery_pending_snapshots.pop(
                pending_key, None
            )
        if not applied_groups:
            return False

        self._expected_recovery_mutation_sequence += 1
        applied_content_ids_hex = [
            group.content_id.hex() for group in applied_groups
        ]
        applied_release_units = [
            int(group.release_units) for group in applied_groups
        ]
        if snapshot_id is not None:
            self._expected_recovery_action_sequence += 1
            self._record_expected_recovery_event(
                "expected_recovery_action",
                success=True,
                snapshot_id=snapshot_id,
                action_sequence=self._expected_recovery_action_sequence,
                mutation_sequence=self._expected_recovery_mutation_sequence,
                clean_serial=self._expected_recovery_clean_serial,
                request_id=request_id,
                tier=tier_name,
                path=path,
                applied_content_ids_hex=applied_content_ids_hex,
                applied_release_units=applied_release_units,
            )
            return True

        self._record_expected_recovery_event(
            "expected_recovery_mutation",
            success=True,
            mutation_sequence=self._expected_recovery_mutation_sequence,
            clean_serial=self._expected_recovery_clean_serial,
            request_id=request_id,
            tier=tier_name,
            path=path,
            applied_content_ids_hex=applied_content_ids_hex,
            applied_release_units=applied_release_units,
        )
        return False

    def close_regret2_eviction(
        self,
        token: int | None,
        selected: Iterable[OffloadKey],
        applied: Iterable[OffloadKey],
    ) -> bool:
        if token is None or self.regret2_engine is None:
            return False
        selected_keys = tuple(selected)
        applied_keys = tuple(applied)
        if selected_keys != applied_keys:
            self.regret2_engine.discard(token)
            if self.metrics is not None:
                self.metrics.record(
                    "regret2_selection_discarded",
                    success=True,
                    reason="selected_applied_mismatch",
                )
            return False
        groups = self._complete_regret2_groups(selected_keys)
        if sum(group.release_units for group in groups) != len(selected_keys):
            self.regret2_engine.discard(token)
            if self.metrics is not None:
                self.metrics.record(
                    "regret2_selection_discarded",
                    success=True,
                    reason="selected_incomplete_group",
                )
            return False
        closed = self.regret2_engine.close_applied(
            token,
            tuple(group.content_id for group in groups),
            tuple(group.release_units for group in groups),
        )
        if closed and self.metrics is not None:
            self.metrics.record(
                "regret2_plan_applied",
                success=True,
                logical_groups=len(groups),
                release_units=len(selected_keys),
            )
        elif not closed:
            self.regret2_engine.discard(token)
            if self.metrics is not None:
                self.metrics.record(
                    "regret2_selection_discarded",
                    success=True,
                    reason="close_rejected",
                )
        return closed

    def discard_regret2_selection(self, token: int | None) -> bool:
        return bool(
            self.regret2_engine is not None
            and self.regret2_engine.discard(token)
        )

    def observe_external_load_feedback(
        self,
        keys: Iterable[OffloadKey],
        request_id: str,
        source_by_key: dict[OffloadKey, dict[str, Any]],
        logical_position_by_key: dict[OffloadKey, int] | None = None,
    ) -> int:
        engine = self.regret2_engine
        if engine is None and not self.expected_recovery_tracking_enabled:
            return 0
        staged = 0
        ssd_groups = 0
        external_groups = 0
        for group in self._complete_regret2_groups(keys):
            logical_positions = (
                {
                    logical_position_by_key[key]
                    for key in group.keys
                    if key in logical_position_by_key
                }
                if logical_position_by_key is not None
                else set()
            )
            logical_position = (
                next(iter(logical_positions))
                if len(logical_positions) == 1
                and all(key in logical_position_by_key for key in group.keys)
                else None
            )
            if logical_position is not None:
                self._request_positions.setdefault(request_id, {})[
                    group.content_id
                ] = logical_position
                self._request_authoritative_positions.setdefault(
                    request_id, {}
                )[group.content_id] = logical_position
                for key in group.keys:
                    state = self._state(key)
                    state.token_start = logical_position * self.block_tokens
                    state.logical_position_known = True
                    state.request_positions[request_id] = logical_position
            if self._expected_recovery_transaction_tracking:
                self._expected_recovery_request_complete_contents.setdefault(
                    request_id, set()
                ).add(group.content_id)
            sources = {source_by_key[key].get("source") for key in group.keys}
            if len(sources) != 1:
                continue
            source = next(iter(sources))
            if source not in {"cpu_primary", "ssd_promotion"}:
                continue
            if logical_position is not None:
                self._request_physical_reuse_positions.setdefault(
                    request_id, set()
                ).add(logical_position)
            external_groups += 1
            ssd_groups += int(source == "ssd_promotion")
            cost: float | None = None
            epoch: int | None = None
            if self._expected_recovery_transaction_tracking or (
                engine is not None and engine.cost_feedback_enabled
            ):
                raw_costs = tuple(
                    source_by_key[key].get("recovery_cost_us")
                    for key in group.keys
                )
                recompute_us = self._recompute_cost_us
                if recompute_us is None:
                    recompute_us = self.estimate_recompute_cost_us(
                        request_id, self.block_tokens
                    )
                cost = (
                    None
                    if recompute_us is None
                    or any(
                        not isinstance(value, (int, float))
                        for value in raw_costs
                    )
                    else min(
                        1.0,
                        sum(cast(float, value) for value in raw_costs)
                        / recompute_us,
                    )
                )
                epochs = {
                    source_by_key[key].get("residency_epoch")
                    for key in group.keys
                }
                raw_epoch = next(iter(epochs)) if len(epochs) == 1 else None
                epoch = cast(int | None, raw_epoch)
            if self._expected_recovery_transaction_tracking:
                self._record_expected_recovery_access(
                    request_id=request_id,
                    content_id=group.content_id,
                    source=str(source),
                    cost=cost,
                    epoch=epoch,
                    access_tier=(
                        "cpu" if source == "cpu_primary" else "ssd"
                    ),
                )
                self._expected_recovery_request_external_contents.setdefault(
                    request_id, set()
                ).add(group.content_id)
            if engine is None or not engine.tracks(group.content_id):
                continue
            if not engine.cost_feedback_enabled:
                staged += engine.observe_recall(
                    request_id,
                    group.content_id,
                    source=str(source),
                )
                continue
            staged += engine.observe_access(
                request_id,
                group.content_id,
                source=str(source),
                cost=cost,
                epoch=epoch,
                access_tier="cpu" if source == "cpu_primary" else "ssd",
                logical_position=logical_position,
            )
        self._observe_expected_recovery_source_mix(
            ssd_groups=ssd_groups,
            total_groups=external_groups,
        )
        return staged

    def latest_request_id(self, keys: Iterable[OffloadKey]) -> str:
        for key in keys:
            state = self._states.get(key)
            if state is not None and state.latest_request_id:
                return state.latest_request_id
        return ""

    def admit(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, OffloadKey]],
    ) -> Sequence[bool]:
        del request_id
        return (True,) * len(candidates)

    def close_admission(
        self,
        request_id: str,
        admitted_keys: Sequence[OffloadKey],
        bypassed_keys: Sequence[OffloadKey],
    ) -> None:
        del request_id, admitted_keys, bypassed_keys

    def prepare_native_victims(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, int, OffloadKey | None]],
        native_handles: Sequence[int],
    ) -> tuple[int | None, Sequence[int] | None]:
        profiles = self._regret2_hot_path_profiles
        profile = (
            profiles.setdefault(request_id, {})
            if profiles is not None
            else None
        )
        started_ns = time.perf_counter_ns() if profile is not None else 0
        candidate_rows = tuple(candidates)
        native = tuple(native_handles)
        candidate_handles = tuple(row[0] for row in candidate_rows)
        candidate_block_ids = tuple(row[1] for row in candidate_rows)
        candidate_cached_keys = tuple(
            key for _handle, _block_id, key in candidate_rows if key is not None
        )
        mapping_valid = bool(
            0 < len(candidate_rows) <= 64
            and candidate_handles == tuple(range(len(candidate_rows)))
            and len(set(candidate_block_ids)) == len(candidate_block_ids)
            and native == tuple(range(len(native)))
            and len(native) <= len(candidate_rows)
            and len(set(candidate_cached_keys))
            == len(candidate_cached_keys)
        )
        cached_native = (
            tuple(
                cast(OffloadKey, candidate_rows[handle][2])
                for handle in native
                if candidate_rows[handle][2] is not None
            )
            if mapping_valid
            else ()
        )
        candidate_done_ns = (
            time.perf_counter_ns() if profile is not None else 0
        )
        if profile is not None:
            _accumulate_hot_path(profile, "prepare_native_victims_calls", 1)
            _accumulate_hot_path(
                profile,
                "prepare_native_victims_candidate_keys",
                len(candidate_cached_keys),
            )
            _accumulate_hot_path(
                profile,
                "prepare_native_victims_native_keys",
                len(cached_native),
            )
            _accumulate_hot_path(
                profile,
                "prepare_native_victims_candidate_us",
                (candidate_done_ns - started_ns) / 1_000.0,
            )
        if not mapping_valid:
            if profile is not None:
                _accumulate_hot_path(
                    profile,
                    "prepare_native_victims_total_us",
                    (candidate_done_ns - started_ns) / 1_000.0,
                )
            return None, None
        if not cached_native:
            if profile is not None:
                _accumulate_hot_path(
                    profile,
                    "prepare_native_victims_total_us",
                    (candidate_done_ns - started_ns) / 1_000.0,
                )
            return None, None
        if not self.victim_selection_enabled:
            if self._prefix_closure is not None:
                self._prefix_closure.record_gpu_decision(
                    request_id, candidate_rows, cached_native
                )
            return None, None
        copied = tuple(
            key
            for key in candidate_cached_keys
            if self.cpu_is_ready(key) or self.ssd_is_ready(key)
        )
        unique = tuple(key for key in candidate_cached_keys if key not in copied)
        baseline_keys = (*copied, *unique)[: len(cached_native)]
        baseline = self.make_regret2_baseline_plan("lru", baseline_keys)
        if baseline is None:
            result = None
        elif self.regret2_engine is None:
            result = (baseline.physical_keys, None, "last_copy")
        else:
            result = self.select_regret2_eviction(
                baseline,
                candidate_cached_keys,
                tier=Tier.GPU,
                request_id=request_id,
            )
        selection_done_ns = (
            time.perf_counter_ns() if profile is not None else 0
        )
        if profile is not None:
            _accumulate_hot_path(
                profile,
                "prepare_native_victims_selection_us",
                (selection_done_ns - candidate_done_ns) / 1_000.0,
            )
        if result is None:
            if self._prefix_closure is not None:
                self._prefix_closure.record_gpu_decision(
                    request_id, candidate_rows, cached_native
                )
            if profile is not None:
                _accumulate_hot_path(
                    profile,
                    "prepare_native_victims_total_us",
                    (selection_done_ns - started_ns) / 1_000.0,
                )
            return None, None
        selected_keys, token, _reason = result
        selected_groups = self._complete_regret2_groups(selected_keys)
        selected_complete = bool(
            len(selected_keys) == len(cached_native)
            and len(set(selected_keys)) == len(selected_keys)
            and sum(group.release_units for group in selected_groups)
            == len(selected_keys)
        )
        handles_by_key: dict[OffloadKey, list[int]] = {}
        for handle, _block_id, key in candidate_rows:
            if key is not None:
                handles_by_key.setdefault(key, []).append(handle)
        mapping_valid = bool(
            selected_complete
            and all(
                len(handles_by_key.get(key, ())) == 1
                for key in selected_keys
            )
        )
        selected_cached_handles = (
            tuple(handles_by_key[key][0] for key in selected_keys)
            if mapping_valid
            else ()
        )
        selected_iter = iter(selected_cached_handles)
        selected_handles = (
            tuple(
                handle if candidate_rows[handle][2] is None else next(selected_iter)
                for handle in native
            )
            if mapping_valid
            else ()
        )
        mapping_valid = bool(
            mapping_valid
            and len(selected_handles) == len(native)
            and len(set(selected_handles)) == len(selected_handles)
        )
        if (
            mapping_valid
            and selected_keys == cached_native
            and token is not None
        ):
            if self._prefix_closure is not None:
                self._prefix_closure.record_gpu_decision(
                    request_id, candidate_rows, cached_native
                )
            if profile is not None:
                _accumulate_hot_path(
                    profile,
                    "prepare_native_victims_total_us",
                    (time.perf_counter_ns() - started_ns) / 1_000.0,
                )
            return token, None
        if not mapping_valid or selected_keys == cached_native:
            self.discard_regret2_selection(token)
            selected_content_ids = tuple(
                group.content_id for group in selected_groups
            )
            discarded_erc_decision = self._expected_recovery_pending_decisions.pop(
                (request_id, "gpu", selected_content_ids), None
            )
            if (
                discarded_erc_decision is not None
                and self.expected_recovery_mode == "online"
            ):
                self._erc_decision_counts["missing_applications"] += 1
            if self._prefix_closure is not None:
                self._prefix_closure.record_gpu_decision(
                    request_id, candidate_rows, cached_native
                )
            if profile is not None:
                _accumulate_hot_path(
                    profile,
                    "prepare_native_victims_total_us",
                    (time.perf_counter_ns() - started_ns) / 1_000.0,
                )
            return None, None
        if self._prefix_closure is not None:
            self._prefix_closure.record_gpu_decision(
                request_id, candidate_rows, selected_keys
            )
        if profile is not None:
            _accumulate_hot_path(
                profile,
                "prepare_native_victims_selected_keys",
                len(selected_keys),
            )
            _accumulate_hot_path(
                profile,
                "prepare_native_victims_total_us",
                (time.perf_counter_ns() - started_ns) / 1_000.0,
            )
        return token, selected_handles

    def close_native_victims(
        self,
        request_id: str,
        token: int | None,
        selected: Sequence[tuple[int, int, OffloadKey]],
        applied: Sequence[tuple[int, int, OffloadKey]],
    ) -> None:
        selected_keys = tuple(key for _handle, _block_id, key in selected)
        applied_keys = tuple(key for _handle, _block_id, key in applied)
        if self._prefix_closure is not None:
            self._prefix_closure.close_gpu_decision(
                request_id,
                selected_keys,
                applied_keys,
            )
        selected_groups = self._complete_regret2_groups(selected_keys)
        applied_groups = self._complete_regret2_groups(applied_keys)
        selected_complete = bool(
            len(selected_keys) == len(set(selected_keys))
            and sum(group.release_units for group in selected_groups)
            == len(selected_keys)
        )
        applied_complete = bool(
            len(applied_keys) == len(set(applied_keys))
            and sum(group.release_units for group in applied_groups)
            == len(applied_keys)
        )
        exact_application = bool(
            selected_complete
            and applied_complete
            and selected_keys == applied_keys
        )
        selected_content_ids = tuple(
            group.content_id for group in selected_groups
        )
        pending_keys = (
            ((request_id, "gpu", selected_content_ids),)
            if selected_complete
            else tuple(
                key
                for key in self._expected_recovery_pending_decisions
                if key[0] == request_id and key[1] == "gpu"
            )
        )
        for pending_key in pending_keys:
            decision_id = self._expected_recovery_pending_decisions.pop(
                pending_key, None
            )
            if (
                decision_id is not None
                and self.expected_recovery_mode == "online"
            ):
                self._erc_decision_counts["joined_applications"] += 1
                self._erc_decision_counts["exact_applied"] += int(
                    exact_application
                )
        self.close_regret2_eviction(
            token,
            selected_keys,
            applied_keys,
        )
        if self.expected_recovery_shadow:
            self.close_expected_recovery_action(
                request_id,
                Tier.GPU,
                selected_keys,
                applied_keys,
                "gpu_native",
            )
        if self.expected_recovery_mode in _EXPECTED_RECOVERY_ACTIVE_MODES:
            self._refresh_expected_recovery_contents(
                (
                    group.content_id
                    for group in self._complete_regret2_groups(applied_keys)
                ),
                request_id,
            )

    def _stage_gpu_access(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, OffloadKey]],
        *,
        recomputed: bool,
    ) -> None:
        positions = {
            self.content_id(key): int(position) for position, key in candidates
        }
        self.begin_request(request_id)
        self._request_authoritative_positions.setdefault(
            request_id, {}
        ).update(positions)
        self._observe_order(
            (key for _position, key in candidates),
            request_id,
            self.block_tokens,
            positions,
        )
        staged = self._gpu_access_staged.setdefault(
            request_id, OrderedDict()
        )
        for position, key in candidates:
            prior = staged.get(key)
            staged[key] = (
                int(position),
                recomputed or (prior is not None and prior[1]),
            )

    def stage_hits(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, OffloadKey]],
    ) -> None:
        if not self.access_tracking_enabled:
            return
        profiles = self._regret2_hot_path_profiles
        profile = (
            profiles.setdefault(request_id, {})
            if profiles is not None
            else None
        )
        started_ns = time.perf_counter_ns() if profile is not None else 0
        self._stage_gpu_access(request_id, candidates, recomputed=False)
        if profile is not None:
            _accumulate_hot_path(profile, "stage_hits_calls", 1)
            _accumulate_hot_path(profile, "stage_hits_keys", len(candidates))
            _accumulate_hot_path(
                profile,
                "stage_hits_total_us",
                (time.perf_counter_ns() - started_ns) / 1_000.0,
            )

    def stage_new_blocks(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, OffloadKey]],
    ) -> None:
        if not self.access_tracking_enabled:
            return
        profiles = self._regret2_hot_path_profiles
        profile = (
            profiles.setdefault(request_id, {})
            if profiles is not None
            else None
        )
        started_ns = time.perf_counter_ns() if profile is not None else 0
        engine = self.regret2_engine
        epoch_sequence_before = (
            self._content_epoch_sequence if profile is not None else 0
        )
        if (
            engine is not None and engine.cost_feedback_enabled
        ) or self.expected_recovery_shadow:
            feedback_epochs = (
                self._recompute_feedback_epochs.setdefault(request_id, {})
                if engine is not None and engine.cost_feedback_enabled
                else None
            )
            if engine is not None and engine.cost_feedback_enabled:
                self._recompute_started_ns.setdefault(
                    request_id, time.perf_counter_ns()
                )
            for group in self._complete_regret2_groups(
                key for _position, key in candidates
            ):
                if feedback_epochs is not None:
                    feedback_epochs.setdefault(
                        group.content_id,
                        self._content_epochs.get(group.content_id),
                    )
                self._content_epoch_sequence += 1
                self._content_epochs[group.content_id] = (
                    self._content_epoch_sequence
                )
        epoch_group_done_ns = (
            time.perf_counter_ns() if profile is not None else 0
        )
        self._stage_gpu_access(request_id, candidates, recomputed=True)
        if profile is not None:
            finished_ns = time.perf_counter_ns()
            _accumulate_hot_path(profile, "stage_new_blocks_calls", 1)
            _accumulate_hot_path(
                profile, "stage_new_blocks_keys", len(candidates)
            )
            _accumulate_hot_path(
                profile,
                "stage_new_blocks_epoch_groups",
                self._content_epoch_sequence - epoch_sequence_before,
            )
            _accumulate_hot_path(
                profile,
                "stage_new_blocks_epoch_group_us",
                (epoch_group_done_ns - started_ns) / 1_000.0,
            )
            _accumulate_hot_path(
                profile,
                "stage_new_blocks_staging_order_us",
                (finished_ns - epoch_group_done_ns) / 1_000.0,
            )
            _accumulate_hot_path(
                profile,
                "stage_new_blocks_total_us",
                (finished_ns - started_ns) / 1_000.0,
            )

    def complete_access(self, request_id: str, completed_blocks: int) -> None:
        if not self.access_tracking_enabled:
            return
        profiles = self._regret2_hot_path_profiles
        profile = (
            profiles.setdefault(request_id, {})
            if profiles is not None
            else None
        )
        profile_started_ns = (
            time.perf_counter_ns() if profile is not None else 0
        )
        if profile is not None:
            _accumulate_hot_path(profile, "complete_access_calls", 1)
            _accumulate_hot_path(
                profile,
                "complete_access_requested_blocks",
                int(completed_blocks),
            )
        staged = self._gpu_access_staged.get(request_id)
        if staged is None or completed_blocks <= 0:
            if profile is not None:
                finished_ns = time.perf_counter_ns()
                _accumulate_hot_path(
                    profile,
                    "complete_access_selection_extract_us",
                    (finished_ns - profile_started_ns) / 1_000.0,
                )
                _accumulate_hot_path(
                    profile,
                    "complete_access_total_us",
                    (finished_ns - profile_started_ns) / 1_000.0,
                )
            return
        recompute_feedback_epochs = self._recompute_feedback_epochs.get(
            request_id, {}
        )
        positions = sorted({position for position, _new in staged.values()})[
            : int(completed_blocks)
        ]
        completed_positions = set(positions)
        completed = tuple(
            key
            for key, (position, _new) in staged.items()
            if position in completed_positions
        )
        completed_groups = self._complete_regret2_groups(completed)
        physical_reuse_positions = (
            self._request_physical_reuse_positions.setdefault(
                request_id, set()
            )
        )
        for group in completed_groups:
            logical_positions = {staged[key][0] for key in group.keys}
            if (
                len(logical_positions) == 1
                and all(not staged[key][1] for key in group.keys)
            ):
                physical_reuse_positions.add(next(iter(logical_positions)))
        selection_done_ns = (
            time.perf_counter_ns() if profile is not None else 0
        )
        if profile is not None:
            _accumulate_hot_path(
                profile, "complete_access_keys", len(completed)
            )
            _accumulate_hot_path(
                profile,
                "complete_access_selection_extract_us",
                (selection_done_ns - profile_started_ns) / 1_000.0,
            )
        self.touch(completed, request_id)
        touch_done_ns = time.perf_counter_ns() if profile is not None else 0
        if profile is not None:
            _accumulate_hot_path(
                profile,
                "complete_access_touch_us",
                (touch_done_ns - selection_done_ns) / 1_000.0,
            )
        if self._expected_recovery_transaction_tracking:
            request_contents = (
                self._expected_recovery_request_complete_contents.setdefault(
                    request_id, set()
                )
            )
            request_contents.update(
                group.content_id for group in completed_groups
            )
            external_contents = (
                self._expected_recovery_request_external_contents.get(
                    request_id, set()
                )
            )
            for group in completed_groups:
                if group.content_id in external_contents:
                    continue
                sources = {
                    "recompute" if staged[key][1] else "gpu_primary"
                    for key in group.keys
                }
                if len(sources) != 1:
                    continue
                source = next(iter(sources))
                self._record_expected_recovery_access(
                    request_id=request_id,
                    content_id=group.content_id,
                    source=source,
                    cost=1.0 if source == "recompute" else 0.0,
                    epoch=self._content_epochs.get(group.content_id),
                    access_tier="gpu",
                )
            if self.expected_recovery_mode in _EXPECTED_RECOVERY_ACTIVE_MODES:
                self._refresh_expected_recovery_contents(
                    (group.content_id for group in completed_groups),
                    request_id,
                )
        feedback_groups = 0
        if self.regret2_engine is not None:
            recomputed = tuple(
                key
                for key in completed
                if staged[key][1]
            )
            recomputed_groups = self._complete_regret2_groups(recomputed)
            feedback_groups += len(recomputed_groups)
            if not self.regret2_engine.cost_feedback_enabled:
                for group in recomputed_groups:
                    if self.regret2_engine.tracks(group.content_id):
                        self.regret2_engine.observe_recall(
                            request_id,
                            group.content_id,
                            source="recompute",
                        )
                for key in completed:
                    staged.pop(key, None)
                if not staged:
                    self._gpu_access_staged.pop(request_id, None)
                    self._recompute_feedback_epochs.pop(request_id, None)
                if profile is not None:
                    finished_ns = time.perf_counter_ns()
                    _accumulate_hot_path(
                        profile, "complete_access_groups", feedback_groups
                    )
                    _accumulate_hot_path(
                        profile,
                        "complete_access_feedback_us",
                        (finished_ns - touch_done_ns) / 1_000.0,
                    )
                    _accumulate_hot_path(
                        profile,
                        "complete_access_total_us",
                        (finished_ns - profile_started_ns) / 1_000.0,
                    )
                return
            started_ns = self._recompute_started_ns.get(request_id)
            if recomputed_groups and started_ns is not None:
                per_group_us = (
                    (time.perf_counter_ns() - started_ns)
                    / 1_000.0
                    / len(recomputed_groups)
                )
                self._recompute_cost_us = (
                    per_group_us
                    if self._recompute_cost_us is None
                    else 0.8 * self._recompute_cost_us + 0.2 * per_group_us
                )
                if self.expected_recovery_online_risk_budget > 0.0:
                    self._expected_recovery_cost_epoch += 1
            recomputed_contents = {
                group.content_id for group in recomputed_groups
            }
            feedback_groups = len(completed_groups)
            for group in completed_groups:
                if not self.regret2_engine.tracks(group.content_id):
                    continue
                recomputed_access = group.content_id in recomputed_contents
                logical_positions = {
                    staged[key][0] for key in group.keys
                }
                self.regret2_engine.observe_access(
                    request_id,
                    group.content_id,
                    source="recompute" if recomputed_access else "gpu_primary",
                    cost=1.0 if recomputed_access else 0.0,
                    epoch=(
                        recompute_feedback_epochs.get(group.content_id)
                        if recomputed_access
                        else self._content_epochs.get(group.content_id)
                    ),
                    access_tier="gpu",
                    logical_position=(
                        next(iter(logical_positions))
                        if len(logical_positions) == 1
                        else None
                    ),
                )
        for key in completed:
            staged.pop(key, None)
        if not staged:
            self._gpu_access_staged.pop(request_id, None)
            self._recompute_feedback_epochs.pop(request_id, None)
            self._recompute_started_ns.pop(request_id, None)
        if profile is not None:
            finished_ns = time.perf_counter_ns()
            _accumulate_hot_path(
                profile, "complete_access_groups", feedback_groups
            )
            _accumulate_hot_path(
                profile,
                "complete_access_feedback_us",
                (finished_ns - touch_done_ns) / 1_000.0,
            )
            _accumulate_hot_path(
                profile,
                "complete_access_total_us",
                (finished_ns - profile_started_ns) / 1_000.0,
            )

    def observe_prefix_closure_access(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, OffloadKey]],
    ) -> None:
        """Observe GPU positions in the adapter without live feedback."""

        if self._prefix_closure is not None:
            self._prefix_closure.observe_gpu_access(request_id, candidates)

    def complete_prefix_closure_access(
        self,
        request_id: str,
        completed_blocks: int,
    ) -> None:
        """Publish adapter GPU readiness without touching live feedback."""

        if self._prefix_closure is not None:
            self._prefix_closure.complete_gpu_access(
                request_id,
                completed_blocks,
            )

    def begin_request(self, req_id: str) -> bool:
        created = req_id not in self._active_request_ids
        self._active_request_ids.add(req_id)
        if created and self.eviction_engine is not None:
            self._chain_generation_seq += 1
            generation = self._chain_generation_seq
            self._chain_generations[req_id] = generation
            self.eviction_engine.begin_chain(generation)
        return created

    def record_initial_gpu_prefix(self, req_id: str, blocks: int) -> None:
        self._initial_gpu_prefix_blocks.setdefault(req_id, blocks)

    def observe_request(
        self,
        keys: Iterable[OffloadKey],
        req_id: str,
        block_tokens: int | None = None,
    ) -> None:
        self.begin_request(req_id)
        self._observe_order(keys, req_id, int(block_tokens or self.block_tokens))

    def observe_lookup(
        self,
        key: OffloadKey,
        req_id: str,
    ) -> None:
        self.begin_request(req_id)
        self._observe_order((key,), req_id, self.block_tokens)

    def observe_prefix_lookup(
        self,
        key: OffloadKey,
        req_id: str,
        *,
        logical_position: int,
    ) -> None:
        """Observe an authoritative external position in the shadow adapter."""

        if self._prefix_closure is not None:
            self._prefix_closure.observe_positions(
                req_id,
                ((logical_position, key),),
                source="external_lookup",
            )

    def _observe_order(
        self,
        keys: Iterable[OffloadKey],
        req_id: str,
        block_tokens: int,
        explicit_positions: dict[bytes, int] | None = None,
    ) -> None:
        order = self._request_order.setdefault(req_id, [])
        positions = self._request_positions.setdefault(req_id, {})
        request_keys = self._request_keys.setdefault(req_id, set())
        for key in keys:
            content = self.content_id(key)
            position = positions.get(content)
            if position is None:
                position = (
                    explicit_positions[content]
                    if explicit_positions is not None
                    else len(order)
                )
                order.append(content)
                positions[content] = position
                generation = self._chain_generations.get(req_id)
                if generation is not None and self.eviction_engine is not None:
                    self.eviction_engine.stage_access(
                        generation,
                        content,
                        position,
                        self.expected_kv_groups,
                    )
            state = self._state(key)
            state.token_start = position * block_tokens
            state.token_count = block_tokens
            state.logical_position_known = True
            state.request_positions.setdefault(req_id, position)
            state.active_requests.add(req_id)
            state.latest_request_id = req_id
            request_keys.add(key)

    def touch(self, keys: Iterable[OffloadKey], req_id: str | None = None) -> None:
        key_list = list(keys)
        self._step += 1
        if req_id is not None:
            self.begin_request(req_id)
            self._observe_order(key_list, req_id, self.block_tokens)
        for key in key_list:
            state = self._state(key)
            if req_id is None:
                state.reuse_count += int(state.access_count > 0)
                state.access_count += 1
                state.last_access_step = self._step
                continue
            ready = self._ready_keys.setdefault(req_id, set())
            if key in ready:
                continue
            ready.add(key)
            content = self.content_id(key)
            reused = state.access_count > 0
            state.access_count += 1
            state.last_access_step = self._step
            self._request_reused.setdefault(req_id, {})[content] = (
                self._request_reused.setdefault(req_id, {}).get(content, False)
                or reused
            )
            groups = self._ready_groups.setdefault(req_id, {}).setdefault(
                content, set()
            )
            groups.add(int(get_offload_group_idx(key)))
            if groups != set(range(self.expected_kv_groups)):
                continue
            ghost_recalled = False
            generation = self._chain_generations.get(req_id)
            if generation is not None and self.eviction_engine is not None:
                ghost_recalled = self.eviction_engine.complete_access(
                    generation,
                    content,
                    reused=self._request_reused[req_id][content],
                )
            for group_key in self._keys_by_content.get(content, ()):
                group_state = self._states.get(group_key)
                if group_state is not None:
                    group_state.reuse_count += int(
                        self._request_reused[req_id][content] or ghost_recalled
                    )

    def finish_request(self, req_id: str, *, commit_allowed: bool = True) -> None:
        profiles = self._regret2_hot_path_profiles
        profile = profiles.get(req_id) if profiles is not None else None
        finish_started_ns = time.perf_counter_ns() if profile is not None else 0
        if self._prefix_closure is not None:
            self._prefix_closure.finish_request(
                req_id,
                commit_allowed=commit_allowed,
            )
        self._expected_recovery_risk_plan_cache.pop(req_id, None)
        was_active = req_id in self._active_request_ids
        initial_gpu_prefix_blocks = self._initial_gpu_prefix_blocks.pop(
            req_id, 0
        )
        authoritative_positions = self._request_authoritative_positions.get(
            req_id, {}
        )
        physical_reuse_positions = self._request_physical_reuse_positions.pop(
            req_id, set()
        )
        physical_reuse_positions.update(range(initial_gpu_prefix_blocks))
        content_by_position = {
            position: content
            for content, position in authoritative_positions.items()
        }
        reusable_prefix_blocks = None
        if 0 in content_by_position:
            reusable_prefix_blocks = 0
            while (
                reusable_prefix_blocks in content_by_position
                and reusable_prefix_blocks in physical_reuse_positions
            ):
                reusable_prefix_blocks += 1
        self._active_request_ids.discard(req_id)
        self._request_order.pop(req_id, None)
        for key in self._request_keys.pop(req_id, set()):
            state = self._states.get(key)
            if state is None:
                continue
            state.request_positions.pop(req_id, None)
            state.active_requests.discard(req_id)
            if commit_allowed:
                state.finished_owners += 1
            if state.cpu_resident:
                self.refresh_resident(Tier.CPU, key)
            if state.ssd_resident:
                self.refresh_resident(Tier.SSD, key)
        refresh_done_ns = time.perf_counter_ns() if profile is not None else 0
        if profile is not None:
            _accumulate_hot_path(
                profile,
                "finish_resident_refresh_us",
                (refresh_done_ns - finish_started_ns) / 1_000.0,
            )
        self._request_positions.pop(req_id, None)
        self._request_authoritative_positions.pop(req_id, None)
        self._ready_keys.pop(req_id, None)
        self._ready_groups.pop(req_id, None)
        self._request_reused.pop(req_id, None)
        generation = self._chain_generations.pop(req_id, None)
        if generation is not None and self.eviction_engine is not None:
            self.eviction_engine.finish_chain(
                generation,
                commit_allowed=commit_allowed,
            )
        if was_active and self.regret2_engine is not None:
            before_physical_miss, before_recovery_cost = (
                self.regret2_engine.loss_components
            )
            before_loss_semantics = (
                self.regret2_engine.applied_loss_semantic_counts
            )
            commit = self.regret2_engine.finish_request(
                req_id,
                commit_allowed=commit_allowed,
                reusable_prefix_blocks=reusable_prefix_blocks,
            )
            if self.metrics is not None:
                feedback_fields: dict[str, Any] = {
                    "success": True,
                    "request_id": req_id,
                    "commit_allowed": commit.clean,
                    "published_decisions": commit.published_decisions,
                    "feedback_updates": commit.feedback_updates,
                }
                if (
                    self.regret2_engine.loss_semantics
                    == "physical_hit_cost_v3"
                ):
                    physical_miss, recovery_cost = (
                        self.regret2_engine.loss_components
                    )
                    after_loss_semantics = (
                        self.regret2_engine.applied_loss_semantic_counts
                    )
                    semantic_deltas = {
                        semantics: (
                            after_loss_semantics.get(semantics, 0)
                            - before_loss_semantics.get(semantics, 0)
                        )
                        for semantics in after_loss_semantics
                    }
                    applied_semantics = tuple(
                        semantics
                        for semantics, count in semantic_deltas.items()
                        if count
                    )
                    feedback_fields.update(
                        {
                            "loss_semantics": (
                                "none"
                                if not applied_semantics
                                else applied_semantics[0]
                                if len(applied_semantics) == 1
                                else "mixed"
                            ),
                            "configured_loss_semantics": (
                                self.regret2_engine.loss_semantics
                            ),
                            "applied_loss_semantic_counts": semantic_deltas,
                            "physical_miss_loss": (
                                physical_miss - before_physical_miss
                            ),
                            "recovery_cost_loss": (
                                recovery_cost - before_recovery_cost
                            ),
                        }
                    )
                self.metrics.record("regret2_clean_feedback", **feedback_fields)
        if was_active and self._expected_recovery_transaction_tracking:
            recovery_contents = self._finish_expected_recovery_request(
                req_id, commit_allowed=commit_allowed
            )
            self._refresh_expected_recovery_contents(
                recovery_contents, req_id
            )
        elif self._expected_recovery_transaction_tracking:
            self._expected_recovery_request_external_contents.pop(req_id, None)
        feedback_done_ns = time.perf_counter_ns() if profile is not None else 0
        if profile is not None:
            _accumulate_hot_path(
                profile,
                "finish_feedback_commit_us",
                (feedback_done_ns - refresh_done_ns) / 1_000.0,
            )
        self._gpu_access_staged.pop(req_id, None)
        self._recompute_feedback_epochs.pop(req_id, None)
        self._recompute_started_ns.pop(req_id, None)
        self._recompute_profiles.pop(req_id, None)
        self._trim_states()
        if profiles is not None:
            profile = profiles.pop(req_id, None)
            if profile is not None and self.metrics is not None:
                _accumulate_hot_path(
                    profile,
                    "finish_cleanup_us",
                    (time.perf_counter_ns() - feedback_done_ns) / 1_000.0,
                )
                _accumulate_hot_path(
                    profile,
                    "finish_total_us",
                    (time.perf_counter_ns() - finish_started_ns) / 1_000.0,
                )
                self.metrics.record(
                    "regret2_hot_path_profile",
                    success=True,
                    request_id=req_id,
                    commit_allowed=commit_allowed,
                    **profile,
                )
        if was_active and self.metrics is not None:
            self.metrics.record(
                "native_request_terminal",
                success=True,
                request_id=req_id,
                commit_allowed=commit_allowed,
                initial_gpu_prefix_blocks=initial_gpu_prefix_blocks,
            )

    def rollback_request_start(
        self,
        req_id: str,
        *,
        created: bool,
        profile_existed: bool = True,
    ) -> None:
        self._expected_recovery_risk_plan_cache.pop(req_id, None)
        if created:
            if self._prefix_closure is not None:
                self._prefix_closure.abort_request_start(req_id)
            self._active_request_ids.discard(req_id)
            generation = self._chain_generations.pop(req_id, None)
            if generation is not None and self.eviction_engine is not None:
                self.eviction_engine.abort_chain(generation)
            self._request_order.pop(req_id, None)
            self._request_positions.pop(req_id, None)
            self._request_authoritative_positions.pop(req_id, None)
            for key in self._request_keys.pop(req_id, set()):
                state = self._states.get(key)
                if state is not None:
                    state.request_positions.pop(req_id, None)
                    state.active_requests.discard(req_id)
            self._ready_keys.pop(req_id, None)
            self._ready_groups.pop(req_id, None)
            self._request_reused.pop(req_id, None)
            self._request_physical_reuse_positions.pop(req_id, None)
            self._gpu_access_staged.pop(req_id, None)
            self._recompute_feedback_epochs.pop(req_id, None)
            self._recompute_started_ns.pop(req_id, None)
            if self._expected_recovery_transaction_tracking:
                self._expected_recovery_request_complete_contents.pop(
                    req_id, None
                )
                self._expected_recovery_request_external_contents.pop(
                    req_id, None
                )
                for pending_key in tuple(
                    key
                    for key in self._expected_recovery_pending_snapshots
                    if key[0] == req_id
                ):
                    self._expected_recovery_pending_snapshots.pop(pending_key)
            if self._regret2_hot_path_profiles is not None:
                self._regret2_hot_path_profiles.pop(req_id, None)
            if self.regret2_engine is not None:
                self.regret2_engine.finish_request(
                    req_id,
                    commit_allowed=False,
                )
        if not profile_existed:
            self._recompute_profiles.pop(req_id, None)

    def has_recompute_profile(self, req_id: str) -> bool:
        return req_id in self._recompute_profiles

    def observe_recompute_profile(
        self, req_id: str, params: dict[str, Any] | None
    ) -> None:
        if not params or req_id in self._recompute_profiles:
            return
        cost = params.get("saver_recompute_cost_us")
        tokens = params.get("saver_recompute_tokens")
        if (
            isinstance(cost, (int, float))
            and not isinstance(cost, bool)
            and math.isfinite(float(cost))
            and float(cost) > 0
            and isinstance(tokens, int)
            and not isinstance(tokens, bool)
            and tokens > 0
        ):
            self._recompute_profiles[req_id] = _RecomputeProfile(
                float(cost), tokens
            )
            if self.expected_recovery_online_risk_budget > 0.0:
                self._expected_recovery_cost_epoch += 1

    def estimate_recompute_cost_us(
        self, req_id: str, saved_tokens: int
    ) -> float | None:
        profile = self._recompute_profiles.get(req_id)
        if profile is None or saved_tokens <= 0:
            return None
        return (
            profile.total_cost_us
            * min(saved_tokens, profile.token_count)
            / profile.token_count
        )

    def estimate_load_cost_us(self, block_count: int) -> float | None:
        if self._ssd_load_cost_us is None or block_count <= 0:
            return None
        return self._ssd_load_cost_us * block_count

    def record_external_gpu_load_cost(
        self, source: str, transfer_us: float
    ) -> float:
        transfer_us = float(transfer_us)
        self._cpu_load_cost_us = (
            transfer_us
            if self._cpu_load_cost_us is None
            else 0.8 * self._cpu_load_cost_us + 0.2 * transfer_us
        )
        if self.expected_recovery_online_risk_budget > 0.0:
            self._expected_recovery_cost_epoch += 1
        if source == "ssd_promotion" and self._ssd_load_cost_us is not None:
            return transfer_us + self._ssd_load_cost_us
        return transfer_us

    def snapshot(
        self, key: OffloadKey, *, ref_count: int = 0, **_unused: Any
    ) -> PolicySnapshot:
        state = self._state(key)
        return PolicySnapshot(
            token_start=state.token_start,
            token_count=state.token_count,
            access_count=state.access_count,
            reuse_count=state.reuse_count,
            request_seen_count=(
                state.finished_owners + len(state.active_requests)
            ),
            ref_count=max(0, int(ref_count)),
            gpu_resident=False,
            cpu_resident=state.cpu_resident,
            ssd_resident=state.ssd_resident,
        )

    def _store_frontier(self, owners: int) -> int:
        return self.store_probation_tokens * (
            self.store_frontier_growth_factor ** max(0, owners - 1)
        )

    def _admit_by_frontier(
        self,
        state: _SignalState,
        *,
        initial_gpu_prefix_blocks: int = 0,
    ) -> bool:
        owners = state.finished_owners + len(state.active_requests)
        prefix_tokens = max(0, int(initial_gpu_prefix_blocks)) * self.block_tokens
        token_start = max(0, state.token_start - prefix_tokens)
        return bool(
            self.store_admission_mode == "all"
            or token_start < self._store_frontier(max(1, owners))
        )

    def decide_store_prefix(
        self,
        keys: Iterable[OffloadKey],
        *,
        req_id: str | None = None,
        backing_only: bool = False,
    ) -> dict[OffloadKey, SAVERDecision]:
        decisions: dict[OffloadKey, SAVERDecision] = {}
        initial_gpu_prefix_blocks = (
            self._initial_gpu_prefix_blocks.get(req_id, 0)
            if req_id is not None
            else 0
        )
        for key in keys:
            state = self._state(key)
            admit = not backing_only and self._admit_by_frontier(
                state,
                initial_gpu_prefix_blocks=initial_gpu_prefix_blocks,
            )
            backing = (
                Tier.SSD
                if admit
                and self.ssd_enabled
                and self.backing_mode == "eager"
                else None
            )
            decisions[key] = SAVERDecision(
                action="store",
                admit=admit,
                target_tier=Tier.CPU if admit else None,
                score=float(state.reuse_count),
                reason=("admit" if admit else "outside_store_frontier"),
                backing_tier=backing,
            )
        return decisions

    def decide_load(
        self,
        key: OffloadKey,
        *,
        saved_tokens: int,
        req_id: str | None = None,
        physical_blocks: int = 1,
        **_unused: Any,
    ) -> SAVERDecision:
        load_cost = self.estimate_load_cost_us(physical_blocks)
        recompute_cost = (
            self.estimate_recompute_cost_us(req_id, saved_tokens)
            if req_id is not None
            else None
        )
        admit = saved_tokens > 0 and not (
            load_cost is not None
            and recompute_cost is not None
            and load_cost >= recompute_cost
        )
        return SAVERDecision(
            "load",
            admit,
            Tier.GPU if admit else None,
            (recompute_cost - load_cost)
            if recompute_cost is not None and load_cost is not None
            else float(saved_tokens),
            "external_kv_beneficial" if admit else "recompute_cheaper",
        )

    def upgrade_backing_for_reuse(
        self, keys: Iterable[OffloadKey], req_id: str
    ) -> None:
        del req_id
        if not self.ssd_enabled or self.backing_mode != "deferred":
            return
        self.request_urgent_backing(
            key
            for key in keys
            if self.should_persist(key) and not self.ssd_is_ready(key)
        )

    def complete_content_keys(
        self, key: OffloadKey
    ) -> tuple[OffloadKey, ...] | None:
        keys = self._keys_by_content.get(self.content_id(key), set())
        ordered = tuple(sorted(keys, key=get_offload_group_idx))
        if (
            len(ordered) != self.expected_kv_groups
            or {int(get_offload_group_idx(item)) for item in ordered}
            != set(range(self.expected_kv_groups))
        ):
            return None
        return ordered

    def should_persist(self, key: OffloadKey) -> bool:
        if not self.ssd_enabled:
            return False
        state = self._state(key)
        return bool(
            key in self._urgent_backing
            or state.ssd_resident
            or state.reuse_count > 0
            or state.finished_owners + len(state.active_requests) >= 2
        )

    def should_schedule_backing(self, key: OffloadKey) -> bool:
        state = self._state(key)
        return bool(
            self.should_persist(key)
            and state.cpu_resident
            and not state.ssd_resident
            and key not in self._inflight_backing
            and state.ssd_backing_attempts < self.backing_retry_limit
        )

    def backing_is_satisfied(self, key: OffloadKey) -> bool:
        state = self._state(key)
        return state.ssd_resident or key in self._inflight_backing

    def can_evict_without_backing(self, key: OffloadKey) -> bool:
        state = self._state(key)
        return bool(
            not self.should_persist(key)
            or state.ssd_resident
            or state.ssd_backing_attempts >= self.backing_retry_limit
        )

    def eviction_safety_class(self, key: OffloadKey) -> str:
        state = self._state(key)
        if state.ssd_resident:
            return "ssd_backed"
        if not self.should_persist(key):
            return "droppable"
        if state.ssd_backing_attempts >= self.backing_retry_limit:
            return "retry_exhausted"
        return "unsafe"

    def request_urgent_backing(self, keys: Iterable[OffloadKey]) -> None:
        requested: OrderedDict[OffloadKey, None] = OrderedDict()
        for key in keys:
            complete = self.complete_content_keys(key)
            for group_key in complete or (key,):
                requested[group_key] = None
        for key in requested:
            state = self._states.get(key)
            if (
                state is not None
                and state.cpu_resident
                and not state.ssd_resident
                and state.ssd_backing_attempts < self.backing_retry_limit
            ):
                self._urgent_backing[key] = None

    def urgent_backing_keys(self) -> tuple[OffloadKey, ...]:
        for key in tuple(self._urgent_backing):
            state = self._states.get(key)
            if (
                state is None
                or not state.cpu_resident
                or state.ssd_resident
                or (
                    key not in self._inflight_backing
                    and state.ssd_backing_attempts >= self.backing_retry_limit
                )
            ):
                self._urgent_backing.pop(key, None)
        return tuple(self._urgent_backing)

    def consume_urgent_backing(self, keys: Iterable[OffloadKey]) -> None:
        for key in keys:
            self._urgent_backing.pop(key, None)

    def backing_reserve_counts(self) -> tuple[int, int]:
        resident = sum(
            state.cpu_resident and state.ssd_resident
            for state in self._states.values()
        )
        inflight = sum(
            state.cpu_resident and key in self._inflight_backing
            for key, state in self._states.items()
        )
        return resident, inflight

    def track_cpu_block(self, key: OffloadKey, block: BlockStatus) -> None:
        self._cpu_blocks[key] = block
        self._state(key).cpu_resident = True
        self.publish_resident(Tier.CPU, key)
        self._publish_prefix_physical_event(
            "cpu", key, ready=False, state="pending"
        )

    def mark_cpu_resident(self, key: OffloadKey, resident: bool) -> None:
        self._state(key).cpu_resident = bool(resident)
        if resident:
            self.publish_resident(Tier.CPU, key)
            self._publish_prefix_physical_event(
                "cpu", key, ready=False, state="pending"
            )
        else:
            self.retire_resident(Tier.CPU, key)
            self._cpu_blocks.pop(key, None)
            self._urgent_backing.pop(key, None)
            self._publish_prefix_physical_event(
                "cpu", key, ready=False, state="not_ready"
            )

    def complete_cpu_store(self, keys: Iterable[OffloadKey]) -> None:
        if self.prefix_closure_index is None:
            return
        for key in keys:
            ready = self.cpu_is_ready(key)
            self._publish_prefix_physical_event(
                "cpu",
                key,
                ready=ready,
                state="ready" if ready else "failed",
            )

    def cpu_is_ready(self, key: OffloadKey) -> bool:
        state = self._states.get(key)
        if state is None or not state.cpu_resident:
            return False
        block = self._cpu_blocks.get(key)
        return block is None or block.is_ready

    def gpu_is_ready(self, key: OffloadKey) -> bool:
        probe = self._gpu_residency_probe
        return probe is not None and probe(key)

    def set_gpu_residency_probe(
        self,
        probe: Callable[[OffloadKey], bool] | None,
    ) -> None:
        self._gpu_residency_probe = probe

    def request_owner_counts(
        self,
        keys: Iterable[OffloadKey],
    ) -> dict[str, int]:
        counts: dict[str, int] = {}
        for key in keys:
            state = self._states.get(key)
            if state is None or not state.latest_request_id:
                continue
            request_id = state.latest_request_id
            counts[request_id] = counts.get(request_id, 0) + 1
        return counts

    def key_by_text(self, key_text: str) -> OffloadKey | None:
        return self._keys_by_text.get(key_text)

    def ssd_is_ready(self, key: OffloadKey) -> bool:
        state = self._states.get(key)
        return state is not None and state.ssd_resident

    def mark_ssd_pending(self, key: OffloadKey) -> None:
        state = self._state(key)
        state.ssd_backing_state = "pending"
        self._inflight_backing.add(key)
        self._publish_prefix_physical_event(
            "ssd", key, ready=False, state="pending"
        )

    def mark_ssd_result(self, key: OffloadKey, *, success: bool) -> None:
        state = self._state(key)
        self._inflight_backing.discard(key)
        state.ssd_resident = bool(success)
        state.ssd_backing_state = "resident" if success else "failed"
        if success:
            self.publish_resident(Tier.SSD, key)
            state.ssd_backing_attempts = 0
            self._urgent_backing.pop(key, None)
        else:
            self.retire_resident(Tier.SSD, key)
            state.ssd_backing_attempts += 1
            if state.ssd_backing_attempts >= self.backing_retry_limit:
                self._urgent_backing.pop(key, None)
        self._publish_prefix_physical_event(
            "ssd",
            key,
            ready=bool(success),
            state="ready" if success else "failed",
        )

    def mark_ssd_cancelled(self, key: OffloadKey) -> None:
        state = self._state(key)
        self._inflight_backing.discard(key)
        state.ssd_backing_state = "failed"
        self.retire_resident(Tier.SSD, key)
        state.ssd_backing_attempts += 1
        if state.ssd_backing_attempts >= self.backing_retry_limit:
            self._urgent_backing.pop(key, None)
        self._publish_prefix_physical_event(
            "ssd", key, ready=False, state="cancelled"
        )

    def mark_ssd_skipped(self, key: OffloadKey, *, reason: str) -> None:
        if str(reason).lower() in {"canceled", "cancelled"}:
            self.mark_ssd_cancelled(key)
            return
        state = self._state(key)
        self._inflight_backing.discard(key)
        state.ssd_resident = False
        state.ssd_backing_state = "failed"
        self.retire_resident(Tier.SSD, key)
        state.ssd_backing_attempts += 1
        if state.ssd_backing_attempts >= self.backing_retry_limit:
            self._urgent_backing.pop(key, None)
        self._publish_prefix_physical_event(
            "ssd", key, ready=False, state="failed"
        )

    def observe_ssd_resident(self, key: OffloadKey) -> None:
        state = self._state(key)
        self._inflight_backing.discard(key)
        state.ssd_resident = True
        state.ssd_backing_state = "resident"
        state.ssd_backing_attempts = 0
        self._urgent_backing.pop(key, None)
        self.publish_resident(Tier.SSD, key)
        self._publish_prefix_physical_event(
            "ssd", key, ready=True, state="ready"
        )

    def mark_ssd_absent(self, key: OffloadKey) -> None:
        state = self._state(key)
        was_resident = state.ssd_resident or state.ssd_backing_state == "resident"
        state.ssd_resident = False
        state.ssd_backing_state = "not_requested"
        self.retire_resident(Tier.SSD, key)
        if was_resident:
            state.ssd_backing_attempts = 0
        self._publish_prefix_physical_event(
            "ssd", key, ready=False, state="not_ready"
        )

    def mark_ssd_absent_by_id(self, key_id: str) -> None:
        key = self._keys_by_text.get(key_id)
        if key is not None:
            self.mark_ssd_absent(key)

    def mark_load_result(
        self, keys: Iterable[OffloadKey], *, success: bool
    ) -> None:
        if success:
            for key in keys:
                self.observe_ssd_resident(key)

    def update_cpu_pressure(self, pressure: float) -> None:
        self._cpu_pressure = min(1.0, max(0.0, float(pressure)))

    def placement_takeover_active(self, *, req_id: str) -> bool:
        return bool(
            self.eviction_engine is not None
            and self.eviction_engine.placement_takeover_active(
                pressure=self._cpu_pressure,
                generation=self._chain_generations.get(req_id),
            )
        )

    def placement_priority(
        self, key: OffloadKey, *, req_id: str
    ) -> tuple[float, int]:
        engine = self.eviction_engine
        return cast(
            tuple[float, int],
            engine.placement_priority(
                self.content_id(key),
                pressure=self._cpu_pressure,
                generation=self._chain_generations.get(req_id),
            ),
        )

    def update_ssd_stats(self, stats: dict[str, Any]) -> None:
        del stats

    def record_ssd_latency(
        self, direction: str, latency_us: float, *, blocks: int = 1
    ) -> None:
        per_block = float(latency_us) / max(1, int(blocks))
        attribute = (
            "_ssd_load_cost_us" if direction == "load" else "_ssd_store_cost_us"
        )
        current = getattr(self, attribute)
        setattr(
            self,
            attribute,
            per_block if current is None else 0.8 * current + 0.2 * per_block,
        )
        if self.expected_recovery_online_risk_budget > 0.0:
            self._expected_recovery_cost_epoch += 1

    def active_request_count(self) -> int:
        return len(self._active_request_ids)

    def advance_step(self) -> None:
        self._step += 1

    def rank_eviction_candidates(
        self,
        candidates: list[tuple[OffloadKey, BlockStatus]],
        n: int,
        generation: int | None,
    ) -> list[OffloadKey]:
        if self.eviction_engine is None:
            return [key for key, _block in candidates[:n]]
        projected = self._chain_candidates(candidates)
        decision = self.eviction_engine.select_victims(
            projected,
            n,
            pressure=self._cpu_pressure,
            generation=generation,
        )
        selected = list(decision.physical_keys)
        if decision.lru_fallback or len(selected) != n:
            return [key for key, _block in candidates[:n]]
        candidate_keys = {key for key, _block in candidates}
        if len(set(selected)) != n or any(key not in candidate_keys for key in selected):
            return [key for key, _block in candidates[:n]]
        return selected

    def _chain_candidates(
        self, candidates: Iterable[tuple[OffloadKey, BlockStatus]]
    ) -> tuple[ChainSurvivalCandidate, ...]:
        grouped: OrderedDict[bytes, tuple[list[OffloadKey], list[int]]] = (
            OrderedDict()
        )
        for key, _block in candidates:
            keys, groups = grouped.setdefault(self.content_id(key), ([], []))
            keys.append(key)
            groups.append(int(get_offload_group_idx(key)))
        return tuple(
            ChainSurvivalCandidate(
                content,
                tuple(keys),
                len(keys),
                self.expected_kv_groups,
                tuple(groups),
            )
            for content, (keys, groups) in grouped.items()
        )

    def close_eviction(
        self,
        selected: Iterable[OffloadKey],
        applied: Iterable[OffloadKey],
        generation: int | None,
    ) -> int:
        if self.eviction_engine is None:
            return 0
        selected_keys = tuple(selected)
        applied_keys = tuple(applied)
        groups = tuple(
            ChainSurvivalEvictionGroup(
                candidate.logical_content_id,
                candidate.physical_keys,
                candidate.release_units,
                candidate.expected_group_count,
                candidate.group_indices,
            )
            for candidate in self._chain_candidates(
                (key, None) for key in selected_keys  # type: ignore[arg-type]
            )
            if candidate.complete
        )
        committed = self.eviction_engine.close_eviction_decision(
            generation,
            groups,
            applied_keys,
            selected_physical_keys=selected_keys,
        )
        return committed

    def record_eviction(self, key: OffloadKey) -> None:
        self.mark_cpu_resident(key, False)

    def reset(self) -> None:
        if self.expected_recovery_shadow:
            self._record_expected_recovery_event(
                "expected_recovery_reset",
                success=True,
                clean_serial=self._expected_recovery_clean_serial,
            )
            self._expected_recovery_segment_id += 1
        self._states.clear()
        self._cpu_blocks.clear()
        self._keys_by_text.clear()
        self._keys_by_content.clear()
        self._request_keys.clear()
        self._request_order.clear()
        self._request_positions.clear()
        self._request_authoritative_positions.clear()
        self._active_request_ids.clear()
        self._initial_gpu_prefix_blocks.clear()
        self._ready_keys.clear()
        self._ready_groups.clear()
        self._request_reused.clear()
        self._request_physical_reuse_positions.clear()
        self._chain_generations.clear()
        self._gpu_access_staged.clear()
        self._recompute_feedback_epochs.clear()
        self._recompute_started_ns.clear()
        if self._regret2_hot_path_profiles is not None:
            self._regret2_hot_path_profiles.clear()
        self._urgent_backing.clear()
        self._inflight_backing.clear()
        self._recompute_profiles.clear()
        self._content_epochs.clear()
        self._content_epoch_sequence = 0
        if self._prefix_closure is not None:
            self._prefix_closure.reset()
        self._expected_recovery_snapshot_sequence = 0
        self._expected_recovery_action_sequence = 0
        self._expected_recovery_mutation_sequence = 0
        self._expected_recovery_observation_sequence = 0
        self._expected_recovery_clean_serial = 0
        self._expected_recovery_clean_seen.clear()
        self._expected_recovery_clean_reuse.clear()
        self._expected_recovery_last_clean_access_serial.clear()
        self._expected_recovery_request_complete_contents.clear()
        self._expected_recovery_request_external_contents.clear()
        self._expected_recovery_pending_snapshots.clear()
        self._expected_recovery_plan_stats.clear()
        if self.expected_recovery_mode == "online":
            self._erc_decision_counts["missing_applications"] += len(
                self._expected_recovery_pending_decisions
            )
        self._expected_recovery_pending_decisions.clear()
        self._expected_recovery_risk_plan_cache.clear()
        self._erc_shadow_sample_opportunities.clear()
        self._expected_recovery_ssd_share_ewma = None
        self._expected_recovery_source_samples = 0
        self._expected_recovery_deep_guard_active = False
        self._cpu_load_cost_us = None
        self._ssd_load_cost_us = None
        self._ssd_store_cost_us = None
        self._recompute_cost_us = None
        self._expected_recovery_cost_epoch = 0
        if self._expected_recovery_lock is None:
            self.resident_candidates.clear()
        else:
            with self._expected_recovery_lock:
                self.resident_candidates.clear()
        if self.eviction_engine is not None:
            self.eviction_engine.reset()
        if self.regret2_engine is not None:
            self.regret2_engine.reset()

    def erc_decision_funnel_summary(self) -> dict[str, Any]:
        counts = dict(self._erc_decision_counts)
        if self.expected_recovery_mode == "online":
            counts["missing_applications"] += len(
                self._expected_recovery_pending_decisions
            )
        valid = bool(
            counts["missing_applications"] == 0
            and counts["exact_applied"]
            == counts["joined_applications"]
        )
        summary: dict[str, Any] = {
            "available": counts["opportunities"] > 0,
            "valid": valid,
            **counts,
            "eligibility_reasons": dict(self._erc_eligibility_reasons),
            "duplicate_opportunities": 0,
            "duplicate_applications": 0,
            "orphan_applications": 0,
        }
        if (
            self._erc_risk_budget is not None
            and self._erc_risk_budget["opportunities"] > 0
        ):
            summary["risk_budget"] = {
                **self._erc_risk_budget,
                "fail_reasons": dict(
                    self._erc_risk_budget["fail_reasons"]
                ),
            }
        return summary

    def native_run_telemetry_summary(self) -> dict[str, Any]:
        return {
            "prefix_closure_shadow": (
                self._prefix_closure.telemetry_summary()
                if self._prefix_closure is not None
                else None
            ),
            "erc_decision_funnel": self.erc_decision_funnel_summary(),
        }

    def emit_feature_summary(self) -> None:
        if self.regret2_engine is None or self.metrics is None:
            return
        summary = self.regret2_engine.state_summary()
        loss_fields: dict[str, Any] = {}
        if self.regret2_engine.loss_semantics == "physical_hit_cost_v3":
            loss_fields = {
                "loss_semantics": self.regret2_engine.loss_semantics,
                "physical_miss_loss": summary["physical_miss_loss"],
                "recovery_cost_loss": summary["recovery_cost_loss"],
            }
        self.metrics.record(
            "regret2_policy_summary",
            success=True,
            state=summary,
            expected_recovery_plans={
                f"{tier}:{path}": dict(stats)
                for (tier, path), stats in sorted(
                    self._expected_recovery_plan_stats.items()
                )
            },
            observed_cost_us={
                "cpu_load_per_block": self._cpu_load_cost_us,
                "ssd_load_per_block": self._ssd_load_cost_us,
                "recompute_per_logical_group": self._recompute_cost_us,
            },
            expected_recovery_source_guard={
                "ssd_share_ewma": self._expected_recovery_ssd_share_ewma,
                "source_samples": self._expected_recovery_source_samples,
                "online_ready": self._expected_recovery_online_ready(),
                "deep_guard_active": self._expected_recovery_deep_guard_active,
            },
            **loss_fields,
        )


class SAVERAdvisoryCachePolicy(CachePolicy):
    """vLLM-owned block map with an oldest-64 advisory victim window."""

    def __init__(
        self,
        cache_capacity: int,
        coordinator: SAVERPolicyCoordinator | None = None,
    ) -> None:
        self.blocks: OrderedDict[OffloadKey, BlockStatus] = OrderedDict()
        self.coordinator = coordinator or SAVERPolicyCoordinator(
            block_tokens=16, policy_mode="chain"
        )
        self.cache_capacity = int(cache_capacity)
        self._pending_source_slot_offer: PromotionSourceSlotOffer | None = None
        self._pending_eviction_request_id = ""
        self._pending_eviction_generation: int | None = None
        self._pending_promotion_eviction = False
        self._pending_destructive_promotion = False
        self._eviction_shortfall: dict[str, int | str] | None = None
        self._promotion_eviction_action: dict[str, int] | None = None
        self._promotion_source_slot_offer: PromotionSourceSlotOffer | None = None

    def stage_eviction_once(
        self,
        req_id: str,
        plan: PromotionSourceSlotOffer | None = None,
        *,
        promotion: bool = False,
        destructive_promotion: bool = False,
    ) -> None:
        self._pending_eviction_request_id = req_id
        self._pending_eviction_generation = self.coordinator._chain_generations.get(
            req_id
        )
        self._pending_source_slot_offer = plan
        self._pending_promotion_eviction = promotion
        self._pending_destructive_promotion = destructive_promotion

    def discard_staged_eviction(self) -> None:
        self._pending_eviction_request_id = ""
        self._pending_eviction_generation = None
        self._pending_source_slot_offer = None
        self._pending_promotion_eviction = False
        self._pending_destructive_promotion = False

    def pop_eviction_shortfall(self) -> dict[str, int | str] | None:
        summary = self._eviction_shortfall
        self._eviction_shortfall = None
        return summary

    def pop_promotion_eviction_action(self) -> dict[str, int] | None:
        summary = self._promotion_eviction_action
        self._promotion_eviction_action = None
        return summary

    def pop_promotion_source_slot_offer(
        self,
    ) -> PromotionSourceSlotOffer | None:
        offer = self._promotion_source_slot_offer
        self._promotion_source_slot_offer = None
        return offer

    def _build_promotion_source_slot_offer(
        self,
        candidates: list[tuple[OffloadKey, BlockStatus]],
        safe: list[tuple[OffloadKey, BlockStatus]],
    ) -> PromotionSourceSlotOffer | None:
        victim_keys = tuple(key for key, block in candidates if block.is_ready)
        if len(victim_keys) != len(candidates):
            return None
        victim_set = set(victim_keys)
        exchange: list[OffloadKey] = []
        visited: set[OffloadKey] = set()
        for key in victim_keys:
            if key in visited or self.coordinator.ssd_is_ready(key):
                continue
            complete = self.coordinator.complete_content_keys(key)
            if complete is None or any(item not in victim_set for item in complete):
                return None
            visited.update(complete)
            exchange.extend(
                item for item in complete if not self.coordinator.ssd_is_ready(item)
            )
        return PromotionSourceSlotOffer(
            victim_keys=victim_keys,
            exchange_keys=tuple(exchange),
            initial_safe_blocks=len(safe),
        )

    def _capture_eviction_shortfall(
        self,
        n: int,
        protected: set[OffloadKey],
        candidates: list[tuple[OffloadKey, BlockStatus]] | None = None,
        safe: list[tuple[OffloadKey, BlockStatus]] | None = None,
    ) -> None:
        eligible = {
            key
            for key, block in self.blocks.items()
            if block.ref_cnt == 0 and key not in protected
        }
        safety_class = {
            key: self.coordinator.eviction_safety_class(key) for key in eligible
        }
        safe_eligible = {
            key for key, safety in safety_class.items() if safety != "unsafe"
        }
        unsafe_eligible = eligible - safe_eligible
        candidate_keys = (
            {key for key, _block in candidates} if candidates is not None else set()
        )
        exchangeable_blocks = 0
        global_exchangeable_blocks = 0
        visited: set[OffloadKey] = set()
        for key in self.blocks:
            if key in visited:
                continue
            complete_keys = self.coordinator.complete_content_keys(key)
            if complete_keys is None:
                continue
            visited.update(complete_keys)
            if all(group_key in unsafe_eligible for group_key in complete_keys):
                global_exchangeable_blocks += len(complete_keys)
                if all(group_key in candidate_keys for group_key in complete_keys):
                    exchangeable_blocks += len(complete_keys)
        safe_candidate_blocks = len(safe) if safe is not None else 0
        self._eviction_shortfall = {
            "failure_class": (
                "candidate_shortage"
                if len(eligible) < n
                else "backing_shortage"
            ),
            "required_evictions": n,
            "eligible_eviction_blocks": len(eligible),
            "safe_candidate_blocks": safe_candidate_blocks,
            "unsafe_shortfall_blocks": (
                n - safe_candidate_blocks if safe is not None else 0
            ),
            "global_safe_eligible_blocks": len(safe_eligible),
            "ssd_backed_safe_candidate_blocks": sum(
                safety_class[key] == "ssd_backed" for key in candidate_keys
            ),
            "global_ssd_backed_safe_eligible_blocks": sum(
                safety == "ssd_backed" for safety in safety_class.values()
            ),
            "droppable_safe_candidate_blocks": sum(
                safety_class[key] == "droppable" for key in candidate_keys
            ),
            "global_droppable_safe_eligible_blocks": sum(
                safety == "droppable" for safety in safety_class.values()
            ),
            "retry_exhausted_safe_candidate_blocks": sum(
                safety_class[key] == "retry_exhausted" for key in candidate_keys
            ),
            "global_retry_exhausted_safe_eligible_blocks": sum(
                safety == "retry_exhausted" for safety in safety_class.values()
            ),
            "exchangeable_complete_blocks": exchangeable_blocks,
            "global_exchangeable_complete_blocks": global_exchangeable_blocks,
        }

    def observe_request(
        self,
        keys: Iterable[OffloadKey],
        block_tokens: int,
        req_id: str = "policy-direct",
    ) -> None:
        self.coordinator.observe_request(keys, req_id, block_tokens)

    def get(self, key: OffloadKey) -> BlockStatus | None:
        return self.blocks.get(key)

    def insert(self, key: OffloadKey, block: BlockStatus) -> None:
        self.blocks[key] = block
        self.coordinator.track_cpu_block(key, block)

    def remove(self, key: OffloadKey) -> None:
        del self.blocks[key]
        self.coordinator.mark_cpu_resident(key, False)

    def touch(self, keys: Iterable[OffloadKey]) -> None:
        touched: list[OffloadKey] = []
        for key in reversed(tuple(keys)):
            if key in self.blocks:
                self.blocks.move_to_end(key)
                touched.append(key)
        self.coordinator.touch_resident(Tier.CPU, touched)

    def first_admission_reference(
        self,
        offered: Collection[OffloadKey],
        *,
        req_id: str,
    ) -> tuple[tuple[OffloadKey, ...], tuple[float, int]] | None:
        offered_keys = set(offered)
        grouped: OrderedDict[
            bytes, list[tuple[OffloadKey, BlockStatus]]
        ] = OrderedDict()
        for key, block in islice(
            self.blocks.items(), CHAIN_SURVIVAL_CANDIDATE_WINDOW
        ):
            grouped.setdefault(self.coordinator.content_id(key), []).append(
                (key, block)
            )
        expected = self.coordinator.expected_kv_groups
        for entries in grouped.values():
            keys = tuple(key for key, _block in entries)
            if (
                len(keys) == expected
                and {int(get_offload_group_idx(key)) for key in keys}
                == set(range(expected))
                and all(
                    block.ref_cnt == 0 and key not in offered_keys
                    for key, block in entries
                )
                and all(
                    self.coordinator.can_evict_without_backing(key)
                    for key in keys
                )
            ):
                return (
                    keys,
                    self.coordinator.placement_priority(
                        keys[0], req_id=req_id
                    ),
                )
        return None

    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, BlockStatus]] | None:
        self._eviction_shortfall = None
        self._promotion_eviction_action = None
        self._promotion_source_slot_offer = None
        exact_plan = self._pending_source_slot_offer
        request_id = self._pending_eviction_request_id
        generation = self._pending_eviction_generation
        promotion = self._pending_promotion_eviction
        destructive_promotion = self._pending_destructive_promotion
        self._pending_source_slot_offer = None
        self._pending_eviction_request_id = ""
        self._pending_eviction_generation = None
        self._pending_promotion_eviction = False
        self._pending_destructive_promotion = False
        if n == 0:
            if exact_plan is None:
                return []
            self._capture_eviction_shortfall(n, protected)
            return None
        self.coordinator.update_cpu_pressure(
            len(self.blocks) / max(1, self.cache_capacity)
        )
        indexed_regret2 = None
        indexed_cold_last_copy = None
        if (
            exact_plan is None
            and self.coordinator.policy_mode == "regret2"
        ):

            def legal(candidate: ResidentCandidate) -> bool:
                for key in candidate.physical_keys:
                    block = self.blocks.get(key)
                    if (
                        block is None
                        or block.ref_cnt != 0
                        or key in protected
                        or (
                            not destructive_promotion
                            and not self.coordinator.can_evict_without_backing(key)
                        )
                    ):
                        return False
                return True

            if destructive_promotion:
                indexed_cold_last_copy = (
                    self.coordinator.select_indexed_cold_last_copy(
                        n,
                        tier=Tier.CPU,
                        legal=legal,
                    )
                )
            if destructive_promotion and indexed_cold_last_copy is None:
                return None
        physical_window = (
            ()
            if indexed_cold_last_copy is not None
            else tuple(
                islice(self.blocks.items(), CHAIN_SURVIVAL_CANDIDATE_WINDOW)
            )
        )
        window_candidates = [
            (key, block)
            for key, block in physical_window
            if block.ref_cnt == 0 and key not in protected
        ]
        if exact_plan is not None:
            selected = list(exact_plan.victim_keys)
            selected_set = set(selected)
            valid = exact_plan.required_victims == n and len(selected_set) == n
            if valid:
                for key in selected:
                    block = self.blocks.get(key)
                    if (
                        block is None
                        or not block.is_ready
                        or block.ref_cnt != 0
                        or key in protected
                    ):
                        valid = False
                        break
                    complete = self.coordinator.complete_content_keys(key)
                    if complete is None or any(
                        item not in selected_set for item in complete
                    ):
                        valid = False
                        break
            if not valid:
                self._capture_eviction_shortfall(n, protected)
                return None
        elif indexed_cold_last_copy is not None:
            selected = list(indexed_cold_last_copy)
            regret2_token = None
        else:
            selected: list[OffloadKey] | None = None
            regret2_token: int | None = None
            chain_window = (
                self.coordinator.policy_mode == "chain"
                and (
                    len(window_candidates) >= n
                    or (
                        promotion
                        and self.coordinator.backing_mode == "deferred"
                        and n <= CHAIN_SURVIVAL_CANDIDATE_WINDOW
                    )
                )
            )
            candidates = window_candidates
            if promotion and self.coordinator.policy_mode == "regret2":
                candidates = [
                    (key, block)
                    for key, block in self.blocks.items()
                    if block.ref_cnt == 0 and key not in protected
                ]
            elif not chain_window:
                candidates = list(
                    islice(
                        (
                            (key, block)
                            for key, block in self.blocks.items()
                            if block.ref_cnt == 0 and key not in protected
                        ),
                        n,
                    )
                )
            if len(candidates) < n:
                self._capture_eviction_shortfall(n, protected)
                return None
            if self.coordinator.backing_mode == "deferred":
                safe = [
                    candidate
                    for candidate in candidates
                    if self.coordinator.can_evict_without_backing(candidate[0])
                ]
                if promotion and chain_window:
                    safe_keys = {key for key, _block in safe}
                    complete_safe = [
                        candidate
                        for candidate in safe
                        if (
                            complete := self.coordinator.complete_content_keys(
                                candidate[0]
                            )
                        )
                        is not None
                        and all(key in safe_keys for key in complete)
                    ]
                    if len(complete_safe) >= n:
                        candidates = complete_safe
                    else:
                        self.coordinator.request_urgent_backing(
                            key
                            for key, _block in candidates
                            if key not in safe_keys
                        )
                        offer_candidates = candidates[:n]
                        offer_safe = [
                            candidate
                            for candidate in offer_candidates
                            if candidate[0] in safe_keys
                        ]
                        offer = self._build_promotion_source_slot_offer(
                            offer_candidates,
                            offer_safe,
                        )
                        if offer is not None:
                            self._promotion_source_slot_offer = offer
                            return None
                        self._capture_eviction_shortfall(
                            n,
                            protected,
                            candidates,
                            safe,
                        )
                        return None
                elif len(safe) < n:
                    safe_keys = {key for key, _block in safe}
                    self.coordinator.request_urgent_backing(
                        key
                        for key, _block in candidates
                        if key not in safe_keys
                    )
                    if promotion and self.coordinator.policy_mode in {
                        "lru",
                        "regret2",
                    }:
                        selected = list(
                            islice(
                                (
                                    key
                                    for key, block in self.blocks.items()
                                    if block.ref_cnt == 0
                                    and key not in protected
                                    and self.coordinator.ssd_is_ready(key)
                                ),
                                n,
                            )
                        )
                    if selected is None or len(selected) < n:
                        offer_allowed = promotion and (
                            self.coordinator.policy_mode in {"lru", "regret2"}
                            or n > CHAIN_SURVIVAL_CANDIDATE_WINDOW
                        )
                        if offer_allowed:
                            offer = self._build_promotion_source_slot_offer(
                                candidates,
                                safe,
                            )
                            if offer is not None:
                                self._promotion_source_slot_offer = offer
                                return None
                        self._capture_eviction_shortfall(
                            n,
                            protected,
                            candidates,
                            safe,
                        )
                        return None
                    self._promotion_eviction_action = {
                        "required_evictions": n,
                        "initial_safe_blocks": len(safe),
                        "selected_ssd_backed_blocks": len(selected),
                    }
                else:
                    candidates = safe
            if selected is None:
                selected = (
                    self.coordinator.rank_eviction_candidates(
                        candidates,
                        n,
                        generation,
                    )
                    if chain_window
                    else [key for key, _block in candidates[:n]]
                )
        if (
            exact_plan is None
            and indexed_cold_last_copy is None
            and self.coordinator.policy_mode == "regret2"
        ):
            baseline = self.coordinator.make_regret2_baseline_plan(
                "lru", selected
            )
            if baseline is not None:
                reuse_plan = self.coordinator.make_regret2_reuse_plan(
                    Tier.CPU,
                    baseline.release_units,
                    legal,
                )
                indexed_regret2 = (
                    self.coordinator.select_indexed_regret2_eviction(
                        baseline,
                        reuse_plan,
                        tier=Tier.CPU,
                        request_id=request_id,
                        legal=legal,
                    )
                )
                if indexed_regret2 is not None:
                    indexed_selected, regret2_token, _indexed_reason = (
                        indexed_regret2
                    )
                    selected = list(indexed_selected)
        if exact_plan is not None:
            regret2_token = None

        victims = [(key, self.blocks[key]) for key in selected]
        applied: list[OffloadKey] = []
        for key, _block in victims:
            del self.blocks[key]
            self.coordinator.record_eviction(key)
            applied.append(key)
        self.coordinator.close_regret2_eviction(
            regret2_token,
            selected,
            applied,
        )
        if self.coordinator.expected_recovery_shadow:
            self.coordinator.close_expected_recovery_action(
                request_id,
                Tier.CPU,
                selected,
                applied,
                (
                    "cpu_indexed"
                    if indexed_regret2 is not None
                    else "cpu_promotion"
                    if promotion
                    else "cpu_eviction"
                ),
            )
        self.coordinator.close_eviction(selected, applied, generation)
        return victims

    def clear(self) -> None:
        self.discard_staged_eviction()
        self.blocks.clear()
        self.coordinator.reset()


__all__ = [
    "PolicySignals",
    "PolicySnapshot",
    "PromotionSourceSlotOffer",
    "SAVERAdvisoryCachePolicy",
    "SAVERDecision",
    "SAVERPolicyCoordinator",
]
