from __future__ import annotations

import math

import pytest

from src.integration.vllm.offloading import policy as policy_module
from src.integration.vllm.offloading.policy import SAVERPolicyCoordinator
from src.saver.engine.regret2 import Regret2Engine, Regret2Plan

_THREE_EXPERTS = (
    "lru",
    "reuse_prefix",
    "expected_recovery_cost",
)
_BASE_V2 = "base_v2_reuse_over_lru"
_THIRD_ACTIVE_LRU = "third_active_over_lru"
_THIRD_ACTIVE_REUSE = "third_active_over_reuse"


def _plan(
    expert: str,
    *entries: tuple[bytes, int, str, float | None],
) -> Regret2Plan:
    return Regret2Plan(
        expert,
        tuple(entry[0] for entry in entries),
        tuple(1 for _entry in entries),
        tuple(entry[1] for entry in entries),
        tuple(entry[2] for entry in entries),
        tuple(entry[3] for entry in entries),
    )


def _select_and_close(
    engine: Regret2Engine,
    request_id: str,
    plans: tuple[Regret2Plan, ...],
    *,
    tier: str = "gpu",
):
    decision = engine.select(tier, request_id, plans)
    assert decision is not None
    assert engine.close_applied(
        decision.token,
        decision.plan.logical_content_ids,
        decision.plan.release_units,
    )
    return decision


def _continuous_budget(
    engine: Regret2Engine, tier: str = "gpu"
) -> dict[str, float]:
    return engine.state_summary()["tiers"][tier][
        "paired_advantage_budget"
    ][_BASE_V2]


def _continuous_selection_sequence(
    primary: float,
    *,
    cost: float = 0.0,
    count: int = 64,
    engine: Regret2Engine | None = None,
    start: int = 0,
) -> list[str]:
    if engine is None:
        engine = Regret2Engine(
            loss_semantics="continuous_prefix_v1", block_tokens=16
        )
    engine._continuous_paired_advantages["gpu"].primary = primary
    engine._continuous_paired_advantages["gpu"].cost = cost
    plans = (
        _plan("lru", (b"selection-lru", 1, "recompute", 1.0)),
        _plan(
            "reuse_prefix", (b"selection-reuse", 2, "recompute", 1.0)
        ),
    )
    selected: list[str] = []
    for index in range(count):
        decision = engine.select(
            "gpu", f"selection-{start + index}", plans
        )
        assert decision is not None
        selected.append(decision.expert)
        assert engine.discard(decision.token)
    return selected


class _Metrics:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def record(self, event: str, **fields: object) -> None:
        self.events.append((event, fields))

    def flush(self) -> None:
        return None


def _offload_key(content: int, group: int = 0) -> bytes:
    return bytes([content]) * 16 + group.to_bytes(4, "big")


def test_regret2_hot_path_profiling_is_zero_cost_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        metrics=metrics,
    )

    def unexpected_clock_read() -> int:
        raise AssertionError("disabled profiling read the diagnostic clock")

    monkeypatch.setattr(
        policy_module.time,
        "perf_counter_ns",
        unexpected_clock_read,
    )
    coordinator.stage_hits("default-off", ((0, _offload_key(1)),))
    coordinator.finish_request("default-off")

    assert coordinator._regret2_hot_path_profiles is None
    assert not any(
        event == "regret2_hot_path_profile"
        for event, _fields in metrics.events
    )


def test_regret2_hot_path_profiling_aggregates_one_event_per_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        metrics=metrics,
        regret2_hot_path_profiling=True,
    )
    tick = 0

    def diagnostic_clock() -> int:
        nonlocal tick
        tick += 1_000
        return tick

    monkeypatch.setattr(
        policy_module.time,
        "perf_counter_ns",
        diagnostic_clock,
    )
    request_id = "profiled"
    first = _offload_key(2)
    second = _offload_key(3)
    coordinator.stage_hits(request_id, ((0, first),))
    coordinator.stage_hits(request_id, ((0, first),))
    coordinator.stage_new_blocks(request_id, ((1, second),))
    coordinator.complete_access(request_id, 2)
    coordinator.prepare_native_victims(
        request_id,
        ((0, 10, None),),
        (0,),
    )
    coordinator.prepare_native_victims(
        request_id,
        ((0, 11, first), (1, 12, second)),
        (0,),
    )
    coordinator.finish_request(request_id)
    coordinator.finish_request(request_id)

    events = [
        fields
        for event, fields in metrics.events
        if event == "regret2_hot_path_profile"
    ]
    assert len(events) == 1
    assert sum(
        event == "native_request_terminal" for event, _fields in metrics.events
    ) == 1
    profile = events[0]
    assert profile["request_id"] == request_id
    assert profile["stage_hits_calls"] == 2
    assert profile["stage_hits_keys"] == 2
    assert profile["stage_new_blocks_calls"] == 1
    assert profile["stage_new_blocks_keys"] == 1
    assert profile["stage_new_blocks_epoch_groups"] == 1
    assert profile["complete_access_calls"] == 1
    assert profile["complete_access_keys"] == 2
    assert profile["complete_access_groups"] == 2
    assert profile["prepare_native_victims_calls"] == 2
    assert profile["prepare_native_victims_candidate_keys"] == 2
    assert profile["prepare_native_victims_native_keys"] == 1
    for field in (
        "stage_hits_total_us",
        "stage_new_blocks_epoch_group_us",
        "stage_new_blocks_staging_order_us",
        "stage_new_blocks_total_us",
        "complete_access_selection_extract_us",
        "complete_access_touch_us",
        "complete_access_feedback_us",
        "complete_access_total_us",
        "prepare_native_victims_candidate_us",
        "prepare_native_victims_selection_us",
        "prepare_native_victims_total_us",
    ):
        assert profile[field] > 0


def test_chosen_only_uses_factual_source_and_cost() -> None:
    engine = Regret2Engine()
    plans = (
        _plan("lru", (b"chosen", 1, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"other", 2, "recompute", 0.9)),
    )
    _select_and_close(engine, "action", plans)
    assert engine.finish_request("action", commit_allowed=True).published_decisions == 1

    assert engine.observe_access(
        "feedback",
        b"chosen",
        source="cpu_primary",
        cost=0.25,
        epoch=1,
    ) == 1
    assert engine.finish_request("feedback", commit_allowed=True).feedback_updates == 1

    summary = engine.state_summary()
    assert summary["tiers"]["gpu"]["scores"] == pytest.approx((-0.25, 0.0))
    assert summary["attribution_modes"]["factual"] == 1
    assert summary["attribution_sources"] == {"cpu_primary": 1}


def test_unchosen_same_tier_access_uses_action_snapshot_counterfactual() -> None:
    engine = Regret2Engine()
    plans = (
        _plan("lru", (b"chosen", 1, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"retained", 2, "recompute", 0.8)),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)

    assert engine.observe_access(
        "feedback",
        b"retained",
        source="gpu",
        cost=0.0,
        epoch=2,
    ) == 1
    engine.finish_request("feedback", commit_allowed=True)

    summary = engine.state_summary()
    assert summary["tiers"]["gpu"]["scores"] == pytest.approx((0.0, -0.8))
    assert summary["attribution_modes"]["counterfactual"] == 1
    assert summary["attribution_sources"] == {"recompute": 1}


def test_overlap_assigns_the_same_factual_cost_to_both_experts() -> None:
    engine = Regret2Engine()
    plans = (
        _plan(
            "lru",
            (b"overlap", 3, "cpu_primary", 0.4),
            (b"chosen", 4, "cpu_primary", 0.4),
        ),
        _plan(
            "reuse_prefix",
            (b"overlap", 3, "cpu_primary", 0.4),
            (b"other", 5, "recompute", 0.9),
        ),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)

    assert engine.observe_access(
        "feedback",
        b"overlap",
        source="cpu_primary",
        cost=0.35,
        epoch=3,
    ) == 1
    engine.finish_request("feedback", commit_allowed=True)

    summary = engine.state_summary()
    assert summary["tiers"]["gpu"]["scores"] == pytest.approx((-0.175, -0.175))
    assert summary["attribution_modes"]["overlap"] == 1


@pytest.mark.parametrize("finish_order", ("action_first", "feedback_first"))
def test_action_abort_deletes_provisional_action_and_feedback(
    finish_order: str,
) -> None:
    engine = Regret2Engine()
    plans = (
        _plan("lru", (b"chosen", 1, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"other", 2, "recompute", 0.9)),
    )
    _select_and_close(engine, "action", plans)
    assert engine.observe_access(
        "feedback", b"chosen", source="cpu_primary", cost=0.3, epoch=1
    ) == 1

    if finish_order == "feedback_first":
        feedback = engine.finish_request("feedback", commit_allowed=True)
        assert feedback.feedback_updates == 0
        action = engine.finish_request("action", commit_allowed=False)
        assert action.feedback_updates == 0
    else:
        engine.finish_request("action", commit_allowed=False)
        feedback = engine.finish_request("feedback", commit_allowed=True)

    summary = engine.state_summary()
    assert feedback.feedback_updates == 0
    assert summary["open_decisions"] == 0
    assert summary["feedback_pending"] == 0
    assert summary["tiers"]["gpu"]["scores"] == (0.0, 0.0)


def test_feedback_abort_rearms_the_causal_reference() -> None:
    engine = Regret2Engine()
    plans = (
        _plan("lru", (b"chosen", 1, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"other", 2, "recompute", 0.9)),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)

    assert engine.observe_access(
        "aborted", b"chosen", source="cpu_primary", cost=0.2, epoch=1
    ) == 1
    engine.finish_request("aborted", commit_allowed=False)
    assert engine.state_summary()["candidate_refs"] == 2

    assert engine.observe_access(
        "clean", b"chosen", source="ssd_promotion", cost=0.6, epoch=1
    ) == 1
    assert engine.finish_request("clean", commit_allowed=True).feedback_updates == 1
    assert engine.state_summary()["tiers"]["gpu"]["scores"] == pytest.approx(
        (-0.6, 0.0)
    )


def test_feedback_clean_can_precede_action_clean() -> None:
    engine = Regret2Engine()
    plans = (
        _plan("lru", (b"chosen", 1, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"other", 2, "recompute", 0.9)),
    )
    _select_and_close(engine, "action", plans)
    assert engine.observe_access(
        "feedback", b"chosen", source="cpu_primary", cost=0.45, epoch=1
    ) == 1

    early = engine.finish_request("feedback", commit_allowed=True)
    assert early.feedback_updates == 0
    assert engine.state_summary()["feedback_pending"] == 1

    action = engine.finish_request("action", commit_allowed=True)
    assert action.published_decisions == 1
    assert action.feedback_updates == 1
    assert engine.state_summary()["tiers"]["gpu"]["scores"] == pytest.approx(
        (-0.45, 0.0)
    )


@pytest.mark.parametrize("cpu_commit_allowed", (True, False))
def test_early_clean_feedback_waits_for_all_action_terminals(
    cpu_commit_allowed: bool,
) -> None:
    engine = Regret2Engine()
    gpu_plans = (
        _plan("lru", (b"gpu-chosen", 1, "cpu_primary", 0.3)),
        _plan("reuse_prefix", (b"gpu-other", 2, "recompute", 0.8)),
    )
    cpu_plans = (
        _plan("lru", (b"cpu-chosen", 3, "ssd_promotion", 0.5)),
        _plan("reuse_prefix", (b"cpu-other", 4, "recompute", 0.9)),
    )
    _select_and_close(engine, "gpu-action", gpu_plans, tier="gpu")
    _select_and_close(engine, "cpu-action", cpu_plans, tier="cpu")
    assert engine.observe_access(
        "feedback",
        b"gpu-chosen",
        source="cpu_primary",
        cost=0.2,
        epoch=1,
    ) == 1
    assert engine.observe_access(
        "feedback",
        b"cpu-chosen",
        source="ssd_promotion",
        cost=0.4,
        epoch=3,
    ) == 1

    assert engine.finish_request(
        "feedback", commit_allowed=True
    ).feedback_updates == 0
    assert engine.finish_request(
        "gpu-action", commit_allowed=True
    ).feedback_updates == 0
    pending = engine.state_summary()
    assert pending["feedback_pending"] == 2
    assert pending["tiers"]["gpu"]["scores"] == (0.0, 0.0)
    assert pending["tiers"]["cpu"]["scores"] == (0.0, 0.0)

    terminal = engine.finish_request(
        "cpu-action", commit_allowed=cpu_commit_allowed
    )
    assert terminal.feedback_updates == (2 if cpu_commit_allowed else 1)
    summary = engine.state_summary()
    assert summary["feedback_pending"] == 0
    assert summary["tiers"]["gpu"]["scores"] == pytest.approx((-0.2, 0.0))
    expected_cpu_scores = (-0.4, 0.0) if cpu_commit_allowed else (0.0, 0.0)
    assert summary["tiers"]["cpu"]["scores"] == pytest.approx(
        expected_cpu_scores
    )
    assert summary["tiers"]["gpu"]["feedback_updates"] == 1
    assert summary["tiers"]["cpu"]["feedback_updates"] == int(
        cpu_commit_allowed
    )
    assert summary["attribution_events"] == (2 if cpu_commit_allowed else 1)


def test_action_request_does_not_train_on_its_own_eviction() -> None:
    engine = Regret2Engine()
    plans = (
        _plan("lru", (b"chosen", 1, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"other", 2, "recompute", 0.9)),
    )
    _select_and_close(engine, "action", plans)

    assert engine.observe_access(
        "action", b"chosen", source="cpu_primary", cost=0.3, epoch=1
    ) == 0
    commit = engine.finish_request("action", commit_allowed=True)

    assert commit.feedback_updates == 0
    assert engine.state_summary()["candidate_refs"] == 2


def test_missing_cost_and_epoch_mismatch_are_censored() -> None:
    engine = Regret2Engine()
    plans = (
        _plan(
            "lru",
            (b"missing", 1, "cpu_primary", 0.4),
            (b"stale", 2, "cpu_primary", 0.4),
        ),
        _plan(
            "reuse_prefix",
            (b"other-1", 3, "recompute", 0.9),
            (b"other-2", 4, "recompute", 0.9),
        ),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)

    assert engine.observe_access(
        "missing", b"missing", source="cpu_primary", cost=None, epoch=1
    ) == 0
    assert engine.observe_access(
        "stale", b"stale", source="cpu_primary", cost=0.4, epoch=99
    ) == 0
    engine.finish_request("missing", commit_allowed=True)
    engine.finish_request("stale", commit_allowed=True)

    summary = engine.state_summary()
    assert summary["censors"]["missing_cost"] == 1
    assert summary["censors"]["epoch_mismatch"] == 1
    assert summary["tiers"]["gpu"]["scores"] == (0.0, 0.0)


def test_new_same_tier_action_supersedes_old_content_reference() -> None:
    engine = Regret2Engine()
    first = (
        _plan("lru", (b"shared", 1, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"old-other", 1, "recompute", 0.9)),
    )
    second = (
        _plan("lru", (b"shared", 2, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"new-other", 2, "recompute", 0.9)),
    )
    _select_and_close(engine, "first-action", first)
    engine.finish_request("first-action", commit_allowed=True)
    _select_and_close(engine, "second-action", second)
    engine.finish_request("second-action", commit_allowed=True)

    assert engine.observe_access(
        "feedback", b"shared", source="gpu_primary", cost=0.0, epoch=2
    ) == 1
    engine.finish_request("feedback", commit_allowed=True)

    summary = engine.state_summary()
    assert summary["censors"]["epoch_mismatch"] == 0
    assert summary["attribution_events"] == 1


def test_content_supersession_uses_close_order_not_selection_token() -> None:
    engine = Regret2Engine()
    first_plans = (
        _plan("lru", (b"shared", 2, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"first-other", 2, "recompute", 0.9)),
    )
    second_plans = (
        _plan("lru", (b"shared", 7, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"second-other", 7, "recompute", 0.9)),
    )
    first = engine.select("gpu", "first-action", first_plans)
    second = engine.select("gpu", "second-action", second_plans)
    assert first is not None and second is not None
    assert first.token < second.token

    assert engine.close_applied(
        second.token,
        second.plan.logical_content_ids,
        second.plan.release_units,
    )
    engine.finish_request("second-action", commit_allowed=True)
    assert engine.close_applied(
        first.token,
        first.plan.logical_content_ids,
        first.plan.release_units,
    )
    engine.finish_request("first-action", commit_allowed=True)

    assert engine._candidate_index[b"shared"] == [first.token]
    assert b"shared" not in engine._actions[second.token].remaining
    assert b"shared" in engine._actions[first.token].remaining
    assert engine.observe_access(
        "feedback", b"shared", source="gpu_primary", cost=0.0, epoch=2
    ) == 1


def test_erc_shadow_third_only_does_not_supersede_live_reference() -> None:
    engine = Regret2Engine(
        experts=_THREE_EXPERTS,
        loss_semantics="physical_hit_cost_v3",
    )
    old_live = (
        _plan("lru", (b"shared", 1, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"old-other", 2, "recompute", 0.9)),
    )
    old = _select_and_close(engine, "old-action", old_live)
    engine.finish_request("old-action", commit_allowed=True)

    live = (
        _plan("lru", (b"new-lru", 3, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"new-reuse", 4, "recompute", 0.9)),
    )
    shadow = live + (
        _plan(
            "expected_recovery_cost",
            (b"shared", 1, "cpu_primary", 0.1),
        ),
    )
    decision = engine.select(
        "gpu",
        "shadow-action",
        live,
        erc_shadow_plans=shadow,
    )
    assert decision is not None
    assert engine.close_applied(
        decision.token,
        decision.plan.logical_content_ids,
        decision.plan.release_units,
    )
    engine.finish_request("shadow-action", commit_allowed=True)

    assert engine._candidate_index[b"shared"] == [old.token]
    assert engine._erc_shadow_candidate_index[b"shared"] == [
        decision.token
    ]
    assert engine.observe_access(
        "feedback",
        b"shared",
        source="cpu_primary",
        cost=0.4,
        epoch=1,
        access_tier="gpu",
    ) == 2
    engine.finish_request("feedback", commit_allowed=True)

    summary = engine.state_summary()
    assert summary["attribution_events"] == 1
    assert summary["tiers"]["gpu"]["scores_by_expert"]["lru"] == (
        pytest.approx(-0.4)
    )


def test_feedback_aggregates_same_tier_events_before_one_decay() -> None:
    engine = Regret2Engine()
    plans = (
        _plan(
            "lru",
            (b"chosen-1", 1, "cpu_primary", 0.4),
            (b"chosen-2", 2, "cpu_primary", 0.4),
        ),
        _plan(
            "reuse_prefix",
            (b"other-1", 3, "recompute", 0.9),
            (b"other-2", 4, "recompute", 0.9),
        ),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)
    engine.observe_access(
        "feedback", b"chosen-1", source="cpu_primary", cost=0.5, epoch=1
    )
    engine.observe_access(
        "feedback", b"chosen-2", source="cpu_primary", cost=0.25, epoch=2
    )
    assert engine.finish_request(
        "feedback", commit_allowed=True
    ).feedback_updates == 1
    before = engine.state_summary()["tiers"]["gpu"]["scores"]
    assert before == pytest.approx((-0.375, 0.0))
    assert engine.state_summary()["tiers"]["gpu"]["feedback_updates"] == 1

    assert engine.finish_request("empty", commit_allowed=True).feedback_updates == 0
    after = engine.state_summary()["tiers"]["gpu"]["scores"]
    assert after == before


def test_capacity_rejects_new_work_without_dropping_selected_or_open_action() -> None:
    engine = Regret2Engine(pending_capacity=1)
    plans = (
        _plan("lru", (b"chosen", 1, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"other", 2, "recompute", 0.9)),
    )
    first = engine.select("gpu", "first", plans)
    assert first is not None
    assert engine.select("gpu", "blocked-selected", plans) is None
    assert engine.state_summary()["selected_pending"] == 1

    assert engine.close_applied(
        first.token,
        first.plan.logical_content_ids,
        first.plan.release_units,
    )
    assert engine.select("gpu", "blocked-open", plans) is None
    summary = engine.state_summary()
    assert summary["open_decisions"] == 1
    assert summary["candidate_refs"] == 2
    assert summary["capacity_censors"] == 2


def test_reset_censors_pending_action() -> None:
    engine = Regret2Engine()
    plans = (
        _plan("lru", (b"chosen", 1, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"other", 2, "recompute", 0.9)),
    )
    _select_and_close(engine, "action", plans)

    engine.reset()

    summary = engine.state_summary()
    assert summary["reset_censors"] == 1
    assert summary["open_decisions"] == 0


def test_reset_never_reuses_token_for_stale_async_callback() -> None:
    engine = Regret2Engine()
    plans = (
        _plan("lru", (b"chosen", 1, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"other", 2, "recompute", 0.9)),
    )
    stale = engine.select("gpu", "before-reset", plans)
    assert stale is not None

    engine.reset()
    current = engine.select("gpu", "after-reset", plans)
    assert current is not None
    assert current.token > stale.token
    assert not engine.close_applied(stale.token, (b"chosen",), (1,))
    assert engine.state_summary()["selected_pending"] == 1
    assert engine.close_applied(
        current.token,
        current.plan.logical_content_ids,
        current.plan.release_units,
    )


def test_three_expert_agreement_uses_every_available_named_plan() -> None:
    engine = Regret2Engine(experts=_THREE_EXPERTS)
    agreement = (
        _plan("lru", (b"shared", 1, "cpu_primary", 0.2)),
        _plan("reuse_prefix", (b"shared", 1, "cpu_primary", 0.2)),
        _plan(
            "expected_recovery_cost",
            (b"shared", 1, "cpu_primary", 0.2),
        ),
    )
    assert engine.select("gpu", "agreement", agreement) is None

    disagreement = (
        agreement[0],
        agreement[1],
        _plan(
            "expected_recovery_cost",
            (b"third-only", 2, "recompute", 0.8),
        ),
    )
    decision = engine.select("gpu", "disagreement", disagreement)

    assert decision is not None
    assert decision.disagreement is True
    assert decision.expert == "lru"
    assert decision.plan is disagreement[0]
    assert engine.state_summary()["arbitrations"] == 1


def test_plan_tuple_order_is_not_used_as_the_global_expert_index() -> None:
    engine = Regret2Engine(experts=_THREE_EXPERTS)
    plans = (
        _plan(
            "expected_recovery_cost",
            (b"recovery", 2, "recompute", 0.8),
        ),
        _plan("reuse_prefix", (b"reuse", 1, "cpu_primary", 0.2)),
    )

    decision = _select_and_close(engine, "action", plans)

    assert decision.expert == "reuse_prefix"
    assert decision.plan is plans[1]
    assert engine.finish_request(
        "action", commit_allowed=True
    ).published_decisions == 1


def test_paired_advantage_cold_start_and_equal_loss_stay_on_lru() -> None:
    engine = Regret2Engine()
    plans = (
        _plan(
            "lru",
            (b"shared", 1, "cpu_primary", 0.2),
            (b"lru-only", 2, "cpu_primary", 0.2),
        ),
        _plan(
            "reuse_prefix",
            (b"shared", 1, "cpu_primary", 0.2),
            (b"reuse-only", 3, "recompute", 0.8),
        ),
    )
    for index in range(4):
        decision = engine.select("gpu", f"cold-{index}", plans)
        assert decision is not None and decision.expert == "lru"
        assert engine.discard(decision.token)

    _select_and_close(engine, "equal-action", plans)
    engine.finish_request("equal-action", commit_allowed=True)
    assert engine.observe_access(
        "equal-feedback",
        b"shared",
        source="cpu_primary",
        cost=0.6,
        epoch=1,
    ) == 1
    engine.finish_request("equal-feedback", commit_allowed=True)

    summary = engine.state_summary()
    tier = summary["tiers"]["gpu"]
    assert tier["paired_advantage_budget"] == {_BASE_V2: 0.0}
    assert tier["scores"] == pytest.approx((-0.3, -0.3))
    assert summary["paired_advantage_rule"] == {
        "enabled": True,
        "requires_lru_participant": True,
        "update": "decay*B+sum(loss_first-loss_second)",
        "takeover_threshold": 0.0,
        "strict_takeover": False,
        "sleeping_experts": True,
    }
    next_decision = engine.select("gpu", "equal-next", plans)
    assert next_decision is not None and next_decision.expert == "lru"


def test_paired_advantage_zero_ties_lru_and_positive_selects_reuse() -> None:
    engine = Regret2Engine()
    plans = (
        _plan("lru", (b"threshold-lru", 1, "cpu_primary", 0.2)),
        _plan("reuse_prefix", (b"threshold-reuse", 2, "recompute", 0.8)),
    )
    engine._paired_advantages["gpu"][_BASE_V2] = 0.0
    tie = engine.select("gpu", "threshold-tie", plans)
    assert tie is not None and tie.expert == "lru"
    assert engine.discard(tie.token)

    engine._paired_advantages["gpu"][_BASE_V2] = 0.000001
    above = engine.select("gpu", "threshold-positive", plans)
    assert above is not None and above.expert == "reuse_prefix"


def test_paired_advantage_drift_falls_back_then_reacquires() -> None:
    engine = Regret2Engine()
    plans = (
        _plan("lru", (b"drift-lru", 1, "cpu_primary", 0.2)),
        _plan("reuse_prefix", (b"drift-reuse", 2, "recompute", 0.8)),
    )

    def sample(label: str, advantage: float) -> list[str]:
        engine._paired_advantages["gpu"][_BASE_V2] = advantage
        selections = []
        for index in range(64):
            decision = engine.select("gpu", f"{label}-{index}", plans)
            assert decision is not None
            selections.append(decision.expert)
            assert engine.discard(decision.token)
        return selections

    gain = sample("gain", 4.0)
    drift = sample("drift", -4.0)
    regain = sample("regain", 4.0)

    assert gain.count("reuse_prefix") > gain.count("lru")
    assert drift.count("lru") > drift.count("reuse_prefix")
    assert regain.count("reuse_prefix") > regain.count("lru")


def test_continuous_prefix_positive_advantage_biases_without_takeover() -> None:
    selected = _continuous_selection_sequence(16.0)

    assert selected.count("reuse_prefix") > selected.count("lru")
    assert selected.count("lru") > 0


def test_continuous_prefix_advantage_strength_changes_share_progressively() -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    strong = _continuous_selection_sequence(64.0, engine=engine, start=0)
    moderate = _continuous_selection_sequence(
        16.0, engine=engine, start=64
    )
    neutral = _continuous_selection_sequence(0.0, engine=engine, start=128)

    assert strong.count("reuse_prefix") > moderate.count("reuse_prefix")
    assert moderate.count("reuse_prefix") > neutral.count("reuse_prefix")


def test_continuous_prefix_zero_or_negative_advantage_prefers_lru() -> None:
    neutral = _continuous_selection_sequence(0.0)
    negative = _continuous_selection_sequence(-64.0)

    assert neutral.count("lru") >= neutral.count("reuse_prefix")
    assert negative.count("lru") > negative.count("reuse_prefix")


def test_continuous_prefix_zero_advantage_tie_breaks_to_lru() -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    plans = (
        _plan("lru", (b"tie-lru", 1, "recompute", 1.0)),
        _plan("reuse_prefix", (b"tie-reuse", 2, "recompute", 1.0)),
    )
    decision = engine.select("gpu", "tie", plans)
    assert decision is not None
    assert decision.expert == "lru"
    assert engine.discard(decision.token)


def test_continuous_prefix_smooth_selection_is_deterministic() -> None:
    assert _continuous_selection_sequence(16.0) == (
        _continuous_selection_sequence(16.0)
    )


def test_continuous_prefix_ignores_old_selection_scores() -> None:
    lru_scores = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    reuse_scores = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    lru_scores._selection_tiers["gpu"].scores[:] = [1000.0, -1000.0]
    reuse_scores._selection_tiers["gpu"].scores[:] = [-1000.0, 1000.0]

    lru_biased = _continuous_selection_sequence(
        16.0, engine=lru_scores, start=0
    )
    reuse_biased = _continuous_selection_sequence(
        16.0, engine=reuse_scores, start=0
    )

    assert lru_biased == reuse_biased
    assert lru_biased.count("reuse_prefix") > lru_biased.count("lru")
    assert lru_biased.count("lru") > 0


def test_mixed_subsets_update_only_event_paired_advantages_once_per_action() -> None:
    engine = Regret2Engine(
        experts=_THREE_EXPERTS,
        loss_semantics="physical_hit_cost_v3",
        third_expert_prior=2.0,
    )
    engine._paired_advantages["gpu"][_BASE_V2] = 0.8
    pair = (
        _plan("lru", (b"pair-lru", 1, "cpu_primary", 0.2)),
        _plan("reuse_prefix", (b"pair-reuse", 2, "recompute", 0.8)),
    )
    triple = (
        _plan(
            "lru",
            (b"triple-shared", 3, "cpu_primary", 0.2),
            (b"triple-lru", 4, "cpu_primary", 0.2),
        ),
        _plan(
            "reuse_prefix",
            (b"triple-shared", 3, "cpu_primary", 0.2),
            (b"triple-reuse", 5, "recompute", 0.8),
        ),
        _plan(
            "expected_recovery_cost",
            (b"triple-erc-a", 6, "cpu_primary", 0.1),
            (b"triple-erc-b", 7, "cpu_primary", 0.1),
        ),
    )
    _select_and_close(engine, "pair-action", pair)
    _select_and_close(engine, "triple-action", triple)
    engine.finish_request("pair-action", commit_allowed=True)
    engine.finish_request("triple-action", commit_allowed=True)
    assert engine.observe_access(
        "mixed-feedback",
        b"pair-lru",
        source="cpu_primary",
        cost=0.4,
        epoch=1,
    ) == 1
    assert engine.observe_access(
        "mixed-feedback",
        b"triple-shared",
        source="cpu_primary",
        cost=0.4,
        epoch=3,
    ) == 1
    engine.finish_request("mixed-feedback", commit_allowed=True)

    tier = engine.state_summary()["tiers"]["gpu"]
    assert tier["paired_advantage_budget"] == pytest.approx(
        {
            _BASE_V2: (0.8 * (63.0 / 64.0) + 0.4) * (63.0 / 64.0),
            _THIRD_ACTIVE_LRU: -2.0 * (63.0 / 64.0) + 0.01,
            _THIRD_ACTIVE_REUSE: -2.0 * (63.0 / 64.0) + 0.01,
        }
    )
    assert tier["paired_advantage_updates"] == {
        _BASE_V2: 2,
        _THIRD_ACTIVE_LRU: 1,
        _THIRD_ACTIVE_REUSE: 1,
    }


def test_paired_advantage_batch_matches_split_action_commits() -> None:
    def run(*, batched: bool) -> Regret2Engine:
        engine = Regret2Engine()
        actions = (("first", 0.4, 1), ("second", 0.8, 2))
        observed = []
        for name, cost, epoch in actions:
            plans = (
                _plan(
                    "lru",
                    (f"{name}-lru".encode(), epoch, "cpu_primary", cost),
                ),
                _plan(
                    "reuse_prefix",
                    (f"{name}-reuse".encode(), epoch + 2, "recompute", 0.8),
                ),
            )
            decision = _select_and_close(engine, f"{name}-action", plans)
            engine.finish_request(f"{name}-action", commit_allowed=True)
            selected_epoch = (
                epoch if decision.expert == "lru" else epoch + 2
            )
            observed.append(
                (decision.plan.logical_content_ids[0], cost, selected_epoch)
            )

        event_order = tuple(reversed(observed))
        feedback_groups = (
            (event_order,)
            if batched
            else tuple((action,) for action in event_order)
        )
        for index, group in enumerate(feedback_groups):
            request_id = f"feedback-{index}"
            for content_id, cost, epoch in group:
                assert engine.observe_access(
                    request_id,
                    content_id,
                    source="cpu_primary",
                    cost=cost,
                    epoch=epoch,
                ) == 1
            engine.finish_request(request_id, commit_allowed=True)
        return engine

    batched = run(batched=True)
    split = run(batched=False)
    batched_tier = batched.state_summary()["tiers"]["gpu"]
    split_tier = split.state_summary()["tiers"]["gpu"]

    assert batched_tier["paired_advantage_budget"] == pytest.approx(
        {_BASE_V2: 1.19375}
    )
    assert batched_tier["paired_advantage_budget"] == pytest.approx(
        split_tier["paired_advantage_budget"]
    )
    assert batched_tier["paired_advantage_updates"] == {
        _BASE_V2: 2,
    }
    assert batched_tier["paired_advantage_updates"] == split_tier[
        "paired_advantage_updates"
    ]

    next_plans = (
        _plan("lru", (b"next-lru", 5, "cpu_primary", 0.2)),
        _plan("reuse_prefix", (b"next-reuse", 6, "recompute", 0.8)),
    )
    batch_decision = batched.select("gpu", "batch-next", next_plans)
    split_decision = split.select("gpu", "split-next", next_plans)
    assert batch_decision is not None and split_decision is not None
    assert batch_decision.expert == split_decision.expert


def test_continuous_prefix_uses_earliest_recompute_cut() -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    plans = (
        _plan(
            "lru",
            (b"early-gap", 1, "recompute", 1.0),
            (b"lru-2", 2, "recompute", 1.0),
            (b"lru-3", 3, "recompute", 1.0),
            (b"lru-4", 4, "recompute", 1.0),
        ),
        _plan(
            "reuse_prefix",
            (b"reuse-1", 5, "recompute", 0.8),
            (b"reuse-2", 6, "recompute", 0.8),
            (b"reuse-3", 7, "recompute", 0.8),
            (b"reuse-4", 8, "recompute", 0.8),
        ),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)

    assert engine.observe_access(
        "feedback",
        b"early-gap",
        source="recompute",
        cost=1.0,
        epoch=1,
        access_tier="gpu",
        logical_position=2,
    ) == 1
    engine.finish_request(
        "feedback",
        commit_allowed=True,
        reusable_prefix_blocks=8,
    )

    summary = engine.state_summary()
    tier = summary["tiers"]["gpu"]
    assert tier["scores"] == pytest.approx((-0.25, 0.0))
    assert _continuous_budget(engine) == {
        "primary_tokens": 0.0,
        "recovery_cost": 0.0,
    }
    assert tier["paired_advantage_updates"] == {_BASE_V2: 0}
    assert summary["continuous_prefix_loss_tokens"] == 96.0
    assert summary["physical_miss_loss"] == pytest.approx(0.25)
    assert summary["recovery_cost_loss"] == 0.0


def test_continuous_prefix_does_not_double_count_nested_gaps() -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    plans = (
        _plan(
            "lru",
            (b"early-gap", 1, "recompute", 1.0),
            (b"nested-gap", 2, "recompute", 1.0),
            (b"lru-3", 3, "recompute", 1.0),
            (b"lru-4", 4, "recompute", 1.0),
        ),
        _plan(
            "reuse_prefix",
            (b"reuse-first", 3, "recompute", 1.0),
            (b"reuse-second", 4, "recompute", 1.0),
            (b"reuse-third", 5, "recompute", 1.0),
            (b"reuse-fourth", 6, "recompute", 1.0),
        ),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)

    for position, content_id, epoch in (
        (2, b"early-gap", 1),
        (5, b"nested-gap", 2),
    ):
        assert engine.observe_access(
            "feedback",
            content_id,
            source="recompute",
            cost=1.0,
            epoch=epoch,
            access_tier="gpu",
            logical_position=position,
        ) == 1
    engine.finish_request(
        "feedback",
        commit_allowed=True,
        reusable_prefix_blocks=8,
    )

    summary = engine.state_summary()
    tier = summary["tiers"]["gpu"]
    assert tier["scores"] == pytest.approx((-0.5, 0.0))
    assert _continuous_budget(engine) == {
        "primary_tokens": 0.0,
        "recovery_cost": 0.0,
    }
    assert tier["paired_advantage_updates"] == {_BASE_V2: 0}
    assert summary["continuous_prefix_loss_tokens"] == 96.0
    assert summary["physical_miss_loss"] == pytest.approx(0.5)
    assert summary["recovery_cost_loss"] == 0.0


@pytest.mark.parametrize("source", ("gpu_primary", "cpu_primary", "ssd_promotion"))
def test_continuous_prefix_uses_physical_recovery_as_tie_break(source: str) -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    plans = (
        _plan("lru", (b"physical", 1, source, 0.2)),
        _plan("reuse_prefix", (b"retained", 2, "recompute", 1.0)),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)

    assert engine.observe_access(
        "feedback",
        b"physical",
        source=source,
        cost=0.2,
        epoch=1,
        access_tier="gpu",
        logical_position=0,
    ) == 1
    engine.finish_request(
        "feedback",
        commit_allowed=True,
        reusable_prefix_blocks=4,
    )

    summary = engine.state_summary()
    tier = summary["tiers"]["gpu"]
    assert tier["scores"] == pytest.approx((-0.2, 0.0))
    assert _continuous_budget(engine) == {
        "primary_tokens": 0.0,
        "recovery_cost": 0.0,
    }
    assert tier["paired_advantage_updates"] == {_BASE_V2: 0}
    assert summary["physical_miss_loss"] == 0.0
    assert summary["recovery_cost_loss"] == pytest.approx(0.2)


def test_continuous_prefix_requires_both_owner_endpoints() -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    first_plans = (
        _plan("lru", (b"first-lru", 1, "cpu_primary", 0.2)),
        _plan("reuse_prefix", (b"first-reuse", 2, "recompute", 1.0)),
    )
    first = _select_and_close(engine, "first-action", first_plans)
    assert first.expert == "lru"
    engine.finish_request("first-action", commit_allowed=True)
    assert engine.observe_access(
        "first-feedback",
        b"first-lru",
        source="cpu_primary",
        cost=0.2,
        epoch=1,
        access_tier="gpu",
        logical_position=0,
    ) == 1
    engine.finish_request(
        "first-feedback",
        commit_allowed=True,
        reusable_prefix_blocks=4,
    )

    second_plans = (
        _plan("lru", (b"second-lru", 3, "cpu_primary", 0.2)),
        _plan("reuse_prefix", (b"second-reuse", 4, "recompute", 1.0)),
    )
    second = _select_and_close(engine, "second-action", second_plans)
    assert second.expert == "reuse_prefix"
    engine.finish_request("second-action", commit_allowed=True)
    assert engine.observe_access(
        "second-feedback",
        b"second-reuse",
        source="recompute",
        cost=1.0,
        epoch=4,
        access_tier="gpu",
        logical_position=0,
    ) == 1
    engine.finish_request(
        "second-feedback",
        commit_allowed=True,
        reusable_prefix_blocks=4,
    )

    third = engine.select(
        "gpu",
        "third-action",
        (
            _plan("lru", (b"third-lru", 5, "recompute", 1.0)),
            _plan("reuse_prefix", (b"third-reuse", 6, "recompute", 1.0)),
        ),
    )
    assert third is not None
    assert third.expert == "lru"
    assert _continuous_budget(engine) == {
        "primary_tokens": 0.0,
        "recovery_cost": 0.0,
    }
    assert engine.state_summary()["tiers"]["gpu"][
        "paired_advantage_updates"
    ] == {_BASE_V2: 0}


def test_cpu_observation_keeps_action_time_ssd_fallback_cost_unexpanded() -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    plans = (
        _plan("lru", (b"chosen", 1, "recompute", 1.0)),
        _plan("reuse_prefix", (b"retained", 2, "ssd_promotion", 0.2)),
    )
    _select_and_close(engine, "action", plans, tier="cpu")
    engine.finish_request("action", commit_allowed=True)

    assert engine.observe_access(
        "feedback",
        b"retained",
        source="cpu_primary",
        cost=0.0,
        epoch=2,
        access_tier="cpu",
        logical_position=0,
    ) == 1
    engine.finish_request(
        "feedback",
        commit_allowed=True,
        reusable_prefix_blocks=4,
    )

    tier = engine.state_summary()["tiers"]["cpu"]
    assert tier["scores"] == pytest.approx((0.0, -0.2))
    assert _continuous_budget(engine, "cpu") == {
        "primary_tokens": 0.0,
        "recovery_cost": 0.0,
    }


def test_continuous_prefix_skips_tuple_when_position_is_unknown() -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    plans = (
        _plan(
            "lru",
            (b"known", 1, "recompute", 1.0),
            (b"unknown", 2, "recompute", 1.0),
            (b"lru-3", 3, "recompute", 1.0),
            (b"lru-4", 4, "recompute", 1.0),
        ),
        _plan(
            "reuse_prefix",
            (b"reuse-1", 5, "recompute", 1.0),
            (b"reuse-2", 6, "recompute", 1.0),
            (b"reuse-3", 7, "recompute", 1.0),
            (b"reuse-4", 8, "recompute", 1.0),
        ),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)
    engine._continuous_paired_advantages["gpu"].primary = 64.0
    engine._continuous_paired_advantages["gpu"].cost = 4.0

    for content_id, epoch, position in (
        (b"known", 1, 2),
        (b"unknown", 2, None),
    ):
        assert engine.observe_access(
            "feedback",
            content_id,
            source="recompute",
            cost=1.0,
            epoch=epoch,
            access_tier="gpu",
            logical_position=position,
        ) == 1
    engine.finish_request(
        "feedback",
        commit_allowed=True,
        reusable_prefix_blocks=8,
    )

    tier = engine.state_summary()["tiers"]["gpu"]
    assert tier["scores"] == pytest.approx((-0.5, 0.0))
    assert tier["paired_advantage_updates"] == {_BASE_V2: 0}
    assert _continuous_budget(engine) == pytest.approx(
        {"primary_tokens": 63.0, "recovery_cost": 4.0 * (63.0 / 64.0)}
    )


def test_continuous_prefix_same_request_uses_one_global_owner() -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    for tier, epoch in (("gpu", 1), ("cpu", 5)):
        plans = (
            _plan("lru", (f"{tier}-lru".encode(), epoch, "recompute", 1.0)),
            _plan(
                "reuse_prefix",
                (f"{tier}-reuse".encode(), epoch + 1, "recompute", 1.0),
            ),
        )
        _select_and_close(engine, f"{tier}-action", plans, tier=tier)
        engine.finish_request(f"{tier}-action", commit_allowed=True)

    for tier, epoch in (("gpu", 1), ("cpu", 5)):
        assert engine.observe_access(
            "feedback",
            f"{tier}-lru".encode(),
            source="recompute",
            cost=1.0,
            epoch=epoch,
            access_tier=tier,
            logical_position=1,
        ) == 1
        assert engine.observe_access(
            "feedback",
            f"{tier}-reuse".encode(),
            source="recompute",
            cost=1.0,
            epoch=epoch + 1,
            access_tier=tier,
            logical_position=2,
        ) == 1
    engine.finish_request(
        "feedback",
        commit_allowed=True,
        reusable_prefix_blocks=8,
    )

    assert _continuous_budget(engine, "gpu") == {
        "primary_tokens": 0.0,
        "recovery_cost": 0.0,
    }
    assert _continuous_budget(engine, "cpu") == pytest.approx(
        {"primary_tokens": 16.0, "recovery_cost": 0.0}
    )
    assert engine.state_summary()["tiers"]["gpu"][
        "paired_advantage_updates"
    ] == {_BASE_V2: 0}
    assert engine.state_summary()["tiers"]["cpu"][
        "paired_advantage_updates"
    ] == {_BASE_V2: 1}
    assert engine.state_summary()["continuous_prefix_loss_tokens"] == 208.0


def test_continuous_prefix_single_tier_pair_updates_once() -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    plans = (
        _plan("lru", (b"single-lru", 1, "recompute", 1.0)),
        _plan(
            "reuse_prefix",
            (b"single-reuse", 2, "recompute", 0.5),
        ),
    )
    _select_and_close(engine, "single-action", plans)
    engine.finish_request("single-action", commit_allowed=True)

    assert engine.observe_access(
        "single-feedback",
        b"single-lru",
        source="recompute",
        cost=1.0,
        epoch=1,
        access_tier="gpu",
        logical_position=1,
    ) == 1
    assert engine.observe_access(
        "single-feedback",
        b"single-reuse",
        source="recompute",
        cost=1.0,
        epoch=2,
        access_tier="gpu",
        logical_position=2,
    ) == 1
    engine.finish_request(
        "single-feedback",
        commit_allowed=True,
        reusable_prefix_blocks=8,
    )

    assert _continuous_budget(engine) == pytest.approx(
        {"primary_tokens": 16.0, "recovery_cost": 0.5}
    )
    assert engine.state_summary()["tiers"]["gpu"][
        "paired_advantage_updates"
    ] == {_BASE_V2: 1}


def test_continuous_prefix_out_of_order_close_uses_latest_paired_owner() -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    first_plans = (
        _plan("lru", (b"first-lru", 1, "recompute", 7.0)),
        _plan("reuse_prefix", (b"first-reuse", 2, "recompute", 11.0)),
    )
    second_plans = (
        _plan("lru", (b"second-lru", 3, "recompute", 1.0)),
        _plan("reuse_prefix", (b"second-reuse", 4, "recompute", 2.0)),
    )
    first = engine.select("gpu", "first-action", first_plans)
    second = engine.select("gpu", "second-action", second_plans)
    assert first is not None and second is not None
    assert first.token < second.token
    assert engine.close_applied(
        second.token,
        second.plan.logical_content_ids,
        second.plan.release_units,
    )
    engine.finish_request("second-action", commit_allowed=True)
    assert engine.close_applied(
        first.token,
        first.plan.logical_content_ids,
        first.plan.release_units,
    )
    engine.finish_request("first-action", commit_allowed=True)

    for content_id, epoch, cost in (
        (b"first-lru", 1, 7.0),
        (b"first-reuse", 2, 1.0),
        (b"second-lru", 3, 1.0),
        (b"second-reuse", 4, 1.0),
    ):
        assert engine.observe_access(
            "feedback",
            content_id,
            source="recompute",
            cost=cost,
            epoch=epoch,
            access_tier="gpu",
            logical_position=1,
        ) == 1
    engine.finish_request(
        "feedback", commit_allowed=True, reusable_prefix_blocks=8
    )

    assert engine.state_summary()["tiers"]["gpu"][
        "paired_advantage_updates"
    ] == {_BASE_V2: 1}
    assert _continuous_budget(engine) == pytest.approx(
        {"primary_tokens": 0.0, "recovery_cost": -4.0}
    )


def test_continuous_prefix_missing_owner_still_ages_without_pair_update() -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    plans = (
        _plan("lru", (b"only-lru", 1, "recompute", 1.0)),
        _plan("reuse_prefix", (b"only-reuse", 2, "recompute", 1.0)),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)
    engine._continuous_paired_advantages["gpu"].primary = 64.0
    engine._continuous_paired_advantages["gpu"].cost = 4.0

    assert engine.observe_access(
        "feedback",
        b"only-lru",
        source="recompute",
        cost=1.0,
        epoch=1,
        access_tier="gpu",
        logical_position=1,
    ) == 1
    engine.finish_request(
        "feedback", commit_allowed=True, reusable_prefix_blocks=8
    )

    assert _continuous_budget(engine) == pytest.approx(
        {"primary_tokens": 63.0, "recovery_cost": 4.0 * (63.0 / 64.0)}
    )
    assert engine.state_summary()["tiers"]["gpu"][
        "paired_advantage_updates"
    ] == {_BASE_V2: 0}


def test_continuous_prefix_ticked_owner_ages_once_on_next_feedback() -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    plans = (
        _plan(
            "lru",
            (b"first-lru", 1, "recompute", 1.0),
            (b"second-lru", 2, "recompute", 1.0),
        ),
        _plan(
            "reuse_prefix",
            (b"first-reuse", 3, "recompute", 0.0),
            (b"second-reuse", 4, "recompute", 0.0),
        ),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)

    for request_id, content_ids, epochs in (
        (
            "first-feedback",
            (b"first-lru", b"first-reuse"),
            (1, 3),
        ),
        (
            "second-feedback",
            (b"second-lru", b"second-reuse"),
            (2, 4),
        ),
    ):
        for content_id, epoch in zip(content_ids, epochs):
            assert engine.observe_access(
                request_id,
                content_id,
                source="recompute",
                cost=1.0,
                epoch=epoch,
                access_tier="gpu",
                logical_position=1,
            ) == 1
        engine.finish_request(
            request_id, commit_allowed=True, reusable_prefix_blocks=8
        )

    assert _continuous_budget(engine) == pytest.approx(
        {"primary_tokens": 0.0, "recovery_cost": 1.0 * (63.0 / 64.0)}
    )
    assert engine.state_summary()["tiers"]["gpu"][
        "paired_advantage_updates"
    ] == {_BASE_V2: 1}


def test_continuous_prefix_cross_tier_owners_do_not_update() -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    gpu_plans = (
        _plan("lru", (b"cross-lru", 1, "recompute", 1.0)),
        _plan("reuse_prefix", (b"gpu-other", 2, "recompute", 1.0)),
    )
    cpu_plans = (
        _plan("lru", (b"cpu-other", 3, "recompute", 1.0)),
        _plan("reuse_prefix", (b"cross-reuse", 4, "recompute", 1.0)),
    )
    _select_and_close(engine, "gpu-action", gpu_plans, tier="gpu")
    engine.finish_request("gpu-action", commit_allowed=True)
    _select_and_close(engine, "cpu-action", cpu_plans, tier="cpu")
    engine.finish_request("cpu-action", commit_allowed=True)
    engine._continuous_paired_advantages["gpu"].primary = 64.0
    engine._continuous_paired_advantages["gpu"].cost = 4.0
    engine._continuous_paired_advantages["cpu"].primary = 32.0
    engine._continuous_paired_advantages["cpu"].cost = 2.0

    assert engine.observe_access(
        "cross-feedback",
        b"cross-lru",
        source="recompute",
        cost=1.0,
        epoch=1,
        access_tier="gpu",
        logical_position=1,
    ) == 1
    assert engine.observe_access(
        "cross-feedback",
        b"cross-reuse",
        source="recompute",
        cost=1.0,
        epoch=4,
        access_tier="cpu",
        logical_position=2,
    ) == 1
    engine.finish_request(
        "cross-feedback",
        commit_allowed=True,
        reusable_prefix_blocks=8,
    )

    assert _continuous_budget(engine, "gpu") == pytest.approx(
        {"primary_tokens": 63.0, "recovery_cost": 4.0 * (63.0 / 64.0)}
    )
    assert _continuous_budget(engine, "cpu") == pytest.approx(
        {
            "primary_tokens": 32.0 * (63.0 / 64.0),
            "recovery_cost": 2.0 * (63.0 / 64.0),
        }
    )
    for tier in ("gpu", "cpu"):
        assert engine.state_summary()["tiers"][tier][
            "paired_advantage_updates"
        ] == {_BASE_V2: 0}


def test_continuous_prefix_non_owner_actions_receive_no_credit() -> None:
    def run(*, reverse_staging: bool) -> dict[str, object]:
        engine = Regret2Engine(
            loss_semantics="continuous_prefix_v1", block_tokens=16
        )
        actions = (("first", 2, 1), ("second", 4, 5))
        for name, position, epoch in actions:
            plans = (
                _plan(
                    "lru",
                    (f"{name}-gap".encode(), epoch, "recompute", 1.0),
                    (f"{name}-lru-2".encode(), epoch + 1, "recompute", 1.0),
                    (f"{name}-lru-3".encode(), epoch + 2, "recompute", 1.0),
                    (f"{name}-lru-4".encode(), epoch + 3, "recompute", 1.0),
                ),
                _plan(
                    "reuse_prefix",
                    (f"{name}-retained".encode(), epoch + 2, "recompute", 1.0),
                    (f"{name}-reuse-2".encode(), epoch + 4, "recompute", 1.0),
                    (f"{name}-reuse-3".encode(), epoch + 5, "recompute", 1.0),
                    (f"{name}-reuse-4".encode(), epoch + 6, "recompute", 1.0),
                ),
            )
            _select_and_close(engine, f"{name}-action", plans)
            engine.finish_request(f"{name}-action", commit_allowed=True)

        staged = tuple(reversed(actions)) if reverse_staging else actions
        for name, position, epoch in staged:
            assert engine.observe_access(
                "feedback",
                f"{name}-gap".encode(),
                source="recompute",
                cost=1.0,
                epoch=epoch,
                access_tier="gpu",
                logical_position=position,
            ) == 1
        engine.finish_request(
            "feedback",
            commit_allowed=True,
            reusable_prefix_blocks=8,
        )
        return engine.state_summary()

    batched = run(reverse_staging=False)
    split = run(reverse_staging=True)
    batched_tier = batched["tiers"]["gpu"]
    split_tier = split["tiers"]["gpu"]

    batched_budget = batched_tier["paired_advantage_budget"][_BASE_V2]
    split_budget = split_tier["paired_advantage_budget"][_BASE_V2]
    assert batched_budget == pytest.approx(split_budget)
    assert batched_tier["paired_advantage_updates"] == split_tier[
        "paired_advantage_updates"
    ] == {_BASE_V2: 0}
    assert batched_budget == {
        "primary_tokens": 0.0,
        "recovery_cost": 0.0,
    }
    assert batched["continuous_prefix_loss_tokens"] == 96.0
    assert split["continuous_prefix_loss_tokens"] == 96.0


def test_continuous_prefix_accumulates_independent_feedback_requests() -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    actions = (("first", 2, 1), ("second", 4, 5))
    for name, _position, epoch in actions:
        plans = (
            _plan(
                "lru",
                (f"{name}-gap".encode(), epoch, "recompute", 1.0),
                (f"{name}-lru-2".encode(), epoch + 1, "recompute", 1.0),
                (f"{name}-lru-3".encode(), epoch + 2, "recompute", 1.0),
                (f"{name}-lru-4".encode(), epoch + 3, "recompute", 1.0),
            ),
            _plan(
                "reuse_prefix",
                (f"{name}-retained".encode(), epoch + 2, "recompute", 1.0),
                (f"{name}-reuse-2".encode(), epoch + 4, "recompute", 1.0),
                (f"{name}-reuse-3".encode(), epoch + 5, "recompute", 1.0),
                (f"{name}-reuse-4".encode(), epoch + 6, "recompute", 1.0),
            ),
        )
        _select_and_close(engine, f"{name}-action", plans)
        engine.finish_request(f"{name}-action", commit_allowed=True)

    for index, (name, position, epoch) in enumerate(reversed(actions)):
        request_id = f"feedback-{index}"
        assert engine.observe_access(
            request_id,
            f"{name}-gap".encode(),
            source="recompute",
            cost=1.0,
            epoch=epoch,
            access_tier="gpu",
            logical_position=position,
        ) == 1
        assert engine.observe_access(
            request_id,
            f"{name}-retained".encode(),
            source="recompute",
            cost=1.0,
            epoch=epoch + 2,
            access_tier="gpu",
            logical_position=position + 1,
        ) == 1
        engine.finish_request(
            request_id,
            commit_allowed=True,
            reusable_prefix_blocks=8,
        )

    summary = engine.state_summary()
    tier = summary["tiers"]["gpu"]
    assert summary["continuous_prefix_loss_tokens"] == 288.0
    assert tier["paired_advantage_updates"] == {_BASE_V2: 2}
    assert tier["paired_advantage_budget"][_BASE_V2] == pytest.approx(
        {
            "primary_tokens": 16.0 * (63.0 / 64.0) + 16.0,
            "recovery_cost": 0.0,
        }
    )


def test_continuous_prefix_equal_cut_uses_latest_action_owner() -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    for name, epoch in (("first", 1), ("second", 3)):
        plans = (
            _plan(
                "lru",
                (f"{name}-gap".encode(), epoch, "recompute", 1.0),
            ),
            _plan(
                "reuse_prefix",
                (f"{name}-retained".encode(), epoch + 1, "recompute", 1.0),
            ),
        )
        _select_and_close(engine, f"{name}-action", plans)
        engine.finish_request(f"{name}-action", commit_allowed=True)

    for name, epoch in (("first", 1), ("second", 3)):
        assert engine.observe_access(
            "feedback",
            f"{name}-gap".encode(),
            source="recompute",
            cost=1.0,
            epoch=epoch,
            access_tier="gpu",
            logical_position=1,
        ) == 1
        assert engine.observe_access(
            "feedback",
            f"{name}-retained".encode(),
            source="recompute",
            cost=1.0,
            epoch=epoch + 1,
            access_tier="gpu",
            logical_position=2,
        ) == 1
    engine.finish_request(
        "feedback",
        commit_allowed=True,
        reusable_prefix_blocks=8,
    )

    summary = engine.state_summary()
    tier = summary["tiers"]["gpu"]
    assert summary["continuous_prefix_loss_tokens"] == 208.0
    assert tier["paired_advantage_updates"] == {_BASE_V2: 1}
    assert tier["paired_advantage_budget"][_BASE_V2] == pytest.approx(
        {
            "primary_tokens": 16.0,
            "recovery_cost": 0.0,
        }
    )


def test_continuous_prefix_two_owner_actions_use_one_clock_and_owner_costs() -> None:
    engine = Regret2Engine(
        loss_semantics="continuous_prefix_v1", block_tokens=16
    )
    first_plans = (
        _plan("lru", (b"first-lru", 1, "recompute", 7.0)),
        _plan("reuse_prefix", (b"first-reuse", 2, "recompute", 11.0)),
    )
    second_plans = (
        _plan("lru", (b"second-lru", 3, "recompute", 1.0)),
        _plan("reuse_prefix", (b"second-reuse", 4, "recompute", 2.0)),
    )
    _select_and_close(engine, "first-action", first_plans)
    engine.finish_request("first-action", commit_allowed=True)
    _select_and_close(engine, "second-action", second_plans)
    engine.finish_request("second-action", commit_allowed=True)

    for content_id, epoch, position, cost in (
        (b"first-lru", 1, 1, 7.0),
        (b"first-reuse", 2, 4, 1.0),
        (b"second-lru", 3, 3, 1.0),
        (b"second-reuse", 4, 2, 1.0),
    ):
        assert engine.observe_access(
            "feedback",
            content_id,
            source="recompute",
            cost=cost,
            epoch=epoch,
            access_tier="gpu",
            logical_position=position,
        ) == 1
    engine.finish_request(
        "feedback",
        commit_allowed=True,
        reusable_prefix_blocks=8,
    )

    tier = engine.state_summary()["tiers"]["gpu"]
    assert tier["paired_advantage_updates"] == {_BASE_V2: 1}
    assert _continuous_budget(engine) == pytest.approx(
        {"primary_tokens": 16.0, "recovery_cost": 6.0}
    )


def test_coordinator_finish_uses_contiguous_historical_reuse_scope() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=1,
        policy_mode="regret2",
        regret2_loss_semantics="continuous_prefix_v1",
    )
    engine = coordinator.regret2_engine
    assert engine is not None
    first = _offload_key(20)
    second = _offload_key(21)
    gap = _offload_key(22)
    retained = _offload_key(23)
    coordinator.touch((first, second, gap))
    plans = (
        _plan(
            "lru",
            (coordinator.content_id(gap), None, "recompute", 1.0),
        ),
        _plan(
            "reuse_prefix",
            (coordinator.content_id(retained), None, "recompute", 1.0),
        ),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)

    coordinator.stage_hits("feedback", ((0, first), (1, second)))
    coordinator.stage_new_blocks("feedback", ((2, gap),))
    coordinator.complete_access("feedback", 3)
    coordinator.finish_request("feedback")

    assert _continuous_budget(engine) == {
        "primary_tokens": 0.0,
        "recovery_cost": 0.0,
    }
    next_decision = engine.select("gpu", "next", plans)
    assert next_decision is not None
    assert next_decision.expert == "reuse_prefix"


def test_coordinator_recompute_feedback_uses_pre_rollover_epoch() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=1,
        policy_mode="regret2",
        regret2_loss_semantics="continuous_prefix_v1",
    )
    engine = coordinator.regret2_engine
    assert engine is not None
    seed_lru = _offload_key(24)
    seed_reuse = _offload_key(25)
    next_lru = _offload_key(26)
    recomputed_reuse = _offload_key(27)

    primed = (
        (0, seed_lru),
        (1, seed_reuse),
        (2, next_lru),
        (3, recomputed_reuse),
    )
    coordinator.stage_new_blocks("prime", primed)
    coordinator.complete_access("prime", len(primed))
    coordinator.finish_request("prime")

    def epoch(key: bytes) -> int:
        value = coordinator._content_epochs[coordinator.content_id(key)]
        assert value is not None
        return value

    seed_plans = (
        _plan(
            "lru",
            (
                coordinator.content_id(seed_lru),
                epoch(seed_lru),
                "cpu_primary",
                0.2,
            ),
        ),
        _plan(
            "reuse_prefix",
            (
                coordinator.content_id(seed_reuse),
                epoch(seed_reuse),
                "recompute",
                1.0,
            ),
        ),
    )
    first = _select_and_close(engine, "seed-action", seed_plans)
    assert first.expert == "lru"
    engine.finish_request("seed-action", commit_allowed=True)
    assert engine.observe_access(
        "seed-feedback",
        coordinator.content_id(seed_lru),
        source="cpu_primary",
        cost=0.2,
        epoch=epoch(seed_lru),
        access_tier="gpu",
        logical_position=0,
    ) == 1
    engine.finish_request(
        "seed-feedback",
        commit_allowed=True,
        reusable_prefix_blocks=1,
    )

    victim_epoch = epoch(recomputed_reuse)
    plans = (
        _plan(
            "lru",
            (
                coordinator.content_id(next_lru),
                epoch(next_lru),
                "recompute",
                1.0,
            ),
        ),
        _plan(
            "reuse_prefix",
            (
                coordinator.content_id(recomputed_reuse),
                victim_epoch,
                "recompute",
                1.0,
            ),
        ),
    )
    selected = _select_and_close(engine, "reuse-action", plans)
    assert selected.expert == "reuse_prefix"
    engine.finish_request("reuse-action", commit_allowed=True)

    censors_before = engine.state_summary()["censors"]["epoch_mismatch"]
    coordinator.stage_new_blocks("recompute", ((0, recomputed_reuse),))
    assert epoch(recomputed_reuse) != victim_epoch
    coordinator.complete_access("recompute", 1)
    coordinator.finish_request("recompute")

    summary = engine.state_summary()
    assert summary["censors"]["epoch_mismatch"] == censors_before
    assert summary["continuous_prefix_loss_tokens"] == 0.0
    assert _continuous_budget(engine) == {
        "primary_tokens": 0.0,
        "recovery_cost": 0.0,
    }
    assert "recompute" not in coordinator._recompute_feedback_epochs
    next_decision = engine.select("gpu", "next", plans)
    assert next_decision is not None
    assert next_decision.expert == "lru"


def test_coordinator_historical_reuse_scope_stops_at_first_gap() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=1,
        policy_mode="regret2",
        regret2_loss_semantics="continuous_prefix_v1",
    )
    engine = coordinator.regret2_engine
    assert engine is not None
    first = _offload_key(30)
    new_middle = _offload_key(31)
    gap = _offload_key(32)
    retained = _offload_key(33)
    coordinator.touch((first, gap))
    plans = (
        _plan(
            "lru",
            (coordinator.content_id(gap), None, "recompute", 1.0),
        ),
        _plan(
            "reuse_prefix",
            (coordinator.content_id(retained), None, "recompute", 1.0),
        ),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)

    coordinator.stage_hits("feedback", ((0, first), (1, new_middle)))
    coordinator.stage_new_blocks("feedback", ((2, gap),))
    coordinator.complete_access("feedback", 3)
    coordinator.finish_request("feedback")

    assert _continuous_budget(engine) == {
        "primary_tokens": 0.0,
        "recovery_cost": 0.0,
    }


def test_paired_advantage_same_action_candidates_match_split_feedback() -> None:
    def run(*, batched: bool) -> Regret2Engine:
        engine = Regret2Engine()
        plans = (
            _plan(
                "lru",
                (b"lru-first", 1, "cpu_primary", 0.4),
                (b"lru-second", 2, "cpu_primary", 0.8),
            ),
            _plan(
                "reuse_prefix",
                (b"reuse-first", 3, "recompute", 0.8),
                (b"reuse-second", 4, "recompute", 0.8),
            ),
        )
        _select_and_close(engine, "action", plans)
        engine.finish_request("action", commit_allowed=True)

        candidates = ((b"lru-first", 0.4, 1), (b"lru-second", 0.8, 2))
        feedback_groups = (
            (candidates,)
            if batched
            else tuple((candidate,) for candidate in candidates)
        )
        for index, group in enumerate(feedback_groups):
            request_id = f"feedback-{index}"
            for content_id, cost, epoch in group:
                assert engine.observe_access(
                    request_id,
                    content_id,
                    source="cpu_primary",
                    cost=cost,
                    epoch=epoch,
                ) == 1
            engine.finish_request(request_id, commit_allowed=True)
        return engine

    batched = run(batched=True).state_summary()["tiers"]["gpu"]
    split = run(batched=False).state_summary()["tiers"]["gpu"]

    assert batched["paired_advantage_budget"] == pytest.approx(
        {_BASE_V2: 0.6}
    )
    assert batched["paired_advantage_budget"] == pytest.approx(
        split["paired_advantage_budget"]
    )
    assert batched["paired_advantage_updates"] == {_BASE_V2: 1}
    assert batched["paired_advantage_updates"] == split[
        "paired_advantage_updates"
    ]


def test_shadow_feedback_interleaving_preserves_live_base_action_clock() -> None:
    def apply_base_action(
        engine: Regret2Engine,
        name: str,
        cost: float,
        epoch: int,
    ) -> None:
        plans = (
            _plan(
                "lru",
                (f"{name}-lru".encode(), epoch, "cpu_primary", cost),
            ),
            _plan(
                "reuse_prefix",
                (f"{name}-reuse".encode(), epoch + 2, "recompute", 0.8),
            ),
        )
        _select_and_close(engine, f"{name}-action", plans)
        engine.finish_request(f"{name}-action", commit_allowed=True)

    reference = Regret2Engine(
        experts=_THREE_EXPERTS,
        loss_semantics="physical_hit_cost_v3",
    )
    interleaved = Regret2Engine(
        experts=_THREE_EXPERTS,
        loss_semantics="physical_hit_cost_v3",
    )
    for engine in (reference, interleaved):
        apply_base_action(engine, "first", 0.4, 1)

    shadow_live = (
        _plan("lru", (b"shadow-live-lru", 5, "cpu_primary", 0.2)),
        _plan(
            "reuse_prefix",
            (b"shadow-live-reuse", 6, "recompute", 0.8),
        ),
    )
    shadow_plans = shadow_live + (
        _plan(
            "expected_recovery_cost",
            (b"shadow-third", 7, "cpu_primary", 0.1),
        ),
    )
    shadow = interleaved.select(
        "gpu",
        "shadow-action",
        shadow_live,
        erc_shadow_plans=shadow_plans,
    )
    assert shadow is not None
    assert interleaved.close_applied(
        shadow.token,
        shadow.plan.logical_content_ids,
        shadow.plan.release_units,
    )
    interleaved.finish_request("shadow-action", commit_allowed=True)

    for engine in (reference, interleaved):
        apply_base_action(engine, "second", 0.8, 2)

    for engine in (reference, interleaved):
        assert engine.observe_access(
            "second-feedback",
            b"second-lru",
            source="cpu_primary",
            cost=0.8,
            epoch=2,
        ) == 1
        engine.finish_request("second-feedback", commit_allowed=True)

    assert interleaved.observe_access(
        "shadow-feedback",
        b"shadow-third",
        source="cpu_primary",
        cost=0.1,
        epoch=7,
        access_tier="gpu",
    ) == 1
    interleaved.finish_request("shadow-feedback", commit_allowed=True)

    for engine in (reference, interleaved):
        assert engine.observe_access(
            "first-feedback",
            b"first-lru",
            source="cpu_primary",
            cost=0.4,
            epoch=1,
        ) == 1
        engine.finish_request("first-feedback", commit_allowed=True)

    reference_tier = reference.state_summary()["tiers"]["gpu"]
    interleaved_tier = interleaved.state_summary()["tiers"]["gpu"]
    assert interleaved_tier["paired_advantage_budget"][_BASE_V2] == (
        pytest.approx(reference_tier["paired_advantage_budget"][_BASE_V2])
    )
    assert interleaved_tier["paired_advantage_updates"][_BASE_V2] == 2


def test_third_expert_uses_only_budget_relative_to_selected_base() -> None:
    engine = Regret2Engine(experts=_THREE_EXPERTS)
    plans = (
        _plan("lru", (b"lru", 1, "cpu_primary", 0.2)),
        _plan("reuse_prefix", (b"reuse", 2, "recompute", 0.8)),
        _plan(
            "expected_recovery_cost",
            (b"recovery", 3, "cpu_primary", 0.1),
        ),
    )
    budgets = engine._paired_advantages["gpu"]
    budgets.update(
        {
            _BASE_V2: 20.0,
            _THIRD_ACTIVE_LRU: 100.0,
            _THIRD_ACTIVE_REUSE: 1.0,
        }
    )
    reuse = engine.select("gpu", "third-reuse", plans)
    assert reuse is not None and reuse.expert == "reuse_prefix"
    assert engine.discard(reuse.token)

    budgets[_THIRD_ACTIVE_REUSE] = 1.1
    ahead = engine.select("gpu", "third-ahead", plans)
    assert ahead is not None and ahead.expert == "expected_recovery_cost"
    assert engine.discard(ahead.token)

    budgets.update({_BASE_V2: 0.0, _THIRD_ACTIVE_LRU: 1.0})
    exact = engine.select("gpu", "third-exact", plans)
    assert exact is not None and exact.expert == "lru"

    assert engine.discard(exact.token)
    budgets[_THIRD_ACTIVE_LRU] = 1.1
    lru_takeover = engine.select("gpu", "third-over-lru", plans)
    assert lru_takeover is not None
    assert lru_takeover.expert == "expected_recovery_cost"


def test_third_expert_can_take_over_lru_base_without_mutation() -> None:
    engine = Regret2Engine(experts=_THREE_EXPERTS)
    budgets = engine._paired_advantages["gpu"]
    budgets.update(
        {
            _BASE_V2: 1.0,
            _THIRD_ACTIVE_LRU: 1.1,
            _THIRD_ACTIVE_REUSE: 0.0,
        }
    )
    before = dict(budgets)

    assert engine.third_expert_can_take_over("gpu")
    assert budgets == before


def test_third_expert_can_take_over_reuse_base() -> None:
    engine = Regret2Engine(experts=_THREE_EXPERTS)
    engine._paired_advantages["cpu"].update(
        {
            _BASE_V2: 1.1,
            _THIRD_ACTIVE_LRU: 100.0,
            _THIRD_ACTIVE_REUSE: 1.1,
        }
    )

    assert engine.third_expert_can_take_over("cpu")


def test_expected_recovery_takeover_threshold_is_strict() -> None:
    engine = Regret2Engine(experts=_THREE_EXPERTS)
    budgets = engine._paired_advantages["ssd"]
    budgets[_THIRD_ACTIVE_LRU] = 1.0
    assert not engine.third_expert_can_take_over("ssd")

    budgets[_THIRD_ACTIVE_LRU] = 1.000001
    assert engine.third_expert_can_take_over("ssd")


def test_reuse_takeover_uses_signed_advantage_without_extra_threshold() -> None:
    engine = Regret2Engine()
    plans = (
        _plan("lru", (b"signed-lru", 1, "cpu_primary", 0.2)),
        _plan("reuse_prefix", (b"signed-reuse", 2, "recompute", 0.8)),
    )
    engine._paired_advantages["cpu"][_BASE_V2] = 0.0
    tie = engine.select("cpu", "signed-tie", plans)
    assert tie is not None and tie.expert == "lru"
    assert engine.discard(tie.token)

    engine._paired_advantages["cpu"][_BASE_V2] = 0.000001
    reuse = engine.select("cpu", "signed-positive", plans)
    assert reuse is not None and reuse.expert == "reuse_prefix"


def test_third_takeover_uses_the_configured_expert_name() -> None:
    generic = Regret2Engine(experts=("lru", "reuse_prefix", "other"))
    generic._paired_advantages["gpu"][_THIRD_ACTIVE_LRU] = 1.1

    assert generic.third_expert_can_take_over("gpu")
    assert not Regret2Engine().third_expert_can_take_over("gpu")
    assert not Regret2Engine(
        selection_semantics="legacy_v1"
    ).third_expert_can_take_over("gpu")


def test_reordered_named_roster_uses_the_same_paired_budget() -> None:
    canonical = Regret2Engine(experts=_THREE_EXPERTS)
    reordered = Regret2Engine(
        experts=("expected_recovery_cost", "reuse_prefix", "lru")
    )
    plans = (
        _plan("reuse_prefix", (b"reuse", 2, "recompute", 0.8)),
        _plan("lru", (b"lru", 1, "cpu_primary", 0.2)),
        _plan(
            "expected_recovery_cost",
            (b"recovery", 3, "cpu_primary", 0.1),
        ),
    )
    for index, engine in enumerate((canonical, reordered)):
        engine._paired_advantages["gpu"].update(
            {_BASE_V2: 1.5, _THIRD_ACTIVE_REUSE: 0.5}
        )
        decision = engine.select("gpu", f"reordered-{index}", plans)
        assert decision is not None and decision.expert == "reuse_prefix"


def test_named_two_expert_subsets_use_paired_only_with_lru() -> None:
    engine = Regret2Engine(experts=_THREE_EXPERTS)
    plans = {
        "lru": _plan("lru", (b"lru", 1, "cpu_primary", 0.2)),
        "reuse_prefix": _plan(
            "reuse_prefix", (b"reuse", 2, "recompute", 0.8)
        ),
        "expected_recovery_cost": _plan(
            "expected_recovery_cost",
            (b"recovery", 3, "cpu_primary", 0.1),
        ),
    }
    engine._paired_advantages["gpu"].update(
        {_BASE_V2: 2.0, _THIRD_ACTIVE_LRU: 3.0, _THIRD_ACTIVE_REUSE: 3.0}
    )

    lru_reuse = engine.select(
        "gpu", "lru-reuse", (plans["lru"], plans["reuse_prefix"])
    )
    lru_erc = engine.select(
        "gpu",
        "lru-erc",
        (plans["lru"], plans["expected_recovery_cost"]),
    )
    no_lru_first = engine.select(
        "gpu",
        "no-lru-first",
        (plans["reuse_prefix"], plans["expected_recovery_cost"]),
    )
    no_lru_second = engine.select(
        "gpu",
        "no-lru-second",
        (plans["expected_recovery_cost"], plans["reuse_prefix"]),
    )

    assert lru_reuse is not None and lru_reuse.expert == "reuse_prefix"
    assert lru_erc is not None and lru_erc.expert == "expected_recovery_cost"
    assert no_lru_first is not None and no_lru_first.expert == "reuse_prefix"
    assert no_lru_second is not None
    assert no_lru_second.expert == "expected_recovery_cost"
    assert all(
        decision.expert in {plan.expert for plan in subset}
        for decision, subset in (
            (lru_reuse, (plans["lru"], plans["reuse_prefix"])),
            (lru_erc, (plans["lru"], plans["expected_recovery_cost"])),
            (
                no_lru_first,
                (plans["reuse_prefix"], plans["expected_recovery_cost"]),
            ),
            (
                no_lru_second,
                (plans["expected_recovery_cost"], plans["reuse_prefix"]),
            ),
        )
    )


def test_no_lru_subset_is_named_roster_order_independent() -> None:
    plans = (
        _plan("reuse_prefix", (b"reuse", 2, "recompute", 0.8)),
        _plan(
            "expected_recovery_cost",
            (b"recovery", 3, "cpu_primary", 0.1),
        ),
    )
    canonical = Regret2Engine(experts=_THREE_EXPERTS)
    reordered = Regret2Engine(experts=tuple(reversed(_THREE_EXPERTS)))

    canonical_decision = canonical.select("gpu", "canonical", plans)
    reordered_decision = reordered.select("gpu", "reordered", plans)

    assert canonical_decision is not None
    assert reordered_decision is not None
    assert canonical_decision.expert == reordered_decision.expert
    assert canonical_decision.expert == "reuse_prefix"


def test_third_expert_prior_penalizes_only_effective_weight() -> None:
    assert Regret2Engine(experts=_THREE_EXPERTS).state_summary() == (
        Regret2Engine(
            experts=_THREE_EXPERTS, third_expert_prior=0.0
        ).state_summary()
    )
    engine = Regret2Engine(experts=_THREE_EXPERTS, third_expert_prior=4.5)

    summary = engine.state_summary()
    tier = summary["tiers"]["gpu"]

    assert summary["third_expert_prior"] == pytest.approx(4.5)
    assert tier["scores_by_expert"] == dict.fromkeys(_THREE_EXPERTS, 0.0)
    assert tier["weights_by_expert"] == pytest.approx(
        {
            "lru": 1.0,
            "reuse_prefix": 1.0,
            "expected_recovery_cost": math.exp(-2.25),
        }
    )
    assert tier["third_expert_effective_penalty"] == pytest.approx(4.5)
    assert tier["clean_feedback_counts_by_expert"] == dict.fromkeys(
        _THREE_EXPERTS, 0
    )

    two_expert = Regret2Engine(third_expert_prior=4.5).state_summary()
    assert two_expert["tiers"]["gpu"]["weights"] == (1.0, 1.0)
    assert two_expert["tiers"]["gpu"][
        "third_expert_effective_penalty"
    ] == 0.0


def test_unselected_third_expert_learns_once_per_clean_request_tier() -> None:
    engine = Regret2Engine(experts=_THREE_EXPERTS, third_expert_prior=4.5)
    plans = (
        _plan(
            "lru",
            (b"lru-a", 1, "cpu_primary", 0.2),
            (b"lru-b", 2, "cpu_primary", 0.2),
        ),
        _plan(
            "reuse_prefix",
            (b"reuse-a", 3, "recompute", 0.8),
            (b"reuse-b", 4, "recompute", 0.8),
        ),
        _plan(
            "expected_recovery_cost",
            (b"recovery-a", 5, "recompute", 0.6),
            (b"recovery-b", 6, "recompute", 0.6),
        ),
    )
    initial_weight = engine.state_summary()["tiers"]["gpu"][
        "weights_by_expert"
    ]["expected_recovery_cost"]
    decision = _select_and_close(engine, "action", plans)
    assert decision.expert == "lru"
    engine.finish_request("action", commit_allowed=True)
    assert engine.observe_access(
        "feedback", b"lru-a", source="cpu_primary", cost=0.0, epoch=1
    ) == 1
    assert engine.observe_access(
        "feedback", b"lru-b", source="cpu_primary", cost=0.0, epoch=2
    ) == 1
    assert engine.finish_request(
        "feedback", commit_allowed=True
    ).feedback_updates == 1

    tier = engine.state_summary()["tiers"]["gpu"]
    assert tier["scores_by_expert"] == dict.fromkeys(_THREE_EXPERTS, 0.0)
    assert tier["clean_feedback_counts_by_expert"] == dict.fromkeys(
        _THREE_EXPERTS, 1
    )
    assert tier["third_expert_effective_penalty"] == pytest.approx(
        4.5 * (63.0 / 64.0)
    )
    assert tier["weights_by_expert"]["expected_recovery_cost"] > initial_weight


def test_aborted_censored_and_absent_third_expert_feedback_do_not_count() -> None:
    all_plans = (
        _plan("lru", (b"abort-lru", 1, "cpu_primary", 0.2)),
        _plan("reuse_prefix", (b"abort-reuse", 2, "recompute", 0.8)),
        _plan(
            "expected_recovery_cost",
            (b"abort-recovery", 3, "recompute", 0.6),
        ),
    )
    aborted = Regret2Engine(experts=_THREE_EXPERTS, third_expert_prior=4.5)
    decision = _select_and_close(aborted, "abort-action", all_plans)
    aborted.finish_request("abort-action", commit_allowed=True)
    assert aborted.observe_access(
        "aborted-feedback",
        decision.plan.logical_content_ids[0],
        source="cpu_primary",
        cost=0.0,
        epoch=1,
    ) == 1
    aborted.finish_request("aborted-feedback", commit_allowed=False)
    aborted_tier = aborted.state_summary()["tiers"]["gpu"]
    assert aborted_tier["clean_feedback_counts"] == (0, 0, 0)
    assert aborted_tier["paired_advantage_budget"] == {
        _BASE_V2: 0.0,
        _THIRD_ACTIVE_LRU: -4.5,
        _THIRD_ACTIVE_REUSE: -4.5,
    }

    censored = Regret2Engine(experts=_THREE_EXPERTS, third_expert_prior=4.5)
    decision = _select_and_close(censored, "censor-action", all_plans)
    censored.finish_request("censor-action", commit_allowed=True)
    assert censored.observe_access(
        "censored-feedback",
        decision.plan.logical_content_ids[0],
        source="cpu_primary",
        cost=None,
        epoch=1,
    ) == 0
    censored.finish_request("censored-feedback", commit_allowed=True)
    censored_tier = censored.state_summary()["tiers"]["gpu"]
    assert censored_tier["clean_feedback_counts"] == (0, 0, 0)
    assert censored_tier["paired_advantage_updates"] == {
        _BASE_V2: 0,
        _THIRD_ACTIVE_LRU: 0,
        _THIRD_ACTIVE_REUSE: 0,
    }

    absent = Regret2Engine(experts=_THREE_EXPERTS, third_expert_prior=4.5)
    pair = all_plans[:2]
    decision = _select_and_close(absent, "pair-action", pair)
    absent.finish_request("pair-action", commit_allowed=True)
    assert absent.observe_access(
        "pair-feedback",
        decision.plan.logical_content_ids[0],
        source="cpu_primary",
        cost=0.0,
        epoch=1,
    ) == 1
    absent.finish_request("pair-feedback", commit_allowed=True)
    assert absent.state_summary()["tiers"]["gpu"][
        "clean_feedback_counts_by_expert"
    ] == {
        "lru": 1,
        "reuse_prefix": 1,
        "expected_recovery_cost": 0,
    }
    absent_budgets = absent.state_summary()["tiers"]["gpu"][
        "paired_advantage_budget"
    ]
    assert absent_budgets[_THIRD_ACTIVE_LRU] == -4.5
    assert absent_budgets[_THIRD_ACTIVE_REUSE] == -4.5


def test_reset_preserves_third_expert_prior_and_clears_feedback_counts() -> None:
    engine = Regret2Engine(experts=_THREE_EXPERTS, third_expert_prior=4.5)
    plans = (
        _plan("lru", (b"reset-lru", 1, "cpu_primary", 0.2)),
        _plan("reuse_prefix", (b"reset-reuse", 2, "recompute", 0.8)),
        _plan(
            "expected_recovery_cost",
            (b"reset-recovery", 3, "recompute", 0.6),
        ),
    )
    decision = _select_and_close(engine, "reset-action", plans)
    engine.finish_request("reset-action", commit_allowed=True)
    engine.observe_access(
        "reset-feedback",
        decision.plan.logical_content_ids[0],
        source="cpu_primary",
        cost=0.0,
        epoch=1,
    )
    engine.finish_request("reset-feedback", commit_allowed=True)

    engine.reset()

    summary = engine.state_summary()
    assert summary["third_expert_prior"] == pytest.approx(4.5)
    assert summary["tiers"]["gpu"]["clean_feedback_counts"] == (0, 0, 0)
    assert summary["tiers"]["gpu"][
        "third_expert_effective_penalty"
    ] == pytest.approx(4.5)
    assert summary["tiers"]["gpu"]["paired_advantage_budget"] == {
        _BASE_V2: 0.0,
        _THIRD_ACTIVE_LRU: -4.5,
        _THIRD_ACTIVE_REUSE: -4.5,
    }


def test_feedback_does_not_decay_an_expert_absent_from_the_action() -> None:
    engine = Regret2Engine(experts=_THREE_EXPERTS)
    first = (
        _plan("lru", (b"first-chosen", 1, "cpu_primary", 0.2)),
        _plan("reuse_prefix", (b"reuse-loss", 2, "recompute", 0.8)),
    )
    _select_and_close(engine, "first-action", first)
    engine.finish_request("first-action", commit_allowed=True)
    assert engine.observe_access(
        "first-feedback",
        b"reuse-loss",
        source="gpu",
        cost=0.0,
        epoch=2,
    ) == 1
    engine.finish_request("first-feedback", commit_allowed=True)
    before = engine.state_summary()["tiers"]["gpu"]["scores_by_expert"]
    assert before == pytest.approx(
        {
            "lru": 0.0,
            "reuse_prefix": -0.8,
            "expected_recovery_cost": 0.0,
        }
    )

    second = (
        _plan("lru", (b"second-chosen", 3, "cpu_primary", 0.2)),
        _plan(
            "expected_recovery_cost",
            (b"recovery-other", 4, "recompute", 0.6),
        ),
    )
    _select_and_close(engine, "second-action", second)
    engine.finish_request("second-action", commit_allowed=True)
    assert engine.observe_access(
        "second-feedback",
        b"second-chosen",
        source="cpu_primary",
        cost=0.4,
        epoch=3,
    ) == 1
    engine.finish_request("second-feedback", commit_allowed=True)

    after = engine.state_summary()["tiers"]["gpu"]["scores_by_expert"]
    assert after == pytest.approx(
        {
            "lru": -0.4,
            "reuse_prefix": -0.8,
            "expected_recovery_cost": 0.0,
        }
    )


def test_reset_preserves_three_expert_roster_and_named_summary_fields() -> None:
    engine = Regret2Engine(experts=_THREE_EXPERTS)
    pending = (
        _plan("lru", (b"lru", 1, "cpu_primary", 0.2)),
        _plan(
            "expected_recovery_cost",
            (b"recovery", 2, "recompute", 0.8),
        ),
    )
    assert engine.select("gpu", "pending", pending) is not None

    engine.reset()

    summary = engine.state_summary()
    tier = summary["tiers"]["gpu"]
    assert summary["experts"] == _THREE_EXPERTS
    assert summary["online_roster"] == _THREE_EXPERTS
    assert summary["experts_by_tier"] == dict.fromkeys(
        ("gpu", "cpu", "ssd"), _THREE_EXPERTS
    )
    assert tier["scores_by_expert"] == dict.fromkeys(_THREE_EXPERTS, 0.0)
    assert tier["weights_by_expert"] == dict.fromkeys(_THREE_EXPERTS, 1.0)
    assert tier["currents_by_expert"] == dict.fromkeys(_THREE_EXPERTS, 0.0)
    assert tier["selections_by_expert"] == dict.fromkeys(_THREE_EXPERTS, 0)
    assert summary["reset_censors"] == 1

    post_reset = engine.select(
        "gpu",
        "post-reset",
        (
            pending[1],
            _plan("reuse_prefix", (b"reuse", 3, "recompute", 0.7)),
            pending[0],
        ),
    )
    assert post_reset is not None
    assert post_reset.expert == "lru"


@pytest.mark.parametrize("selection_semantics", ("legacy_v1", "legacy_only"))
def test_three_expert_roster_is_v2_only(selection_semantics: str) -> None:
    with pytest.raises(ValueError, match="require v2"):
        Regret2Engine(
            selection_semantics=selection_semantics,
            experts=_THREE_EXPERTS,
        )


@pytest.mark.parametrize(
    "experts",
    (
        ("lru",),
        ("lru", "lru"),
        ("lru", "reuse_prefix", "expected_recovery_cost", "fourth"),
    ),
)
def test_online_roster_requires_two_or_three_unique_names(experts) -> None:
    with pytest.raises(ValueError, match="two or three unique names"):
        Regret2Engine(experts=experts)


def test_online_roster_rejects_a_bare_string() -> None:
    with pytest.raises(TypeError, match="collection of expert names"):
        Regret2Engine(experts="lru")


def test_action_participants_must_be_unique_roster_members() -> None:
    engine = Regret2Engine(experts=_THREE_EXPERTS)
    lru = _plan("lru", (b"lru", 1, "cpu_primary", 0.2))

    assert engine.select("gpu", "one", (lru,)) is None
    assert engine.select("gpu", "duplicate", (lru, lru)) is None
    assert engine.select(
        "gpu",
        "unknown",
        (lru, _plan("unknown", (b"unknown", 2, "recompute", 0.8))),
    ) is None
    assert engine.state_summary()["arbitrations"] == 0


def test_legacy_v1_selection_uses_legacy_scores_and_scheduler_state() -> None:
    engine = Regret2Engine(selection_semantics="legacy_v1")
    plans = (
        _plan("lru", (b"chosen", 1, "cpu_primary", 0.0)),
        _plan("reuse_prefix", (b"other", 2, "recompute", 0.0)),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)
    assert engine.observe_access(
        "feedback", b"chosen", source="cpu_primary", cost=0.0, epoch=1
    ) == 1
    engine.finish_request("feedback", commit_allowed=True)

    second = engine.select("gpu", "second", plans)
    assert second is not None
    assert engine.discard(second.token)
    third = engine.select("gpu", "third", plans)
    assert third is not None

    summary = engine.state_summary()
    selection = summary["selection_tiers"]["gpu"]
    shadow = summary["feedback_tiers"]["gpu"]
    assert third.expert == "reuse_prefix"
    assert selection["scores"] == (-1.0, 0.0)
    assert selection["weights"] == pytest.approx((math.exp(-0.5), 1.0))
    assert selection["selections"] == (1, 2)
    assert shadow["scores"] == (0.0, 0.0)
    assert shadow["weights"] == (1.0, 1.0)
    assert shadow["selections"] == (0, 0)


@pytest.mark.parametrize("clean_order", ("action_first", "feedback_first"))
def test_legacy_v1_complete_access_stages_distinct_selection_and_v2_losses(
    clean_order: str,
) -> None:
    engine = Regret2Engine(selection_semantics="legacy_v1")
    plans = (
        _plan(
            "lru",
            (b"chosen", 1, "cpu_primary", 0.2),
            (b"chosen-peer", 2, "cpu_primary", 0.2),
        ),
        _plan(
            "reuse_prefix",
            (b"other", 3, "recompute", 0.8),
            (b"other-peer", 4, "recompute", 0.8),
        ),
    )
    _select_and_close(engine, "action", plans)
    if clean_order == "action_first":
        engine.finish_request("action", commit_allowed=True)
    assert engine.observe_access(
        "feedback", b"chosen", source="cpu_primary", cost=0.2, epoch=1
    ) == 1
    feedback = engine.finish_request("feedback", commit_allowed=True)
    if clean_order == "feedback_first":
        assert feedback.feedback_updates == 0
        assert engine.finish_request(
            "action", commit_allowed=True
        ).feedback_updates == 1
    else:
        assert feedback.feedback_updates == 1

    summary = engine.state_summary()
    assert summary["selection_semantics"] == "legacy_v1"
    assert summary["tiers"] == summary["selection_tiers"]
    expected_legacy = -0.5
    if clean_order == "feedback_first":
        expected_legacy *= engine.decay
    assert summary["selection_tiers"]["gpu"]["scores"] == (
        expected_legacy,
        0.0,
    )
    assert summary["feedback_tiers"]["gpu"]["scores"] == pytest.approx(
        (-0.1, 0.0)
    )
    assert summary["attribution_modes"]["factual"] == 1


def test_legacy_v1_aggregates_one_request_tier_before_decay() -> None:
    engine = Regret2Engine(selection_semantics="legacy_v1")
    plans = (
        _plan(
            "lru",
            (b"chosen-1", 1, "cpu_primary", 0.2),
            (b"chosen-2", 2, "cpu_primary", 0.2),
        ),
        _plan(
            "reuse_prefix",
            (b"other-1", 3, "recompute", 0.8),
            (b"other-2", 4, "recompute", 0.8),
        ),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)
    for content, epoch in ((b"chosen-1", 1), (b"chosen-2", 2)):
        assert engine.observe_access(
            "feedback",
            content,
            source="cpu_primary",
            cost=0.2,
            epoch=epoch,
        ) == 1
    assert engine.finish_request(
        "feedback", commit_allowed=True
    ).feedback_updates == 1

    summary = engine.state_summary()
    assert summary["selection_tiers"]["gpu"]["scores"] == (-1.0, 0.0)
    assert summary["selection_tiers"]["gpu"]["feedback_updates"] == 1
    assert summary["feedback_tiers"]["gpu"]["scores"] == pytest.approx(
        (-0.2, 0.0)
    )
    assert summary["feedback_tiers"]["gpu"]["feedback_updates"] == 1


def test_legacy_v1_keeps_early_clean_feedback_requests_distinct() -> None:
    engine = Regret2Engine(selection_semantics="legacy_v1")
    plans = (
        _plan(
            "lru",
            (b"chosen-1", 1, "cpu_primary", 0.2),
            (b"chosen-2", 2, "cpu_primary", 0.2),
        ),
        _plan(
            "reuse_prefix",
            (b"other-1", 3, "recompute", 0.8),
            (b"other-2", 4, "recompute", 0.8),
        ),
    )
    _select_and_close(engine, "action", plans)
    for request_id, content, epoch in (
        ("feedback-1", b"chosen-1", 1),
        ("feedback-2", b"chosen-2", 2),
    ):
        engine.observe_access(
            request_id,
            content,
            source="cpu_primary",
            cost=0.2,
            epoch=epoch,
        )
        assert engine.finish_request(
            request_id, commit_allowed=True
        ).feedback_updates == 0

    assert engine.finish_request(
        "action", commit_allowed=True
    ).feedback_updates == 2
    summary = engine.state_summary()
    before_empty = (-0.5 * engine.decay - 0.5) * engine.decay
    assert summary["selection_tiers"]["gpu"]["scores"] == pytest.approx(
        (before_empty, 0.0)
    )
    assert summary["selection_tiers"]["gpu"]["feedback_updates"] == 2

    engine.finish_request("empty", commit_allowed=True)
    decayed = engine.state_summary()["selection_tiers"]["gpu"]
    assert decayed["scores"] == pytest.approx(
        (before_empty * engine.decay, 0.0)
    )
    assert decayed["feedback_updates"] == 2


@pytest.mark.parametrize("abort_side", ("action", "feedback"))
def test_legacy_v1_abort_discards_selection_and_shadow_losses(
    abort_side: str,
) -> None:
    engine = Regret2Engine(selection_semantics="legacy_v1")
    plans = (
        _plan("lru", (b"chosen", 1, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"other", 2, "recompute", 0.9)),
    )
    _select_and_close(engine, "action", plans)
    if abort_side == "feedback":
        engine.finish_request("action", commit_allowed=True)

    assert engine.observe_access(
        "feedback", b"chosen", source="cpu_primary", cost=0.25, epoch=1
    ) == 1
    if abort_side == "action":
        assert engine.finish_request(
            "feedback", commit_allowed=True
        ).feedback_updates == 0
        engine.finish_request("action", commit_allowed=False)
    else:
        engine.finish_request("feedback", commit_allowed=False)

    summary = engine.state_summary()
    assert summary["selection_tiers"]["gpu"]["scores"] == (0.0, 0.0)
    assert summary["feedback_tiers"]["gpu"]["scores"] == (0.0, 0.0)
    assert summary["attribution_events"] == 0


def test_default_selection_semantics_remains_v2() -> None:
    engine = Regret2Engine()
    plans = (
        _plan("lru", (b"chosen", 1, "cpu_primary", 0.4)),
        _plan("reuse_prefix", (b"other", 2, "recompute", 0.9)),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)
    engine.observe_access(
        "feedback", b"chosen", source="cpu_primary", cost=0.25, epoch=1
    )
    engine.finish_request("feedback", commit_allowed=True)

    summary = engine.state_summary()
    assert summary["selection_semantics"] == "v2"
    assert summary["tiers"] == summary["selection_tiers"]
    assert summary["selection_tiers"] == summary["feedback_tiers"]
    assert summary["tiers"]["gpu"]["scores"] == pytest.approx((-0.25, 0.0))


def test_legacy_only_commits_legacy_feedback_without_v2_shadow() -> None:
    engine = Regret2Engine(selection_semantics="legacy_only")
    plans = (
        _plan("lru", (b"chosen", 1, "cpu_primary", 0.2)),
        _plan("reuse_prefix", (b"other", 2, "recompute", 0.8)),
    )
    _select_and_close(engine, "action", plans)
    engine.finish_request("action", commit_allowed=True)
    assert engine.observe_recall(
        "feedback", b"chosen", source="cpu_primary"
    ) == 1
    engine.finish_request("feedback", commit_allowed=True)

    summary = engine.state_summary()
    assert not engine.cost_feedback_enabled
    assert summary["selection_tiers"]["gpu"]["scores"] == (-1.0, 0.0)
    assert summary["feedback_tiers"]["gpu"]["scores"] == (0.0, 0.0)
    assert summary["attribution_modes"]["legacy"] == 1


def test_legacy_only_does_not_publish_candidates_before_action_clean() -> None:
    engine = Regret2Engine(selection_semantics="legacy_only")
    plans = (
        _plan("lru", (b"chosen", 1, "cpu_primary", 0.2)),
        _plan("reuse_prefix", (b"other", 2, "recompute", 0.8)),
    )
    _select_and_close(engine, "action", plans)

    assert not engine.tracks(b"chosen")
    assert engine.observe_recall(
        "feedback", b"chosen", source="cpu_primary"
    ) == 0
    committed = engine.finish_request("action", commit_allowed=True)
    assert committed.published_decisions == 1
    assert engine.tracks(b"chosen")

    assert engine.observe_recall(
        "feedback", b"chosen", source="cpu_primary"
    ) == 1
    assert engine.finish_request(
        "feedback", commit_allowed=True
    ).feedback_updates == 1


def test_legacy_only_trains_all_same_tier_candidate_refs() -> None:
    engine = Regret2Engine(selection_semantics="legacy_only")
    for index in range(2):
        plans = (
            _plan(
                "lru",
                (b"shared", index * 4 + 1, "cpu_primary", 0.2),
                (f"lru-{index}".encode(), index * 4 + 2, "cpu_primary", 0.2),
            ),
            _plan(
                "reuse_prefix",
                (b"shared", index * 4 + 1, "cpu_primary", 0.2),
                (
                    f"reuse-{index}".encode(),
                    index * 4 + 3,
                    "recompute",
                    0.8,
                ),
            ),
        )
        _select_and_close(engine, f"action-{index}", plans)
        engine.finish_request(f"action-{index}", commit_allowed=True)

    assert engine.observe_recall(
        "feedback", b"shared", source="cpu_primary"
    ) == 4
    assert engine.finish_request(
        "feedback", commit_allowed=True
    ).feedback_updates == 1

    tier = engine.state_summary()["selection_tiers"]["gpu"]
    assert tier["scores"] == (-1.0, -1.0)
    assert tier["feedback_updates"] == 1


def test_legacy_only_empty_clean_request_decays_every_tier_once() -> None:
    engine = Regret2Engine(selection_semantics="legacy_only")
    for tier, source in (
        ("gpu", "cpu_primary"),
        ("cpu", "ssd_promotion"),
        ("ssd", "recompute"),
    ):
        plans = (
            _plan("lru", (f"{tier}-chosen".encode(), 1, source, 0.2)),
            _plan("reuse_prefix", (f"{tier}-other".encode(), 2, source, 0.8)),
        )
        _select_and_close(engine, f"{tier}-action", plans, tier=tier)
        engine.finish_request(f"{tier}-action", commit_allowed=True)
        assert engine.observe_recall(
            "feedback", f"{tier}-chosen".encode(), source=source
        ) == 1

    assert engine.finish_request(
        "feedback", commit_allowed=True
    ).feedback_updates == 3
    before = engine.state_summary()["selection_tiers"]
    assert all(state["scores"] == (-1.0, 0.0) for state in before.values())

    assert engine.finish_request("empty", commit_allowed=True).feedback_updates == 0
    after = engine.state_summary()["selection_tiers"]
    for state in after.values():
        assert state["scores"] == (-engine.decay, 0.0)
        assert state["feedback_updates"] == 1


@pytest.mark.parametrize("abort_side", ("action", "feedback"))
def test_legacy_only_abort_neither_publishes_nor_trains(abort_side: str) -> None:
    engine = Regret2Engine(selection_semantics="legacy_only")
    plans = (
        _plan("lru", (b"chosen", 1, "cpu_primary", 0.2)),
        _plan("reuse_prefix", (b"other", 2, "recompute", 0.8)),
    )
    _select_and_close(engine, "action", plans)

    if abort_side == "action":
        aborted = engine.finish_request("action", commit_allowed=False)
        assert aborted.published_decisions == 0
        assert not engine.tracks(b"chosen")
        assert engine.observe_recall(
            "feedback", b"chosen", source="cpu_primary"
        ) == 0
    else:
        engine.finish_request("action", commit_allowed=True)
        assert engine.observe_recall(
            "feedback", b"chosen", source="cpu_primary"
        ) == 1
        engine.finish_request("feedback", commit_allowed=False)
        assert engine.observe_recall(
            "later-feedback", b"chosen", source="cpu_primary"
        ) == 0

    summary = engine.state_summary()
    assert summary["selection_tiers"]["gpu"]["scores"] == (0.0, 0.0)
    assert summary["attribution_events"] == 0
