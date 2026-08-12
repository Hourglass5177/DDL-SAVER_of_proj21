from __future__ import annotations

import json
import math

import pytest

from src.integration.vllm.offloading import policy as policy_module
from src.integration.vllm.offloading.policy import SAVERPolicyCoordinator
from src.runtime.native_runner import build_server_command, parse_args
from src.saver.engine.regret2 import Regret2Engine, Regret2Plan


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
    plans: tuple[Regret2Plan, Regret2Plan],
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


class _Metrics:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def record(self, event: str, **fields: object) -> None:
        self.events.append((event, fields))


def _offload_key(content: int, group: int = 0) -> bytes:
    return bytes([content]) * 16 + group.to_bytes(4, "big")


def _gpu_selection_coordinator(
    *,
    selection_semantics: str = "v2",
) -> tuple[SAVERPolicyCoordinator, _Metrics]:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        metrics=metrics,
        regret2_selection_semantics=selection_semantics,
    )
    coordinator._recompute_cost_us = 100.0
    coordinator._cpu_load_cost_us = 20.0
    coordinator._ssd_load_cost_us = 30.0
    return coordinator, metrics


def _seed_gpu_selection_state(
    coordinator: SAVERPolicyCoordinator,
    keys: tuple[bytes, ...],
    *,
    priorities: tuple[int, ...],
    copies: tuple[str, ...],
) -> None:
    for index in reversed(range(len(keys))):
        state = coordinator._state(keys[index])
        state.reuse_count = priorities[index]
        state.finished_owners = index % 2
        state.token_start = index * 16
        state.last_access_step = 100 - index
        state.cpu_resident = copies[index] == "cpu"
        state.ssd_resident = copies[index] == "ssd"
        coordinator._content_epochs[coordinator.content_id(keys[index])] = (
            10 + index
        )


def _capture_regret2_plans(
    coordinator: SAVERPolicyCoordinator,
) -> list[tuple[Regret2Plan, ...]]:
    engine = coordinator.regret2_engine
    assert engine is not None
    captured: list[tuple[Regret2Plan, ...]] = []
    original_select = engine.select

    def capture(tier, request_id, plans):
        captured.append(plans)
        return original_select(tier, request_id, plans)

    engine.select = capture
    return captured


@pytest.mark.parametrize(
    ("case", "selection_semantics", "priorities", "copies", "expected_reason"),
    (
        (
            "deterministic_reorder",
            "v2",
            (9, 8, 1, 2, 7),
            ("none", "cpu", "none", "ssd", "none"),
            "last_copy_duplicate_first",
        ),
        (
            "expert_disagreement",
            "v2",
            (9, 8, 1, 2, 7),
            ("cpu", "ssd", "cpu", "ssd", "none"),
            "regret2_expert",
        ),
        (
            "expert_agreement",
            "v2",
            (2, 1, 9, 8, 7),
            ("cpu", "ssd", "cpu", "ssd", "none"),
            "regret2_experts_agree",
        ),
        (
            "legacy",
            "legacy_only",
            (9, 8, 1, 2, 7),
            ("cpu", "ssd", "cpu", "ssd", "none"),
            "regret2_expert",
        ),
    ),
)
def test_single_group_gpu_fast_path_matches_generic_oracle(
    case: str,
    selection_semantics: str,
    priorities: tuple[int, ...],
    copies: tuple[str, ...],
    expected_reason: str,
) -> None:
    keys = tuple(_offload_key(content) for content in range(20, 25))
    fast, fast_metrics = _gpu_selection_coordinator(
        selection_semantics=selection_semantics
    )
    generic, generic_metrics = _gpu_selection_coordinator(
        selection_semantics=selection_semantics
    )
    for coordinator in (fast, generic):
        _seed_gpu_selection_state(
            coordinator,
            keys,
            priorities=priorities,
            copies=copies,
        )
        engine = coordinator.regret2_engine
        assert engine is not None
        engine._selection_tiers["gpu"].currents[:] = (-10.0, 10.0)

    fast_plans = _capture_regret2_plans(fast)
    generic_plans = _capture_regret2_plans(generic)
    fast_result = fast._select_single_group_gpu_regret2_eviction(
        keys,
        2,
        request_id=case,
    )
    generic_result = generic.select_regret2_eviction(
        keys,
        2,
        tier="gpu",
        request_id=case,
        preserve_last_copy=True,
    )

    assert fast_result == generic_result
    assert fast_result is not None
    assert fast_result[2] == expected_reason
    assert fast_plans == generic_plans
    assert list(fast._states) == list(generic._states)
    assert fast.regret2_engine is not None
    assert generic.regret2_engine is not None
    assert (
        fast.regret2_engine.state_summary()
        == generic.regret2_engine.state_summary()
    )
    assert fast_metrics.events == generic_metrics.events

    if case == "deterministic_reorder":
        assert fast_result == ((keys[1], keys[3]), None, expected_reason)
        assert not fast_plans
        assert list(fast._states) == list(reversed(keys))
    elif case == "expert_agreement":
        assert fast_result == (keys[:2], None, expected_reason)
        assert list(fast._states) == [keys[4], *keys[:4]]
        summary = fast.regret2_engine.state_summary()
        assert summary["arbitrations"] == 0
        assert summary["tiers"]["gpu"]["selections"] == (0, 0)
        assert not fast_metrics.events
    else:
        assert list(fast._states) == [keys[4], *keys[:4]]
        assert len(fast_plans) == 1
        lru, value = fast_plans[0]
        assert lru.logical_content_ids == tuple(
            fast.content_id(key) for key in keys[:2]
        )
        assert value.logical_content_ids == tuple(
            fast.content_id(key) for key in keys[2:4]
        )
        assert lru.release_units == value.release_units == (1, 1)
        if case == "legacy":
            for plan in (lru, value):
                assert plan.residency_epochs == ()
                assert plan.fallback_sources == ()
                assert plan.fallback_costs == ()
        else:
            assert lru.residency_epochs == (10, 11)
            assert value.residency_epochs == (12, 13)
            assert lru.fallback_sources == (
                "cpu_primary",
                "ssd_promotion",
            )
            assert value.fallback_sources == (
                "cpu_primary",
                "ssd_promotion",
            )
            assert lru.fallback_costs == (0.2, 0.5)
            assert value.fallback_costs == (0.2, 0.5)


@pytest.mark.parametrize(
    "keys",
    (
        (_offload_key(30), _offload_key(30)),
        (_offload_key(30), _offload_key(31, 1)),
    ),
)
def test_single_group_gpu_fast_path_delegates_unsupported_keys(
    monkeypatch: pytest.MonkeyPatch,
    keys: tuple[bytes, bytes],
) -> None:
    coordinator, _metrics = _gpu_selection_coordinator()
    expected = ((keys[0],), None, "generic")
    calls = []

    def generic(
        received,
        required_units,
        *,
        tier,
        request_id,
        preserve_last_copy,
    ):
        calls.append(
            (
                tuple(received),
                required_units,
                tier,
                request_id,
                preserve_last_copy,
            )
        )
        return expected

    monkeypatch.setattr(coordinator, "select_regret2_eviction", generic)

    assert coordinator._select_single_group_gpu_regret2_eviction(
        keys, 1, request_id="fallback"
    ) == expected
    assert calls == [(keys, 1, policy_module.Tier.GPU, "fallback", True)]


def test_prepare_native_victims_single_group_matches_generic_handle_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = tuple(_offload_key(content) for content in range(40, 44))
    fast, fast_metrics = _gpu_selection_coordinator()
    generic, generic_metrics = _gpu_selection_coordinator()
    for coordinator in (fast, generic):
        _seed_gpu_selection_state(
            coordinator,
            keys,
            priorities=(9, 8, 1, 2),
            copies=("cpu", "ssd", "cpu", "ssd"),
        )
        engine = coordinator.regret2_engine
        assert engine is not None
        engine._selection_tiers["gpu"].currents[:] = (-10.0, 10.0)

    def generic_select(keys, required_units, *, request_id):
        return generic.select_regret2_eviction(
            keys,
            required_units,
            tier="gpu",
            request_id=request_id,
            preserve_last_copy=True,
        )

    monkeypatch.setattr(
        generic,
        "_select_single_group_gpu_regret2_eviction",
        generic_select,
    )
    candidates = tuple(
        (handle, 100 + handle, key)
        for handle, key in enumerate((*keys, None))
    )
    native_handles = (4, 1, 0)

    fast_result = fast.prepare_native_victims(
        "prepare", candidates, native_handles
    )
    generic_result = generic.prepare_native_victims(
        "prepare", candidates, native_handles
    )

    assert fast_result == generic_result == (1, (4, 2, 3))
    assert list(fast._states) == list(generic._states)
    assert fast.regret2_engine is not None
    assert generic.regret2_engine is not None
    assert (
        fast.regret2_engine.state_summary()
        == generic.regret2_engine.state_summary()
    )
    assert fast_metrics.events == generic_metrics.events


def test_prepare_native_victims_hybrid_dispatches_generic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_kv_groups=2,
    )
    keys = (_offload_key(50, 0), _offload_key(50, 1))
    calls = []

    def unexpected_fast(*_args, **_kwargs):
        raise AssertionError("hybrid prepare dispatched the single-group path")

    def generic(
        received,
        required_units,
        *,
        tier,
        request_id,
        preserve_last_copy,
    ):
        calls.append(
            (
                tuple(received),
                required_units,
                tier,
                request_id,
                preserve_last_copy,
            )
        )
        return keys, None, "generic"

    monkeypatch.setattr(
        coordinator,
        "_select_single_group_gpu_regret2_eviction",
        unexpected_fast,
    )
    monkeypatch.setattr(coordinator, "select_regret2_eviction", generic)

    assert coordinator.prepare_native_victims(
        "hybrid",
        ((0, 100, keys[0]), (1, 101, keys[1])),
        (0, 1),
    ) == (None, None)
    assert calls == [(keys, 2, policy_module.Tier.GPU, "hybrid", True)]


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


def test_native_cli_passes_regret2_hot_path_profiling_to_extra_config(
    tmp_path,
) -> None:
    base = [
        "--model-path",
        "model",
        "--trace",
        "requests.jsonl",
        "--output-dir",
        str(tmp_path),
        "--policy",
        "regret2",
    ]
    disabled = parse_args(base)
    disabled.ssd_root = tmp_path / "disabled-ssd"
    disabled_command = build_server_command(
        disabled,
        metrics_dir=tmp_path / "disabled-events",
        run_id="disabled",
    )
    disabled_config = json.loads(
        disabled_command[disabled_command.index("--kv-transfer-config") + 1]
    )

    enabled = parse_args([*base, "--regret2-hot-path-profiling"])
    enabled.ssd_root = tmp_path / "enabled-ssd"
    enabled_command = build_server_command(
        enabled,
        metrics_dir=tmp_path / "enabled-events",
        run_id="enabled",
    )
    enabled_config = json.loads(
        enabled_command[enabled_command.index("--kv-transfer-config") + 1]
    )

    assert disabled.regret2_hot_path_profiling is False
    assert disabled_config["kv_connector_extra_config"][
        "regret2_hot_path_profiling"
    ] is False
    assert enabled.regret2_hot_path_profiling is True
    assert enabled_config["kv_connector_extra_config"][
        "regret2_hot_path_profiling"
    ] is True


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
    shadow = summary["shadow_v2_tiers"]["gpu"]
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
    assert summary["shadow_v2_tiers"]["gpu"]["scores"] == pytest.approx(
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
    assert summary["shadow_v2_tiers"]["gpu"]["scores"] == pytest.approx(
        (-0.2, 0.0)
    )
    assert summary["shadow_v2_tiers"]["gpu"]["feedback_updates"] == 1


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
    assert summary["shadow_v2_tiers"]["gpu"]["scores"] == (0.0, 0.0)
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
    assert summary["selection_tiers"] == summary["shadow_v2_tiers"]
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
    assert summary["shadow_v2_tiers"]["gpu"]["scores"] == (0.0, 0.0)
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
