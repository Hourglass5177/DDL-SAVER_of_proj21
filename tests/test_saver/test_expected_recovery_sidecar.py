from __future__ import annotations

import json
from typing import Any

import pytest
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus

from src.integration.vllm.offloading import policy as policy_module
from src.integration.vllm.offloading.policy import (
    SAVERAdvisoryCachePolicy,
    SAVERPolicyCoordinator,
    Tier,
)


class _Metrics:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def record(self, event: str, **fields: Any) -> None:
        self.events.append((event, fields))

    def named(self, event: str) -> list[dict[str, Any]]:
        return [fields for name, fields in self.events if name == event]


def _key(content: int, group: int = 0) -> bytes:
    return bytes([content]) * 16 + group.to_bytes(4, "big")


def _select_indexed_regret2(
    coordinator: SAVERPolicyCoordinator,
    baseline_keys: tuple[bytes, ...],
    *,
    tier: Tier,
    request_id: str,
    legal,
):
    baseline = coordinator.make_regret2_baseline_plan("lru", baseline_keys)
    if baseline is None:
        return None
    reuse = coordinator.make_regret2_reuse_plan(
        tier,
        baseline.release_units,
        legal,
    )
    return coordinator.select_indexed_regret2_eviction(
        baseline,
        reuse,
        tier=tier,
        request_id=request_id,
        legal=legal,
    )


def _select_gpu_regret2(
    coordinator: SAVERPolicyCoordinator,
    keys: tuple[bytes, ...],
    required_units: int,
    *,
    request_id: str,
):
    copied = tuple(
        key
        for key in keys
        if coordinator.cpu_is_ready(key) or coordinator.ssd_is_ready(key)
    )
    unique = tuple(key for key in keys if key not in copied)
    baseline = coordinator.make_regret2_baseline_plan(
        "lru", (*copied, *unique)[:required_units]
    )
    if baseline is None:
        return None
    return coordinator.select_regret2_eviction(
        baseline,
        keys,
        tier=Tier.GPU,
        request_id=request_id,
    )


def _content_hex(coordinator: SAVERPolicyCoordinator, key: bytes) -> str:
    return coordinator.content_id(key).hex()


def _coordinator(
    *,
    metrics: _Metrics | None = None,
    enabled: bool = True,
    groups: int = 1,
    policy_mode: str = "regret2",
) -> SAVERPolicyCoordinator:
    return SAVERPolicyCoordinator(
        block_tokens=16,
        metrics=metrics,
        policy_mode=policy_mode,
        regret2_selection_semantics="legacy_only",
        expected_kv_groups=groups,
        expected_recovery_shadow=enabled,
    )


def _make_first_group_hot(
    coordinator: SAVERPolicyCoordinator, keys: tuple[bytes, ...]
) -> None:
    for key in keys:
        state = coordinator._state(key)
        state.reuse_count = 4
        state.finished_owners = 4


def test_shadow_default_off_has_no_events_scans_fallback_or_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _Metrics()
    coordinator = _coordinator(metrics=metrics, enabled=False)
    first, second = _key(1), _key(2)
    coordinator.mark_cpu_resident(first, True)
    coordinator.mark_cpu_resident(second, True)

    def unexpected(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("disabled sidecar took an extra diagnostic path")

    monkeypatch.setattr(
        coordinator.resident_candidates, "snapshot_legal", unexpected
    )
    monkeypatch.setattr(coordinator, "_fallback_snapshot", unexpected)
    monkeypatch.setattr(policy_module.time, "perf_counter_ns", unexpected)

    result = _select_indexed_regret2(
        coordinator,
        (first, second),
        tier=Tier.CPU,
        request_id="disabled",
        legal=lambda _candidate: True,
    )
    assert result is not None
    rows = tuple(
        (index, 100 + index, key) for index, key in enumerate(result[0])
    )
    monkeypatch.setattr(
        coordinator, "close_expected_recovery_action", unexpected
    )
    coordinator.close_native_victims("disabled", result[1], rows, rows)
    coordinator.begin_request("disabled")
    coordinator.finish_request("disabled")

    assert result[2] == "regret2_experts_agree"
    assert not any(name.startswith("expected_recovery_") for name, _ in metrics.events)
    assert coordinator._expected_recovery_snapshot_sequence == 0
    assert coordinator._expected_recovery_action_sequence == 0
    assert coordinator._expected_recovery_mutation_sequence == 0
    assert coordinator._expected_recovery_observation_sequence == 0


@pytest.mark.parametrize("required_units", (1, 2))
def test_gpu_agree_and_disagree_snapshots_and_exact_actions(
    required_units: int,
) -> None:
    metrics = _Metrics()
    coordinator = _coordinator(metrics=metrics)
    keys = (_key(10), _key(11), _key(12))
    if required_units == 1:
        _make_first_group_hot(coordinator, (keys[0],))

    fallback_calls: list[bytes] = []
    original_fallback = coordinator._fallback_snapshot

    def counted_fallback(
        tier: str, physical: tuple[bytes, ...], request_id: str
    ) -> tuple[str, float | None]:
        fallback_calls.append(coordinator.content_id(physical[0]))
        return original_fallback(tier, physical, request_id)

    coordinator._fallback_snapshot = counted_fallback  # type: ignore[method-assign]
    result = _select_gpu_regret2(
        coordinator,
        keys,
        required_units,
        request_id=f"gpu-{required_units}",
    )

    assert result is not None
    selected, token, reason = result
    snapshot = metrics.named("expected_recovery_snapshot")[0]
    assert snapshot["experts_agree"] is (required_units == 2)
    assert reason == (
        "regret2_experts_agree"
        if required_units == 2
        else "regret2_expert"
    )
    assert len(snapshot["candidates"]) == 3
    assert len(fallback_calls) == 3
    assert len(set(fallback_calls)) == 3
    assert snapshot["baseline_expert"] in {"lru", "reuse_prefix"}

    rows = tuple((index, 100 + index, key) for index, key in enumerate(selected))
    coordinator.close_native_victims(
        f"gpu-{required_units}", token, rows, rows
    )

    action = metrics.named("expected_recovery_action")[0]
    assert action["snapshot_id"] == snapshot["snapshot_id"]
    assert action["action_sequence"] == 1
    assert action["mutation_sequence"] == 1
    assert action["applied_content_ids_hex"] == [
        _content_hex(coordinator, key) for key in selected
    ]
    assert action["applied_release_units"] == [1] * len(selected)
    json.dumps(metrics.events)


def test_gpu_copy_first_baseline_closes_the_same_sidecar_action() -> None:
    metrics = _Metrics()
    coordinator = _coordinator(metrics=metrics)
    unique, duplicated = _key(20), _key(21)
    coordinator.mark_cpu_resident(duplicated, True)

    result = _select_gpu_regret2(
        coordinator,
        (unique, duplicated),
        1,
        request_id="last-copy",
    )

    assert result is not None
    assert result[0] == (duplicated,)
    assert result[2] == "regret2_experts_agree"
    snapshot = metrics.named("expected_recovery_snapshot")[0]
    assert snapshot["current_plans"][0]["content_ids_hex"] == [
        _content_hex(coordinator, duplicated)
    ]
    rows = ((0, 100, duplicated),)
    coordinator.close_native_victims("last-copy", result[1], rows, rows)

    action = metrics.named("expected_recovery_action")[0]
    assert action["request_id"] == "last-copy"
    assert action["tier"] == "gpu"
    assert action["path"] == "gpu_native"
    assert action["applied_content_ids_hex"] == [
        _content_hex(coordinator, duplicated)
    ]
    assert action["applied_release_units"] == [1]
    assert metrics.named("expected_recovery_mutation") == []


def test_cpu_snapshot_contains_full_legal_universe_and_closes_after_apply() -> None:
    metrics = _Metrics()
    coordinator = _coordinator(metrics=metrics)
    policy = SAVERAdvisoryCachePolicy(8, coordinator)
    keys = (_key(30), _key(31), _key(32))
    for index, key in enumerate(keys):
        block = BlockStatus(index)
        block.ref_cnt = 0
        policy.insert(key, block)
    _make_first_group_hot(coordinator, (keys[0],))
    coordinator.refresh_resident(Tier.CPU, keys[0])
    policy.stage_eviction_once("cpu-action")

    victims = policy.evict(1, set())

    assert victims is not None
    snapshot = metrics.named("expected_recovery_snapshot")[0]
    planned_ids = {
        content_id
        for plan in snapshot["current_plans"]
        for content_id in plan["content_ids_hex"]
    }
    candidate_ids = {
        candidate["content_id_hex"] for candidate in snapshot["candidates"]
    }
    assert len(planned_ids) == 2
    assert candidate_ids == {_content_hex(coordinator, key) for key in keys}
    assert len(candidate_ids - planned_ids) == 1
    action = metrics.named("expected_recovery_action")[0]
    assert action["snapshot_id"] == snapshot["snapshot_id"]
    assert action["path"] == "cpu_indexed"


@pytest.mark.parametrize(
    ("policy_mode", "promotion", "path"),
    (
        ("lru", True, "cpu_promotion"),
        ("lru", False, "cpu_eviction"),
    ),
)
def test_cpu_nonindexed_physical_eviction_records_mutation(
    policy_mode: str,
    promotion: bool,
    path: str,
) -> None:
    metrics = _Metrics()
    coordinator = _coordinator(metrics=metrics, policy_mode=policy_mode)
    policy = SAVERAdvisoryCachePolicy(4, coordinator)
    victim = _key(33 if promotion else 34)
    block = BlockStatus(0)
    block.ref_cnt = 0
    policy.insert(victim, block)
    policy.stage_eviction_once("cpu-physical", promotion=promotion)

    victims = policy.evict(1, set())

    assert victims is not None
    assert metrics.named("expected_recovery_snapshot") == []
    assert metrics.named("expected_recovery_action") == []
    mutation = metrics.named("expected_recovery_mutation")[0]
    assert mutation["path"] == path
    assert mutation["tier"] == "cpu"
    assert mutation["applied_content_ids_hex"] == [
        _content_hex(coordinator, victim)
    ]
    assert mutation["applied_release_units"] == [1]


def test_complete_access_terminal_clean_age_abort_and_external_none_cost() -> None:
    metrics = _Metrics()
    coordinator = _coordinator(metrics=metrics, groups=2)
    clean = (_key(40, 0), _key(40, 1))
    other = (_key(41, 0), _key(41, 1))
    aborted = (_key(42, 0), _key(42, 1))

    coordinator.stage_hits("clean", ((0, clean[0]), (0, clean[1])))
    coordinator.complete_access("clean", 1)
    coordinator.finish_request("clean", commit_allowed=True)
    coordinator.begin_request("empty-clean")
    coordinator.finish_request("empty-clean", commit_allowed=True)

    _select_gpu_regret2(
        coordinator,
        (*clean, *other),
        4,
        request_id="age-check",
    )
    age_snapshot = metrics.named("expected_recovery_snapshot")[-1]
    by_content = {
        item["content_id_hex"]: item for item in age_snapshot["candidates"]
    }
    clean_candidate = by_content[_content_hex(coordinator, clean[0])]
    assert clean_candidate["clean_seen_count"] == 1
    assert clean_candidate["clean_age"] == 1
    assert clean_candidate["reuse_count"] == 0
    # No-history contents age from serial zero, so their age is the current
    # clean serial rather than being treated as freshly accessed.
    assert by_content[_content_hex(coordinator, other[0])]["clean_age"] == 2

    coordinator.stage_new_blocks(
        "aborted", ((0, aborted[0]), (0, aborted[1]))
    )
    coordinator.complete_access("aborted", 1)
    coordinator.finish_request("aborted", commit_allowed=False)
    assert coordinator._expected_recovery_clean_serial == 2
    assert coordinator.content_id(aborted[0]) not in (
        coordinator._expected_recovery_last_clean_access_serial
    )
    assert coordinator.content_id(aborted[0]) not in (
        coordinator._expected_recovery_clean_seen
    )

    coordinator.stage_hits("clean-again", ((0, clean[0]), (0, clean[1])))
    coordinator.complete_access("clean-again", 1)
    coordinator.finish_request("clean-again", commit_allowed=True)
    _select_gpu_regret2(
        coordinator,
        (*clean, *other),
        4,
        request_id="reuse-check",
    )
    reuse_snapshot = metrics.named("expected_recovery_snapshot")[-1]
    clean_candidate = next(
        item
        for item in reuse_snapshot["candidates"]
        if item["content_id_hex"] == _content_hex(coordinator, clean[0])
    )
    assert clean_candidate["clean_seen_count"] == 2
    assert clean_candidate["reuse_count"] == 1
    assert clean_candidate["clean_age"] == 0

    coordinator.begin_request("external")
    coordinator.observe_external_load_feedback(
        other,
        "external",
        {
            key: {
                "source": "ssd_promotion",
                "recovery_cost_us": None,
                "residency_epoch": 9,
            }
            for key in other
        },
    )
    coordinator.finish_request("external")
    coordinator.begin_request("mixed-external")
    coordinator.observe_external_load_feedback(
        other,
        "mixed-external",
        {
            other[0]: {"source": "cpu_primary"},
            other[1]: {"source": "ssd_promotion"},
        },
    )
    coordinator.finish_request("mixed-external", commit_allowed=False)

    accesses = metrics.named("expected_recovery_access")
    gpu_access = next(item for item in accesses if item["request_id"] == "clean")
    external_access = next(
        item for item in accesses if item["request_id"] == "external"
    )
    aborted_access = next(
        item for item in accesses if item["request_id"] == "aborted"
    )
    assert gpu_access["source"] == "gpu_primary"
    assert gpu_access["cost"] == 0.0
    assert gpu_access["access_tier"] == "gpu"
    assert aborted_access["source"] == "recompute"
    assert aborted_access["cost"] == 1.0
    assert external_access["source"] == "ssd_promotion"
    assert external_access["cost"] is None
    assert external_access["epoch"] == 9
    assert external_access["access_tier"] == "ssd"
    assert not any(
        item["request_id"] == "mixed-external" for item in accesses
    )
    sequences = [
        fields["observation_sequence"]
        for name, fields in metrics.events
        if name
        in {
            "expected_recovery_access",
            "expected_recovery_request_terminal",
        }
    ]
    assert sequences == sorted(sequences)
    terminals = metrics.named("expected_recovery_request_terminal")
    assert [item["commit_allowed"] for item in terminals] == [
        True,
        True,
        False,
        True,
        True,
        False,
    ]
    assert [item["clean_serial"] for item in terminals] == [1, 2, 2, 3, 4, 4]


@pytest.mark.parametrize(
    ("source", "access_tier"),
    (("cpu_primary", "cpu"), ("ssd_promotion", "ssd")),
)
def test_external_factual_access_supersedes_staged_recompute(
    source: str, access_tier: str
) -> None:
    metrics = _Metrics()
    coordinator = _coordinator(metrics=metrics, groups=2)
    keys = (_key(43, 0), _key(43, 1))
    request_id = f"external-{access_tier}"
    content_id = coordinator.content_id(keys[0])
    coordinator._recompute_cost_us = 100.0

    coordinator.stage_new_blocks(
        request_id, ((0, keys[0]), (0, keys[1]))
    )
    coordinator.observe_external_load_feedback(
        keys,
        request_id,
        {
            key: {
                "source": source,
                "recovery_cost_us": 10.0,
                "residency_epoch": 17,
            }
            for key in keys
        },
    )
    coordinator.complete_access(request_id, 1)

    accesses = [
        item
        for item in metrics.named("expected_recovery_access")
        if item["request_id"] == request_id
    ]
    assert len(accesses) == 1
    assert accesses[0]["source"] == source
    assert accesses[0]["access_tier"] == access_tier
    assert accesses[0]["cost"] == pytest.approx(0.2)
    assert accesses[0]["epoch"] == 17
    assert coordinator._expected_recovery_request_complete_contents[
        request_id
    ] == {content_id}
    assert coordinator._expected_recovery_request_external_contents[
        request_id
    ] == {content_id}

    coordinator.finish_request(request_id)

    assert request_id not in (
        coordinator._expected_recovery_request_external_contents
    )
    terminal = metrics.named("expected_recovery_request_terminal")[-1]
    assert terminal["complete_content_ids_hex"] == [content_id.hex()]


def test_pure_recompute_still_records_gpu_access() -> None:
    metrics = _Metrics()
    coordinator = _coordinator(metrics=metrics, groups=2)
    keys = (_key(44, 0), _key(44, 1))

    coordinator.stage_new_blocks(
        "recompute", ((0, keys[0]), (0, keys[1]))
    )
    coordinator.complete_access("recompute", 1)

    accesses = metrics.named("expected_recovery_access")
    assert len(accesses) == 1
    assert accesses[0]["request_id"] == "recompute"
    assert accesses[0]["source"] == "recompute"
    assert accesses[0]["access_tier"] == "gpu"
    assert accesses[0]["cost"] == 1.0
    assert accesses[0]["epoch"] == 1


def test_external_factual_state_clears_on_abort_rollback_and_reset() -> None:
    coordinator = _coordinator(groups=2)
    keys = (_key(45, 0), _key(45, 1))
    source_by_key = {
        key: {"source": "cpu_primary", "residency_epoch": 5}
        for key in keys
    }

    coordinator.begin_request("abort")
    coordinator.observe_external_load_feedback(
        keys, "abort", source_by_key
    )
    coordinator.finish_request("abort", commit_allowed=False)
    assert "abort" not in coordinator._expected_recovery_request_external_contents

    created = coordinator.begin_request("rollback")
    coordinator.observe_external_load_feedback(
        keys, "rollback", source_by_key
    )
    coordinator.rollback_request_start("rollback", created=created)
    assert "rollback" not in (
        coordinator._expected_recovery_request_external_contents
    )

    coordinator.begin_request("reset")
    coordinator.observe_external_load_feedback(
        keys, "reset", source_by_key
    )
    assert coordinator._expected_recovery_request_external_contents
    coordinator.reset()
    assert coordinator._expected_recovery_request_external_contents == {}


def test_shadow_does_not_change_v2_online_external_or_gpu_observe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def observed_calls(
        enabled: bool,
    ) -> list[tuple[str, float | None, int | None, str]]:
        coordinator = SAVERPolicyCoordinator(
            block_tokens=16,
            policy_mode="regret2",
            regret2_selection_semantics="v2",
            expected_kv_groups=2,
            expected_recovery_shadow=enabled,
        )
        engine = coordinator.regret2_engine
        assert engine is not None
        calls: list[tuple[str, float | None, int | None, str]] = []
        monkeypatch.setattr(engine, "tracks", lambda _content_id: True)

        def observe_access(
            _request_id: str,
            _content_id: bytes,
            *,
            source: str,
            cost: float | None,
            epoch: int | None = None,
            access_tier: str | None = None,
            logical_position: int | None = None,
        ) -> int:
            del logical_position
            assert access_tier is not None
            calls.append((source, cost, epoch, access_tier))
            return 0

        monkeypatch.setattr(engine, "observe_access", observe_access)
        keys = (_key(46, 0), _key(46, 1))
        coordinator._recompute_cost_us = 100.0
        coordinator.stage_new_blocks(
            "online", ((0, keys[0]), (0, keys[1]))
        )
        coordinator.observe_external_load_feedback(
            keys,
            "online",
            {
                key: {
                    "source": "cpu_primary",
                    "recovery_cost_us": 10.0,
                    "residency_epoch": 23,
                }
                for key in keys
            },
        )
        coordinator.complete_access("online", 1)
        if not enabled:
            assert coordinator._expected_recovery_request_external_contents == {}
        return calls

    disabled_calls = observed_calls(False)
    enabled_calls = observed_calls(True)

    assert disabled_calls == enabled_calls
    assert disabled_calls == [
        ("cpu_primary", pytest.approx(0.2), 23, "cpu"),
        ("recompute", 1.0, None, "gpu"),
    ]


def test_inexact_action_discards_pending_and_terminal_discards_unapplied() -> None:
    metrics = _Metrics()
    coordinator = _coordinator(metrics=metrics)
    first, second = _key(50), _key(51)
    coordinator.begin_request("discard")
    result = _select_gpu_regret2(
        coordinator,
        (first, second),
        2,
        request_id="discard",
    )
    assert result is not None
    selected, _token, _reason = result

    assert not coordinator.close_expected_recovery_action(
        "discard", Tier.GPU, selected, selected[:1], "gpu_native"
    )
    assert metrics.named("expected_recovery_discard")[-1]["reason"] == (
        "selected_applied_mismatch"
    )
    mutation = metrics.named("expected_recovery_mutation")[0]
    assert mutation["mutation_sequence"] == 1
    assert mutation["applied_content_ids_hex"] == [
        _content_hex(coordinator, selected[0])
    ]
    assert mutation["applied_release_units"] == [1]
    assert metrics.named("expected_recovery_action") == []

    _select_gpu_regret2(
        coordinator,
        (first, second),
        2,
        request_id="discard",
    )
    coordinator.finish_request("discard")
    assert metrics.named("expected_recovery_discard")[-1]["reason"] == (
        "request_terminal_unapplied"
    )


def test_delayed_action_uses_current_clean_serial_and_one_mutation_sequence() -> None:
    metrics = _Metrics()
    coordinator = _coordinator(metrics=metrics)
    first, second = _key(52), _key(53)
    result = _select_gpu_regret2(
        coordinator,
        (first, second),
        2,
        request_id="delayed",
    )
    assert result is not None
    selected, _token, _reason = result
    snapshot = metrics.named("expected_recovery_snapshot")[0]
    assert snapshot["clean_serial"] == 0

    coordinator.begin_request("advance-clean")
    coordinator.finish_request("advance-clean", commit_allowed=True)
    assert coordinator.close_expected_recovery_action(
        "delayed", Tier.GPU, selected, selected, "gpu_native"
    )

    action = metrics.named("expected_recovery_action")[0]
    assert action["clean_serial"] == 1
    assert action["action_sequence"] == 1
    assert action["mutation_sequence"] == 1
    assert metrics.named("expected_recovery_mutation") == []


def test_physical_action_after_abort_is_preserved_as_mutation() -> None:
    metrics = _Metrics()
    coordinator = _coordinator(metrics=metrics)
    first, second = _key(54), _key(55)
    coordinator.begin_request("aborted-action")
    result = _select_gpu_regret2(
        coordinator,
        (first, second),
        2,
        request_id="aborted-action",
    )
    assert result is not None
    selected, _token, _reason = result

    coordinator.finish_request("aborted-action", commit_allowed=False)
    assert not coordinator.close_expected_recovery_action(
        "aborted-action", Tier.GPU, selected, selected, "gpu_native"
    )

    assert metrics.named("expected_recovery_action") == []
    mutation = metrics.named("expected_recovery_mutation")[0]
    assert mutation["clean_serial"] == 0
    assert mutation["mutation_sequence"] == 1
    assert mutation["applied_content_ids_hex"] == [
        _content_hex(coordinator, key) for key in selected
    ]


def test_shadow_ssd_fallback_requires_both_ewmas_and_sums_full_path() -> None:
    metrics = _Metrics()
    coordinator = _coordinator(metrics=metrics, groups=2)
    keys = tuple(
        _key(content, group)
        for content in (56, 57)
        for group in (0, 1)
    )
    for key in keys:
        coordinator.observe_ssd_resident(key)
    coordinator._recompute_cost_us = 100.0
    coordinator._ssd_load_cost_us = 10.0

    # The v2 online path keeps its existing SSD-only fallback behavior.
    assert coordinator._normalized_recovery_cost(
        "ssd_promotion", 2, "missing-transfer"
    ) == pytest.approx(0.2)
    _select_gpu_regret2(
        coordinator,
        keys,
        2,
        request_id="missing-transfer",
    )
    missing = metrics.named("expected_recovery_snapshot")[-1]
    assert {item["fallback_source"] for item in missing["candidates"]} == {
        "ssd_promotion"
    }
    assert all(item["cost"] is None for item in missing["candidates"])

    coordinator._cpu_load_cost_us = 5.0
    _select_gpu_regret2(
        coordinator,
        keys,
        2,
        request_id="full-path",
    )
    complete = metrics.named("expected_recovery_snapshot")[-1]
    assert all(
        item["cost"] == pytest.approx(0.3)
        for item in complete["candidates"]
    )


def test_shadow_does_not_change_regret2_selection_or_engine_state() -> None:
    disabled = _coordinator(enabled=False)
    enabled = _coordinator(metrics=_Metrics(), enabled=True)
    keys = (_key(60), _key(61), _key(62))
    _make_first_group_hot(disabled, (keys[0],))
    _make_first_group_hot(enabled, (keys[0],))

    disabled_result = _select_gpu_regret2(
        disabled, keys, 1, request_id="same"
    )
    enabled_result = _select_gpu_regret2(
        enabled, keys, 1, request_id="same"
    )

    assert disabled_result == enabled_result
    assert disabled.regret2_engine is not None
    assert enabled.regret2_engine is not None
    assert disabled.regret2_engine.state_summary() == (
        enabled.regret2_engine.state_summary()
    )


def test_reset_clears_all_sidecar_state() -> None:
    metrics = _Metrics()
    coordinator = _coordinator(metrics=metrics)
    key = _key(70)
    coordinator.stage_hits("reset", ((0, key),))
    coordinator.complete_access("reset", 1)
    coordinator.finish_request("reset")
    _select_gpu_regret2(
        coordinator, (key,), 1, request_id="pending"
    )

    coordinator.reset()

    reset = metrics.named("expected_recovery_reset")[0]
    assert reset["segment_id"] == 0
    assert reset["clean_serial"] == 1
    assert all(
        fields["segment_id"] == 0
        for name, fields in metrics.events
        if name.startswith("expected_recovery_")
    )

    assert coordinator._expected_recovery_segment_id == 1
    assert coordinator._expected_recovery_snapshot_sequence == 0
    assert coordinator._expected_recovery_action_sequence == 0
    assert coordinator._expected_recovery_mutation_sequence == 0
    assert coordinator._expected_recovery_observation_sequence == 0
    assert coordinator._expected_recovery_clean_serial == 0
    assert coordinator._expected_recovery_clean_seen == {}
    assert coordinator._expected_recovery_clean_reuse == {}
    assert coordinator._expected_recovery_last_clean_access_serial == {}
    assert coordinator._expected_recovery_request_complete_contents == {}
    assert coordinator._expected_recovery_request_external_contents == {}
    assert coordinator._expected_recovery_pending_snapshots == {}

    new_keys = (_key(71), _key(72))
    _select_gpu_regret2(
        coordinator, new_keys, 2, request_id="next-segment"
    )
    next_snapshot = metrics.named("expected_recovery_snapshot")[-1]
    assert next_snapshot["segment_id"] == 1
    assert next_snapshot["snapshot_id"] == 1
    assert next_snapshot["clean_serial"] == 0
