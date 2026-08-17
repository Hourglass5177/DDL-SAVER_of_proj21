"""Focused tests for the live LRU/chain policy surface."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from vllm.v1.kv_offload.cpu.policies.base import BlockStatus

from src.integration.vllm.offloading.io_executor import DualPriorityBlockExecutor
from src.integration.vllm.offloading.policy import (
    _Regret2CandidateGroup,
    PromotionSourceSlotOffer,
    SAVERAdvisoryCachePolicy,
    SAVERPolicyCoordinator,
)
from src.saver.engine.chain_survival import (
    CHAIN_SURVIVAL_CANDIDATE_WINDOW,
    ChainSurvivalCandidate,
    ChainSurvivalEvictionGroup,
    EvidenceGatedChainSurvivalEngine,
)
from src.saver.engine.resident_index import ResidentCandidate, ResidentValue


def _key(content: int, group: int = 0) -> bytes:
    return bytes([content]) * 16 + group.to_bytes(4, "big")


def _block(index: int, *, refs: int = 0) -> BlockStatus:
    block = BlockStatus(index)
    block.ref_cnt = refs
    return block


def _activate_chain(engine: EvidenceGatedChainSurvivalEngine) -> None:
    content = b"recalled"
    key = b"evicted"
    engine.begin_chain(1)
    engine.stage_access(1, content, 0, 1)
    assert engine.close_eviction_decision(
        1,
        (ChainSurvivalEvictionGroup(content, (key,), 1),),
        (key,),
    ) == 1
    assert engine.complete_access(1, content, reused=False)
    assert engine.finish_chain(1, commit_allowed=True)
    assert engine.state_summary()["takeover"]["active"] is True


def _make_chain_content_hot(
    coordinator: SAVERPolicyCoordinator,
    key: bytes,
    generation: int = 2,
) -> None:
    engine = coordinator.eviction_engine
    assert engine is not None
    content = coordinator.content_id(key)
    engine.begin_chain(generation)
    engine.stage_access(generation, content, 0, 1)
    assert engine.complete_access(generation, content, reused=True) is False
    assert engine.finish_chain(generation, commit_allowed=True)


def test_executor_serves_load_before_queued_store() -> None:
    release = [threading.Event(), threading.Event()]
    started = [threading.Event(), threading.Event()]
    load_started = threading.Event()
    executor = DualPriorityBlockExecutor(
        read_workers=1, write_workers=1, max_queued_tasks=2
    )
    try:
        running = [
            executor.submit(
                "store",
                lambda index=index: (
                    started[index].set(),
                    release[index].wait(),
                ),
            )
            for index in range(2)
        ]
        assert all(event.wait(1) for event in started)
        waiting_store = executor.submit("store", lambda: "store")
        waiting_load = executor.submit(
            "load", lambda: (load_started.set(), "load")[-1]
        )
        release[0].set()
        assert load_started.wait(1)
        assert waiting_load.result(1) == "load"
        release[1].set()
        assert waiting_store.result(1) == "store"
        for future in running:
            future.result(1)
    finally:
        for event in release:
            event.set()
        executor.shutdown()


def test_executor_queue_cancel_frees_capacity() -> None:
    releases = [threading.Event(), threading.Event()]
    started = [threading.Event(), threading.Event()]
    executor = DualPriorityBlockExecutor(
        read_workers=1, write_workers=1, max_queued_tasks=1
    )
    try:
        running = []
        for index in range(2):
            running.append(
                executor.submit(
                    "store",
                    lambda index=index: (started[index].set(), releases[index].wait()),
                )
            )
            assert started[index].wait(1)
        executor.submit("store", lambda: None, job_id=9)
        with pytest.raises(RuntimeError, match="queue is full"):
            executor.submit("load", lambda: None)
        assert executor.cancel(9).value == "queued_canceled"
        replacement = executor.submit("load", lambda: "accepted")
        releases[0].set()
        assert replacement.result(1) == "accepted"
        releases[1].set()
        for future in running:
            future.result(1)
    finally:
        for event in releases:
            event.set()
        executor.shutdown()


def test_executor_read_priority_has_finite_burst() -> None:
    releases = [threading.Event(), threading.Event()]
    started = [threading.Event(), threading.Event()]
    order: list[str] = []
    executor = DualPriorityBlockExecutor(
        read_workers=1, write_workers=1, max_queued_tasks=20, max_load_burst=2
    )
    try:
        running = [
            executor.submit(
                "store",
                lambda index=index: (started[index].set(), releases[index].wait()),
            )
            for index in range(2)
        ]
        assert all(event.wait(1) for event in started)
        store = executor.submit("store", lambda: order.append("store"))
        loads = [
            executor.submit("load", lambda: order.append("load"))
            for _ in range(4)
        ]
        releases[0].set()
        store.result(1)
        assert order.index("store") == 2
        releases[1].set()
        for future in [*running, *loads]:
            future.result(1)
    finally:
        for event in releases:
            event.set()
        executor.shutdown()


def test_lru_policy_skips_referenced_and_protected_blocks() -> None:
    coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="lru")
    policy = SAVERAdvisoryCachePolicy(4, coordinator)
    keys = [_key(index) for index in range(4)]
    policy.insert(keys[0], _block(0, refs=1))
    for index, key in enumerate(keys[1:], start=1):
        policy.insert(key, _block(index))

    victims = policy.evict(1, {keys[1]})

    assert victims is not None
    assert [key for key, _block_status in victims] == [keys[2]]
    assert keys[0] in policy.blocks and keys[1] in policy.blocks


def test_admission_reference_is_first_complete_direct_safe_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        backing_mode="deferred",
        expected_kv_groups=2,
    )
    policy = SAVERAdvisoryCachePolicy(10, coordinator)
    offered = (_key(80, 0), _key(80, 1))
    referenced = (_key(81, 0), _key(81, 1))
    partial = (_key(82, 0),)
    unsafe = (_key(83, 0), _key(83, 1))
    safe = (_key(84, 0), _key(84, 1))
    residents = (*offered, *referenced, *partial, *unsafe, *safe)
    for index, key in enumerate(residents):
        policy.insert(key, _block(index))
    policy.blocks[referenced[0]].ref_cnt = 1
    coordinator.request_urgent_backing(unsafe)
    for key in safe:
        coordinator.mark_ssd_result(key, success=True)
    monkeypatch.setattr(
        coordinator,
        "placement_priority",
        lambda key, *, req_id: (float(key[0]), -1),
    )
    before = tuple(policy.blocks.items())

    reference = policy.first_admission_reference(
        offered,
        req_id="admission",
    )

    assert reference == (safe, (84.0, -1))
    assert tuple(policy.blocks.items()) == before


def test_admission_reference_does_not_scan_beyond_oldest_64() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        backing_mode="deferred",
    )
    policy = SAVERAdvisoryCachePolicy(
        CHAIN_SURVIVAL_CANDIDATE_WINDOW + 1,
        coordinator,
    )
    window = tuple(
        _key(100 + index)
        for index in range(CHAIN_SURVIVAL_CANDIDATE_WINDOW)
    )
    outside = _key(200)
    for index, key in enumerate((*window, outside)):
        policy.insert(key, _block(index))
    coordinator.request_urgent_backing(window)
    coordinator.mark_ssd_result(outside, success=True)

    assert policy.first_admission_reference((), req_id="bounded") is None
    assert tuple(policy.blocks) == (*window, outside)


def test_eviction_shortfall_reports_candidate_shortage_and_pop_clears() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
        backing_mode="deferred",
        expected_kv_groups=2,
    )
    policy = SAVERAdvisoryCachePolicy(3, coordinator)
    group = (_key(90, 0), _key(90, 1))
    referenced = _key(91, 0)
    policy.insert(group[0], _block(0))
    policy.insert(group[1], _block(1))
    policy.insert(referenced, _block(2, refs=1))
    coordinator.request_urgent_backing(group)

    assert policy.evict(2, {group[0]}) is None
    assert policy.pop_eviction_shortfall() == {
        "failure_class": "candidate_shortage",
        "required_evictions": 2,
        "eligible_eviction_blocks": 1,
        "safe_candidate_blocks": 0,
        "unsafe_shortfall_blocks": 0,
        "global_safe_eligible_blocks": 0,
        "ssd_backed_safe_candidate_blocks": 0,
        "global_ssd_backed_safe_eligible_blocks": 0,
        "droppable_safe_candidate_blocks": 0,
        "global_droppable_safe_eligible_blocks": 0,
        "retry_exhausted_safe_candidate_blocks": 0,
        "global_retry_exhausted_safe_eligible_blocks": 0,
        "exchangeable_complete_blocks": 0,
        "global_exchangeable_complete_blocks": 0,
    }
    assert policy.pop_eviction_shortfall() is None


def test_eviction_shortfall_counts_only_exchangeable_complete_groups() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
        backing_mode="deferred",
        expected_kv_groups=2,
    )
    policy = SAVERAdvisoryCachePolicy(11, coordinator)
    unsafe = (_key(100, 0), _key(100, 1))
    safe_a = (_key(101, 0), _key(101, 1))
    safe_b = (_key(105, 0), _key(105, 1))
    protected = (_key(102, 0), _key(102, 1))
    referenced = (_key(103, 0), _key(103, 1))
    partial = _key(104, 0)
    keys = [*unsafe, *safe_a, *safe_b, *protected, *referenced, partial]
    for index, key in enumerate(keys):
        policy.insert(
            key,
            _block(index, refs=1 if key in referenced else 0),
        )
    coordinator.request_urgent_backing((*unsafe, *protected, *referenced, partial))
    for _ in range(coordinator.backing_retry_limit):
        coordinator.mark_ssd_result(partial, success=False)
    for key in safe_a:
        coordinator.mark_ssd_result(key, success=True)

    assert policy.evict(3, set(protected)) is None
    assert policy.pop_eviction_shortfall() == {
        "failure_class": "backing_shortage",
        "required_evictions": 3,
        "eligible_eviction_blocks": 7,
        "safe_candidate_blocks": 1,
        "unsafe_shortfall_blocks": 2,
        "global_safe_eligible_blocks": 5,
        "ssd_backed_safe_candidate_blocks": 1,
        "global_ssd_backed_safe_eligible_blocks": 2,
        "droppable_safe_candidate_blocks": 0,
        "global_droppable_safe_eligible_blocks": 3,
        "retry_exhausted_safe_candidate_blocks": 0,
        "global_retry_exhausted_safe_eligible_blocks": 0,
        "exchangeable_complete_blocks": 2,
        "global_exchangeable_complete_blocks": 2,
    }
    assert tuple(policy.blocks) == tuple(keys)


def test_promotion_eviction_scans_global_ssd_backed_lru_and_filters() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
        backing_mode="deferred",
    )
    policy = SAVERAdvisoryCachePolicy(6, coordinator)
    unsafe = (_key(110), _key(111))
    protected = _key(112)
    referenced = _key(113)
    backed = (_key(114), _key(115))
    keys = [*unsafe, protected, referenced, *backed]
    for index, key in enumerate(keys):
        policy.insert(key, _block(index, refs=1 if key == referenced else 0))
    coordinator.request_urgent_backing(unsafe)
    for key in (protected, referenced, *backed):
        coordinator.mark_ssd_result(key, success=True)
    policy.stage_eviction_once("promotion", promotion=True)

    victims = policy.evict(2, {protected})

    assert victims is not None
    assert [key for key, _block_status in victims] == list(backed)
    assert all(key in policy.blocks for key in unsafe)
    assert policy.pop_promotion_eviction_action() == {
        "required_evictions": 2,
        "initial_safe_blocks": 0,
        "selected_ssd_backed_blocks": 2,
    }
    assert policy.pop_promotion_eviction_action() is None
    assert policy.pop_eviction_shortfall() is None


@pytest.mark.parametrize("change", ("ref", "protected", "order"))
def test_promotion_shortfall_offer_rechecks_safety_but_not_lru_order(
    change: str,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
        backing_mode="deferred",
    )
    policy = SAVERAdvisoryCachePolicy(4, coordinator)
    droppable, unsafe, backed_a, backed_b = [_key(116 + index) for index in range(4)]
    for index, key in enumerate((droppable, unsafe, backed_a, backed_b)):
        policy.insert(key, _block(index))
    coordinator.request_urgent_backing((unsafe,))
    coordinator.mark_ssd_result(backed_a, success=True)
    coordinator.mark_ssd_result(backed_b, success=True)
    policy.stage_eviction_once("offer", promotion=True)

    assert policy.evict(3, set()) is None
    offer = policy.pop_promotion_source_slot_offer()

    assert offer == PromotionSourceSlotOffer(
        victim_keys=(droppable, unsafe, backed_a),
        exchange_keys=(droppable, unsafe),
        initial_safe_blocks=2,
    )
    assert policy.pop_promotion_source_slot_offer() is None
    protected: set[bytes] = set()
    if change == "ref":
        policy.blocks[droppable].ref_cnt = 1
    elif change == "protected":
        protected.add(droppable)
    else:
        policy.touch((droppable,))
    policy.stage_eviction_once("exact", offer, promotion=True)
    victims = policy.evict(3, protected)
    if change == "order":
        assert victims is not None
        assert tuple(key for key, _block_status in victims) == offer.victim_keys
        assert tuple(policy.blocks) == (backed_b,)
    else:
        assert victims is None
        assert set(policy.blocks) == {droppable, unsafe, backed_a, backed_b}
    assert policy.pop_promotion_source_slot_offer() is None


def test_promotion_offer_keeps_exact_victims_when_older_ref_is_released() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
        backing_mode="deferred",
    )
    policy = SAVERAdvisoryCachePolicy(3, coordinator)
    older, victim_a, victim_b = (_key(124), _key(125), _key(126))
    policy.insert(older, _block(0, refs=1))
    policy.insert(victim_a, _block(1))
    policy.insert(victim_b, _block(2))
    coordinator.request_urgent_backing((victim_a, victim_b))
    policy.stage_eviction_once("offer", promotion=True)

    assert policy.evict(2, set()) is None
    offer = policy.pop_promotion_source_slot_offer()
    assert offer == PromotionSourceSlotOffer(
        victim_keys=(victim_a, victim_b),
        exchange_keys=(victim_a, victim_b),
        initial_safe_blocks=0,
    )

    policy.blocks[older].ref_cnt = 0
    policy.stage_eviction_once("terminal", offer, promotion=True)
    victims = policy.evict(2, set())

    assert victims is not None
    assert tuple(key for key, _block_status in victims) == (victim_a, victim_b)
    assert tuple(policy.blocks) == (older,)


@pytest.mark.parametrize(
    "change", ("duplicate", "missing", "not_ready", "incomplete")
)
def test_promotion_offer_rejects_invalid_terminal_victim_set(change: str) -> None:
    expected_groups = 2 if change == "incomplete" else 1
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        expected_kv_groups=expected_groups,
    )
    policy = SAVERAdvisoryCachePolicy(2, coordinator)
    victim = _key(127)
    policy.insert(victim, _block(0))
    victim_keys = (victim, victim) if change == "duplicate" else (victim,)
    offer = PromotionSourceSlotOffer(victim_keys, victim_keys, 0)
    if change == "missing":
        policy.remove(victim)
    elif change == "not_ready":
        policy.blocks[victim].ref_cnt = -1
    policy.stage_eviction_once("terminal", offer, promotion=True)

    assert policy.evict(len(victim_keys), set()) is None


def test_nonpromotion_eviction_does_not_scan_global_ssd_backed_blocks() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
        backing_mode="deferred",
    )
    policy = SAVERAdvisoryCachePolicy(4, coordinator)
    unsafe = (_key(120), _key(121))
    backed = (_key(122), _key(123))
    for index, key in enumerate((*unsafe, *backed)):
        policy.insert(key, _block(index))
    coordinator.request_urgent_backing(unsafe)
    for key in backed:
        coordinator.mark_ssd_result(key, success=True)
    policy.stage_eviction_once("store")

    assert policy.evict(2, set()) is None
    assert tuple(policy.blocks) == (*unsafe, *backed)
    assert policy.pop_promotion_eviction_action() is None
    assert policy.pop_eviction_shortfall() is not None


def test_chain_promotion_does_not_scan_beyond_oldest_64_window() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        backing_mode="deferred",
    )
    policy = SAVERAdvisoryCachePolicy(
        CHAIN_SURVIVAL_CANDIDATE_WINDOW + 1,
        coordinator,
    )
    window = [
        _key(130 + index)
        for index in range(CHAIN_SURVIVAL_CANDIDATE_WINDOW)
    ]
    outside = _key(250)
    for index, key in enumerate((*window, outside)):
        policy.insert(key, _block(index))
    coordinator.request_urgent_backing(window)
    coordinator.mark_ssd_result(outside, success=True)
    policy.stage_eviction_once("chain-promotion", promotion=True)

    assert policy.evict(1, set()) is None
    assert tuple(policy.blocks) == (*window, outside)
    assert policy.pop_promotion_eviction_action() is None
    offer = policy.pop_promotion_source_slot_offer()
    assert offer is not None
    assert offer.victim_keys == (window[0],)
    assert outside not in offer.victim_keys
    assert policy.pop_eviction_shortfall() is None


def test_regret2_promotion_passes_native_safe_baseline_to_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        ssd_enabled=True,
        backing_mode="deferred",
    )
    policy = SAVERAdvisoryCachePolicy(
        CHAIN_SURVIVAL_CANDIDATE_WINDOW + 1,
        coordinator,
    )
    unsafe = tuple(
        _key(128 + index)
        for index in range(CHAIN_SURVIVAL_CANDIDATE_WINDOW)
    )
    safe_outside_window = _key(250)
    for index, key in enumerate((*unsafe, safe_outside_window)):
        policy.insert(key, _block(index))
    coordinator.request_urgent_backing(unsafe)
    captured: dict[str, tuple[bytes, ...]] = {}

    def observe_baseline(baseline, *_args, **_kwargs):
        captured["keys"] = baseline.physical_keys
        return None

    monkeypatch.setattr(
        coordinator,
        "select_indexed_regret2_eviction",
        observe_baseline,
    )
    policy.stage_eviction_once("regret2-promotion", promotion=True)

    victims = policy.evict(1, set())

    assert victims is not None
    assert [key for key, _block_status in victims] == [safe_outside_window]
    assert captured["keys"] == (safe_outside_window,)
    assert all(key in policy.blocks for key in unsafe)
    assert policy.pop_promotion_source_slot_offer() is None
    assert policy.pop_eviction_shortfall() is None


def test_regret2_cpu_baseline_comes_from_ordered_dict_not_resident_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
    )
    policy = SAVERAdvisoryCachePolicy(3, coordinator)
    oldest, middle, newest = _key(247), _key(248), _key(249)
    for index, key in enumerate((oldest, middle, newest)):
        policy.insert(key, _block(index))
    coordinator._state(oldest).reuse_count = 100
    coordinator.refresh_resident("cpu", oldest)
    captured: dict[str, tuple[bytes, ...]] = {}

    def observe_baseline(baseline, *_args, **_kwargs):
        captured["keys"] = baseline.physical_keys
        return None

    monkeypatch.setattr(
        coordinator,
        "select_indexed_regret2_eviction",
        observe_baseline,
    )

    victims = policy.evict(1, set())

    assert victims is not None
    assert [key for key, _block_status in victims] == [oldest]
    assert captured["keys"] == (oldest,)


def test_gpu_regret2_reuse_priority_uses_expected_closure_loss() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
    )
    early, late = _key(240), _key(241)
    coordinator.prefix_closure_mode = "online"
    coordinator.prefix_closure_index = SimpleNamespace(
        closure_externality=lambda content_id, _tier: SimpleNamespace(
            available=True,
            successor_tokens=160 if content_id == b"early" else 0,
        )
    )
    coordinator._state(late).reuse_count = 9
    coordinator._state(late).finished_owners = 9
    groups = (
        _Regret2CandidateGroup(b"early", (early,), 1, 1),
        _Regret2CandidateGroup(b"late", (late,), 1, 2),
    )

    priorities = coordinator._regret2_closure_priorities(groups, "gpu")

    assert priorities is not None
    assert priorities[b"late"] < priorities[b"early"]


def test_indexed_regret2_reuse_plan_uses_expected_closure_loss() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
    )
    coordinator.prefix_closure_mode = "online"
    coordinator.prefix_closure_index = SimpleNamespace(
        closure_externality=lambda content_id, _tier: SimpleNamespace(
            available=True,
            successor_tokens=160 if content_id == b"early" else 0,
        )
    )
    early, late = _key(242), _key(243)
    candidates = (
        ResidentCandidate(
            "cpu",
            b"early",
            (early,),
            1,
            1,
            ResidentValue(0, 0, 0, 0),
            1,
            1,
        ),
        ResidentCandidate(
            "cpu",
            b"late",
            (late,),
            1,
            2,
            ResidentValue(9, 9, 0, 1),
            2,
            2,
        ),
    )
    plan = coordinator._indexed_closure_value_plan("cpu", 1, candidates)

    assert plan is not None
    assert plan.logical_content_ids == (b"late",)


@pytest.mark.parametrize("tier", ("cpu", "ssd"))
def test_indexed_closure_can_select_outside_plain_reuse_top_k(
    tier: str,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
    )
    plain_top, closure_safe = _key(244), _key(245)
    if tier == "cpu":
        coordinator.mark_cpu_resident(plain_top, True)
        coordinator.mark_cpu_resident(closure_safe, True)
    else:
        coordinator.mark_ssd_result(plain_top, success=True)
        coordinator.mark_ssd_result(closure_safe, success=True)
    coordinator._state(closure_safe).reuse_count = 9
    coordinator._state(closure_safe).finished_owners = 9
    coordinator.refresh_resident(tier, closure_safe)
    legal = lambda _candidate: True

    plain = coordinator.resident_candidates.reuse_plan(
        tier, "reuse_prefix", 1, legal
    )
    assert plain is not None
    assert plain.physical_keys == (plain_top,)

    coordinator.prefix_closure_mode = "online"
    coordinator.prefix_closure_index = SimpleNamespace(
        closure_externality=lambda content_id, _tier: SimpleNamespace(
            available=True,
            successor_tokens=(
                160
                if content_id == coordinator.content_id(plain_top)
                else 0
            ),
        )
    )
    closure = coordinator.make_regret2_reuse_plan(tier, 1, legal)

    assert closure is not None
    assert closure.physical_keys == (closure_safe,)


def test_gpu_closure_unavailable_uses_exact_lru_plan() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
    )
    coordinator.prefix_closure_mode = "online"
    coordinator.prefix_closure_index = SimpleNamespace(
        closure_externality=lambda _content_id, _tier: SimpleNamespace(
            available=False,
            successor_tokens=0,
        )
    )
    lru, plain_reuse = _key(246), _key(247)
    coordinator._state(lru).reuse_count = 100
    baseline = coordinator.make_regret2_baseline_plan("lru", (lru,))
    assert baseline is not None

    selected = coordinator.select_regret2_eviction(
        baseline,
        (lru, plain_reuse),
        tier="gpu",
        request_id="closure-unavailable",
    )

    assert selected == ((lru,), None, "regret2_experts_agree")


def test_gpu_online_closure_preserves_copied_unique_quota() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
    )
    coordinator.prefix_closure_mode = "online"
    copied = (_key(248), _key(249))
    unique = (_key(250), _key(251))
    for key in copied:
        coordinator.mark_cpu_resident(key, True)
    coordinator._state(unique[0]).reuse_count = 9
    coordinator._state(unique[0]).finished_owners = 9
    copied_content_ids = {coordinator.content_id(key) for key in copied}
    coordinator.prefix_closure_index = SimpleNamespace(
        closure_externality=lambda content_id, _tier: SimpleNamespace(
            available=True,
            successor_tokens=(
                160 if content_id in copied_content_ids else 0
            ),
        )
    )
    engine = coordinator.regret2_engine
    assert engine is not None
    engine._continuous_paired_advantages["gpu"].primary = 16.0
    baseline = coordinator.make_regret2_baseline_plan(
        "lru", (*copied, unique[0])
    )
    assert baseline is not None

    selected = coordinator.select_regret2_eviction(
        baseline,
        (*copied, *unique),
        tier="gpu",
        request_id="closure-quota",
    )

    assert selected is not None
    assert set(copied).issubset(selected[0])
    assert sum(key in copied for key in selected[0]) == 2
    assert sum(key in unique for key in selected[0]) == 1


def test_finish_feedback_scope_uses_completed_physical_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=1,
        policy_mode="regret2",
        regret2_loss_semantics="continuous_prefix_v1",
    )
    engine = coordinator.regret2_engine
    assert engine is not None
    scopes: list[int | None] = []
    finish = engine.finish_request

    def capture_scope(request_id: str, **kwargs):
        scopes.append(kwargs.get("reusable_prefix_blocks"))
        return finish(request_id, **kwargs)

    monkeypatch.setattr(engine, "finish_request", capture_scope)
    first, second, recomputed = _key(252), _key(253), _key(254)
    coordinator.touch((first, second, recomputed))

    coordinator.stage_new_blocks(
        "history-is-not-source",
        ((0, first), (1, second), (2, recomputed)),
    )
    coordinator.complete_access("history-is-not-source", 3)
    coordinator.finish_request("history-is-not-source")

    coordinator.stage_hits("physical-prefix", ((0, first),))
    coordinator.complete_access("physical-prefix", 1)
    coordinator.observe_external_load_feedback(
        (second,),
        "physical-prefix",
        {second: {"source": "cpu_primary"}},
        {second: 1},
    )
    coordinator.stage_new_blocks("physical-prefix", ((2, recomputed),))
    coordinator.complete_access("physical-prefix", 1)
    coordinator.finish_request("physical-prefix")

    assert scopes == [0, 2]


def test_destructive_promotion_rejects_when_no_cold_one_shot_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        ssd_enabled=True,
        backing_mode="deferred",
    )
    policy = SAVERAdvisoryCachePolicy(2, coordinator)
    victims = (_key(251), _key(252))
    for index, key in enumerate(victims):
        policy.insert(key, _block(index))
    monkeypatch.setattr(
        coordinator,
        "select_indexed_cold_last_copy",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        coordinator,
        "select_indexed_regret2_eviction",
        lambda *_args, **_kwargs: pytest.fail(
            "irreversible promotion must not use online expert arbitration"
        ),
    )
    policy.stage_eviction_once(
        "destructive-disagreement",
        promotion=True,
        destructive_promotion=True,
    )

    assert policy.evict(2, set()) is None
    assert tuple(policy.blocks) == victims


def test_sleeping_regret2_expert_yields_to_cpu_lru(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
    )
    policy = SAVERAdvisoryCachePolicy(2, coordinator)
    oldest, newest = _key(254), _key(255)
    policy.insert(oldest, _block(0))
    policy.insert(newest, _block(1))
    monkeypatch.setattr(
        coordinator,
        "select_indexed_regret2_eviction",
        lambda *_args, **_kwargs: None,
    )

    victims = policy.evict(1, set())

    assert victims is not None
    assert [key for key, _block_status in victims] == [oldest]
    assert tuple(policy.blocks) == (newest,)


def test_destructive_promotion_selects_cold_one_shot_before_reused_group() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        ssd_enabled=True,
        backing_mode="deferred",
    )
    policy = SAVERAdvisoryCachePolicy(2, coordinator)
    reused, cold = _key(253), _key(254)
    coordinator._state(reused).reuse_count = 1
    policy.insert(reused, _block(0))
    policy.insert(cold, _block(1))
    policy.stage_eviction_once(
        "destructive-cold",
        promotion=True,
        destructive_promotion=True,
    )

    victims = policy.evict(1, set())

    assert victims is not None
    assert [key for key, _block_status in victims] == [cold]
    assert reused in policy.blocks


def test_active_chain_promotion_offers_lru_victim_without_ranking_unsafe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        backing_mode="deferred",
        expected_kv_groups=2,
    )
    engine = coordinator.eviction_engine
    assert engine is not None
    _activate_chain(engine)
    oldest = (_key(251, 0), _key(251, 1))
    chain_victim = (_key(252, 0), _key(252, 1))
    _make_chain_content_hot(coordinator, oldest[0])
    residents = (*oldest, *chain_victim)
    policy = SAVERAdvisoryCachePolicy(len(residents), coordinator)
    for index, key in enumerate(residents):
        policy.insert(key, _block(index))
    coordinator.request_urgent_backing((oldest[1], chain_victim[1]))
    coordinator.mark_ssd_result(oldest[0], success=True)
    coordinator.mark_ssd_result(chain_victim[0], success=True)
    monkeypatch.setattr(
        coordinator,
        "rank_eviction_candidates",
        lambda *_args, **_kwargs: pytest.fail(
            "chain must not rank unsafe promotion victims"
        ),
    )
    policy.stage_eviction_once("promotion", promotion=True)

    assert policy.evict(2, set()) is None
    offer = policy.pop_promotion_source_slot_offer()
    assert offer == PromotionSourceSlotOffer(
        victim_keys=oldest,
        exchange_keys=(oldest[1],),
        initial_safe_blocks=1,
    )

    evicted_before = engine.state_summary()["ghost"][
        "actual_evicted_physical_blocks"
    ]
    policy.stage_eviction_once("promotion", offer, promotion=True)
    victims = policy.evict(2, set())
    assert victims is not None
    assert [key for key, _block_status in victims] == list(oldest)
    summary = engine.state_summary()
    assert (
        summary["ghost"]["actual_evicted_physical_blocks"]
        == evicted_before + 2
    )
    assert summary["ghost"]["count"] == 1


def test_active_chain_promotion_ranks_only_safe_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        backing_mode="deferred",
        expected_kv_groups=2,
    )
    engine = coordinator.eviction_engine
    assert engine is not None
    _activate_chain(engine)
    unsafe = (_key(246, 0), _key(246, 1))
    partial = (_key(247, 0), _key(247, 1))
    oldest_safe = (_key(248, 0), _key(248, 1))
    chain_victim = (_key(249, 0), _key(249, 1))
    _make_chain_content_hot(coordinator, oldest_safe[0])
    residents = (*unsafe, *partial, *oldest_safe, *chain_victim)
    policy = SAVERAdvisoryCachePolicy(len(residents), coordinator)
    for index, key in enumerate(residents):
        policy.insert(key, _block(index))
    coordinator.request_urgent_backing((*unsafe, partial[1]))
    for key in (partial[0], *oldest_safe, *chain_victim):
        coordinator.mark_ssd_result(key, success=True)
    ranked: list[bytes] = []
    original_rank = coordinator.rank_eviction_candidates

    def record_ranked_candidates(
        candidates: list[tuple[bytes, BlockStatus]],
        n: int,
        generation: int | None,
    ) -> list[bytes]:
        ranked.extend(key for key, _block_status in candidates)
        return original_rank(candidates, n, generation)

    monkeypatch.setattr(
        coordinator,
        "rank_eviction_candidates",
        record_ranked_candidates,
    )
    policy.stage_eviction_once("promotion", promotion=True)

    victims = policy.evict(2, set())
    assert victims is not None
    assert ranked == [*oldest_safe, *chain_victim]
    assert [key for key, _block_status in victims] == list(chain_victim)
    assert all(key in policy.blocks for key in (*unsafe, *partial))
    assert policy.pop_promotion_source_slot_offer() is None


def test_chain_promotion_evidence_fallback_offers_lru_victim() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        backing_mode="deferred",
    )
    policy = SAVERAdvisoryCachePolicy(3, coordinator)
    residents = (_key(254), _key(255), _key(249))
    for index, key in enumerate(residents):
        policy.insert(key, _block(index))
    coordinator.request_urgent_backing(residents)
    policy.stage_eviction_once("promotion", promotion=True)

    assert policy.evict(1, set()) is None
    assert policy.pop_promotion_source_slot_offer() == PromotionSourceSlotOffer(
        victim_keys=(residents[0],),
        exchange_keys=(residents[0],),
        initial_safe_blocks=0,
    )


@pytest.mark.parametrize("change", ("ref", "protected", "window"))
def test_chain_exact_promotion_rechecks_safety_but_not_window(change: str) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        backing_mode="deferred",
    )
    policy = SAVERAdvisoryCachePolicy(
        CHAIN_SURVIVAL_CANDIDATE_WINDOW + 1,
        coordinator,
    )
    residents = tuple(
        _key(150 + index)
        for index in range(CHAIN_SURVIVAL_CANDIDATE_WINDOW + 1)
    )
    for index, key in enumerate(residents):
        policy.insert(key, _block(index))
    coordinator.request_urgent_backing(residents)
    policy.stage_eviction_once("promotion", promotion=True)
    assert policy.evict(1, set()) is None
    offer = policy.pop_promotion_source_slot_offer()
    assert offer is not None
    selected = offer.victim_keys[0]

    protected: set[bytes] = set()
    if change == "ref":
        policy.blocks[selected].ref_cnt = 1
    elif change == "protected":
        protected.add(selected)
    else:
        policy.touch((selected,))
    policy.stage_eviction_once("promotion", offer, promotion=True)

    victims = policy.evict(1, protected)
    if change == "window":
        assert victims is not None
        assert [key for key, _block_status in victims] == [selected]
        assert selected not in policy.blocks
    else:
        assert victims is None
        assert selected in policy.blocks


@pytest.mark.parametrize("change", (None, "ref", "protected", "touch"))
def test_chain_promotion_larger_than_window_offers_exact_global_lru(
    change: str | None,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        backing_mode="deferred",
    )
    required = CHAIN_SURVIVAL_CANDIDATE_WINDOW + 16
    policy = SAVERAdvisoryCachePolicy(required, coordinator)
    residents = tuple(_key(index) for index in range(required))
    for index, key in enumerate(residents):
        policy.insert(key, _block(index))
    coordinator.request_urgent_backing(residents)
    policy.stage_eviction_once("promotion", promotion=True)

    assert policy.evict(required, set()) is None
    offer = policy.pop_promotion_source_slot_offer()
    assert offer == PromotionSourceSlotOffer(
        victim_keys=residents,
        exchange_keys=residents,
        initial_safe_blocks=0,
    )
    protected: set[bytes] = set()
    if change == "ref":
        policy.blocks[residents[0]].ref_cnt = 1
    elif change == "protected":
        protected.add(residents[0])
    elif change == "touch":
        policy.touch((residents[0],))
    policy.stage_eviction_once("promotion", offer, promotion=True)

    victims = policy.evict(required, protected)
    if change in (None, "touch"):
        assert victims is not None
        assert tuple(key for key, _block_status in victims) == residents
    else:
        assert victims is None
        assert set(policy.blocks) == set(residents)


def test_chain_needs_committed_ghost_evidence_before_takeover() -> None:
    engine = EvidenceGatedChainSurvivalEngine()
    candidates = tuple(
        ChainSurvivalCandidate(bytes([index]), (index,), 1)
        for index in range(3)
    )

    decision = engine.select_victims(candidates, 1, pressure=1.0)

    assert decision.lru_fallback is True
    assert decision.reason == "chain_survival_insufficient_ghost_evidence_hard_lru"


@pytest.mark.parametrize(
    ("pressure", "reason"),
    (
        (0.2, "chain_survival_low_pressure_hard_lru"),
        (1.0, "chain_survival_insufficient_ghost_evidence_hard_lru"),
    ),
)
def test_chain_preflight_reports_select_victim_hard_lru_reason(
    pressure: float, reason: str
) -> None:
    preflight_engine = EvidenceGatedChainSurvivalEngine()
    selection_engine = EvidenceGatedChainSurvivalEngine()

    assert (
        preflight_engine.preflight_lru_fallback_reason(pressure=pressure)
        == reason
    )
    assert (
        selection_engine.select_victims((), 1, pressure=pressure).reason
        == reason
    )


def test_chain_records_ghost_only_after_exact_terminal_application() -> None:
    engine = EvidenceGatedChainSurvivalEngine()
    group = ChainSurvivalEvictionGroup(b"content", (b"a", b"b"), 2, 2, (0, 1))

    assert engine.close_eviction_decision(1, (group,), (b"a",)) == 0
    assert engine.state_summary()["ghost"]["count"] == 0
    assert engine.close_eviction_decision(1, (group,), (b"a", b"b")) == 1
    assert engine.state_summary()["ghost"]["count"] == 1


def test_chain_request_commit_and_abort_are_transactional() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16, policy_mode="chain", expected_kv_groups=2
    )
    keys = (_key(1, 0), _key(1, 1))

    coordinator.observe_request(keys, "clean")
    coordinator.touch(keys, "clean")
    coordinator.finish_request("clean")
    summary = coordinator.eviction_engine.state_summary()
    assert summary["committed_chain_count"] == 1
    assert summary["content_metadata"]["count"] == 1
    assert coordinator.snapshot(keys[0]).request_seen_count == 1

    coordinator.observe_request(keys, "terminal-abort")
    coordinator.touch(keys, "terminal-abort")
    coordinator.finish_request("terminal-abort", commit_allowed=False)
    summary = coordinator.eviction_engine.state_summary()
    assert summary["committed_chain_count"] == 1
    assert summary["aborted_chain_count"] == 1
    assert coordinator.snapshot(keys[0]).request_seen_count == 1

    created = coordinator.begin_request("abort")
    coordinator.observe_request(keys, "abort")
    coordinator.touch((keys[0],), "abort")
    coordinator.rollback_request_start("abort", created=created)
    summary = coordinator.eviction_engine.state_summary()
    assert summary["committed_chain_count"] == 1
    assert summary["aborted_chain_count"] == 2
    assert coordinator.snapshot(keys[0]).request_seen_count == 1


def test_chain_feedback_waits_for_complete_kv_group() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16, policy_mode="chain", expected_kv_groups=2
    )
    keys = (_key(2, 0), _key(2, 1))
    coordinator.observe_request(keys, "request")

    coordinator.touch((keys[0],), "request")
    coordinator.finish_request("request")

    summary = coordinator.eviction_engine.state_summary()
    assert summary["committed_chain_count"] == 1
    assert summary["content_metadata"]["count"] == 0


def test_chain_ranking_uses_only_complete_groups_in_oldest_64_window() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16, policy_mode="chain", expected_kv_groups=2
    )
    assert coordinator.eviction_engine is not None
    _activate_chain(coordinator.eviction_engine)
    policy = SAVERAdvisoryCachePolicy(80, coordinator)
    incomplete = _key(10, 0)
    policy.insert(incomplete, _block(0))
    for index in range(1, CHAIN_SURVIVAL_CANDIDATE_WINDOW):
        policy.insert(_key(10 + index, 0), _block(index))
    outside = (_key(250, 0), _key(250, 1))
    policy.insert(outside[0], _block(64))
    policy.insert(outside[1], _block(65))

    victims = policy.evict(2, set())

    assert victims is not None
    selected = {key for key, _block_status in victims}
    # No complete two-way group exists in the window, so chain hard-falls back
    # to the physical LRU prefix instead of reaching beyond the 64-block bound.
    assert selected == {_key(10, 0), _key(11, 0)}
    assert not selected.intersection(outside)


def test_adaptive_store_frontier_expands_on_second_request() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        store_admission_mode="adaptive",
        store_probation_tokens=16,
        store_frontier_growth_factor=2,
    )
    keys = (_key(5), _key(6))
    coordinator.observe_request(keys, "first")
    first = coordinator.decide_store_prefix(keys, req_id="first")
    coordinator.finish_request("first")
    coordinator.observe_request(keys, "second")
    second = coordinator.decide_store_prefix(keys, req_id="second")

    assert first[keys[0]].admit is True
    assert first[keys[1]].admit is False
    assert second[keys[1]].admit is True


def test_adaptive_store_frontier_starts_after_initial_gpu_prefix() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        store_admission_mode="adaptive",
        store_probation_tokens=16 * 64,
        store_frontier_growth_factor=4,
    )
    large_request = tuple(_key(100 + index) for index in range(93))
    coordinator.observe_request(large_request, "cold-large")
    cold = coordinator.decide_store_prefix(large_request, req_id="cold-large")
    assert sum(decision.admit for decision in cold.values()) == 64
    assert all(not cold[key].admit for key in large_request[64:])
    coordinator.finish_request("cold-large")

    prefix = tuple(_key(index) for index in range(64))
    suffix = tuple(_key(64 + index) for index in range(29))
    coordinator.observe_request(prefix, "prime")
    prime = coordinator.decide_store_prefix(prefix, req_id="prime")
    assert all(decision.admit for decision in prime.values())
    coordinator.finish_request("prime")

    coordinator.record_initial_gpu_prefix("growth", 64)
    full_request = (*prefix, *suffix)
    coordinator.observe_request(full_request, "growth")
    growth = coordinator.decide_store_prefix(full_request, req_id="growth")

    assert all(growth[key].admit for key in suffix)
    assert [coordinator.snapshot(key).token_start for key in suffix] == [
        16 * position for position in range(64, 93)
    ]


def test_adaptive_store_frontier_keeps_absolute_limit_without_initial_prefix() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        store_admission_mode="adaptive",
        store_probation_tokens=16 * 64,
        store_frontier_growth_factor=4,
    )
    prefix = tuple(_key(120 + index) for index in range(64))
    suffix = tuple(_key(184 + index) for index in range(29))
    coordinator.observe_request(prefix, "prefix")
    coordinator.finish_request("prefix")

    full_request = (*prefix, *suffix)
    coordinator.observe_request(full_request, "unmarked")
    decisions = coordinator.decide_store_prefix(full_request, req_id="unmarked")

    assert all(not decisions[key].admit for key in suffix)


def test_backing_reserve_counts_backed_and_inflight_cpu_blocks() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16, policy_mode="lru", ssd_enabled=True
    )
    backed, inflight, unbacked = (_key(40), _key(41), _key(42))
    for key in (backed, inflight, unbacked):
        coordinator.mark_cpu_resident(key, True)
    coordinator.mark_ssd_result(backed, success=True)
    coordinator.mark_ssd_pending(inflight)

    assert coordinator.backing_reserve_counts() == (1, 1)


def test_successful_backing_can_be_evicted_and_staged_again() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
        backing_retry_limit=2,
    )
    key = _key(43)
    coordinator.mark_cpu_resident(key, True)

    for _ in range(3):
        coordinator.request_urgent_backing((key,))
        assert coordinator.should_schedule_backing(key) is True
        coordinator.mark_ssd_pending(key)
        coordinator.request_urgent_backing((key,))
        assert coordinator.urgent_backing_keys() == (key,)
        assert coordinator.should_schedule_backing(key) is False
        coordinator.mark_ssd_result(key, success=True)
        assert coordinator.urgent_backing_keys() == ()
        coordinator.mark_ssd_absent(key)

    assert coordinator._states[key].ssd_backing_attempts == 0
    coordinator.request_urgent_backing((key,))
    assert coordinator.should_schedule_backing(key) is True
    assert coordinator.can_evict_without_backing(key) is False


@pytest.mark.parametrize("terminal", ("failure", "cancel", "resource_skip"))
def test_urgent_backing_retries_failures_until_limit(terminal: str) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
        backing_retry_limit=2,
    )
    key = _key(44)
    coordinator.mark_cpu_resident(key, True)
    coordinator.request_urgent_backing((key,))

    for attempt in range(2):
        coordinator.mark_ssd_pending(key)
        assert coordinator.urgent_backing_keys() == (key,)
        assert coordinator.should_schedule_backing(key) is False
        if terminal == "failure":
            coordinator.mark_ssd_result(key, success=False)
        elif terminal == "cancel":
            coordinator.mark_ssd_cancelled(key)
        else:
            coordinator.mark_ssd_skipped(key, reason="write_backpressure")
        assert coordinator._states[key].ssd_backing_attempts == attempt + 1
        assert coordinator.urgent_backing_keys() == (
            (key,) if attempt == 0 else ()
        )

    assert coordinator.should_schedule_backing(key) is False


def test_urgent_backing_is_removed_with_cpu_content() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
    )
    policy = SAVERAdvisoryCachePolicy(1, coordinator)
    key = _key(45)
    policy.insert(key, _block(0))
    coordinator.request_urgent_backing((key,))

    policy.remove(key)

    assert coordinator.urgent_backing_keys() == ()
    assert coordinator.should_persist(key) is False
