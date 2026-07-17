from src.saver.runtime import (
    AdmissionSignals,
    MovementJob,
    MovementScheduler,
    PolicySignals,
    SAVERAdmissionPolicy,
    SAVERCatalog,
    SAVERObjectState,
    SAVERPolicyEngine,
    SAVERRuntime,
)
from src.saver.storage import Tier


def test_catalog_counts_only_complete_ready_prefix():
    SAVERCatalog.clear_global_state()
    catalog = SAVERCatalog()
    catalog.set_known_layers(["layer.0", "layer.1"])

    catalog.mark_layer_ready("k0", "layer.0", tier=Tier.CPU)
    catalog.mark_layer_ready("k0", "layer.1", tier=Tier.CPU)
    catalog.mark_layer_ready("k1", "layer.0", tier=Tier.CPU)
    catalog.mark_layer_ready("k2", "layer.0", tier=Tier.CPU)
    catalog.mark_layer_ready("k2", "layer.1", tier=Tier.CPU)

    assert catalog.count_complete_prefix(["k0", "k1", "k2"]) == 1
    assert catalog.get("k0").state == SAVERObjectState.CPU_READY
    assert catalog.get("k1").state == SAVERObjectState.STORING_TO_CPU


def test_catalog_generation_rejects_stale_transition():
    SAVERCatalog.clear_global_state()
    catalog = SAVERCatalog()
    catalog.set_known_layers(["layer.0"])
    catalog.mark_layer_ready("k0", "layer.0", tier=Tier.CPU)

    old_generation = catalog.begin_transition("k0", SAVERObjectState.DEMOTING_TO_SSD)
    new_generation = catalog.begin_transition("k0", SAVERObjectState.STAGING_TO_CPU)

    assert not catalog.finish_transition("k0", old_generation, Tier.SSD)
    assert catalog.finish_transition("k0", new_generation, Tier.CPU)
    assert catalog.get("k0").state == SAVERObjectState.CPU_READY


def test_movement_scheduler_priority_and_expiry():
    scheduler = MovementScheduler(max_pending=3)
    low = MovementJob("low", Tier.CPU, Tier.SSD, generation=1, priority=1.0)
    high = MovementJob("high", Tier.SSD, Tier.CPU, generation=1, priority=5.0)
    expired = MovementJob(
        "expired",
        Tier.CPU,
        Tier.SSD,
        generation=1,
        priority=10.0,
        deadline_ns=1,
    )

    assert scheduler.submit(low) == 1
    assert scheduler.submit(high) == 2
    assert scheduler.submit(expired) == 3

    first = scheduler.pop_ready(now_ns=10)
    assert first is not None
    assert first.key == "high"
    assert scheduler.complete(first.job_id) is first
    assert scheduler.stats()["completed"] == 1
    assert scheduler.stats()["expired"] == 1


def test_runtime_restores_catalog_when_movement_queue_rejects_job():
    SAVERCatalog.clear_global_state()
    runtime = SAVERRuntime(movement=MovementScheduler(max_pending=0))
    runtime.set_known_layers(["layer.0"])
    runtime.record_layer_saved("k0", "layer.0", tier=Tier.CPU)

    job_id = runtime.enqueue_transition(
        "k0",
        source_tier=Tier.CPU,
        target_tier=Tier.SSD,
        state=SAVERObjectState.DEMOTING_TO_SSD,
    )

    assert job_id is None
    record = runtime.catalog.get("k0")
    assert record.state == SAVERObjectState.CPU_READY
    assert record.last_error == "movement queue full"


def test_runtime_restores_catalog_when_movement_deadline_expires():
    SAVERCatalog.clear_global_state()
    runtime = SAVERRuntime()
    runtime.set_known_layers(["layer.0"])
    runtime.record_layer_saved("k0", "layer.0", tier=Tier.CPU)
    assert runtime.enqueue_transition(
        "k0",
        source_tier=Tier.CPU,
        target_tier=Tier.SSD,
        state=SAVERObjectState.DEMOTING_TO_SSD,
        deadline_ms=0,
    ) is not None

    assert runtime.movement.pop_ready(now_ns=2**63 - 1) is None
    assert runtime.reconcile_expired_transitions() == 1
    record = runtime.catalog.get("k0")
    assert record.state == SAVERObjectState.CPU_READY
    assert record.last_error == "movement deadline expired"


def test_admission_prefers_apc_when_it_already_covers_saved_tokens():
    policy = SAVERAdmissionPolicy()
    decision = policy.decide_load(AdmissionSignals(saved_tokens=128, apc_tokens=128))

    assert not decision.admit
    assert decision.reason == "apc_already_better"


def test_admission_does_not_treat_unavailable_costs_as_zero_measurements():
    policy = SAVERAdmissionPolicy()

    decision = policy.decide_load(
        AdmissionSignals(
            saved_tokens=128,
            apc_tokens=None,
            recompute_cost_us=None,
            load_cost_us=None,
        )
    )

    assert decision.admit
    assert decision.reason == "external_kv_beneficial"


def test_store_admission_rejects_low_reuse_at_hot_cpu_watermark():
    policy = SAVERAdmissionPolicy()
    decision = policy.decide_store(AdmissionSignals(
        token_count=64,
        saved_tokens=64,
        cpu_pressure=policy.cpu_hot_ratio,
        reuse_probability=policy.min_reuse_probability / 2,
    ))

    assert not decision.admit
    assert decision.reason == "cpu_hot_low_reuse"


def test_store_admission_bounds_first_request_prefix_production():
    policy = SAVERAdmissionPolicy(store_tokens_per_observation=256)

    first = policy.decide_store(
        AdmissionSignals(
            token_start=240,
            token_count=16,
            request_seen_count=1,
        )
    )
    tail = policy.decide_store(
        AdmissionSignals(
            token_start=256,
            token_count=16,
            request_seen_count=1,
        )
    )
    repeated = policy.decide_store(
        AdmissionSignals(
            token_start=256,
            token_count=16,
            request_seen_count=2,
        )
    )
    repeated_tail = policy.decide_store(
        AdmissionSignals(
            token_start=512,
            token_count=16,
            request_seen_count=2,
        )
    )
    third_owner = policy.decide_store(
        AdmissionSignals(
            token_start=512,
            token_count=16,
            request_seen_count=3,
        )
    )

    assert first.admit
    assert not tail.admit
    assert tail.reason == "first_request_probation_limit"
    assert repeated.admit
    assert not repeated_tail.admit
    assert repeated_tail.reason == "prefix_observation_budget"
    assert third_owner.admit


def test_adaptive_store_does_not_use_cpu_pressure_as_implicit_ssd_admission():
    policy = SAVERAdmissionPolicy(
        min_ssd_saved_tokens=16,
        pressure_demote_store=False,
        min_reuse_probability=0.25,
    )

    decision = policy.decide_store(
        AdmissionSignals(
            token_count=16,
            saved_tokens=16,
            cpu_pressure=0.95,
            ssd_pressure=0.1,
            request_seen_count=2,
            reuse_probability=0.16,
        )
    )

    assert not decision.admit
    assert decision.reason == "cpu_hot_low_reuse"


def test_backing_admission_requires_repeat_and_positive_cost_margin():
    policy = SAVERAdmissionPolicy(min_ssd_saved_tokens=16)
    base = dict(
        saved_tokens=256,
        reuse_probability=0.5,
        ssd_pressure=0.1,
        pending_ssd_jobs=0,
    )

    assert not policy.decide_backing(
        AdmissionSignals(**base, request_seen_count=1)
    ).admit
    expensive = policy.decide_backing(
        AdmissionSignals(
            **base,
            request_seen_count=2,
            ssd_store_cost_us=400,
            load_cost_us=400,
            recompute_cost_us=500,
        )
    )
    beneficial = policy.decide_backing(
        AdmissionSignals(
            **base,
            request_seen_count=2,
            ssd_store_cost_us=100,
            load_cost_us=100,
            recompute_cost_us=500,
        )
    )

    assert not expensive.admit
    assert expensive.reason == "backing_not_cheaper"
    assert beneficial.admit
    assert beneficial.reason == "backing_cost_beneficial"
    unmeasured = policy.decide_backing(
        AdmissionSignals(**base, request_seen_count=2, reuse_count=0)
    )
    reused = policy.decide_backing(
        AdmissionSignals(**base, request_seen_count=2, reuse_count=1)
    )
    assert not unmeasured.admit
    assert unmeasured.reason == "backing_cost_unavailable"
    assert reused.admit
    assert reused.reason == "backing_reuse_evidence"


def test_policy_feedback_changes_online_weights():
    engine = SAVERPolicyEngine()
    before = engine.weights()["drop"]

    engine.record_feedback("k0", ghost_hit=True)

    assert engine.weights()["drop"] < before
    assert engine.predict_reuse(PolicySignals(key="k0", ghost_hit=True)) > 0.0


def test_runtime_lookup_and_transition_lifecycle():
    SAVERCatalog.clear_global_state()
    runtime = SAVERRuntime(block_size=16)
    runtime.set_known_layers(["layer.0"])
    runtime.record_layer_saved("k0", "layer.0", block_id=0, tier=Tier.CPU)

    lookup = runtime.plan_load(["k0"], apc_tokens=0, recompute_cost_us=2000, load_cost_us=100)
    assert lookup.complete_blocks == 1
    assert lookup.complete_tokens == 16
    assert runtime.catalog.get("k0").pin_count == 1

    job_id = runtime.enqueue_transition(
        "k0",
        source_tier=Tier.CPU,
        target_tier=Tier.SSD,
        state=SAVERObjectState.DEMOTING_TO_SSD,
        priority=1.0,
    )
    assert job_id is not None
    job = runtime.movement.pop_ready()
    assert job is not None
    assert runtime.complete_transition(job.job_id)
    assert runtime.catalog.get("k0").state == SAVERObjectState.SSD_READY


def test_runtime_exposes_rejected_load_decision_without_pinning():
    SAVERCatalog.clear_global_state()
    runtime = SAVERRuntime(block_size=16)
    runtime.set_known_layers(["layer.0"])
    runtime.record_layer_saved("k0", "layer.0", tier=Tier.CPU)

    lookup, decision = runtime.evaluate_load(
        ["k0"],
        apc_tokens=16,
        recompute_cost_us=2000,
        load_cost_us=100,
    )

    assert lookup.complete_blocks == 0
    assert decision is not None and not decision.admit
    assert decision.reason == "apc_already_better"
    assert runtime.catalog.get("k0").pin_count == 0


def test_catalog_state_is_shared_and_clearable():
    SAVERCatalog.clear_global_state()
    writer = SAVERCatalog()
    reader = SAVERCatalog()
    writer.set_known_layers(["layer.0"])
    writer.mark_layer_ready("k0", "layer.0", tier=Tier.CPU)

    assert reader.count_complete_prefix(["k0"]) == 1

    SAVERCatalog.clear_global_state()
    assert reader.count_complete_prefix(["k0"]) == 0
