from src.saver.runtime import (
    AdmissionSignals,
    PolicySignals,
    SAVERAdmissionPolicy,
    SAVERPolicyEngine,
)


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
