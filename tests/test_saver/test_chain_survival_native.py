"""Focused tests for the production chain victim ranking."""

from __future__ import annotations

from src.saver.engine.chain_survival import (
    ChainSurvivalCandidate,
    ChainSurvivalEvictionGroup,
    EvidenceGatedChainSurvivalEngine,
)


def _activate(engine: EvidenceGatedChainSurvivalEngine) -> None:
    content = b"recalled"
    physical_key = b"evicted"
    engine.begin_chain(0)
    engine.stage_access(0, content, 0, 1)
    assert engine.close_eviction_decision(
        0,
        (ChainSurvivalEvictionGroup(content, (physical_key,), 1),),
        (physical_key,),
    ) == 1
    assert engine.complete_access(0, content, reused=False)
    assert engine.finish_chain(0, commit_allowed=True)


def _commit_content(
    engine: EvidenceGatedChainSurvivalEngine,
    generation: int,
    content: bytes,
    *,
    reused: bool,
) -> None:
    engine.begin_chain(generation)
    engine.stage_access(generation, content, 0, 1)
    assert engine.complete_access(generation, content, reused=reused) is False
    assert engine.finish_chain(generation, commit_allowed=True)


def test_victim_selection_uses_chain_heat_and_position() -> None:
    engine = EvidenceGatedChainSurvivalEngine()
    _activate(engine)
    cold = b"cold"
    hot = b"hot"
    _commit_content(engine, 1, cold, reused=False)
    _commit_content(engine, 2, hot, reused=True)

    cold_priority = engine.placement_priority(cold, pressure=1.0)
    hot_priority = engine.placement_priority(hot, pressure=1.0)
    assert cold_priority is not None
    assert hot_priority is not None
    assert cold_priority < hot_priority

    decision = engine.select_victims(
        (
            ChainSurvivalCandidate(hot, (b"hot-key",), 1),
            ChainSurvivalCandidate(cold, (b"cold-key",), 1),
        ),
        1,
        pressure=1.0,
    )
    assert decision.lru_fallback is False
    assert decision.logical_content_ids == (cold,)
    assert decision.physical_keys == (b"cold-key",)


def test_placement_priority_shares_the_victim_evidence_and_pressure_gate() -> None:
    engine = EvidenceGatedChainSurvivalEngine()

    assert engine.placement_priority(b"content", pressure=1.0) is None
    no_evidence = engine.select_victims(
        (ChainSurvivalCandidate(b"content", (b"key",), 1),),
        1,
        pressure=1.0,
    )
    assert no_evidence.lru_fallback is True
    assert no_evidence.reason == (
        "chain_survival_insufficient_ghost_evidence_hard_lru"
    )

    _activate(engine)

    assert engine.placement_priority(b"content", pressure=0.2) is None
    low_pressure = engine.select_victims(
        (ChainSurvivalCandidate(b"content", (b"key",), 1),),
        1,
        pressure=0.2,
    )
    assert low_pressure.lru_fallback is True
    assert low_pressure.reason == "chain_survival_low_pressure_hard_lru"


def test_request_generation_freezes_takeover_evidence_at_begin() -> None:
    engine = EvidenceGatedChainSurvivalEngine()
    candidates = (ChainSurvivalCandidate(b"content", (b"key",), 1),)
    engine.begin_chain(1)

    _activate(engine)

    assert engine.placement_takeover_active(pressure=1.0) is True
    assert engine.placement_takeover_active(
        pressure=1.0, generation=1
    ) is False
    assert engine.placement_priority(
        b"content", pressure=1.0, generation=1
    ) is None
    old_request = engine.select_victims(
        candidates,
        1,
        pressure=1.0,
        generation=1,
    )
    assert old_request.lru_fallback is True
    assert old_request.reason == (
        "chain_survival_insufficient_ghost_evidence_hard_lru"
    )

    engine.begin_chain(2)
    new_request = engine.select_victims(
        candidates,
        1,
        pressure=1.0,
        generation=2,
    )
    assert new_request.lru_fallback is False
    assert new_request.physical_keys == (b"key",)
