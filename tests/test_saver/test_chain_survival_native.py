"""Focused tests for the production chain placement priority."""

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


def test_placement_priority_uses_the_same_evidence_and_pressure_gate() -> None:
    engine = EvidenceGatedChainSurvivalEngine()

    assert engine.placement_priority(b"content", pressure=1.0) is None
    assert engine.select_victims(
        (ChainSurvivalCandidate(b"content", (b"key",), 1),),
        1,
        pressure=1.0,
    ).lru_fallback

    _activate(engine)

    assert engine.placement_priority(b"content", pressure=0.2) is None
    decision = engine.select_victims(
        (ChainSurvivalCandidate(b"content", (b"key",), 1),),
        1,
        pressure=0.2,
    )
    assert decision.lru_fallback
    assert decision.reason == "chain_survival_low_pressure_hard_lru"


def test_victim_selection_reuses_public_placement_priority() -> None:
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
