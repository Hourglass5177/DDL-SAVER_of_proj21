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
