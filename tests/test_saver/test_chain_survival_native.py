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


def test_request_generation_freezes_takeover_evidence_at_begin() -> None:
    engine = EvidenceGatedChainSurvivalEngine()
    candidates = (ChainSurvivalCandidate(b"content", (b"key",), 1),)
    engine.begin_chain(1)

    _activate(engine)

    assert engine.placement_takeover_active(pressure=1.0) is True
    assert engine.placement_takeover_active(
        pressure=1.0, generation=1
    ) is False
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


def test_engine_ranks_the_complete_adapter_frontier_beyond_64() -> None:
    engine = EvidenceGatedChainSurvivalEngine()
    _activate(engine)
    hot_contents = tuple(f"hot-{index}".encode() for index in range(64))
    for generation, content in enumerate(hot_contents, start=1):
        _commit_content(engine, generation, content, reused=True)
    residual = b"residual-cold"

    decision = engine.select_victims(
        tuple(
            ChainSurvivalCandidate(content, (content + b"-key",), 1)
            for content in (*hot_contents, residual)
        ),
        1,
        pressure=1.0,
    )

    assert decision.lru_fallback is False
    assert decision.logical_content_ids == (residual,)
    assert engine.policy_id == "ghost-chain-survival-residual-frontier.v1"
