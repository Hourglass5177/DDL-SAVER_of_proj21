"""Focused tests for the production chain victim ranking."""

from __future__ import annotations

import pytest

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


def _candidate(
    content: bytes,
    *,
    owners: int = 0,
    position: int = 0,
) -> ChainSurvivalCandidate:
    return ChainSurvivalCandidate(
        content,
        (content + b"-key",),
        1,
        finished_owners=owners,
        logical_position=position,
    )


def test_candidate_local_rank_fusion_uses_lru_ordinal() -> None:
    engine = EvidenceGatedChainSurvivalEngine()
    _activate(engine)

    decision = engine.select_victims(
        (
            _candidate(b"oldest"),
            _candidate(b"middle"),
            _candidate(b"youngest"),
        ),
        1,
        pressure=1.0,
    )
    assert decision.lru_fallback is False
    assert decision.logical_content_ids == (b"oldest",)


def test_candidate_local_rank_fusion_uses_decayed_heat() -> None:
    engine = EvidenceGatedChainSurvivalEngine()
    _activate(engine)
    cold, warm, hot = b"cold", b"warm", b"hot"
    _commit_content(engine, 1, cold, reused=False)
    _commit_content(engine, 2, warm, reused=True)
    _commit_content(engine, 3, hot, reused=True)
    _commit_content(engine, 4, hot, reused=True)

    cold_oldest = engine.select_victims(
        (
            _candidate(cold, owners=1, position=1),
            _candidate(hot, owners=0, position=2),
            _candidate(warm, owners=2, position=0),
        ),
        1,
        pressure=1.0,
    )
    hot_oldest = engine.select_victims(
        (
            _candidate(hot, owners=1, position=1),
            _candidate(cold, owners=0, position=2),
            _candidate(warm, owners=2, position=0),
        ),
        1,
        pressure=1.0,
    )

    assert cold_oldest.logical_content_ids == (cold,)
    assert hot_oldest.logical_content_ids == (cold,)


@pytest.mark.parametrize("signal", ("heat", "owners"))
def test_candidate_local_rank_fusion_scales_ties_like_lru(signal: str) -> None:
    engine = EvidenceGatedChainSurvivalEngine()
    _activate(engine)
    contents = tuple(f"content-{index}".encode() for index in range(8))
    if signal == "heat":
        _commit_content(engine, 1, contents[0], reused=True)
    candidates = tuple(
        _candidate(
            content,
            owners=1 if signal == "owners" and index == 0 else 0,
        )
        for index, content in enumerate(contents)
    )

    decision = engine.select_victims(candidates, 1, pressure=1.0)

    assert decision.logical_content_ids == (contents[1],)


def test_candidate_local_rank_fusion_uses_clean_finished_owners() -> None:
    engine = EvidenceGatedChainSurvivalEngine()
    _activate(engine)
    contents = (b"a", b"b", b"c")

    low_owner_oldest = engine.select_victims(
        (
            _candidate(contents[0], owners=0, position=1),
            _candidate(contents[1], owners=2, position=2),
            _candidate(contents[2], owners=1, position=0),
        ),
        1,
        pressure=1.0,
    )
    low_owner_middle = engine.select_victims(
        (
            _candidate(contents[0], owners=2, position=1),
            _candidate(contents[1], owners=0, position=2),
            _candidate(contents[2], owners=1, position=0),
        ),
        1,
        pressure=1.0,
    )

    assert low_owner_oldest.logical_content_ids == (contents[0],)
    assert low_owner_middle.logical_content_ids == (contents[1],)


def test_candidate_local_rank_fusion_uses_deep_logical_position() -> None:
    engine = EvidenceGatedChainSurvivalEngine()
    _activate(engine)
    contents = (b"a", b"b", b"c")

    deep_oldest = engine.select_victims(
        (
            _candidate(contents[0], owners=1, position=2),
            _candidate(contents[1], owners=0, position=0),
            _candidate(contents[2], owners=2, position=1),
        ),
        1,
        pressure=1.0,
    )
    deep_middle = engine.select_victims(
        (
            _candidate(contents[0], owners=1, position=0),
            _candidate(contents[1], owners=0, position=2),
            _candidate(contents[2], owners=2, position=1),
        ),
        1,
        pressure=1.0,
    )

    assert deep_oldest.logical_content_ids == (contents[0],)
    assert deep_middle.logical_content_ids == (contents[1],)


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
    assert engine.placement_priority(b"content", pressure=1.0) == (0.0, 1)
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
    assert engine.placement_priority(
        b"content", pressure=1.0, generation=2
    ) == (0.0, 1)
    new_request = engine.select_victims(
        candidates,
        1,
        pressure=1.0,
        generation=2,
    )
    assert new_request.lru_fallback is False
    assert new_request.physical_keys == (b"key",)
