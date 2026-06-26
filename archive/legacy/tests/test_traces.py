import re

import pytest

from src.simulator.workload.traces import (
    GENERATORS,
    compute_trace_stats,
    generate_beam_search,
    generate_burst_and_idle,
    generate_multi_turn_dialogue,
    generate_rag_long_doc,
    generate_trace,
    list_traces,
    records_to_requests,
)


EXPECTED_TRACES = {
    "multi_turn_dialogue",
    "rag_long_doc",
    "agent_tool_call",
    "zipf_stress",
    "beam_search",
    "burst_and_idle",
}


@pytest.mark.parametrize(
    ("trace_type", "params"),
    [
        (
            "multi_turn_dialogue",
            dict(
                num_sessions=1,
                turns=2,
                system_prompt_tokens=32,
                query_tokens=16,
                response_tokens=16,
                response_tokens_std=0.0,
                block_size=16,
            ),
        ),
        (
            "rag_long_doc",
            dict(
                doc_tokens=64,
                num_queries=3,
                query_tokens=16,
                response_tokens=4,
                block_size=16,
            ),
        ),
        (
            "agent_tool_call",
            dict(
                num_sessions=1,
                turns=1,
                system_prompt_tokens=32,
                tool_desc_tokens=32,
                query_tokens=16,
                tool_result_tokens=16,
                response_tokens=4,
                post_tool_tokens=4,
                block_size=16,
            ),
        ),
        (
            "zipf_stress",
            dict(
                num_requests=5,
                num_hot_blocks=4,
                num_cold_blocks=8,
                blocks_per_request=2,
                output_len=4,
                block_size=16,
                arrival_rate=1.0,
            ),
        ),
        (
            "beam_search",
            dict(
                num_sessions=1,
                num_beams=4,
                prompt_tokens=64,
                beam_steps=32,
                prune_ratio=0.5,
                prune_at_step=16,
                branch_beams=1,
                block_size=16,
            ),
        ),
        (
            "burst_and_idle",
            dict(
                burst_size=3,
                num_bursts=2,
                prompt_tokens=32,
                response_tokens=16,
                idle_steps=20,
                block_size=16,
            ),
        ),
    ],
)
def test_registered_trace_generators_emit_valid_records(trace_type, params):
    records = generate_trace(trace_type, **params)

    assert records
    assert [r.timestamp for r in records] == sorted(
        r.timestamp for r in records
    )
    assert len({r.request_id for r in records}) == len(records)

    for record in records:
        assert record.chunk_size == 16
        assert record.seq_len >= record.prompt_tokens > 0
        assert record.output_len >= 0
        assert all(re.fullmatch(r"0x[0-9a-f]{64}", h) for h in record.chunk_hashes)

    requests = records_to_requests(records)
    assert len(requests) == len(records)
    assert compute_trace_stats(records)["trace"]["num_requests"] == len(records)


def test_trace_registry_has_only_implemented_scenarios():
    assert set(list_traces()) == EXPECTED_TRACES
    assert set(GENERATORS) == EXPECTED_TRACES
    assert "sliding_window" not in list_traces()


def test_multi_turn_response_variance_is_seeded_and_optional():
    variable = generate_multi_turn_dialogue(
        num_sessions=1,
        turns=8,
        response_tokens=64,
        response_tokens_std=0.3,
        seed=7,
    )
    repeated = generate_multi_turn_dialogue(
        num_sessions=1,
        turns=8,
        response_tokens=64,
        response_tokens_std=0.3,
        seed=7,
    )
    fixed = generate_multi_turn_dialogue(
        num_sessions=1,
        turns=4,
        response_tokens=64,
        response_tokens_std=0.0,
        seed=7,
    )

    assert variable == repeated
    assert len({r.output_len for r in variable}) > 1
    assert {r.output_len for r in fixed} == {64}


def test_rag_requests_share_the_document_prefix():
    records = generate_rag_long_doc(
        doc_tokens=64,
        num_queries=3,
        query_tokens=16,
        response_tokens=4,
        block_size=16,
    )

    shared_document_hashes = records[0].chunk_hashes[:4]
    assert all(r.chunk_hashes[:4] == shared_document_hashes for r in records)
    assert len({r.chunk_hashes[4] for r in records}) == 3


def test_beam_search_models_survivors_pruning_and_branching():
    records = generate_beam_search(
        num_sessions=1,
        num_beams=4,
        prompt_tokens=64,
        beam_steps=32,
        prune_ratio=0.5,
        prune_at_step=16,
        branch_beams=1,
        block_size=16,
    )

    assert len(records) == 5
    assert sum("survivor" in r.request_id for r in records) == 2
    assert sum("pruned" in r.request_id for r in records) == 2
    assert sum("branch" in r.request_id for r in records) == 1

    shared_prompt = records[0].chunk_hashes[:4]
    assert all(r.chunk_hashes[:4] == shared_prompt for r in records)
