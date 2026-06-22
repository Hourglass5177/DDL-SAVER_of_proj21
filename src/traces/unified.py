"""Unified trace generator — produces prompts AND events for all 6 scenarios.

One entry point for both simulator (`format="events"`) and real-system vLLM
serve testing (`format="prompts"`).  Scenarios match simulator traces.py
content_id patterns, with real English text from corpus.py.

Usage:
    from src.traces.unified import generate_trace

    prompts, meta = generate_trace("chat", format="prompts")
    events = generate_trace("rag_long_doc", format="events")
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.traces.corpus import (
    CORPUS,
    CHAT_QUESTIONS,
    RAG_KV_QUESTIONS,
    RAG_ATTN_QUESTIONS,
    AGENT_TASKS,
    ZIPF_HOT,
    ZIPF_COLD,
    BURST_SHORT_SYS,
)

SCENARIOS = [
    "multi_turn_dialogue",
    "rag_long_doc",
    "agent_tool_call",
    "zipf_stress",
    "beam_search",
    "burst_and_idle",
    # Aliases for convenience
    "chat",
    "rag",
    "agent",
    "zipf",
    "burst",
]

# Scenario aliases
_ALIASES = {
    "chat": "multi_turn_dialogue",
    "rag": "rag_long_doc",
    "agent": "agent_tool_call",
    "zipf": "zipf_stress",
    "burst": "burst_and_idle",
}


# ═══════════════════════════════════════════════════════════════════════
#  Public API
# ═══════════════════════════════════════════════════════════════════════


def generate_trace(
    scenario: str,
    format: str = "prompts",
    **params,
) -> Tuple[List[str], Dict[str, Any]]:
    """Generate a unified workload trace.

    Args:
        scenario: One of the 11 scenario names (see SCENARIOS).
        format: "prompts" for real text strings, "events" for RequestEnqueued.
        **params: Scenario-specific parameters (see each builder).

    Returns:
        (prompts_or_events, metadata_dict)
    """
    scenario = _ALIASES.get(scenario, scenario)
    if scenario not in _SCENARIO_BUILDERS:
        raise ValueError(
            f"Unknown scenario '{scenario}'. Choose from: {SCENARIOS}"
        )
    builder = _SCENARIO_BUILDERS[scenario]
    prompts, meta = builder(**params)

    if format == "prompts":
        return prompts, meta
    elif format == "events":
        return _prompts_to_events(prompts, meta), meta
    else:
        raise ValueError(f"Unknown format '{format}'. Use 'prompts' or 'events'.")


def list_scenarios() -> List[str]:
    """Return all available scenario names."""
    return list(_SCENARIO_BUILDERS.keys())


# ═══════════════════════════════════════════════════════════════════════
#  Scenario builders
# ═══════════════════════════════════════════════════════════════════════


def _prompt(*parts: str) -> str:
    return "\n\n".join(parts)


# ── chat / multi_turn_dialogue ──────────────────────────────────────


def _build_chat(turns: int = 12) -> Tuple[List[str], Dict]:
    """Growing conversation history with shared system prompt."""
    prompts = []
    history = ""
    for i in range(min(turns, len(CHAT_QUESTIONS))):
        q = CHAT_QUESTIONS[i]
        if history:
            text = _prompt(CORPUS[0], history + q)
        else:
            text = _prompt(CORPUS[0], q)
        prompts.append(text)
        if i < 6:
            history += f"Q: {q}\nA: [answer]\n\n"

    return prompts, {
        "type": "multi_turn_dialogue",
        "shared": "system_prompt",
        "count": len(prompts),
        "pattern": "growing_history",
        "turns": turns,
    }


# ── rag / rag_long_doc ──────────────────────────────────────────────


def _build_rag(num_queries: int = 12) -> Tuple[List[str], Dict]:
    """Shared document prefix with multiple queries (RAG pattern)."""
    prompts = []
    half = num_queries // 2
    for i in range(min(half, len(RAG_KV_QUESTIONS))):
        prompts.append(_prompt(CORPUS[2], RAG_KV_QUESTIONS[i]))
    for i in range(min(num_queries - half, len(RAG_ATTN_QUESTIONS))):
        prompts.append(_prompt(CORPUS[3], RAG_ATTN_QUESTIONS[i]))

    return prompts, {
        "type": "rag_long_doc",
        "shared": "documents",
        "count": len(prompts),
        "pattern": "shared_prefix_A_B",
        "documents": ["kv_cache", "attention"],
    }


# ── agent / agent_tool_call ─────────────────────────────────────────


def _build_agent(tasks: int = 12) -> Tuple[List[str], Dict]:
    """Agent tool-use workflow with shared system+tools prompt."""
    prompts = []
    for i in range(min(tasks, len(AGENT_TASKS))):
        task = AGENT_TASKS[i]
        prompts.append(_prompt(CORPUS[0], CORPUS[1], f"Task: {task}"))

    return prompts, {
        "type": "agent_tool_call",
        "shared": "system+tools",
        "count": len(prompts),
        "pattern": "tool_use_workflow",
    }


# ── zipf / zipf_stress ──────────────────────────────────────────────


def _build_zipf(num_requests: int = 16) -> Tuple[List[str], Dict]:
    """Heavy-tail repetition: a few hot prompts repeat, rest are unique."""
    prompts = []
    hot_prompts = [
        _prompt(CORPUS[cid], text) for text, cid in ZIPF_HOT
    ]
    # Repeat each hot prompt 3 times, interleaved with cold
    cold_idx = 0
    for _ in range(num_requests // 3):
        for hp in hot_prompts:
            prompts.append(hp)
        if cold_idx < len(ZIPF_COLD):
            prompts.append(ZIPF_COLD[cold_idx])
            cold_idx += 1

    return prompts[:num_requests], {
        "type": "zipf_stress",
        "shared": "mixed",
        "count": len(prompts[:num_requests]),
        "pattern": "heavy_tail",
        "hot_count": len(hot_prompts),
        "cold_count": cold_idx,
    }


# ── beam_search ─────────────────────────────────────────────────────


def _build_beam_search(
    num_sessions: int = 2,
    num_beams: int = 4,
    prune_ratio: float = 0.5,
) -> Tuple[List[str], Dict]:
    """Beam search with pruning and branching (simulator-only for now).

    Produces prompts that share initial content then diverge.
    In real system testing, this simulates the branching pattern.
    """
    prompts = []
    for s in range(num_sessions):
        # All beams share the same prompt prefix
        base = _prompt(
            CORPUS[0],
            f"Generate a detailed explanation for session {s}. Consider multiple perspectives.",
        )
        # Beams diverge with different continuation hints
        for b in range(num_beams):
            hint = (
                f" (approach {b}: "
                f"{['analytical', 'empirical', 'theoretical', 'comparative'][b % 4]}"
                f")"
            )
            prompts.append(base + hint)

        # A branch beam (simulates survivor branching)
        prompts.append(
            base + " (branch: synthesizing approaches 0 and 2)"
        )

    return prompts, {
        "type": "beam_search",
        "shared": "prompt_prefix",
        "count": len(prompts),
        "pattern": "branching",
        "sessions": num_sessions,
        "beams": num_beams,
    }


# ── burst / burst_and_idle ──────────────────────────────────────────


def _build_burst(
    num_bursts: int = 4,
    burst_size: int = 3,
) -> Tuple[List[str], Dict]:
    """Bursts of requests with idle gaps between them."""
    prompts = []
    for b in range(num_bursts):
        if b == 0:
            # Burst 1: document systems + specific queries
            queries = [
                "What is PagedAttention?",
                "How does continuous batching work?",
                "What is Automatic Prefix Caching?",
            ]
            prefix = CORPUS[4]
        elif b == 1:
            # Burst 2: short system prompt (cold start)
            queries = [
                "What is Docker?",
                "Explain Kubernetes.",
                "What is Terraform?",
            ]
            prefix = BURST_SHORT_SYS
        elif b == 2:
            # Burst 3: same document as burst 1 (warm — tests retention)
            queries = [
                "Compare vLLM with traditional serving systems.",
                "How does LMCache extend vLLM?",
                "What are the benefits of block-level KV cache?",
            ]
            prefix = CORPUS[4]
        else:
            # Burst 4: mixed documents
            queries = [
                "Explain KV cache eviction strategies.",
                "What is multi-head attention?",
                "How does memory sharing work in PagedAttention?",
            ]
            prefix_map = [CORPUS[2], CORPUS[3], CORPUS[4]]
            for j, q in enumerate(queries[:burst_size]):
                prompts.append(_prompt(prefix_map[j], q))
            continue

        for q in queries[:burst_size]:
            prompts.append(_prompt(prefix, q))

    return prompts, {
        "type": "burst_and_idle",
        "shared": "per_burst",
        "count": len(prompts),
        "pattern": "bursts_with_idle",
        "bursts": num_bursts,
    }


# ── Registry ──────────────────────────────────────────────────────────

_SCENARIO_BUILDERS = {
    "multi_turn_dialogue": _build_chat,
    "rag_long_doc": _build_rag,
    "agent_tool_call": _build_agent,
    "zipf_stress": _build_zipf,
    "beam_search": _build_beam_search,
    "burst_and_idle": _build_burst,
}


# ═══════════════════════════════════════════════════════════════════════
#  Event conversion (for simulator compatibility)
# ═══════════════════════════════════════════════════════════════════════


def _prompts_to_events(
    prompts: List[str], meta: Dict[str, Any]
) -> List[Any]:
    """Convert prompts to RequestEnqueued events (simulator-compatible)."""
    from src.events import RequestEnqueued

    events = []
    for i, prompt in enumerate(prompts):
        # Estimate: prompt_len ≈ word_count * 1.3 (rough token estimate)
        est_tokens = max(16, int(len(prompt.split()) * 1.3))
        events.append(
            RequestEnqueued(
                timestamp=float(i),
                request_id=f"{meta['type']}-req-{i:04d}",
                model_name="qwen2.5-1.5b",
                chunk_size=256,
                seq_len=est_tokens,
                prompt_tokens=est_tokens,
                output_len=128,
                chunk_hashes=[],  # filled by simulator
            )
        )
    return events
