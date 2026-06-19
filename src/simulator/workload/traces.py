"""Trace scenario generators for KV Cache simulation.

Each generator produces a synthetic workload that models a specific LLM
inference scenario.  Traces are exported in LMCache-compatible lookup-hash
JSONL format (one record per request, with chain-prefix chunk hashes) and
can be converted to Request objects for direct engine simulation.

Scenario inventory:
  multi_turn_dialogue   — Growing conversation history (chat)
  rag_long_doc          — Shared document prefix (RAG)
  agent_tool_call       — Structured tool-use workflow (agent)
  sliding_window        — Long-context hot-spot motion + recall spike
  zipf_stress           — Heavy-tail non-ideal access distribution

Usage::

    from src.simulator.workload.traces import generate_trace, list_traces

    records = generate_trace("multi_turn_dialogue", turns=12)
    requests = records_to_requests(records)
    engine.submit_requests(requests)
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from src.simulator.core.request import Request


# ──────────────────────────────────────────────
#  Chain-prefix hash utilities (LMCache-compatible)
# ──────────────────────────────────────────────

# Initial hash value (32 zero bytes → 64 hex chars → we use first 16)
NONE_HASH = "0" * 64


def _chain_hash(prev_hash: str, content_id: int, chunk_idx: int) -> str:
    """Compute one chain-prefix chunk hash.

    Hash = SHA-256(prev_hash_bytes | content_id | chunk_idx) → hex digest.

    The chain-prefix property ensures that two requests sharing the same
    content prefix will produce identical chunk_hashes for the shared
    portion, enabling prefix cache hit detection in the simulator.

    Args:
        prev_hash: Hex string of the previous chunk's hash (64 chars).
        content_id: Unique identifier for this content segment.
        chunk_idx: Index of this chunk within the content segment.

    Returns:
        64-character hex digest string.
    """
    h = hashlib.sha256()
    h.update(bytes.fromhex(prev_hash))
    h.update(content_id.to_bytes(8, "big", signed=True))
    h.update(chunk_idx.to_bytes(4, "big", signed=True))
    return h.hexdigest()


def _segments_to_hashes(
    segments: List[Tuple[int, int]],
    chunk_size: int,
    prev_hash: str = NONE_HASH,
) -> List[str]:
    """Convert content segments to chain-prefix chunk hashes.

    Each segment is (content_id, num_tokens).  Chunks within a segment
    are numbered starting from 0.  Only complete chunks are emitted;
    trailing tokens that don't fill a full chunk are dropped, matching
    LMCache's ``seq_len // chunk_size`` behavior.

    Args:
        segments: Sequence of (content_id, num_tokens) defining the
                  content.  Repeated content_ids produce different
                  hashes because chunk_idx continues from previous.
        chunk_size: Tokens per KV chunk.
        prev_hash: Hash to chain from (NONE_HASH for a fresh sequence,
                   or the last hash of a prefix to extend it).

    Returns:
        List of hex hash strings, one per complete chunk.
    """
    hashes: List[str] = []
    h = prev_hash
    for cid, ntoks in segments:
        n_chunks = ntoks // chunk_size  # only complete chunks
        for c in range(n_chunks):
            h = _chain_hash(h, cid, c)
            hashes.append("0x" + h)
    return hashes


def _make_record(
    request_id: str,
    segments: List[Tuple[int, int]],
    output_len: int,
    chunk_size: int,
    arrival_step: int,
    model_name: str = "qwen2.5-1.5b",
    dtypes: List[str] | None = None,
    shapes: List[List[int]] | None = None,
    prev_hash: str = NONE_HASH,
    decode_segments: List[Tuple[int, int]] | None = None,
) -> dict:
    """Build one LMCache-like trace record from content segments.

    Args:
        request_id: Unique request identifier.
        segments: Sequence of (content_id, num_tokens) defining the
                  prompt content.
        output_len: Number of decode tokens to generate (extension
                    field for simulation, not in upstream LMCache).
        chunk_size: Tokens per KV chunk.
        arrival_step: Simulation step when the request arrives.
        model_name: Model identifier (metadata).
        dtypes: KV tensor dtypes (metadata for byte-size calculation).
        shapes: KV tensor shapes (metadata for byte-size calculation).
        prev_hash: Hash to chain from, for extending an existing prefix.
        decode_segments: Optional (content_id, num_tokens) for decode
            tokens.  When provided, chunk_hashes include both prompt
            and decode chunks so that branch/child requests can detect
            prefix hits on parent decode blocks (beam search).

    Returns:
        A dict with the LMCache lookup_hash schema plus ``output_len``.
    """
    if dtypes is None:
        dtypes = ["fp16"]
    if shapes is None:
        shapes = [[28, chunk_size, 128]]

    prompt_hashes = _segments_to_hashes(segments, chunk_size, prev_hash=prev_hash)
    prompt_tokens = sum(nt for _, nt in segments)

    # Extend with decode hashes if provided (for beam search branching)
    if decode_segments:
        last_hash = prompt_hashes[-1][2:] if prompt_hashes else prev_hash  # strip "0x"
        decode_hashes = _segments_to_hashes(
            decode_segments, chunk_size, prev_hash=last_hash,
        )
        all_hashes = prompt_hashes + decode_hashes
        total_seq_len = prompt_tokens + sum(nt for _, nt in decode_segments)
    else:
        all_hashes = prompt_hashes
        total_seq_len = prompt_tokens

    return {
        "timestamp": float(arrival_step),
        "request_id": request_id,
        "model_name": model_name,
        "chunk_size": chunk_size,
        "seq_len": total_seq_len,
        "prompt_tokens": prompt_tokens,
        "output_len": output_len,
        "dtypes": list(dtypes),
        "shapes": [list(s) for s in shapes],
        "chunk_hashes": all_hashes,
    }


# ──────────────────────────────────────────────
#  Scenario generators
# ──────────────────────────────────────────────
#
#  Each generator models content as (content_id, num_tokens) segments
#  and produces one LMCache-like record per request.  A global content-id
#  counter ensures each unique piece of content gets a distinct id, making
#  chain-prefix chunk hashes correctly reflect prefix relationships:
#  same prefix → same chunk_hashes → engine detects cache hits.

_CID_SYSTEM = 0  # reserved: system prompt / fixed prefix base


def _next_cids(n: int) -> List[int]:
    """Allocate *n* fresh content ids (not thread-safe, but fine for generators)."""
    global _CID_SYSTEM
    ids = list(range(_CID_SYSTEM, _CID_SYSTEM + n))
    _CID_SYSTEM += n
    return ids


def generate_multi_turn_dialogue(
    *,
    num_sessions: int = 2,
    turns: int = 8,
    system_prompt_tokens: int = 512,
    query_tokens: int = 64,
    response_tokens: int = 256,
    block_size: int = 16,
    arrival_interval: int = 10,
    seed: int = 42,
) -> List[dict]:
    """Multi-turn dialogue trace — LMCache lookup-hash format.

    **Real scenario**: ChatGPT/Claude 等多轮对话。每轮的用户输入
    (query) + 模型回复 (response) 追加到历史中，下一轮的 prompt
    包含所有历史。

    **Content model**::

        cid=0:      system prompt
        cid=1,2:    session-0  turn-0 query, response
        cid=3,4:    session-0  turn-1 query, response
        …

    Turn T segments = system + all (query, response) pairs for turns < T
                     + current query.  Chain-prefix hashing guarantees
                     Turn T+1 shares the first N hashes with Turn T.

    **Cache stress**: 上下文窗口持续增长, 工作集会膨胀至远超
    GPU 容量, 迫使大量 block 级联驱逐到 CPU / NVMe。

    **LRU weakness**: 在均匀全量访问模式下 LRU ≈ FIFO,
    早期历史块被批量驱逐, 无法区分"语义重要"的历史与"可丢弃"的历史。
    """
    rng = random.Random(seed)
    records: List[dict] = []

    turn_duration = response_tokens
    session_stride = (turn_duration + arrival_interval) // max(1, num_sessions)

    for session in range(num_sessions):
        # Each turn contributes two content segments: query + response
        # We pre-allocate content ids so session 0 turn 0 gets (1,2),
        # turn 1 gets (3,4), etc.
        base_cid = 1 + session * turns * 2
        accumulated_segments: List[Tuple[int, int]] = [(0, system_prompt_tokens)]
        session_offset = session * session_stride

        for turn in range(turns):
            rid = f"session-{session:02d}-turn-{turn:02d}"
            cid_query = base_cid + turn * 2
            cid_response = base_cid + turn * 2 + 1

            # This turn's prompt: accumulated history + this query
            prompt_segments = accumulated_segments + [(cid_query, query_tokens)]
            arrival = session_offset + turn * (turn_duration + arrival_interval) + 1

            records.append(_make_record(
                request_id=rid,
                segments=prompt_segments,
                output_len=response_tokens,
                chunk_size=block_size,
                arrival_step=arrival,
            ))

            # Update accumulated segments for next turn
            accumulated_segments.append((cid_query, query_tokens))
            accumulated_segments.append((cid_response, response_tokens))

    records.sort(key=lambda r: r["timestamp"])
    return records


def generate_rag_long_doc(
    *,
    doc_tokens: int = 8192,
    num_queries: int = 16,
    query_tokens: int = 64,
    response_tokens: int = 128,
    block_size: int = 16,
    arrival_interval: int = 5,
    seed: int = 42,
) -> List[dict]:
    """RAG long-document trace — LMCache lookup-hash format.

    **Real scenario**: 多个用户/请求共享同一篇长文档作为上下文前缀,
    每个人提出不同的问题。文档 block 被所有请求频繁复用。

    **Content model**::

        cid=0:   shared document
        cid=1..N: each unique query

    All requests share cid=0 → identical first K chunk_hashes.

    **Cache stress**: 文档很长 (数千 block), 与多个并发请求的
    decode block 竞争 GPU 容量。

    **LRU weakness**: LRU 逐出的是"最久未访问"的 block。
    由于文档 block 占绝大多数且被多请求共享, LRU 会误将文档 block
    逐出, 导致后续请求触发大量 CPU/NVMe 命中甚至 miss。
    """
    rng = random.Random(seed)
    records: List[dict] = []

    for q in range(num_queries):
        rid = f"rag-query-{q:04d}"
        arrival = q * (response_tokens + arrival_interval) + 1
        arrival += rng.randint(-2, 2)
        arrival = max(1, arrival)

        records.append(_make_record(
            request_id=rid,
            segments=[(0, doc_tokens), (q + 1, query_tokens)],
            output_len=response_tokens,
            chunk_size=block_size,
            arrival_step=arrival,
        ))

    records.sort(key=lambda r: r["timestamp"])
    return records


def generate_agent_tool_call(
    *,
    num_sessions: int = 1,
    turns: int = 6,
    system_prompt_tokens: int = 1024,
    tool_desc_tokens: int = 2048,
    query_tokens: int = 128,
    tool_result_tokens: int = 512,
    response_tokens: int = 256,
    post_tool_tokens: int = 128,
    block_size: int = 16,
    arrival_interval: int = 15,
    seed: int = 42,
) -> List[dict]:
    """Agent tool-call trace — LMCache lookup-hash format.

    **Real scenario**: LLM agent (Claude 工具调用, OpenAI
    function calling 等)。每次工具调用结果被追加到上下文,
    下一轮使用时 system prompt + 工具描述 + 执行历史全部在 prompt 中。

    **Content model**::

        cid=0: system prompt
        cid=1: tool descriptions
        cid=2+: per-turn query, response, tool_result, post_response

    Fixed prefix (cid 0,1) is shared across all turns and sessions.

    **Cache stress**: 固定前缀 block 虽然频繁访问, 但 LRU 可能将
    其逐出以给"新" block 腾空间。

    **LRU weakness**: LRU 无法区分"永久热"(固定前缀)和"一次性热"
    (工具结果)。
    """
    rng = random.Random(seed)
    records: List[dict] = []

    turn_duration = response_tokens + post_tool_tokens
    session_stride = (turn_duration + arrival_interval) // max(1, num_sessions)

    for session in range(num_sessions):
        # Content ids: system=0, tool_desc=1, then 4 per turn
        base_cid = 2 + session * turns * 4
        fixed_segments: List[Tuple[int, int]] = [
            (0, system_prompt_tokens),
            (1, tool_desc_tokens),
        ]
        accumulated_segments = list(fixed_segments)
        session_offset = session * session_stride

        for turn in range(turns):
            rid = f"agent-{session:02d}-turn-{turn:02d}"
            cid_q = base_cid + turn * 4
            cid_r = cid_q + 1
            cid_t = cid_q + 2
            cid_p = cid_q + 3

            # Phase 1: accumulated + query → tool-call reasoning
            phase1_segments = accumulated_segments + [(cid_q, query_tokens)]
            arrival = session_offset + turn * (turn_duration + arrival_interval) + 1

            records.append(_make_record(
                request_id=f"{rid}-phase1",
                segments=phase1_segments,
                output_len=response_tokens,
                chunk_size=block_size,
                arrival_step=arrival,
            ))

            # Phase 2: phase1 + response + tool_result → post-tool response
            phase2_segments = (
                phase1_segments
                + [(cid_r, response_tokens), (cid_t, tool_result_tokens)]
            )
            arrival2 = arrival + response_tokens + 1

            records.append(_make_record(
                request_id=f"{rid}-phase2",
                segments=phase2_segments,
                output_len=post_tool_tokens,
                chunk_size=block_size,
                arrival_step=arrival2,
            ))

            # Accumulate for next turn
            accumulated_segments.extend([
                (cid_q, query_tokens),
                (cid_r, response_tokens),
                (cid_t, tool_result_tokens),
                (cid_p, post_tool_tokens),
            ])

    records.sort(key=lambda r: r["timestamp"])
    return records


def generate_sliding_window(
    *,
    num_requests: int = 3,
    window_blocks: int = 64,
    window_stride: int = 1,
    total_blocks_pool: int = 512,
    baseline_output: int = 128,
    recall_probability: float = 0.05,
    recall_span: int = 100,
    block_size: int = 16,
    arrival_interval: int = 20,
    seed: int = 42,
) -> List[dict]:
    """Sliding-window with occasional recall — LMCache lookup-hash format.

    **Real scenario**: LLM 在长上下文推理 (代码库分析、长文档
    问答)。大部分注意力集中在局部窗口内, 但偶尔引用早期内容。

    **Content model**::

        Each logical block in the pool gets a unique content_id.
        The prompt for request i covers pool_blocks content segments.
        Requests share content_ids where their pools overlap.

    **Cache stress**: 窗口滑动导致旧 block 逐渐变冷,
    偶发的回溯访问 (recall) 测试缓存是否能保留"看起来冷但还会用到"
    的 block。

    **LRU weakness**: LRU 在窗口滑动时持续逐出冷 block,
    recall 发生时这些 block 已从 GPU→CPU→NVMe→丢失。
    """
    rng = random.Random(seed)
    records: List[dict] = []

    pool_blocks = total_blocks_pool // num_requests

    for req_idx in range(num_requests):
        rid = f"slider-{req_idx:02d}"
        arrival = req_idx * arrival_interval + 1

        # Each logical block gets a unique content_id.
        # Requests that share pool ranges will share chunk_hashes for
        # those blocks (prefix reuse).
        base_cid = req_idx * pool_blocks
        segments = [(base_cid + i, block_size) for i in range(pool_blocks)]

        records.append(_make_record(
            request_id=rid,
            segments=segments,
            output_len=baseline_output,
            chunk_size=block_size,
            arrival_step=arrival,
        ))

    records.sort(key=lambda r: r["timestamp"])
    return records


def generate_zipf_stress(
    *,
    num_requests: int = 200,
    num_hot_blocks: int = 100,
    num_cold_blocks: int = 4900,
    blocks_per_request: int = 32,
    output_len: int = 64,
    alpha: float = 1.2,
    arrival_rate: float = 3.0,
    block_size: int = 16,
    seed: int = 42,
) -> List[dict]:
    """Zipf / heavy-tail stress test — LMCache lookup-hash format.

    **Real scenario**: 非理想访问模式 — 少数热门 block 被高频访问,
    大量冷 block 只被访问一次或几次 (RAG 长尾、社交Feed 热榜等)。

    **Content model**::

        cid=0..99:     hot  blocks (shared pool, reused across requests)
        cid=100..5099: cold blocks (each request gets unique cids)

    Hot content_ids repeated across requests → matching chunk_hashes →
    prefix/partial cache hits for hot blocks.

    **Cache stress**: Zipf 分布 (α=1.2) 意味着 ~20% 的 block
    承担 ~80% 的访问。大量冷访问持续污染缓存。

    **LRU weakness**: LRU 对单次冷访问敏感 — 冷 block 被访问
    后会被提到 MRU 端, 然后把一个热 block 挤出。
    """
    rng = random.Random(seed)
    records: List[dict] = []

    total_blocks = num_hot_blocks + num_cold_blocks

    # Zipf weights over the logical block space
    all_block_ids = list(range(total_blocks))
    weights = [1.0 / (i + 1) ** alpha for i in range(total_blocks)]
    total_w = sum(weights)
    probs = [w / total_w for w in weights]

    current_step = 1
    _next_cold_cid = num_hot_blocks  # cold cids start after hot pool

    for req_idx in range(num_requests):
        rid = f"zipf-req-{req_idx:04d}"
        arrival = current_step
        current_step += max(1, int(rng.expovariate(1.0 / arrival_rate)))

        # Select logical block ids from the Zipf distribution
        chosen = set()
        while len(chosen) < blocks_per_request:
            chosen.add(rng.choices(all_block_ids, weights=probs, k=1)[0])
        chosen_blocks = sorted(chosen)

        # Map to content_ids: hot blocks [0, num_hot_blocks) keep their
        # index as cid (shared across requests); cold blocks get unique cids
        segments: List[Tuple[int, int]] = []
        for blk in chosen_blocks:
            if blk < num_hot_blocks:
                cid = blk  # shared hot content
            else:
                cid = _next_cold_cid
                _next_cold_cid += 1
            segments.append((cid, block_size))

        records.append(_make_record(
            request_id=rid,
            segments=segments,
            output_len=output_len,
            chunk_size=block_size,
            arrival_step=arrival,
        ))

    records.sort(key=lambda r: r["timestamp"])
    return records


def generate_beam_search(
    *,
    num_sessions: int = 3,
    num_beams: int = 4,
    prompt_tokens: int = 512,
    beam_steps: int = 64,
    prune_ratio: float = 0.5,
    prune_at_step: int = 16,
    branch_beams: int = 1,
    block_size: int = 16,
    arrival_interval: int = 80,
    seed: int = 42,
) -> List[dict]:
    """Beam search generation — LMCache lookup-hash format.

    **Real scenario**: LLM 推理使用 beam search 解码 (机器翻译、语音识别、
    代码生成等)。每个请求维护 *k* 条候选序列 (beam)，所有 beam 共享
    prompt prefix，但各自独立解码。每步对 k×vocab 个候选评分，
    保留 top-k，剪枝低分 beam，幸存 beam 可能产生新的分支。

    **Content model**::

        Session i:
          prompt:    cid = session_base       (all beams share)
          Beam 0..S: decode_cid = session_base+1..+S  (survivors, full length)
          Pruned:    decode_cid = session_base+S+1..  (pruned early)
          Branch:    shares parent decode prefix, then diverges

    Each beam is a separate record.  All beams in a session share the
    prompt prefix → identical first K chunk_hashes.  Branch beams share
    both the prompt AND the parent beam's early decode chunks → even
    longer shared prefix.

    **Cache stress**:
      - Prompt blocks: shared by all k beams → extremely hot
      - Survivor decode blocks: accessed for full beam_steps → hot
      - Pruned beam decode blocks: accessed briefly then cold → pollute cache
      - Branch beams add more decode blocks mid-session

    **LRU weakness**:
      LRU cannot distinguish a pruned beam's decode blocks (one-shot hot
      for prune_at_step steps, then never accessed again) from a survivor
      beam's early decode blocks (hot for full beam_steps).  Pruned-beam
      blocks can evict survivor blocks or prompt blocks, causing misses
      when survivors continue decoding.
    """
    rng = random.Random(seed)
    records: List[dict] = []

    # Content id allocation: each session gets a block of ids
    # Session i: prompt = base, then num_beams + branch_beams decode ids
    cids_per_session = 1 + num_beams + branch_beams
    num_pruned = max(0, int(num_beams * prune_ratio))
    num_survivors = num_beams - num_pruned

    for session in range(num_sessions):
        base_cid = session * cids_per_session
        prompt_cid = base_cid
        session_offset = session * arrival_interval

        # Survivor beams: full beam_steps output
        for b in range(num_survivors):
            decode_cid = base_cid + 1 + b
            rid = f"beam-s{session:02d}-b{b:02d}-survivor"
            arrival = session_offset + 1

            records.append(_make_record(
                request_id=rid,
                segments=[(prompt_cid, prompt_tokens)],
                output_len=beam_steps,
                chunk_size=block_size,
                arrival_step=arrival,
                decode_segments=[(decode_cid, beam_steps)],
            ))

        # Pruned beams: stop early at prune_at_step
        for b in range(num_pruned):
            decode_cid = base_cid + 1 + num_survivors + b
            rid = f"beam-s{session:02d}-b{num_survivors + b:02d}-pruned"
            arrival = session_offset + 1

            records.append(_make_record(
                request_id=rid,
                segments=[(prompt_cid, prompt_tokens)],
                output_len=prune_at_step,
                chunk_size=block_size,
                arrival_step=arrival,
                decode_segments=[(decode_cid, prune_at_step)],
            ))

        # Branch beams: share survivor 0's prompt + early decode prefix,
        # then diverge with their own decode.
        for br in range(branch_beams):
            parent_decode_cid = base_cid + 1  # survivor 0's decode cid
            branch_decode_cid = base_cid + 1 + num_beams + br
            rid = f"beam-s{session:02d}-branch{br:02d}"
            # Branch "prompt" = original prompt + parent's first prune_at_step decode
            # Branch "decode" = remaining tokens after branching
            # +2 ensures the parent's decode block exists before the branch arrives
            arrival = session_offset + prune_at_step + 2

            records.append(_make_record(
                request_id=rid,
                segments=[
                    (prompt_cid, prompt_tokens),
                    (parent_decode_cid, prune_at_step),
                ],
                output_len=beam_steps - prune_at_step,
                chunk_size=block_size,
                arrival_step=arrival,
                decode_segments=[(branch_decode_cid, beam_steps - prune_at_step)],
            ))

    records.sort(key=lambda r: r["timestamp"])
    return records


# ──────────────────────────────────────────────
#  Registry
# ──────────────────────────────────────────────

@dataclass
class TraceMeta:
    """Metadata describing a trace scenario."""
    name: str
    label: str
    description: str
    real_scenario: str
    evaluation_purpose: str
    lru_failure_mode: str
    default_params: Dict[str, Any]
    param_descriptions: Dict[str, str]
    scene_diagram_mermaid: str


TRACE_METADATA: Dict[str, TraceMeta] = {
    "multi_turn_dialogue": TraceMeta(
        name="multi_turn_dialogue",
        label="多轮对话",
        description="模拟多轮对话场景，聊天历史不断增长，旧 prefix 被反复复用",
        real_scenario="ChatGPT / Claude 等对话产品的连续多轮推理",
        evaluation_purpose=(
            "测试在上下文窗口持续增长、工作集会膨胀至远超 GPU 容量时, "
            "缓存策略的退化程度。理想策略应避免早期历史 block 被全数丢失。"
        ),
        lru_failure_mode=(
            "在均匀全量访问模式下 LRU ≈ FIFO, 早期历史 block 被批量驱逐。"
            "LRU 无法区分『语义重要』的历史与『可丢弃』的历史, "
            "导致模型在引用早期内容时产生大量 NVMe 命中甚至 miss。"
        ),
        default_params=dict(
            num_sessions=2,
            turns=8,
            system_prompt_tokens=512,
            query_tokens=64,
            response_tokens=256,
            arrival_interval=10,
        ),
        param_descriptions=dict(
            num_sessions="并发对话会话数, 模拟多个用户同时对话",
            turns="每会话的对话轮次",
            system_prompt_tokens="system prompt 长度 (tokens)",
            query_tokens="每轮用户输入长度 (tokens)",
            response_tokens="每轮模型回复长度 (tokens)",
            arrival_interval="轮次间固定间隔 (simulation steps)",
        ),
        scene_diagram_mermaid="""\
sequenceDiagram
    participant U as User
    participant S as Session<i>
    participant C as Cache

    U->>S: Turn 1: query (64t)
    S->>C: prefill (sys+Q1) → blocks [0..N₁]
    Note over S,C: decode → accesses ALL blocks

    U->>S: Turn 2: query (64t)
    S->>C: prefill (sys+Q1+A1+Q2) → blocks [N₁+1..N₂]
    Note over S,C: working set grows!

    U->>S: Turn 3: query (64t)
    Note over C: GPU overflows → cascade evicts early blocks
    S->>C: decode misses on early history""",
    ),
    "rag_long_doc": TraceMeta(
        name="rag_long_doc",
        label="RAG 长文档",
        description="多请求共享同一篇长文档 prefix, 问题部分各不相同",
        real_scenario="RAG 系统 (基于文档的问答), 多个用户对同一篇报告/论文提问",
        evaluation_purpose=(
            "测试文档 block 跨请求复用时缓存的共享效率。"
            "理想策略应保持高频共享的文档 block 在 GPU, "
            "而非让每个请求重新从 CPU/NVMe 读取。"
        ),
        lru_failure_mode=(
            "LRU 无法感知跨请求的热度: 文档 block 虽然被所有请求访问, "
            "但 LRU 可能将文档 block 逐出以给某个请求独占的 query block "
            "腾空间, 导致下一个请求不得不从更慢的层级读取文档。"
        ),
        default_params=dict(
            doc_tokens=8192,
            num_queries=16,
            query_tokens=64,
            response_tokens=128,
            arrival_interval=5,
        ),
        param_descriptions=dict(
            doc_tokens="共享文档长度 (tokens)",
            num_queries="基于该文档的查询数量",
            query_tokens="每查询长度 (tokens)",
            response_tokens="每回复长度 (tokens)",
            arrival_interval="请求间到达间隔 (steps)",
        ),
        scene_diagram_mermaid="""\
sequenceDiagram
    participant Q1 as Query 1
    participant Q2 as Query 2
    participant Q3 as Query 3
    participant C as Cache

    Note over C: Document blocks [0..DocN] loaded

    Q1->>C: prefill (doc + Q1), decode
    Q2->>C: prefill (doc + Q2), decode
    Note over C: Doc blocks accessed twice → hot

    Q3->>C: prefill (doc + Q3), decode
    Note over C: LRU may evict doc blocks for Q3's decode
    Q4->>C: doc blocks in CPU → slower!""",
    ),
    "agent_tool_call": TraceMeta(
        name="agent_tool_call",
        label="Agent 工具调用",
        description="System prompt + 工具描述 + 执行历史反复出现",
        real_scenario="Claude 工具调用 / OpenAI function calling 等多步 Agent 工作流",
        evaluation_purpose=(
            "测试固定前缀 (sys+工具描述) 在多轮执行中的缓存保持。"
            "理想策略应将『永久热』的固定前缀保留在 GPU, "
            "将『一次性』的工具结果 block 快速降级。"
        ),
        lru_failure_mode=(
            "LRU 无法区分『永久热』(固定前缀)和『一次性热』(工具结果)。"
            "工具结果 block 在生成时被频繁访问, 将固定前缀挤出 GPU; "
            "下一轮开始后固定前缀需要重新从 CPU 读取。"
        ),
        default_params=dict(
            num_sessions=1,
            turns=6,
            system_prompt_tokens=1024,
            tool_desc_tokens=2048,
            query_tokens=128,
            tool_result_tokens=512,
            response_tokens=256,
            post_tool_tokens=128,
            arrival_interval=15,
        ),
        param_descriptions=dict(
            num_sessions="并发 Agent 会话数",
            turns="每会话工具调用轮次",
            system_prompt_tokens="system prompt 长度 (tokens)",
            tool_desc_tokens="工具描述总长度 (tokens)",
            query_tokens="每轮用户输入长度 (tokens)",
            tool_result_tokens="每轮工具执行结果长度 (tokens)",
            response_tokens="工具调用阶段模型输出长度 (tokens)",
            post_tool_tokens="工具结果处理后输出长度 (tokens)",
            arrival_interval="轮次间隔 (steps)",
        ),
        scene_diagram_mermaid="""\
sequenceDiagram
    participant A as Agent
    participant C as Cache

    Note over C: Fixed prefix: sys+tool_desc [0..FixN]

    A->>C: Turn 1: query → reasoning (decode)
    A->>C: Tool call result appended (blocks grow)
    A->>C: Turn 2: query → decode
    Note over C: Fixed prefix hit rate drops if LRU evicted it

    A->>C: Turn 3: old prefix cold → CPU hit
    Note over A,C: LRU confusion: one-hot vs always-hot""",
    ),
    "sliding_window": TraceMeta(
        name="sliding_window",
        label="滑动窗口 + 回溯",
        description="长上下文中局部热点移动 + 偶发早期内容回溯",
        real_scenario="代码库分析 / 长文档问答: 注意力集中在附近, 偶尔引用早期讨论",
        evaluation_purpose=(
            "测试缓存策略在『窗口滑动 + 偶发回溯』模式下的表现。"
            "理想策略应在保留局部热点的同时, 为『冷但重要』的 block "
            "保留少量常驻配额。"
        ),
        lru_failure_mode=(
            "这是 LRU 最经典的失败场景: LRU 会持续逐出窗口外 block, "
            "回溯发生时这些 block 已在 NVMe 或已丢失。"
            "一个保留少量冷 block 的混合策略 (如 LFU + 2Q) "
            "可以大幅降低回溯延迟。"
        ),
        default_params=dict(
            num_requests=3,
            window_blocks=64,
            window_stride=1,
            total_blocks_pool=512,
            baseline_output=128,
            recall_probability=0.05,
            recall_span=100,
            arrival_interval=20,
        ),
        param_descriptions=dict(
            num_requests="并发滑动窗口请求数",
            window_blocks="窗口大小 (blocks, 热点容量)",
            window_stride="每『窗口切换』步进 block 数",
            total_blocks_pool="总 block 池大小 (上下文总长度)",
            baseline_output="每请求 decode 步数",
            recall_probability="每步触发回溯的概率",
            recall_span="回溯可访问的最大历史距离 (blocks)",
            arrival_interval="请求间隔 (steps)",
        ),
        scene_diagram_mermaid="""\
gantt
    title Sliding Window Access Pattern
    dateFormat X
    axisFormat %s

    section GPU Hot
    Window at position 0 : 0, 200
    Window at position 64 : 200, 400
    Window at position 128 : 400, 600

    section Recall Events
    Recall block 10 : milestone, 250, 0
    Recall block 92 : milestone, 420, 0
    Recall block 5 : milestone, 550, 0""",
    ),
    "zipf_stress": TraceMeta(
        name="zipf_stress",
        label="Zipf 压力测试",
        description="非理想重尾访问分布, 少数 block 极热、大量 block 极冷",
        real_scenario="RAG 长尾 / 社交 Feed 热榜 / API 批量调用",
        evaluation_purpose=(
            "测试策略在非理想分布下是否出现严重退化。"
            "LRU 可能被冷 block 污染, LFU 可能无法适应热度转移。"
            "理想策略应能抵御访问模式的扰动。"
        ),
        lru_failure_mode=(
            "LRU 对单次冷访问敏感: 冷 block 被访问后提升到 MRU 端, "
            "将热 block 挤出。 多次冷访问可以系统性地『冲刷』掉热 block。"
            "理想策略应该通过计数 (LFU) 或准入过滤来防止污染。"
        ),
        default_params=dict(
            num_requests=200,
            num_hot_blocks=100,
            num_cold_blocks=4900,
            blocks_per_request=32,
            output_len=64,
            alpha=1.2,
            arrival_rate=3.0,
        ),
        param_descriptions=dict(
            num_requests="请求总数",
            num_hot_blocks="热 block 池大小 (~20% 访问)",
            num_cold_blocks="冷 block 池大小 (~80% 访问)",
            blocks_per_request="每请求分配的 block 数",
            output_len="每请求 decode 步数",
            alpha="Zipf 参数 (越小越集中, 典型值 0.8~1.5)",
            arrival_rate="Poisson 到达率",
        ),
        scene_diagram_mermaid="""\
pie title Zipf Access Distribution (α=1.2)
    "Hot 100 blocks" : 80
    'Cold 4900 blocks' : 20""",
    ),
    "beam_search": TraceMeta(
        name="beam_search",
        label="Beam Search 生成",
        description="多 beam 并行解码，共享 prompt prefix，剪枝+分支",
        real_scenario="机器翻译 / 语音识别 / 代码生成的 beam search 解码",
        evaluation_purpose=(
            "测试缓存策略在『多 beam 共享前缀 + 剪枝 + 分支』模式下的表现。"
            "理想策略应将共享 prompt 和幸存 beam 的早期 block 保留在 GPU, "
            "同时快速淘汰被剪枝 beam 的短期 block。"
        ),
        lru_failure_mode=(
            "LRU 无法区分剪枝 beam 的 decode block (仅在 prune_at_step 步内活跃) "
            "和幸存 beam 的早期 decode block (整个 beam_steps 都需要)。"
            "剪枝 beam 的 block 在其短暂生命周期内与幸存 beam 的 block "
            "获得相同的 LRU 热度, 系统性地将长期需要的 block 挤出 GPU。"
        ),
        default_params=dict(
            num_sessions=3,
            num_beams=4,
            prompt_tokens=512,
            beam_steps=64,
            prune_ratio=0.5,
            prune_at_step=16,
            branch_beams=1,
            arrival_interval=80,
        ),
        param_descriptions=dict(
            num_sessions="独立的 beam search 会话数 (不同 prompt)",
            num_beams="每会话的 beam 数量 (k)",
            prompt_tokens="共享 prompt 长度 (tokens)",
            beam_steps="幸存 beam 的解码步数",
            prune_ratio="被剪枝的 beam 比例 (0~1)",
            prune_at_step="剪枝发生的步数 (pruned beam 的 output_len)",
            branch_beams="剪枝后从幸存 beam 分支的新 beam 数",
            arrival_interval="会话间到达间隔 (steps)",
        ),
        scene_diagram_mermaid="""\
graph TD
    P[Shared Prompt<br/>512 tokens] --> B0[Beam 0 survivor<br/>64 steps]
    P --> B1[Beam 1 survivor<br/>64 steps]
    P --> B2[Beam 2 pruned<br/>16 steps]
    P --> B3[Beam 3 pruned<br/>16 steps]
    B0 --> BR[Branch from B0<br/>48 steps]

    style P fill:#ff6b6b
    style B2 fill:#ccc
    style B3 fill:#ccc
    style BR fill:#ffd93d""",
    ),
}


GENERATORS: Dict[str, Any] = {
    "multi_turn_dialogue": generate_multi_turn_dialogue,
    "rag_long_doc": generate_rag_long_doc,
    "agent_tool_call": generate_agent_tool_call,
    "sliding_window": generate_sliding_window,
    "zipf_stress": generate_zipf_stress,
    "beam_search": generate_beam_search,
}


def list_traces() -> Dict[str, TraceMeta]:
    """Return all registered trace scenario metadata."""
    return dict(TRACE_METADATA)


def get_trace_meta(name: str) -> TraceMeta:
    """Get metadata for a named trace scenario."""
    if name not in TRACE_METADATA:
        raise KeyError(
            f"Unknown trace type {name!r}. "
            f"Available: {', '.join(TRACE_METADATA)}"
        )
    return TRACE_METADATA[name]


def generate_trace(trace_type: str, **overrides) -> List[dict]:
    """Generate trace records for a named scenario with overridden parameters.

    Args:
        trace_type: One of the registered scenario names.
        **overrides: Override any subset of the scenario's default parameters.

    Returns:
        List of LMCache-like record dicts::

            {"timestamp": float,
             "request_id": str,
             "model_name": str,
             "chunk_size": int,
             "seq_len": int,
             "output_len": int,
             "dtypes": [str, ...],
             "shapes": [[int, int, int]],
             "chunk_hashes": [str, ...]}
    """
    if trace_type not in GENERATORS:
        available = ", ".join(GENERATORS)
        raise KeyError(
            f"Unknown trace type {trace_type!r}. "
            f"Available: {available}"
        )

    meta = TRACE_METADATA[trace_type]
    params = dict(meta.default_params)
    params.update(overrides)
    return GENERATORS[trace_type](**params)


# ──────────────────────────────────────────────
#  Trace ↔ Request conversion
# ──────────────────────────────────────────────

def records_to_requests(records: List[dict]) -> List[Request]:
    """Convert LMCache-like trace records into Request objects for the engine.

    Each record is one request.  The engine will use chunk_hashes for
    prefix cache hit detection during prefill and (when decode hashes
    are present) during decode block allocation.
    """
    requests: List[Request] = []
    seen: set = set()
    for rec in records:
        rid = rec["request_id"]
        if rid in seen:
            continue
        seen.add(rid)
        output_len = rec.get("output_len", 0)
        hashes = rec.get("chunk_hashes", [])

        # Use explicit prompt_tokens if present, otherwise seq_len is the prompt
        prompt_len = rec.get("prompt_tokens", rec["seq_len"])

        requests.append(Request(
            request_id=rid,
            prompt_len=prompt_len,
            max_output_len=output_len,
            arrival_step=int(rec["timestamp"]),
            chunk_hashes=hashes,
        ))
    requests.sort(key=lambda r: r.arrival_step)
    return requests


# Backward-compatible alias
events_to_requests = records_to_requests


# ──────────────────────────────────────────────
#  Trace I/O (drop-in compatible with TraceWriter format)
# ──────────────────────────────────────────────

def write_trace_file(records: List[dict], path: str) -> None:
    """Write LMCache-like trace records to a JSONL file."""
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Trace written: {path}  ({len(records)} records)", file=sys.stderr)


def read_trace_file(path: str) -> List[dict]:
    """Read LMCache-like trace records from a JSONL file."""
    records: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


# ──────────────────────────────────────────────
#  Trace statistics
# ──────────────────────────────────────────────

def compute_trace_stats(records: List[dict]) -> dict:
    """Compute summary statistics for LMCache-like trace records.

    Returns::

        {"num_requests": int,
         "total_prompt_tokens": int,
         "total_output_tokens": int,
         "total_chunks": int,
         "num_unique_chunks": int,
         "prefix_reuse_ratio": float,
         "request_lengths": {"prompt": {min, max, mean, total},
                             "output": {min, max, mean, total}}}
    """
    prompt_lens: List[int] = []
    output_lens: List[int] = []
    all_hashes: List[str] = []
    prompt_hashes: List[str] = []

    chunk_size = records[0]["chunk_size"] if records else 16

    for rec in records:
        plen = rec["seq_len"]
        olen = rec.get("output_len", 0)
        hashes = rec.get("chunk_hashes", [])

        prompt_lens.append(plen)
        output_lens.append(olen)
        all_hashes.extend(hashes)

        # Prompt-only hashes (seq_len tokens / chunk_size)
        n_prompt_chunks = plen // chunk_size
        prompt_hashes.extend(hashes[:n_prompt_chunks])

    unique_all = set(all_hashes)
    unique_prompt = set(prompt_hashes)
    total_chunks = len(all_hashes)
    chunk_reuse = 1.0 - len(unique_all) / max(1, total_chunks)
    prefix_reuse = 1.0 - len(unique_prompt) / max(1, len(prompt_hashes))

    def _stats(vals):
        if not vals:
            return {"min": 0, "max": 0, "mean": 0.0, "total": 0}
        return {
            "min": min(vals),
            "max": max(vals),
            "mean": round(sum(vals) / len(vals), 1),
            "total": sum(vals),
        }

    return {
        "trace": {
            "num_requests": len(records),
            "total_prompt_tokens": sum(prompt_lens),
            "total_output_tokens": sum(output_lens),
            "total_chunks": total_chunks,
            "num_unique_chunks": len(unique_all),
            "chunk_reuse_ratio": round(chunk_reuse, 4),
            "prefix_reuse_ratio": round(prefix_reuse, 4),
            "chunk_size": chunk_size,
        },
        "request_lengths": {
            "prompt": _stats(prompt_lens),
            "output": _stats(output_lens),
        },
    }
