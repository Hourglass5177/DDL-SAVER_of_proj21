"""Trace scenario generators for KV Cache simulation.

Each generator produces a synthetic workload that models a specific LLM
inference scenario.  Traces are exported as proj21 unified KV event JSONL
(``RequestEnqueued`` records with chain-prefix chunk hashes) and can be
converted to Request objects for direct engine simulation.

Scenario inventory:
  multi_turn_dialogue   — Growing conversation history (chat)
  rag_long_doc          — Shared document prefix (RAG)
  agent_tool_call       — Structured tool-use workflow (agent)
  zipf_stress           — Heavy-tail non-ideal access distribution
  beam_search           — Multi-beam parallel decoding with pruning

Usage::

    from src.simulator.workload.traces import generate_trace, list_traces

    events = generate_trace("multi_turn_dialogue", turns=12)
    requests = records_to_requests(events)
    engine.submit_requests(requests)
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple, Union

from src.events import RequestEnqueued, KVEvent, read_events as _events_read
from src.events import write_events as _events_write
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
    stall_until_step: int = 0,
) -> RequestEnqueued:
    """Build one RequestEnqueued event from content segments.

    Args:
        request_id: Unique request identifier.
        segments: Sequence of (content_id, num_tokens) defining the
                  prompt content.
        output_len: Number of decode tokens to generate.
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
        A ``RequestEnqueued`` event with the proj21 unified schema.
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

    return RequestEnqueued(
        timestamp=float(arrival_step),
        request_id=request_id,
        model_name=model_name,
        chunk_size=chunk_size,
        seq_len=total_seq_len,
        prompt_tokens=prompt_tokens,
        output_len=output_len,
        dtypes=list(dtypes),
        shapes=[list(s) for s in shapes],
        chunk_hashes=all_hashes,
        stall_until_step=stall_until_step,
    )


# ──────────────────────────────────────────────
#  Scenario generators
# ──────────────────────────────────────────────
#
#  Each generator models content as (content_id, num_tokens) segments
#  and produces one LMCache-like record per request.  A global content-id
#  counter ensures each unique piece of content gets a distinct id, making
#  chain-prefix chunk hashes correctly reflect prefix relationships:
#  same prefix → same chunk_hashes → engine detects cache hits.

def generate_multi_turn_dialogue(
    *,
    num_sessions: int = 2,
    turns: int = 8,
    system_prompt_tokens: int = 512,
    query_tokens: int = 64,
    response_tokens: int = 256,
    response_tokens_std: float = 0.3,
    block_size: int = 16,
    arrival_interval: int = 10,
    inter_turn_gap: int = 20,
    seed: int = 42,
) -> List[RequestEnqueued]:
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

    turn_duration = response_tokens + inter_turn_gap
    session_stride = (turn_duration + arrival_interval) // max(1, num_sessions)

    for session in range(num_sessions):
        base_cid = 1 + session * turns * 2
        accumulated_segments: List[Tuple[int, int]] = [(0, system_prompt_tokens)]
        session_offset = session * session_stride

        for turn in range(turns):
            rid = f"session-{session:02d}-turn-{turn:02d}"
            cid_query = base_cid + turn * 2
            cid_response = base_cid + turn * 2 + 1

            actual_output = max(
                block_size,
                int(rng.gauss(response_tokens, response_tokens * response_tokens_std)),
            )

            prompt_segments = accumulated_segments + [(cid_query, query_tokens)]
            arrival = session_offset + turn * (turn_duration + arrival_interval) + 1

            records.append(_make_record(
                request_id=rid,
                segments=prompt_segments,
                output_len=actual_output,
                chunk_size=block_size,
                arrival_step=arrival,
            ))

            accumulated_segments.append((cid_query, query_tokens))
            accumulated_segments.append((cid_response, actual_output))

    records.sort(key=lambda r: r.timestamp)
    return records


def generate_rag_long_doc(
    *,
    doc_tokens: int = 8192,
    num_queries: int = 16,
    query_tokens: int = 64,
    response_tokens: int = 128,
    response_tokens_std: float = 0.5,
    block_size: int = 16,
    arrival_interval: int = 5,
    seed: int = 42,
) -> List[RequestEnqueued]:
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

        actual_output = max(
            block_size,
            int(rng.gauss(response_tokens, response_tokens * response_tokens_std)),
        )

        records.append(_make_record(
            request_id=rid,
            segments=[(0, doc_tokens), (q + 1, query_tokens)],
            output_len=actual_output,
            chunk_size=block_size,
            arrival_step=arrival,
        ))

    records.sort(key=lambda r: r.timestamp)
    return records


def generate_agent_tool_call(
    *,
    num_sessions: int = 3,
    turns: int = 6,
    system_prompt_tokens: int = 1024,
    tool_desc_tokens: int = 2048,
    query_tokens: int = 128,
    tool_result_tokens: int = 512,
    response_tokens: int = 256,
    post_tool_tokens: int = 128,
    block_size: int = 16,
    arrival_interval: int = 15,
    tool_call_delay: int = 40,
    seed: int = 42,
) -> List[RequestEnqueued]:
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
    默认 num_sessions=3 使多个 agent 会话并发运行, 创建足够
    的缓存竞争以暴露固定前缀被逐出的问题。

    **LRU weakness**: LRU 无法区分"永久热"(固定前缀)和"一次性热"
    (工具结果)。
    """
    rng = random.Random(seed)
    records: List[dict] = []

    turn_duration = response_tokens + post_tool_tokens
    session_stride = (turn_duration + arrival_interval) // max(1, num_sessions)

    for session in range(num_sessions):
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

            # Phase 1 stalls after generating response_tokens,
            # simulating tool call round-trip latency
            stall_until = arrival + response_tokens + tool_call_delay

            records.append(_make_record(
                request_id=f"{rid}-phase1",
                segments=phase1_segments,
                output_len=response_tokens,
                chunk_size=block_size,
                arrival_step=arrival,
                stall_until_step=stall_until,
            ))

            # Phase 2 arrives after the tool call completes
            phase2_segments = (
                phase1_segments
                + [(cid_r, response_tokens), (cid_t, tool_result_tokens)]
            )
            arrival2 = stall_until + 1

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

    records.sort(key=lambda r: r.timestamp)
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
    burst_ratio: float = 0.3,
    block_size: int = 16,
    seed: int = 42,
) -> List[RequestEnqueued]:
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

    num_burst = max(0, int(num_requests * burst_ratio))
    current_step = 1
    _next_cold_cid = num_hot_blocks

    for req_idx in range(num_requests):
        rid = f"zipf-req-{req_idx:04d}"
        if req_idx < num_burst:
            arrival = 1  # burst at step 1
        else:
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

    records.sort(key=lambda r: r.timestamp)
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
) -> List[RequestEnqueued]:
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

    **Known limitation** (时序压缩):
      真实 beam search 中所有 beam 每步并行解码, 逐步产生 token;
      trace 中所有 beam 同时到达 (step 1), 引擎通过渐进式 allocate
      模拟解码过程。最终 cache 状态与真实情况相近,
      但中间过程的时间线略有压缩。对 LRU 评估影响有限。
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

    records.sort(key=lambda r: r.timestamp)
    return records


def generate_burst_and_idle(
    *,
    burst_size: int = 12,
    num_bursts: int = 3,
    prompt_tokens: int = 256,
    response_tokens: int = 128,
    idle_steps: int = 100,
    block_size: int = 16,
    seed: int = 42,
) -> List[RequestEnqueued]:
    """Burst-and-idle trace — alternating GPU pressure and quiet periods.

    **Real scenario**: Batch API processing where requests arrive in
    waves (e.g., scheduled batch jobs, traffic spikes followed by lulls).

    **Pattern**: burst → idle → burst → idle → burst.
    During idle periods, proactive demotion can safely move cold blocks
    down.  When the next burst hits, the cache should still have hot
    blocks from the previous burst.

    **Cache stress**: Burst arrivals create acute GPU pressure.  Idle
    periods provide migration opportunities.  Poor policies evict
    everything during the burst and have nothing during idle.
    """
    rng = random.Random(seed)
    records: List[dict] = []
    cid = 0

    for burst_idx in range(num_bursts):
        burst_start = burst_idx * (response_tokens + idle_steps) + 1
        for b in range(burst_size):
            cid += 1
            # Each request has a unique prompt but share pattern
            records.append(_make_record(
                request_id=f"burst-{burst_idx:02d}-req-{b:03d}",
                segments=[(cid, prompt_tokens)],
                output_len=response_tokens,
                chunk_size=block_size,
                arrival_step=burst_start + rng.randint(0, 3),
            ))

    records.sort(key=lambda r: r.timestamp)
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
            response_tokens_std=0.3,
            arrival_interval=10,
            inter_turn_gap=20,
        ),
        param_descriptions=dict(
            num_sessions="并发对话会话数, 模拟多个用户同时对话",
            turns="每会话的对话轮次",
            system_prompt_tokens="system prompt 长度 (tokens)",
            query_tokens="每轮用户输入长度 (tokens)",
            response_tokens="每轮模型回复平均长度 (tokens)",
            response_tokens_std="回复长度相对标准差 (0=固定, 0.3=±30%)",
            arrival_interval="轮次间固定间隔 (simulation steps)",
            inter_turn_gap="轮间用户思考间隙 (steps), 历史块在此期间冷却",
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
            response_tokens_std=0.5,
            arrival_interval=5,
        ),
        param_descriptions=dict(
            doc_tokens="共享文档长度 (tokens)",
            num_queries="基于该文档的查询数量",
            query_tokens="每查询长度 (tokens)",
            response_tokens="每回复平均长度 (tokens)",
            response_tokens_std="回复长度标准差 (0.5=±50%变化, 产生早完成/晚完成差异)",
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
            num_sessions=3,
            turns=6,
            system_prompt_tokens=1024,
            tool_desc_tokens=2048,
            query_tokens=128,
            tool_result_tokens=512,
            response_tokens=256,
            post_tool_tokens=128,
            arrival_interval=15,
            tool_call_delay=40,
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
            tool_call_delay="工具调用等待延迟 (steps), phase1完成后stall至此",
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
            burst_ratio=0.3,
        ),
        param_descriptions=dict(
            num_requests="请求总数",
            num_hot_blocks="热 block 池大小 (~20% 访问)",
            num_cold_blocks="冷 block 池大小 (~80% 访问)",
            blocks_per_request="每请求分配的 block 数",
            output_len="每请求 decode 步数",
            alpha="Zipf 参数 (越小越集中, 典型值 0.8~1.5)",
            arrival_rate="Poisson 到达率",
            burst_ratio="突发比例 (前N个请求同时到达 step=1)",
        ),
        scene_diagram_mermaid="""\
pie title Zipf Access Distribution (α=1.2)
    "Hot 100 blocks" : 80
    'Cold 4900 blocks' : 20""",
    ),
    "burst_and_idle": TraceMeta(
        name="burst_and_idle",
        label="突发-空闲交替",
        description="请求分批集中到达, 批次间有长空闲期, 模拟批量API处理",
        real_scenario="定时批量推理 / 流量波峰波谷 / 离线评测任务",
        evaluation_purpose=(
            "测试迁移策略在空闲期主动降级冷块、在突发期保留热块的能力。"
            "ProactiveDemotion 应在空闲时安全降级, 突发时 GPU 仍保留热数据。"
        ),
        lru_failure_mode=(
            "LRU 在突发时将所有块视为同等热度, 空闲时不主动降级, "
            "导致下一波突发时 GPU 空间被冷块占满, 新块立即被驱逐。"
        ),
        default_params=dict(
            burst_size=12,
            num_bursts=3,
            prompt_tokens=256,
            response_tokens=128,
            idle_steps=100,
        ),
        param_descriptions=dict(
            burst_size="每波突发的请求数",
            num_bursts="突发波次数",
            prompt_tokens="每个请求的 prompt 长度 (tokens)",
            response_tokens="每个请求的输出长度 (tokens)",
            idle_steps="突发间的空闲步数",
        ),
        scene_diagram_mermaid="""\
gantt
    title Burst-Idle Pattern
    dateFormat X
    axisFormat %s
    section GPU Load
    Burst 1 (12 reqs) :0, 128
    Idle 1            :128, 228
    Burst 2 (12 reqs) :228, 356
    Idle 2            :356, 456
    Burst 3 (12 reqs) :456, 584""",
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
    "zipf_stress": generate_zipf_stress,
    "beam_search": generate_beam_search,
    "burst_and_idle": generate_burst_and_idle,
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


def generate_trace(trace_type: str, **overrides) -> List[RequestEnqueued]:
    """Generate trace events for a named scenario with overridden parameters.

    Args:
        trace_type: One of the registered scenario names.
        **overrides: Override any subset of the scenario's default parameters.

    Returns:
        List of ``RequestEnqueued`` events (proj21 unified schema).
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

def records_to_requests(records: Union[List[RequestEnqueued], List[dict]]) -> List[Request]:
    """Convert trace records (proj21 events or legacy dicts) to Request objects.

    Each record is one request.  The engine will use chunk_hashes for
    prefix cache hit detection during prefill and (when decode hashes
    are present) during decode block allocation.
    """
    requests: List[Request] = []
    seen: set = set()
    for rec in records:
        # Accept both RequestEnqueued instances and legacy dicts
        if isinstance(rec, RequestEnqueued):
            rid = rec.request_id
            output_len = rec.output_len
            hashes = rec.chunk_hashes
            prompt_len = rec.prompt_tokens if rec.prompt_tokens > 0 else rec.seq_len
            group_idx = rec.group_idx
        else:
            rid = rec["request_id"]
            if rid in seen:
                continue
            output_len = rec.get("output_len", 0)
            hashes = rec.get("chunk_hashes", [])
            prompt_len = rec.get("prompt_tokens", rec["seq_len"])
            group_idx = rec.get("group_idx")

        if rid in seen:
            continue
        seen.add(rid)

        requests.append(Request(
            request_id=rid,
            prompt_len=prompt_len,
            max_output_len=output_len,
            arrival_step=int(
                rec.timestamp if isinstance(rec, RequestEnqueued) else rec.get("timestamp", 0)
            ),
            chunk_hashes=hashes,
            group_idx=group_idx,
            stall_until_step=rec.stall_until_step if isinstance(rec, RequestEnqueued) else rec.get("stall_until_step", 0),
        ))
    requests.sort(key=lambda r: r.arrival_step)
    return requests


# Backward-compatible alias
events_to_requests = records_to_requests


# ──────────────────────────────────────────────
#  Trace I/O (drop-in compatible with TraceWriter format)
# ──────────────────────────────────────────────

def write_trace_file(events: List[KVEvent], path: str) -> None:
    """Write proj21 KV events to a JSONL file (delegates to src.events)."""
    _events_write(events, path)
    print(f"Trace written: {path}  ({len(events)} events)", file=sys.stderr)


def read_trace_file(path: str) -> List[KVEvent]:
    """Read proj21 KV events from a JSONL file (delegates to src.events).

    Accepts both new-format JSONL (with ``type`` field) and legacy
    LMCache-like records (without ``type`` → treated as RequestEnqueued).
    """
    raw_events = _events_read(path)
    return raw_events


# ──────────────────────────────────────────────
#  Trace statistics
# ──────────────────────────────────────────────

def compute_trace_stats(
    records: Union[List[KVEvent], List[dict]],
) -> dict:
    """Compute summary statistics for trace events (Event or legacy dict).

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

    chunk_size = 16
    if records:
        first = records[0]
        if isinstance(first, RequestEnqueued):
            chunk_size = first.chunk_size
        else:
            chunk_size = first.get("chunk_size", 16)

    for rec in records:
        if isinstance(rec, RequestEnqueued):
            plen = rec.seq_len
            olen = rec.output_len
            hashes = rec.chunk_hashes
        else:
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
