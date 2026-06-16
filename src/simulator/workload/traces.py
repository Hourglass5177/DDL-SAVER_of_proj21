"""Trace scenario generators for KV Cache simulation.

Each generator produces a synthetic workload that models a specific LLM
inference scenario.  Traces can be exported to JSONL files via TraceWriter
or converted to Request objects for direct engine simulation.

Scenario inventory:
  multi_turn_dialogue   — Growing conversation history (chat)
  rag_long_doc          — Shared document prefix (RAG)
  agent_tool_call       — Structured tool-use workflow (agent)
  sliding_window        — Long-context hot-spot motion + recall spike
  zipf_stress           — Heavy-tail non-ideal access distribution

Usage::

    from src.simulator.workload.traces import generate_trace, list_traces

    events = generate_trace("multi_turn_dialogue", turns=12)
    requests = events_to_requests(events)
    engine.submit_requests(requests)
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from src.simulator.core.request import Request


# ──────────────────────────────────────────────
#  Trace event type helpers
# ──────────────────────────────────────────────

PREFILL = "prefill"
DECODE = "decode"
FINISH = "finish"


def _make_prefill(step: int, rid: str, block_ids: List[int],
                  prompt_len: int, output_len: int) -> dict:
    return {
        "type": PREFILL,
        "step": step,
        "request_id": rid,
        "block_ids": list(block_ids),
        "prompt_len": prompt_len,
        "output_len": output_len,
    }


def _make_decode(step: int, rid: str, block_ids: List[int]) -> dict:
    return {
        "type": DECODE,
        "step": step,
        "request_id": rid,
        "block_ids": list(block_ids),
    }


def _make_finish(step: int, rid: str) -> dict:
    return {"type": FINISH, "step": step, "request_id": rid}


# ──────────────────────────────────────────────
#  Core helper — simulate one request's lifecycle
# ──────────────────────────────────────────────

def _simulate_request_events(
    rid: str,
    prompt_len: int,
    output_len: int,
    block_size: int,
    arrival_step: int,
    next_block_id: int,
) -> Tuple[List[dict], int]:
    """Generate trace events for a single request.

    Returns (events, next_available_block_id).
    """
    events: List[dict] = []
    bid = next_block_id
    initial_blocks = (prompt_len + block_size - 1) // block_size
    allocated = list(range(bid, bid + initial_blocks))
    bid += initial_blocks

    # Prefill
    events.append(_make_prefill(arrival_step, rid, allocated,
                                prompt_len, output_len))

    # Decode steps
    blocks = initial_blocks  # number of blocks at start of decode
    for d in range(1, output_len + 1):
        step = arrival_step + d
        # Read: all currently allocated blocks
        events.append(_make_decode(step, rid,
                                   list(range(next_block_id,
                                              next_block_id + blocks))))
        # After read, advance decode and maybe allocate new block
        if (prompt_len + d) % block_size == 0:
            blocks += 1
            bid += 1

    # Finish
    events.append(_make_finish(arrival_step + output_len, rid))
    return events, bid


# ──────────────────────────────────────────────
#  Scenario generators
# ──────────────────────────────────────────────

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
    """Multi-turn dialogue trace.

    **Real scenario**: ChatGPT/Claude 等多轮对话。每轮的用户输入
    (query) + 模型回复 (response) 追加到历史中，下一轮的 prompt
    包含所有历史。

    **Cache stress**: 上下文窗口持续增长, 工作集会膨胀至远超
    GPU 容量, 迫使大量 block 级联驱逐到 CPU / NVMe。

    **LRU weakness**: 在均匀全量访问模式下 LRU ≈ FIFO,
    早期历史块被批量驱逐, 无法区分"语义重要"的历史与"可丢弃"的历史。
    """
    rng = random.Random(seed)
    events: List[dict] = []
    next_id = 0

    total_turns = num_sessions * turns
    turn_duration = response_tokens  # steps this turn's request is active
    session_stride = (turn_duration + arrival_interval) // max(1, num_sessions)

    for session in range(num_sessions):
        context_tokens = system_prompt_tokens  # grows each turn
        session_offset = session * session_stride

        for turn in range(turns):
            rid = f"session-{session:02d}-turn-{turn:02d}"
            prompt_len = context_tokens + query_tokens
            output_len = response_tokens
            arrival = session_offset + turn * (turn_duration + arrival_interval) + 1

            ev, next_id = _simulate_request_events(
                rid, prompt_len, output_len, block_size, arrival, next_id,
            )
            events.extend(ev)

            # Update context for next turn
            context_tokens += query_tokens + response_tokens

    events.sort(key=lambda e: (e["step"], e["type"]))
    return events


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
    """RAG long-document trace.

    **Real scenario**: 多个用户/请求共享同一篇长文档作为上下文前缀,
    每个人提出不同的问题。文档 block 被所有请求频繁复用。

    **Cache stress**: 文档很长 (数千 block), 与多个并发请求的
    decode block 竞争 GPU 容量。文档 block 理论上"热" (多请求复用),
    但 LRU 无法感知这种跨请求的热度。

    **LRU weakness**: LRU 逐出的是"最久未访问"的 block。
    由于文档 block 占绝大多数且被多请求共享, LRU 会误将文档 block
    逐出, 导致后续请求触发大量 CPU/NVMe 命中甚至 miss。
    """
    rng = random.Random(seed)
    events: List[dict] = []
    next_id = 0
    prompt_len = doc_tokens + query_tokens
    output_len = response_tokens

    for q in range(num_queries):
        rid = f"rag-query-{q:04d}"
        arrival = q * (output_len + arrival_interval) + 1
        # Jitter the arrival by ±2 steps
        arrival += rng.randint(-2, 2)
        arrival = max(1, arrival)

        ev, next_id = _simulate_request_events(
            rid, prompt_len, output_len, block_size, arrival, next_id,
        )
        events.extend(ev)

    events.sort(key=lambda e: (e["step"], e["type"]))
    return events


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
    """Agent tool-call trace.

    **Real scenario**: LLM agent (Claude 工具调用, OpenAI
    function calling 等)。每次工具调用结果被追加到上下文,
    下一轮使用时 system prompt + 工具描述 + 执行历史全部在 prompt 中。

    **Cache stress**: system prompt (1K) + 工具描述 (2K) 是固定前缀,
    每轮工具调用结果 (512) 不断追加。 多 session 并发时固定前缀
    的复用带来大量跨请求访问。

    **LRU weakness**: 固定前缀 block 虽然频繁访问, 但 LRU 可能将
    其逐出以给"新" block 腾空间; 而新 block (工具结果) 只在当前
    轮次活跃, 之后不再访问。 LRU 无法区分"永久热"和"一次性热"。
    """
    rng = random.Random(seed)
    events: List[dict] = []
    next_id = 0

    turn_duration = response_tokens + post_tool_tokens
    session_stride = (turn_duration + arrival_interval) // max(1, num_sessions)

    for session in range(num_sessions):
        # Fixed prefix: system + tool descriptions
        fixed_prefix_tokens = system_prompt_tokens + tool_desc_tokens
        context_tokens = fixed_prefix_tokens
        session_offset = session * session_stride

        for turn in range(turns):
            rid = f"agent-{session:02d}-turn-{turn:02d}"

            # Turn i prompt = fixed prefix + all previous tool results + this query
            prompt_len = context_tokens + query_tokens

            # Two decode phases: tool-call reasoning + post-tool response
            phase1_output = response_tokens
            phase2_output = post_tool_tokens

            arrival = session_offset + turn * (turn_duration + arrival_interval) + 1

            # Phase 1: generate tool call + reasoning (response_tokens tokens)
            ev1, next_id = _simulate_request_events(
                f"{rid}-phase1", prompt_len, phase1_output,
                block_size, arrival, next_id,
            )
            events.extend(ev1)

            # After tool result, context grows
            context_after_tool = prompt_len + phase1_output + tool_result_tokens

            # Phase 2: post-tool continuation
            arrival2 = arrival + phase1_output + 1
            ev2, next_id = _simulate_request_events(
                f"{rid}-phase2", context_after_tool, phase2_output,
                block_size, arrival2, next_id,
            )
            events.extend(ev2)

            # Update context for next turn (each turn adds: query + response + tool_result + post_response)
            context_tokens += query_tokens + phase1_output + tool_result_tokens + phase2_output

    events.sort(key=lambda e: (e["step"], e["type"]))
    return events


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
    """Sliding-window with occasional recall trace.

    **Real scenario**: LLM 在长上下文推理 (代码库分析、长文档
    问答)。大部分注意力集中在局部窗口内, 但偶尔引用早期内容
    ("你之前的回答中提到...")。

    **Cache stress**: 窗口滑动导致旧 block 逐渐变冷,
    偶发的回溯访问 (recall) 测试缓存是否能保留"看起来冷但还会用到"
    的 block。

    **LRU weakness**: LRU 在窗口滑动时持续逐出冷 block,
    recall 发生时这些 block 已从 GPU→CPU→NVMe→丢失。
    一个带长期记忆的缓存可以通过保留少量"语义热点"显著降低 recall 延迟。

    **Mechanism**:
      - 每 *output_steps* 步切换一次窗口位置, 窗口向前滑动
        *window_stride* 个 block.
      - 大部分 decode 步骤访问窗口内的 block (按 block_size 对齐).
      - 以 *recall_probability* 概率在 decode 中混入若干个
        窗口之外的旧 block (recall).
    """
    rng = random.Random(seed)
    events: List[dict] = []
    next_id = 0

    for req_idx in range(num_requests):
        rid = f"slider-{req_idx:02d}"
        base_offset = req_idx * (total_blocks_pool // num_requests)
        output_len = baseline_output
        arrival = req_idx * arrival_interval + 1

        # We model each request as having a 'prompt' that provides its base
        # block pool, and decode steps that only access a sliding window
        # over those blocks.  We simulate this with a single prefill for
        # the entire pool, then decode steps that access subsets.

        # Prefill: allocate the full block pool (the model has seen all this content)
        pool_blocks = total_blocks_pool // num_requests
        prompt_tokens = pool_blocks * block_size
        num_prompt_blocks = (prompt_tokens + block_size - 1) // block_size

        # Generate prefill event directly (don't use _simulate_request_events
        # because we hand-craft decode events with sliding-window logic)
        prefill_block_ids = list(range(next_id, next_id + num_prompt_blocks))
        next_id += num_prompt_blocks
        prefill_event = _make_prefill(arrival, rid,
                                      prefill_block_ids,
                                      prompt_tokens, output_len)
        base_bid = prefill_event["block_ids"][0]
        pool_bids = list(range(base_bid, base_bid + num_prompt_blocks))

        events.append(prefill_event)

        # Now simulate decode steps with sliding window
        window_start = base_bid
        # We choose a series of "active blocks" for each step
        # Most steps: window [pos, pos+window_blocks)
        # Some steps: + recall blocks from outside the window

        # Each request has its own block pool starting at base_bid;
        # the sliding window moves within this pool starting from index 0.
        current_pos = 0

        for step_idx in range(1, output_len + 1):
            step = arrival + step_idx

            # Base window: blocks from current_pos to current_pos + window_blocks
            window_end = min(current_pos + window_blocks, num_prompt_blocks)
            active = list(range(base_bid + current_pos,
                                base_bid + window_end))

            # Occasionally shift window
            if step_idx % max(1, output_len // (total_blocks_pool // window_stride)) == 0:
                current_pos = min(current_pos + window_stride,
                                  num_prompt_blocks - window_blocks)
                current_pos = max(0, current_pos)

            # Recall: with some probability, access an old block outside window
            if rng.random() < recall_probability:
                # Pick a block from outside current window
                outside = [b for b in pool_bids if b not in active]
                if outside:
                    recall_count = min(rng.randint(1, 3), len(outside))
                    recalled = rng.sample(outside, recall_count)
                    active.extend(recalled)

            events.append(_make_decode(step, rid, sorted(set(active))))

        events.append(_make_finish(arrival + output_len, rid))

    events.sort(key=lambda e: (e["step"], e["type"]))
    return events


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
    """Zipf / heavy-tail stress test trace.

    **Real scenario**: 非理想访问模式 — 少数热门 block 被高频访问,
    大量冷 block 只被访问一次或几次 (RAG 长尾、社交Feed 热榜等)。

    **Cache stress**: Zipf 分布 (α=1.2) 意味着 ~20% 的 block
    承担 ~80% 的访问。 高频访问使热门 block 保持 GPU 驻留,
    但大量的冷访问持续污染缓存, 驱逐频率极高。

    **LRU weakness**: LRU 对突发冷访问敏感 — 一个冷 block 被访问
    后会被提到 MRU 端, 然后把一个热 block 挤出。 理想策略应该
    通过频率 (LFU) 或 请求感知 (request-aware) 来抵御这种污染。
    """
    rng = random.Random(seed)
    events: List[dict] = []
    next_id = 0

    total_blocks = num_hot_blocks + num_cold_blocks

    # Pre-generate Zipf-distributed block ids for all accesses
    # We generate "blocks_per_request" unique blocks per request, each
    # following a Zipf distribution over the total block space.
    all_block_ids = list(range(total_blocks))

    # Zipf weights
    weights = [1.0 / (i + 1) ** alpha for i in range(total_blocks)]
    total_w = sum(weights)
    probs = [w / total_w for w in weights]

    current_step = 1

    for req_idx in range(num_requests):
        rid = f"zipf-req-{req_idx:04d}"
        arrival = current_step
        current_step += max(1, int(rng.expovariate(1.0 / arrival_rate)))

        # Select blocks for this request's prompt from Zipf distribution
        chosen = set()
        while len(chosen) < blocks_per_request:
            chosen.add(rng.choices(all_block_ids, weights=probs, k=1)[0])
        chosen_blocks = sorted(chosen)

        prompt_len = len(chosen_blocks) * block_size  # one block per 'chunk'

        # The prompt consists of these chosen blocks
        # We need to map them to sequential block IDs for the simulator
        prompt_block_ids = list(range(next_id, next_id + len(chosen_blocks)))
        next_id += len(chosen_blocks)

        # Prefill
        events.append(_make_prefill(arrival, rid,
                                    prompt_block_ids,
                                    prompt_len, output_len))

        # Decode: each step accesses all prompt blocks
        for d in range(1, output_len + 1):
            step = arrival + d
            events.append(_make_decode(step, rid,
                                       list(prompt_block_ids)))

        events.append(_make_finish(arrival + output_len, rid))

    events.sort(key=lambda e: (e["step"], e["type"]))
    return events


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
}


GENERATORS: Dict[str, Any] = {
    "multi_turn_dialogue": generate_multi_turn_dialogue,
    "rag_long_doc": generate_rag_long_doc,
    "agent_tool_call": generate_agent_tool_call,
    "sliding_window": generate_sliding_window,
    "zipf_stress": generate_zipf_stress,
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
    """Generate trace events for a named scenario with overridden parameters.

    Args:
        trace_type: One of the registered scenario names.
        **overrides: Override any subset of the scenario's default parameters.

    Returns:
        List of event dicts::

            {"type": "prefill"|"decode"|"finish",
             "step": int,
             "request_id": str,
             "block_ids": [int, ...],    # prefill & decode only
             "prompt_len": int,          # prefill only
             "output_len": int}          # prefill only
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

def events_to_requests(events: List[dict]) -> List[Request]:
    """Convert a list of trace events into Request objects for the engine.

    Only prefill events are needed — they contain prompt_len, output_len,
    arrival_step, and request_id.  The engine will allocate its own block IDs
    during simulation (block IDs in the trace are informational).
    """
    seen: set = set()
    requests: List[Request] = []
    for ev in events:
        if ev["type"] != PREFILL:
            continue
        rid = ev["request_id"]
        if rid in seen:
            continue
        seen.add(rid)
        requests.append(Request(
            request_id=rid,
            prompt_len=ev["prompt_len"],
            max_output_len=ev["output_len"],
            arrival_step=ev["step"],
        ))
    requests.sort(key=lambda r: r.arrival_step)
    return requests


# ──────────────────────────────────────────────
#  Trace I/O (drop-in compatible with TraceWriter format)
# ──────────────────────────────────────────────

def write_trace_file(events: List[dict], path: str) -> None:
    """Write trace events to a JSONL file."""
    with open(path, "w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    print(f"Trace written: {path}  ({len(events)} events)", file=sys.stderr)


def read_trace_file(path: str) -> List[dict]:
    """Read trace events from a JSONL file."""
    events: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))
    return events


# ──────────────────────────────────────────────
#  Trace statistics
# ──────────────────────────────────────────────

def compute_trace_stats(events: List[dict]) -> dict:
    """Compute summary statistics for a trace event list.

    Returns::

        {"num_events": int,
         "num_requests": int,
         "total_steps": int,
         "total_prefills": int,
         "total_decodes": int,
         "total_finishes": int,
         "total_blocks_allocated": int,
         "max_concurrent_requests": int,
         "request_lengths": {"prompt": {min, max, mean, total},
                             "output": {min, max, mean, total}},
         "step_histogram": {step: event_count, ...}}
    """
    from collections import Counter

    counts = Counter(ev["type"] for ev in events)
    steps = sorted({ev["step"] for ev in events})
    request_ids = set()

    prompt_lens: List[int] = []
    output_lens: List[int] = []
    total_blocks = 0
    step_active: Dict[int, set] = {}

    for ev in events:
        request_ids.add(ev["request_id"])
        if ev["type"] == PREFILL:
            prompt_lens.append(ev["prompt_len"])
            output_lens.append(ev["output_len"])
            total_blocks += len(ev["block_ids"])

            # Track concurrent requests
            step = ev["step"]
            if step not in step_active:
                step_active[step] = set()
            step_active[step].add(ev["request_id"])

        elif ev["type"] == DECODE:
            step = ev["step"]
            if step not in step_active:
                step_active[step] = set()
            step_active[step].add(ev["request_id"])

    max_concurrent = max((len(v) for v in step_active.values()), default=0)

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
            "num_events": len(events),
            "num_requests": len(request_ids),
            "total_steps": max(steps) - min(steps) if len(steps) > 1 else 0,
            "total_prefills": counts.get(PREFILL, 0),
            "total_decodes": counts.get(DECODE, 0),
            "total_finishes": counts.get(FINISH, 0),
            "total_blocks_allocated": total_blocks,
            "max_concurrent_requests": max_concurrent,
        },
        "request_lengths": {
            "prompt": _stats(prompt_lens),
            "output": _stats(output_lens),
        },
    }
