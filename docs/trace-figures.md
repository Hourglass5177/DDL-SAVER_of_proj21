# Trace 场景图

本文档包含每个 trace 场景的 **Mermaid 场景图**，展示访问模式与缓存压力机制。

---

## 1. 多轮对话 — 场景图

```mermaid
sequenceDiagram
    participant U as User
    participant S as Session<i>
    participant C as Cache

    U->>S: Turn 1: query
    S->>C: prefill (sys+Q1) → new blocks
    Note over S,C: decode → accesses ALL blocks

    U->>S: Turn 2: query
    S->>C: prefill (sys+Q1+A1+Q2) → more blocks
    Note over S,C: working set grows!

    U->>S: Turn 3: query
    Note over C: GPU overflows → cascade evicts early blocks
    S->>C: decode misses on early history
```

**LRU 缺陷**：在均匀全量访问模式下 LRU ≈ FIFO，早期历史 block 被批量驱逐。模型引用早期内容时将产生 CPU/NVMe 命中甚至 miss。

---

## 2. RAG 长文档 — 场景图

```mermaid
sequenceDiagram
    participant Q1 as Query 1
    participant Q2 as Query 2
    participant Q3 as Query 3
    participant C as Cache

    Note over C: Document blocks loaded (shared prefix)

    Q1->>C: prefill (doc + Q1), decode
    Q2->>C: prefill (doc + Q2), decode
    Note over C: Doc blocks accessed repeatedly → hot

    Q3->>C: prefill (doc + Q3), decode
    Note over C: LRU may evict doc blocks for Q3's decode
    Q4->>C: doc blocks in CPU → slower!
```

**LRU 缺陷**：LRU 无法感知跨请求共享热度。文档 block 被所有请求高频访问，但 LRU 按最新访问时间排序，可能被单次访问的 query block 挤出。

---

## 3. Agent 工具调用 — 场景图

```mermaid
sequenceDiagram
    participant A as Agent
    participant C as Cache

    Note over C: Fixed prefix: sys+tool_desc (permanent hot)

    A->>C: Turn 1: query → reasoning (decode)
    A->>C: Tool call result appended (blocks grow)
    A->>C: Turn 2: query → decode
    Note over C: Fixed prefix hit rate drops if LRU evicted it

    A->>C: Turn 3: old prefix cold → CPU hit
    Note over A,C: LRU confusion: one-hot vs always-hot
```

**LRU 缺陷**：LRU 无法区分"永久热"（固定前缀）和"一次性热"（工具结果）。工具结果的临时活跃性将固定前缀挤出 GPU。

---

## 4. Zipf 压力测试 — 场景图

```mermaid
pie title Zipf 访问分布
    "热 block (少数)" : 80
    "冷 block (大量)" : 20
```

### 时间线上的缓存污染

```
Step:   访问热 block → hit ✓          热 block 驻留 GPU
        访问冷 block → miss            冷 block 插入，热 block 被驱逐
        再访问热 block → CPU hit !     被迫从 CPU 重新加载
        ...冷 block 持续冲刷 → 缓存抖动
```

**LRU 缺陷**：LRU 对单次冷访问敏感。冷 block 被访问后提升到 MRU 端，将真正的热 block 挤出 GPU。连续冷访问可以系统性地"冲刷"掉热 block。

---

## 5. Beam Search 生成 — 场景图

```mermaid
graph TD
    P[Shared Prompt] --> B0[Beam 0 survivor<br/>full decode]
    P --> B1[Beam 1 survivor<br/>full decode]
    P --> B2[Beam 2 pruned<br/>short decode]
    P --> B3[Beam 3 pruned<br/>short decode]
    B0 --> BR[Branch from B0<br/>continued decode]

    style P fill:#ff6b6b
    style B2 fill:#ccc
    style B3 fill:#ccc
    style BR fill:#ffd93d
```

**LRU 缺陷**：LRU 无法区分剪枝 beam 的 decode block（仅在剪枝前活跃）和幸存 beam 的早期 decode block（全程需要）。剪枝 beam 在其短暂生命周期内与幸存 beam 获得相同 LRU 热度。
