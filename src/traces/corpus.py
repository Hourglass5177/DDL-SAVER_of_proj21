"""Unified text corpus for trace generation.

Maps content_id values (matching simulator traces.py) to real English text
segments. Each entry has a unique cid and a text string that can be used
both for LMCache chain-hash computation (in the simulator) and for vLLM
prompt generation (in real-system testing).

Content ID assignments match src/simulator/workload/traces.py:
  cid=0   — System prompt (all scenarios)
  cid=1   — Tool descriptions (agent scenario)
  cid=2   — KV Cache document (rag scenario)
  cid=3   — Attention document (rag scenario)
  cid=4   — LLM serving systems document (rag/burst scenarios)
  cid=100+ — Unique query/response content (per-scenario dynamic)
"""

from __future__ import annotations

from typing import Dict

# ── Fixed content segments (cid=0..9) ─────────────────────────────────

CORPUS: Dict[int, str] = {
    0: (
        "You are a helpful AI assistant specialized in computer science, "
        "mathematics, and engineering. Answer questions accurately and "
        "concisely. Use technical terminology where appropriate. If you "
        "are unsure about an answer, state your uncertainty clearly. "
        "Format code snippets with appropriate markdown. When explaining "
        "algorithms, provide step-by-step reasoning and complexity analysis. "
        "Consider edge cases and performance implications in your answers. "
        "When discussing system design, consider scalability, reliability, "
        "and maintainability. Cite relevant sources when possible."
    ),

    1: (
        "You have access to the following tools:\n"
        "  - search_docs(query: str) → Search internal documentation.\n"
        "  - run_code(language: str, code: str) → Execute code and return output.\n"
        "  - read_file(path: str) → Read file contents.\n"
        "  - write_file(path: str, content: str) → Write content to a file.\n"
        "  - query_db(sql: str) → Execute SQL query on the database.\n"
        "  - deploy_service(name: str, config: dict) → Deploy a microservice.\n"
        "Use tools when appropriate. Always explain which tool you are calling "
        "and why. If a tool call fails, suggest an alternative approach."
    ),

    2: (
        "Key-Value (KV) Cache is a critical optimization in large language model "
        "inference. During autoregressive decoding, the model processes all "
        "previous tokens to generate each new token. Without caching, this "
        "requires recomputing attention for the entire sequence at each step, "
        "resulting in O(n²) complexity for n tokens. The KV Cache stores the "
        "Key and Value projections from previous attention computations, "
        "allowing each new token to only compute attention against its own "
        "query — reducing the per-step cost to O(n). However, the KV Cache "
        "grows linearly with sequence length and batch size. For a model with "
        "L layers and H attention heads of dimension D, processing T tokens "
        "requires 2 × L × H × D × T bytes of storage (fp16). At 8192 tokens "
        "with 32 layers, 32 heads, and 128 dimensions, this is approximately "
        "2 × 32 × 32 × 128 × 8192 × 2 bytes ≈ 4 GiB — per request. "
        "Managing this cache across GPU, CPU, and storage tiers is the core "
        "challenge addressed by KV cache offloading and eviction strategies."
    ),

    3: (
        "Attention mechanisms compute relevance scores between elements in a "
        "sequence. The standard formulation is scaled dot-product attention: "
        "Attention(Q,K,V) = softmax(QK^T/√d_k)V. For an input sequence of "
        "length T, the QK^T matrix has dimensions T×T, making the computation "
        "quadratic in sequence length. This is why long-context models require "
        "optimizations like FlashAttention (which fuses the softmax and matrix "
        "multiplication into a single CUDA kernel to avoid materializing the "
        "full attention matrix), sparse attention patterns (limiting each "
        "token to attend to a subset), and linear attention approximations "
        "(replacing the softmax with kernel functions). Grouped-query attention "
        "and multi-query attention reduce the number of key-value heads to "
        "decrease KV Cache size during inference."
    ),

    4: (
        "Modern LLM serving systems face unique challenges compared to "
        "traditional web services. First, the memory footprint is dominated "
        "by model weights and KV Cache rather than request payloads. Second, "
        "the autoregressive generation process means each request holds GPU "
        "resources for extended periods. Third, batching strategies must "
        "balance throughput against latency — continuous batching allows "
        "requests to join and leave the batch dynamically as they complete "
        "generation. PagedAttention, introduced by vLLM, applies virtual "
        "memory concepts to the KV Cache, storing it in fixed-size blocks "
        "that can be allocated and freed independently. This eliminates "
        "fragmentation and enables memory sharing across requests through "
        "Automatic Prefix Caching. LMCache extends this further by enabling "
        "KV Cache offloading to CPU memory and persistent storage."
    ),

    5: (
        "TCP (Transmission Control Protocol) and UDP (User Datagram Protocol) "
        "are the two main transport layer protocols in the Internet protocol "
        "suite. TCP provides reliable, ordered, and error-checked delivery of "
        "a stream of bytes. It uses a three-way handshake to establish "
        "connections, acknowledgments and retransmissions for reliability, "
        "and flow control and congestion control to manage network load. "
        "UDP provides a connectionless datagram service that emphasizes "
        "reduced latency over reliability. It does not guarantee delivery, "
        "ordering, or duplicate protection. This makes UDP suitable for "
        "applications like video streaming, online gaming, and DNS queries "
        "where occasional packet loss is acceptable and retransmission delay "
        "would be worse than missing data."
    ),

    6: (
        "Virtual memory is a memory management technique that provides an "
        "abstraction of the storage resources available on a computer. It "
        "creates the illusion of a very large main memory by using disk "
        "storage as an extension. Each process gets its own virtual address "
        "space, which is divided into fixed-size blocks called pages. The "
        "operating system maintains a page table mapping virtual pages to "
        "physical frames. When a process accesses a virtual address not "
        "currently in physical memory, a page fault occurs, and the OS "
        "loads the required page from disk. This enables running programs "
        "larger than physical memory, memory isolation between processes, "
        "and efficient memory sharing through copy-on-write. Paging policies "
        "like LRU determine which pages to evict when memory is full."
    ),

    7: (
        "Gradient descent is an optimization algorithm used to minimize a "
        "loss function by iteratively moving in the direction of steepest "
        "descent. The gradient of the loss function with respect to the "
        "model parameters indicates the direction of maximum increase, so "
        "moving in the opposite direction reduces the loss. Batch gradient "
        "descent computes the gradient using the entire training dataset, "
        "providing stable convergence but requiring significant memory. "
        "Stochastic gradient descent (SGD) uses a single randomly selected "
        "example per iteration, which is fast but noisy. Mini-batch gradient "
        "descent balances both by using a small batch of examples. The "
        "learning rate controls the step size, with adaptive methods like "
        "Adam dynamically adjusting it per parameter based on gradient history."
    ),

    8: (
        "Blockchain technology achieves consensus through distributed "
        "agreement mechanisms that allow a network of nodes to agree on "
        "a single version of the truth without a central authority. "
        "Proof of Work (PoW), used by Bitcoin, requires miners to solve "
        "computationally intensive cryptographic puzzles. The first miner "
        "to find a valid solution gets to add the next block and receives "
        "a reward. This makes attacks expensive but consumes significant "
        "energy. Proof of Stake (PoS), used by Ethereum 2.0, selects "
        "validators based on the amount of cryptocurrency they have locked "
        "up as stake. Validators are randomly chosen to propose and attest "
        "to blocks, with penalties for malicious behavior. PoS is much more "
        "energy-efficient and allows for faster block times."
    ),
}

# ── Scenario-specific query/question templates ────────────────────────

CHAT_QUESTIONS = [
    "What is a KV Cache and why is it important for LLM inference?",
    "How does the KV Cache affect memory usage in long conversations?",
    "What is PagedAttention and how does it improve memory efficiency?",
    "Compare vLLM's approach to KV Cache management with traditional methods.",
    "Explain how Automatic Prefix Caching works in vLLM.",
    "What are the trade-offs between recomputing KV Cache versus offloading?",
    "How does LMCache handle multi-tier KV Cache storage?",
    "What eviction policies are most effective for KV Cache management?",
    "How do different attention patterns affect cache hit rates?",
    "What is the relationship between chunk size and cache efficiency?",
    "How can we measure the effectiveness of an eviction strategy?",
    "What future improvements could be made to KV Cache management?",
]

RAG_KV_QUESTIONS = [
    "Summarize the key points about KV Cache memory usage.",
    "How many bytes of KV Cache does the example model need at 8192 tokens?",
    "What is the core challenge in KV cache management?",
    "Explain the O(n²) vs O(n) complexity difference.",
    "How does batch size affect KV Cache memory?",
    "What does '2 × L × H × D × T' represent in the formula?",
]

RAG_ATTN_QUESTIONS = [
    "What is the formula for scaled dot-product attention?",
    "Why is the attention matrix quadratic in sequence length?",
    "How does FlashAttention optimize the attention computation?",
    "What is the benefit of grouped-query attention?",
    "Compare sparse attention with linear attention approximations.",
    "How does multi-query attention reduce KV Cache size?",
]

AGENT_TASKS = [
    "Search the documentation for how to implement a binary search tree.",
    "Run the following Python code: print(sorted([5,2,8,1,9,3]))",
    "Read the file /src/config/database.yaml and report its contents.",
    "Write a function to /src/utils/validator.py that validates email addresses.",
    "Query the database: SELECT COUNT(*) FROM users WHERE active = 1",
    "Search for best practices in REST API error handling.",
    "Run this SQL query through the database: EXPLAIN SELECT * FROM orders",
    "Read the deployment configuration from /etc/nginx/nginx.conf",
    "Write a Dockerfile to /app/Dockerfile for a Python FastAPI service.",
    "Search docs for memory leak debugging techniques in Python.",
    "Query: SELECT department, AVG(salary) FROM employees GROUP BY department",
    "Deploy the authentication microservice to staging environment.",
]

# Zipf-stress: hot prompts (repeated) and cold prompts (unique)
ZIPF_HOT = [
    ("Explain the KV Cache memory formula in detail with examples.", 2),
    ("Compare FlashAttention with standard attention implementation.", 3),
    ("How does continuous batching improve LLM serving throughput?", 4),
]

ZIPF_COLD = [
    "What is the capital of Burkina Faso and its main export?",
    "Explain the process of photosynthesis in simple terms.",
    "What are the main causes of the French Revolution?",
    "How does a refrigerator work using thermodynamics?",
    "Describe the life cycle of a butterfly.",
    "What is the difference between weather and climate?",
]

# Burst scenario: short system prompt for burst 2
BURST_SHORT_SYS = (
    "You are a concise technical assistant. Answer in one sentence."
)
