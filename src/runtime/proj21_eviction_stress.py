"""Eviction stress test: multi-scenario, fills GPU cache to force eviction.

Matches the simulator's 5 trace scenarios with real English text prompts.
GPU memory is artificially constrained (gpu_memory_utilization=0.15) so
that the KV cache overflows and triggers eviction decisions.

Scenarios (matching src/simulator/workload/traces.py):
  chat       — Growing conversation history, shared system prompt
  rag        — Shared long document prefix, multiple queries
  agent      — Shared tool descriptions + system prompt, varied calls
  zipf       — Heavy-tail repetition pattern (a few prompts repeat often)
  burst      — Bursts of requests with idle gaps (forces cold-start)

Usage (native Linux):
    python src/runtime/proj21_eviction_stress.py --scenario chat --eviction-policy lru
    python src/runtime/proj21_eviction_stress.py --scenario all --eviction-policy hybrid
Usage (WSL2, auto-detected):
    VLLM_ENABLE_V1_MULTIPROCESSING=0 \\
    python src/runtime/proj21_eviction_stress.py --scenario chat --eviction-policy lru
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

ALL_STRATEGIES = [
    "lru", "lfu", "fifo", "greedy", "clock",
    "shared-aware", "phase-aware", "prefix-chain", "sieve",
    "cost-aware", "hyperbolic", "hybrid", "adaptive-hybrid",
    "completion-aware", "freq-guard", "lru-2", "gdsf",
]

SCENARIOS = ["chat", "rag", "agent", "zipf", "burst"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="proj21 multi-scenario eviction stress test")
    p.add_argument("--scenario", required=True,
                   choices=SCENARIOS + ["all"],
                   help="Which workload scenario to run")
    p.add_argument("--eviction-policy", required=True, choices=ALL_STRATEGIES)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--max-tokens", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    p.add_argument("--max-num-seqs", type=int, default=4)
    p.add_argument("--enforce-eager", action="store_true", default=True)
    p.add_argument("--disable-async-scheduling", action="store_true", default=True)
    p.add_argument("--output", default=None, help="Save JSON result to file")
    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════════
#  Text corpus — reusable content segments for building prompts
# ═══════════════════════════════════════════════════════════════════════

# Content_id → text mapping (for prefix-sharing simulation)
CORPUS = {
    "sys": (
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

    "tools": (
        "You have access to the following tools:\n"
        "  - search_docs(query: str) → Search internal documentation.\n"
        "  - run_code(language: str, code: str) → Execute code and return output.\n"
        "  - read_file(path: str) → Read file contents.\n"
        "  - write_file(path: str, content: str) → Write content to a file.\n"
        "  - query_db(sql: str) → Execute SQL query on the database.\n"
        "  - deploy_service(name: str, config: dict) → Deploy a microservice.\n"
        "Use tools when appropriate. Always explain which tool you are calling "
        "and why. If a tool call fails, suggest an alternative approach. "
        "Do not call tools that could modify production systems without "
        "explicit user confirmation."
    ),

    "doc_kv": (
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

    "doc_attention": (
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

    "doc_systems": (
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
}

# ═══════════════════════════════════════════════════════════════════════
#  Scenario builders — each returns (prompt_texts, metadata)
# ═══════════════════════════════════════════════════════════════════════


def _prompt(parts: list[str]) -> str:
    return "\n\n".join(parts)


def build_chat_scenario() -> tuple[list[str], dict]:
    """Multi-turn dialogue: 12 turns sharing system prompt.

    Models a user progressively asking deeper questions.
    Each turn = system prompt + accumulated history + new question.
    Later turns have longer prompts → more KV cache pressure.
    """
    questions = [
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

    prompts = []
    history = ""
    for i, q in enumerate(questions):
        text = _prompt([CORPUS["sys"], history + q]) if history else _prompt([CORPUS["sys"], q])
        prompts.append(text)
        history += f"Q: {q}\nA: [answer]\n\n" if i < 6 else ""

    return prompts, {"type": "chat", "shared": "system_prompt", "count": len(prompts),
                     "pattern": "growing_history", "share_ratio": 1.0}


def build_rag_scenario() -> tuple[list[str], dict]:
    """RAG long document: 12 queries sharing 2 document prefixes.

    6 queries share doc_kv, 6 share doc_attention.
    Models a document QA system with multiple users.
    """
    kv_questions = [
        "Summarize the key points about KV Cache memory usage.",
        "How many bytes of KV Cache does the example model need at 8192 tokens?",
        "What is the core challenge in KV cache management?",
        "Explain the O(n²) vs O(n) complexity difference.",
        "How does batch size affect KV Cache memory?",
        "What does '2 × L × H × D × T' represent in the formula?",
    ]
    attn_questions = [
        "What is the formula for scaled dot-product attention?",
        "Why is the attention matrix quadratic in sequence length?",
        "How does FlashAttention optimize the attention computation?",
        "What is the benefit of grouped-query attention?",
        "Compare sparse attention with linear attention approximations.",
        "How does multi-query attention reduce KV Cache size?",
    ]

    prompts = []
    for q in kv_questions:
        prompts.append(_prompt([CORPUS["doc_kv"], q]))
    for q in attn_questions:
        prompts.append(_prompt([CORPUS["doc_attention"], q]))

    return prompts, {"type": "rag", "shared": "documents", "count": len(prompts),
                     "pattern": "shared_prefix_A_B", "share_ratio": 0.5}


def build_agent_scenario() -> tuple[list[str], dict]:
    """Agent tool-call: 12 requests with shared system+tools, varied tasks.

    Models an AI coding agent handling different types of requests.
    System prompt + tool descriptions are shared across all requests.
    """
    tasks = [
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

    prompts = []
    for task in tasks:
        prompts.append(_prompt([CORPUS["sys"], CORPUS["tools"], f"Task: {task}"]))

    return prompts, {"type": "agent", "shared": "system+tools", "count": len(prompts),
                     "pattern": "tool_use_workflow", "share_ratio": 1.0}


def build_zipf_scenario() -> tuple[list[str], dict]:
    """Zipf-stress: 12 prompts with heavy-tail repetition pattern.

    A few "hot" prompts repeat many times, others appear once.
    Tests whether policies protect frequently-reused prefixes.
    """
    hot_1 = _prompt([CORPUS["doc_kv"],
                     "Explain the KV Cache memory formula in detail with examples."])
    hot_2 = _prompt([CORPUS["doc_attention"],
                     "Compare FlashAttention with standard attention implementation."])
    hot_3 = _prompt([CORPUS["doc_systems"],
                     "How does continuous batching improve LLM serving throughput?"])

    cold_1 = "What is the capital of Burkina Faso and what is its main export?"
    cold_2 = "Explain the process of photosynthesis in simple terms."
    cold_3 = "What are the main causes of the French Revolution?"
    cold_4 = "How does a refrigerator work using thermodynamics?"
    cold_5 = "Describe the life cycle of a butterfly."
    cold_6 = "What is the difference between weather and climate?"

    # Zipf-like distribution: hot prompts repeat, cold appear once
    prompts = [hot_1, hot_1, hot_2, hot_2, hot_3, hot_3,
               hot_1, hot_2, hot_3, cold_1, cold_2, cold_3,
               hot_1, cold_4, cold_5, cold_6]

    return prompts, {"type": "zipf", "shared": "mixed", "count": len(prompts),
                     "pattern": "heavy_tail", "hot_count": 3, "cold_count": 6}


def build_burst_scenario() -> tuple[list[str], dict]:
    """Burst-and-idle: 4 bursts of 3 requests, simulating traffic spikes.

    Each burst has requests sharing different prefixes.
    Between bursts there would be idle periods (simulated by batch structure).
    """
    burst_sys = "You are a concise technical assistant. Answer in one sentence."
    burst_doc = CORPUS["doc_systems"]

    # Burst 1: doc_systems + specific queries
    b1 = [_prompt([burst_doc, "What is PagedAttention?"]),
          _prompt([burst_doc, "How does continuous batching work?"]),
          _prompt([burst_doc, "What is Automatic Prefix Caching?"])]

    # Burst 2: unique system prompts + varied queries (cold start)
    b2 = [_prompt([burst_sys, "What is Docker?"]),
          _prompt([burst_sys, "Explain Kubernetes."]),
          _prompt([burst_sys, "What is Terraform?"])]

    # Burst 3: doc_systems again (warm — tests cache retention across bursts)
    b3 = [_prompt([burst_doc, "Compare vLLM with traditional serving systems."]),
          _prompt([burst_doc, "How does LMCache extend vLLM?"]),
          _prompt([burst_doc, "What are the benefits of block-level KV cache?"])]

    # Burst 4: mixed — tests if policy adapted after bursts 1-3
    b4 = [_prompt([CORPUS["doc_kv"], "Explain KV cache eviction."]),
          _prompt([CORPUS["doc_attention"], "What is multi-head attention?"]),
          _prompt([burst_doc, "How does memory sharing work in PagedAttention?"])]

    prompts = b1 + b2 + b3 + b4
    return prompts, {"type": "burst", "shared": "per_burst", "count": len(prompts),
                     "pattern": "burst_and_idle", "bursts": 4}


BUILDERS = {
    "chat": build_chat_scenario,
    "rag": build_rag_scenario,
    "agent": build_agent_scenario,
    "zipf": build_zipf_scenario,
    "burst": build_burst_scenario,
}


# ═══════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════


def main() -> int:
    args = parse_args()

    from src.runtime.qwen_vllm_smoke import is_wsl, apply_wsl_uva_workaround
    if is_wsl():
        os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
        os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
        os.environ.setdefault("PYTHONHASHSEED", "0")
        apply_wsl_uva_workaround()

    lmcache_config_path = _REPO_ROOT / "configs" / "lmcache_cpu.yaml"
    os.environ["LMCACHE_CONFIG_FILE"] = str(lmcache_config_path)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
    )

    scenarios_to_run = SCENARIOS if args.scenario == "all" else [args.scenario]
    all_results = {}

    for scenario_name in scenarios_to_run:
        print(f"\n{'='*60}")
        print(f"SCENARIO: {scenario_name} | POLICY: {args.eviction_policy}")
        print(f"{'='*60}", flush=True)

        prompts, meta = BUILDERS[scenario_name]()
        prompt_ids = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
        token_counts = [len(ids) for ids in prompt_ids]

        extra_config = {
            "proj21.eviction_policy": args.eviction_policy,
            "proj21.min_retrieve_tokens": 0,
            "proj21.force_skip_save": False,
            "proj21.load_policy": "always-load",
            "proj21.prefetch_policy": "no-prefetch",
            "proj21.save_policy": "always-save",
            "lmcache.local_cpu": True,
            "lmcache.max_local_cpu_size": 2.0,
            "lmcache.chunk_size": 256,
            "lmcache.save_decode_cache": False,
        }
        kv_transfer_config = {
            "kv_connector": "Proj21Connector",
            "kv_connector_module_path": "src.runtime.proj21_connector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": extra_config,
        }

        from vllm import LLM, SamplingParams

        load_start = time.perf_counter()
        llm = LLM(
            model=args.model,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enforce_eager=args.enforce_eager,
            kv_transfer_config=kv_transfer_config,
        )
        load_sec = round(time.perf_counter() - load_start, 3)
        print(f"Model loaded: {load_sec}s | Prompts: {len(prompts)} | "
              f"Tokens: {sum(token_counts)} total | "
              f"KV cache: ~{int(8188 * args.gpu_memory_utilization * 0.5)} tokens est.",
              flush=True)

        sampling_params = SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )

        batch_start = time.perf_counter()
        outputs = llm.generate(
            [{"prompt_token_ids": ids} for ids in prompt_ids],
            sampling_params,
            use_tqdm=False,
        )
        batch_sec = round(time.perf_counter() - batch_start, 3)

        # Results
        per_request = []
        cache_hits = 0
        for i, out in enumerate(outputs):
            nc = getattr(out, 'num_cached_tokens', 0) or 0
            if nc > 0:
                cache_hits += 1
            per_request.append({
                "idx": i, "tokens": token_counts[i], "cached": nc,
            })

        result = {
            "scenario": scenario_name,
            "meta": meta,
            "load_sec": load_sec,
            "batch_sec": batch_sec,
            "num_prompts": len(prompts),
            "total_tokens": sum(token_counts),
            "cache_hits": cache_hits,
            "cache_hit_rate": round(cache_hits / len(prompts) * 100, 1),
            "avg_tokens_per_prompt": round(sum(token_counts) / len(prompts)),
        }
        all_results[scenario_name] = result

        print(f"Batch: {batch_sec}s | Hits: {cache_hits}/{len(prompts)} "
              f"({result['cache_hit_rate']}%)", flush=True)

        # Clean up LLM to release GPU memory for next scenario
        del llm
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Final summary
    print(f"\n{'='*60}")
    print(f"RESULTS: {args.eviction_policy}")
    print(f"{'='*60}")
    print(json.dumps(all_results, ensure_ascii=False, indent=2))

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(all_results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
