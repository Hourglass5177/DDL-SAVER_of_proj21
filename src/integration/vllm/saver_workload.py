"""SAVER-specific benchmark workloads.

Designed for the scenario where SAVERConnector provides the most value:
external KV recovery after GPU cache eviction.

Borrowed patterns:
  - HotMigrate: ``budget_ratio`` GPU pressure, fixed-length short-answer
    amplification, output correctness validation
  - 3384: adversarial workload structure, phase-based request scheduling
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any


@dataclass
class WorkloadPhase:
    """One phase of a multi-phase benchmark."""
    name: str                      # "warmup", "pressure", "recovery"
    prompts: list[str]             # prompts for this phase
    expected_cache_hits: list[int]  # per-prompt expected cached_tokens (0 or >0)
    min_delay_s: float = 0.0       # delay before this phase
    validate_output: bool = False   # compare output with reference


@dataclass
class SAVERWorkload:
    """A complete SAVER benchmark workload with multiple phases."""
    name: str
    phases: list[WorkloadPhase]
    target_prompt: str             # the prompt whose KV we want to recover
    reference_output: str = ""     # expected output (from warmup phase)


# ── Filler text (deterministic, reproducible, content-diverse) ──────

_FILLER_POOL = [
    "The history of computing hardware spans from early mechanical devices "
    "like the abacus and Babbage's Analytical Engine to modern transistor-based "
    "circuits and quantum computers. The transistor revolutionized computing "
    "in the 1950s, enabling smaller, faster, and more reliable machines. "
    "Integrated circuits followed, packing millions of transistors onto a "
    "single silicon chip. Moore's Law predicted that transistor density would "
    "double roughly every two years. This observation held for decades, "
    "driving exponential growth in computing power. The microprocessor "
    "emerged in the 1970s, putting an entire CPU on one chip. Personal "
    "computers became affordable in the 1980s. The internet connected "
    "these machines globally in the 1990s. Cloud computing virtualized "
    "hardware resources in the 2000s. Today, specialized accelerators "
    "like GPUs and TPUs handle machine learning workloads at unprecedented "
    "scale. Edge computing pushes computation closer to data sources. "
    "Neuromorphic chips attempt to mimic biological neural networks. "
    "Quantum supremacy demonstrations suggest a coming paradigm shift.",

    "The Python programming language was created by Guido van Rossum and "
    "first released in 1991. Python emphasizes code readability through "
    "significant whitespace and a clean syntax. It supports multiple "
    "programming paradigms including procedural, object-oriented, and "
    "functional programming. Python's standard library is comprehensive, "
    "offering modules for file I/O, networking, data serialization, and "
    "more. The language gained popularity in scientific computing through "
    "libraries like NumPy, SciPy, and pandas. Machine learning frameworks "
    "such as TensorFlow, PyTorch, and scikit-learn further cemented "
    "Python's dominance in data science. Web frameworks like Django and "
    "Flask made Python a popular choice for backend development. "
    "Asynchronous programming with asyncio improved Python's concurrency "
    "story. Type hints added optional static typing. The Global Interpreter "
    "Lock remains a limitation for CPU-bound multithreading. Efforts to "
    "remove the GIL are ongoing in recent Python versions.",

    "Database management systems organize and store structured data for "
    "efficient retrieval and manipulation. Relational databases use SQL "
    "to query tables with predefined schemas. ACID transactions ensure "
    "atomicity, consistency, isolation, and durability. PostgreSQL and "
    "MySQL are popular open-source relational databases. NoSQL databases "
    "handle unstructured or semi-structured data at scale. MongoDB stores "
    "documents in a JSON-like format. Redis provides in-memory key-value "
    "storage for caching and real-time applications. Columnar databases "
    "like Cassandra optimize for write-heavy analytical workloads. Graph "
    "databases model relationships explicitly, useful for social networks "
    "and recommendation engines. NewSQL databases attempt to combine ACID "
    "guarantees with NoSQL scalability. Database indexing strategies "
    "include B-trees, hash indexes, and full-text search indexes. Query "
    "optimizers use statistics and cost models to choose efficient "
    "execution plans. CAP theorem states that consistency, availability, "
    "and partition tolerance cannot all be simultaneously satisfied.",

    "Operating systems manage computer hardware resources and provide "
    "common services for application programs. The kernel is the core "
    "component, handling process scheduling, memory management, file "
    "systems, and device drivers. Linux is a widely used open-source "
    "kernel powering servers, embedded devices, and Android phones. "
    "Windows NT architecture uses a hybrid kernel design. Microkernels "
    "minimize privileged code, running most services in user space. "
    "Virtual memory gives each process the illusion of a large contiguous "
    "address space. Page tables translate virtual addresses to physical "
    "addresses. Translation lookaside buffers cache recent translations. "
    "Copy-on-write optimizes fork operations by sharing pages until "
    "modification. Memory-mapped files allow file I/O through the page "
    "cache. The OOM killer terminates processes when memory is exhausted. "
    "Containerization through cgroups and namespaces provides lightweight "
    "isolation without full virtualization overhead.",

    "Computer networks enable communication between computing devices "
    "through standardized protocols. The OSI model defines seven layers "
    "from physical transmission to application semantics. TCP/IP is the "
    "dominant protocol suite, with IP handling routing and TCP ensuring "
    "reliable delivery. UDP provides connectionless datagram service with "
    "lower overhead. HTTP runs over TCP and powers the World Wide Web. "
    "TLS encrypts HTTP traffic to provide confidentiality and integrity. "
    "DNS translates human-readable domain names to IP addresses. BGP "
    "routes traffic between autonomous systems on the internet backbone. "
    "Software-defined networking separates the control plane from the "
    "data plane for more flexible management. Network function "
    "virtualization replaces dedicated hardware appliances with software. "
    "Content delivery networks cache static assets at edge locations "
    "close to users. QUIC is a modern transport protocol built on UDP "
    "that reduces connection establishment latency.",

    "Machine learning algorithms learn patterns from data without being "
    "explicitly programmed for every case. Supervised learning uses "
    "labeled training data to predict outputs for new inputs. Linear "
    "regression fits a line through data points to minimize squared error. "
    "Decision trees split data recursively based on feature thresholds. "
    "Random forests combine multiple trees to reduce overfitting. Support "
    "vector machines find maximum-margin decision boundaries. Neural "
    "networks use layers of interconnected neurons with nonlinear "
    "activation functions. Backpropagation computes weight gradients "
    "through the chain rule. Convolutional neural networks excel at image "
    "recognition by learning spatial hierarchies of features. Recurrent "
    "networks process sequential data through hidden state feedback loops. "
    "The attention mechanism allows models to focus on relevant parts "
    "of the input regardless of distance. Transformer architectures "
    "replace recurrence with self-attention, enabling parallel training. "
    "Large language models based on transformers demonstrate emergent "
    "reasoning capabilities at scale. Reinforcement learning trains agents "
    "through reward signals and environment interaction.",

    "Distributed systems coordinate multiple computers to appear as a "
    "single coherent system. Consistency models define the guarantees "
    "about the order in which operations appear to execute. Linearizability "
    "provides the strongest guarantee: every operation appears to execute "
    "at a single instant between its invocation and response. Sequential "
    "consistency requires that operations appear in program order. "
    "Eventual consistency only guarantees that replicas converge if no "
    "new updates occur. The Paxos algorithm achieves consensus among "
    "unreliable processors. Raft is a more understandable consensus "
    "algorithm designed as an alternative to Paxos. Two-phase commit "
    "coordinates distributed transactions but blocks on coordinator "
    "failure. The FLP impossibility result proves that deterministic "
    "consensus is impossible in asynchronous systems with even one "
    "faulty process. Byzantine fault tolerance handles arbitrary failures "
    "including malicious behavior. MapReduce pioneered large-scale batch "
    "processing on commodity clusters. Apache Spark improved on MapReduce "
    "with in-memory computation and a richer API. Distributed hash tables "
    "like Chord provide efficient key lookup in peer-to-peer networks. "
    "Kubernetes orchestrates containerized applications across clusters "
    "with declarative configuration and self-healing capabilities.",
]

_FILLER_COUNTERS: dict[int, int] = {}


def _unique_filler(target_tokens: int, seed: int = 0) -> str:
    """Return filler text that is unique per call (avoids APC sharing)."""
    global _FILLER_COUNTERS
    rng = random.Random(seed)
    pool_idx = rng.randint(0, len(_FILLER_POOL) - 1)
    base = _FILLER_POOL[pool_idx]
    cnt = _FILLER_COUNTERS.get(pool_idx, 0) + 1
    _FILLER_COUNTERS[pool_idx] = cnt
    # Make each call unique by wrapping with a counter-based header
    # (different prefix = no APC sharing = forced new block allocation)
    unique_prefix = f"[FILLER-{pool_idx}-{cnt}-{hashlib.md5(str(cnt).encode()).hexdigest()[:8]}] "
    text = unique_prefix + base
    needed = target_tokens * 4  # ~4 chars per token for English
    repeats = max(1, needed // max(len(text), 1) + 1)
    return (text * repeats)[:needed]


def _target_prompt() -> str:
    """The prompt whose KV cache we want SAVER to recover.

    This is a real, meaningful prompt that produces a consistent output
    for correctness validation.
    """
    return (
        "Please explain what artificial intelligence is in detail. "
        "Artificial intelligence, or AI, is a branch of computer science "
        "that aims to create machines capable of intelligent behavior. "
        "The field of AI research was founded at a workshop at Dartmouth College in 1956. "
        "Today, AI technologies include machine learning, natural language processing, "
        "computer vision, robotics, and expert systems. The ultimate goal of AI research "
        "is to create systems that can perceive their environment and take actions "
        "that maximize their chances of success. Key approaches include symbolic AI, "
        "which uses formal logic, and connectionist approaches like neural networks "
        "and deep learning. Recent advances in large language models have demonstrated "
        "remarkable capabilities in text generation, translation, and reasoning."
    )


def build_prefix_reuse_workload(
    *,
    filler_tokens: int = 2048,
    num_fillers: int = 3,
    seed: int = 42,
) -> SAVERWorkload:
    """Build the core SAVER benchmark workload.

    Phase layout (matching HotMigrate's prefix rotation pattern)::

        WARMUP:  [TARGET]                  ← SAVER saves target KV blocks
        PRESSURE: [F1][F2][F3]            ← fill GPU with unique large prompts
        RECOVERY: [TARGET]                ← GPU cache evicted; SAVER must recover

    Each filler has a *unique prefix* so vLLM's APC cannot share blocks
    across them — every filler forces new block allocation, consuming GPU
    KV cache until the target prefix is evicted.
    """
    target = _target_prompt()
    fillers = [_unique_filler(filler_tokens, seed=seed + i) for i in range(num_fillers)]

    return SAVERWorkload(
        name="prefix-reuse-after-eviction",
        phases=[
            WorkloadPhase(
                name="warmup",
                prompts=[target],
                expected_cache_hits=[0],
                min_delay_s=0.0,
                validate_output=False,
            ),
            WorkloadPhase(
                name="pressure",
                prompts=fillers,
                expected_cache_hits=[0] * len(fillers),
                min_delay_s=1.0,
                validate_output=False,
            ),
            WorkloadPhase(
                name="recovery",
                prompts=[target],
                expected_cache_hits=[0],  # we expect SAVER to provide, not APC
                min_delay_s=0.5,
                validate_output=True,
            ),
        ],
        target_prompt=target,
        reference_output="",
    )


def build_short_answer_workload(
    *,
    filler_tokens: int = 2048,
    num_fillers: int = 3,
    seed: int = 42,
) -> SAVERWorkload:
    """Short-answer variant — 16 token output amplifies prefill differences.

    Borrowed from HotMigrate: short output (16 tokens) minimizes decode
    time, making TTFT differences from external KV loading more visible.
    """
    return build_prefix_reuse_workload(
        filler_tokens=filler_tokens,
        num_fillers=num_fillers,
        seed=seed,
    )
