"""SAVER-specific benchmark workloads.

Designed for the scenario where SAVERConnector provides the most value:
external KV recovery after GPU cache eviction.

Borrowed patterns:
  - budget_ratio GPU pressure, fixed-length short-answer
    amplification, output correctness validation
  - adversarial workload structure, phase-based request scheduling
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Any

@dataclass
class WorkloadPhase:
    """One phase of a multi-phase benchmark."""
    name: str                      # "warmup", "pressure", "recovery"
    prompts: list[str | list[int]] # prompts for this phase
    expected_cache_hits: list[int]  # per-prompt expected cached_tokens (0 or >0)
    min_delay_s: float = 0.0       # delay before this phase
    validate_output: bool = False   # compare output with reference
    concurrent: bool = False        # issue all phase prompts concurrently

@dataclass
class SAVERWorkload:
    """A complete SAVER benchmark workload with multiple phases."""
    name: str
    phases: list[WorkloadPhase]
    target_prompt: str | list[int] # the prompt whose KV we want to recover
    reference_output: str = ""     # expected output (from warmup phase)
    contract: dict[str, Any] = field(default_factory=dict)

# ── Filler text (15 hand-crafted technical paragraphs, process-group) ──

_FILLER_POOL = [
    # 1 — KV Cache
    "Large language model inference depends critically on the key-value cache, "
    "which stores intermediate attention states to avoid recomputing them for "
    "every generated token. As context lengths grow to tens of thousands of "
    "tokens, the KV cache becomes the dominant consumer of GPU memory, often "
    "exceeding the model weights themselves. Each transformer layer maintains "
    "its own key and value tensors with dimensions proportional to batch size "
    "times sequence length times number of attention heads times head "
    "dimension. For a 7B model serving 32 concurrent requests of 8K tokens "
    "each, the KV cache alone can consume over 40 GB. Efficient KV cache "
    "management therefore requires moving less frequently accessed blocks to "
    "CPU memory or even solid-state storage, while keeping hot blocks in GPU "
    "memory for fast access. The challenge is predicting which blocks will be "
    "needed again, since evicting a block that is later requested forces an "
    "expensive reload from slower storage tiers or a full recomputation of "
    "the attention state from the original context tokens.",

    # 2 — GPU Memory
    "Graphics processing units have evolved from fixed-function rasterization "
    "pipelines into general-purpose parallel processors with thousands of "
    "compute cores and high-bandwidth memory systems. Modern data-center GPUs "
    "feature 80 GB or more of high-bandwidth memory with bandwidth exceeding "
    "2 terabytes per second, enabling the training and serving of models with "
    "hundreds of billions of parameters. However, the memory capacity of even "
    "the largest GPUs is orders of magnitude smaller than the working set of "
    "a production LLM serving system that must handle many concurrent users "
    "with long context windows. GPU memory is also non-uniform: coalesced "
    "accesses to consecutive addresses achieve peak bandwidth while strided "
    "or random accesses suffer significant performance penalties. The PCI "
    "Express bus connecting the GPU to the host system provides only a "
    "fraction of on-device bandwidth, making CPU-to-GPU data transfers a "
    "critical bottleneck for KV cache offloading strategies. Effective memory "
    "management must account for both capacity limits and access pattern "
    "locality to avoid stalling the inference pipeline on data movement.",

    # 3 — vLLM
    "vLLM is an open-source LLM serving system that introduced PagedAttention, "
    "a memory management technique inspired by operating system virtual memory. "
    "Instead of allocating a single contiguous KV cache region per sequence, "
    "PagedAttention partitions the KV cache into fixed-size blocks that can be "
    "mapped non-contiguously into physical GPU memory. This eliminates the "
    "fragmentation and overallocation waste of traditional approaches, allowing "
    "much higher GPU memory utilization. vLLM also supports continuous batching "
    "where new requests can join a running batch as soon as a previous request "
    "completes, rather than waiting for the entire batch to finish. The system "
    "provides a KV connector interface that allows external cache management "
    "systems to observe block allocation and trigger save and load operations "
    "without modifying vLLM source code. This makes it an ideal platform for "
    "experimenting with novel KV cache eviction, compression, and tiering "
    "strategies.",

    # 4 — Operating System
    "Modern operating system kernels manage diverse hardware resources through "
    "a layered architecture of process schedulers, memory managers, file "
    "systems, and device drivers. The Linux kernel, with over thirty million "
    "lines of code, supports everything from embedded microcontrollers to "
    "massive multi-socket servers. Its completely fair scheduler uses a "
    "red-black tree ordered by virtual runtime to provide proportional CPU "
    "shares to competing processes. The buddy memory allocator splits and "
    "coalesces power-of-two sized blocks to serve allocation requests with "
    "minimal fragmentation. Transparent huge pages opportunistically promote "
    "4 KB pages to 2 MB pages, reducing translation lookaside buffer pressure "
    "for workloads with large working sets such as LLM inference. The page "
    "cache sits between the virtual filesystem layer and block device drivers, "
    "buffering recently accessed file data in otherwise idle memory. Control "
    "groups and namespaces provide the isolation primitives that make Linux "
    "containers possible, forming the foundation of modern cloud-native "
    "infrastructure.",

    # 5 — Distributed Systems
    "Distributed consensus is one of the fundamental problems in computer "
    "science, asking how a collection of unreliable processes can agree on a "
    "single value despite crashes, network partitions, and message delays. "
    "The Paxos algorithm, proposed by Leslie Lamport in 1989, provides a "
    "provably correct solution assuming a partially synchronous system model "
    "where messages can be delayed but not lost indefinitely. Paxos separates "
    "the roles of proposers, acceptors, and learners to achieve fault "
    "tolerance through majority voting. Raft was designed as a more "
    "understandable alternative, decomposing consensus into leader election, "
    "log replication, and safety enforcement through term numbers and "
    "committed log prefixes. In distributed databases, consensus enables "
    "strongly consistent replication across geographic regions, at the cost "
    "of increased write latency due to the need for cross-datacenter round "
    "trips. Systems like Spanner use atomic clocks and GPS to bound clock "
    "uncertainty and provide externally consistent transactions at global "
    "scale.",

    # 6 — Databases
    "Database index structures have been a subject of intense research since "
    "the earliest days of computing. B-trees and their variants remain the "
    "dominant on-disk index structure due to their logarithmic lookup, insert, "
    "and delete complexity combined with excellent cache efficiency from wide "
    "fan-out. Log-structured merge trees write data in sequential batches and "
    "periodically compact multiple sorted runs, achieving high write throughput "
    "at the cost of read amplification. Hash indexes provide constant-time "
    "point lookups but cannot efficiently support range scans or ordered "
    "iteration. Bitmap indexes compress repeated values in low-cardinality "
    "columns into compact bit vectors that can be combined with fast bitwise "
    "operations. Inverted indexes map terms to document postings lists and "
    "power full-text search engines like Elasticsearch. Learned indexes "
    "propose replacing traditional data structures with small neural networks "
    "that predict the position of a key in a sorted array, correcting "
    "prediction errors with local search. The choice of index structure "
    "depends on the workload's read-write ratio, key distribution, and "
    "whether queries are point lookups, range scans, or full-text searches.",

    # 7 — Machine Learning
    "The transformer architecture has become the dominant neural network design "
    "for sequence processing tasks. Unlike recurrent networks that process "
    "tokens sequentially, transformers compute attention between all pairs of "
    "input positions in parallel, enabling much more efficient training on "
    "GPU hardware. The multi-head attention mechanism projects queries, keys, "
    "and values into multiple lower-dimensional subspaces, allowing the model "
    "to attend to different aspects of the input simultaneously. During "
    "inference, each new token must attend to all previous tokens, making the "
    "computational cost quadratic in sequence length. This has motivated "
    "research into efficient attention variants such as sliding window "
    "attention, sparse attention patterns, and linear attention approximations. "
    "Rotary position embeddings encode relative position information directly "
    "into the attention computation through rotation matrices applied to query "
    "and key vectors, providing better length generalization than absolute "
    "position encodings.",

    # 8 — Networking
    "QUIC is a modern transport protocol designed by Google and standardized "
    "by the IETF as RFC 9000. Unlike TCP which operates at the kernel level, "
    "QUIC runs in user space over UDP datagrams, enabling rapid protocol "
    "evolution without operating system updates. QUIC integrates TLS 1.3 "
    "encryption directly into the transport handshake, eliminating the "
    "separate TCP and TLS round trips required by traditional HTTPS. Stream "
    "multiplexing avoids the head-of-line blocking problem that plagues HTTP/2 "
    "over TCP, where a lost packet on one stream blocks delivery of all other "
    "streams. Connection migration allows a QUIC connection to survive network "
    "changes such as switching from WiFi to cellular by identifying "
    "connections with a cryptographic identifier rather than the IP address "
    "and port tuple. HTTP/3 maps HTTP semantics onto QUIC streams, providing "
    "the same request-response API with improved latency under packet loss. "
    "Content delivery networks have rapidly adopted QUIC, with Google "
    "reporting that it carries over a third of their total internet traffic.",

    # 9 — NLP
    "Natural language processing has undergone a paradigm shift with the "
    "emergence of large language models trained on internet-scale text corpora. "
    "The pre-training and fine-tuning paradigm exposes models to broad "
    "linguistic knowledge during unsupervised pre-training on raw text, then "
    "adapts them to specific tasks through supervised fine-tuning on labeled "
    "examples. In-context learning allows models to perform novel tasks from "
    "natural language instructions and a few demonstrations without any weight "
    "updates, blurring the distinction between training and inference. Chain "
    "of thought prompting elicits step-by-step reasoning by prefacing the "
    "model's response with a phrase like \"Let me think through this step by "
    "step,\" significantly improving performance on multi-step reasoning "
    "benchmarks. Retrieval augmented generation augments LLMs with external "
    "knowledge by searching a document index for relevant passages and "
    "prepending them to the model's context. The combination of retrieval and "
    "generation enables models to answer questions about documents they have "
    "never seen during training, making them practical for enterprise "
    "knowledge management applications.",

    # 10 — Compilers
    "Just-in-time compilation bridges the gap between interpreted and compiled "
    "language implementations by translating frequently executed code paths to "
    "native machine code at runtime. Modern JavaScript engines use multiple "
    "compilation tiers: a fast baseline compiler generates unoptimized code "
    "for quick startup, while a slower optimizing compiler recompiles hot "
    "functions with aggressive optimizations informed by runtime type feedback. "
    "Inline caching accelerates property access by remembering the hidden class "
    "of objects seen at each access site, generating type-specialized code "
    "paths. PyTorch 2.0 introduced torch.compile, a just-in-time compiler for "
    "Python machine learning code that uses a two-phase compilation model: "
    "Dynamo captures Python bytecode and generates FX graph representations, "
    "while the Inductor backend lowers those graphs to efficient Triton or "
    "C++ kernels. The compiler can fuse sequences of element-wise operations "
    "into single GPU kernels, eliminating intermediate tensor allocations and "
    "reducing memory bandwidth pressure during training.",

    # 11 — Security
    "Cryptographic protocols form the foundation of secure communication on "
    "the modern internet. The Transport Layer Security protocol provides "
    "confidentiality through symmetric encryption with per-session keys "
    "negotiated via asymmetric cryptography, integrity through message "
    "authentication codes, and authenticity through certificate chains rooted "
    "in trusted certificate authorities. Forward secrecy ensures that "
    "compromising a server's long-term private key does not decrypt previously "
    "recorded sessions by using ephemeral Diffie-Hellman key exchange to "
    "generate fresh session keys for each connection. Zero-knowledge proofs "
    "allow a prover to convince a verifier that a statement is true without "
    "revealing any information beyond the validity of the statement itself. "
    "Homomorphic encryption enables computation directly on encrypted data "
    "without decryption, opening the possibility of privacy-preserving cloud "
    "services where the provider processes data they cannot read. Side-channel "
    "attacks exploit information leaked through physical implementation "
    "characteristics such as timing, power consumption, or electromagnetic "
    "emanation rather than weaknesses in the abstract cryptographic algorithms.",

    # 12 — Storage
    "Non-volatile memory express is a storage protocol designed from the "
    "ground up for solid-state drives connected via the PCI Express bus, "
    "replacing the decades-old AHCI protocol that was designed for spinning "
    "hard disks. NVMe supports deep command queues with up to sixty-four "
    "thousand queues each capable of holding sixty-four thousand commands, "
    "enabling massive parallelism that saturates modern flash memory's "
    "internal bandwidth. Computational storage offloads data processing "
    "directly to the storage device, filtering and transforming data before "
    "it reaches the host CPU and reducing PCIe bandwidth consumption. The "
    "evolution from single-level cell to quad-level cell flash has increased "
    "density but reduced endurance and increased latency, requiring "
    "sophisticated flash translation layers that map logical block addresses "
    "to physical pages and manage garbage collection, wear leveling, and bad "
    "block remapping transparently to the host. Zone namespace SSDs expose "
    "the underlying flash geometry to the host, allowing applications to "
    "control data placement and garbage collection for predictable latency.",

    # 13 — Programming
    "Rust is a systems programming language that guarantees memory safety "
    "without garbage collection through a novel ownership type system. Each "
    "value in Rust has exactly one owner at a time, and the compiler tracks "
    "ownership transfers and borrows at compile time, eliminating use-after "
    "free, double free, and data race bugs. Lifetimes annotate the scope "
    "during which references are valid, allowing the compiler to verify that "
    "no reference outlives the data it points to. The borrow checker enforces "
    "the rule that there can be either one mutable reference or any number of "
    "immutable references to a value at any point. Traits provide ad-hoc "
    "polymorphism through type classes, similar to Haskell's type classes "
    "or Swift's protocols. Pattern matching with exhaustive checking ensures "
    "that all possible cases are handled at compile time. Zero-cost "
    "abstractions allow high-level generic code to compile to the same "
    "machine code as hand-written low-level implementations. The cargo build "
    "system and crates.io package registry provide integrated dependency "
    "management, testing, and documentation generation.",

    # 14 — AI
    "Large language model training requires coordinating thousands of "
    "accelerators across multiple nodes to process datasets containing "
    "trillions of tokens. Data parallelism replicates the model across devices "
    "and partitions the training batch, with gradients synchronized through "
    "all-reduce collectives after each backward pass. Tensor parallelism splits "
    "individual weight matrices across devices, communicating activations "
    "through high-bandwidth interconnects on each forward and backward pass. "
    "Pipeline parallelism partitions layers across devices, with micro-batches "
    "flowing through the pipeline to keep all devices busy. The combination of "
    "all three strategies, known as 3D parallelism, scales training to "
    "thousands of GPUs for models with hundreds of billions of parameters. "
    "Mixed precision training stores weights and activations in 16-bit "
    "floating-point formats while accumulating gradients in 32-bit to preserve "
    "numerical accuracy, halving memory bandwidth requirements compared to "
    "full precision. Activation checkpointing trades recomputation for memory "
    "by discarding intermediate activations during the forward pass and "
    "recomputing them during backward, reducing peak memory at the cost of "
    "approximately 33 percent additional computation.",

    # 15 — Hardware
    "The end of Dennard scaling around 2006 marked a fundamental shift in "
    "semiconductor design: while transistor density continued to follow "
    "Moore's Law, power density could no longer be held constant. This led to "
    "the rise of multi-core processors and domain-specific accelerators. "
    "Application-specific integrated circuits achieve the highest performance "
    "and energy efficiency for a fixed algorithm by eliminating the overhead "
    "of general-purpose instruction decoding and control logic. Field "
    "programmable gate arrays offer reconfigurable hardware that can be "
    "reprogrammed after deployment, filling a flexibility gap between "
    "processors and ASICs. Systolic arrays, a classic parallel architecture "
    "where data flows rhythmically through a grid of processing elements, "
    "have found renewed purpose as the core compute unit in Google's tensor "
    "processing units for matrix multiplication in neural networks. Near "
    "memory computing places simple processing elements inside the memory "
    "chips themselves, addressing the processor-memory bottleneck by "
    "performing computation where the data resides. Optical interconnects "
    "promise to replace copper traces for chip-to-chip communication, "
    "offering higher bandwidth with lower power consumption.",
]

_FILLER_COUNTERS: dict[int, int] = {}
_TOKENIZER: object | None = None
_TOKENIZER_MODEL: str | None = None
_MODEL_PARAM_OVERRIDES: dict[str, dict] = {}


def set_tokenizer_model(model_ref: str | None) -> None:
    """Set preferred tokenizer source for benchmark prompt sizing."""
    global _TOKENIZER_MODEL, _TOKENIZER
    if model_ref and model_ref != _TOKENIZER_MODEL:
        _TOKENIZER_MODEL = model_ref
        _TOKENIZER = None


def set_model_params(model_id: str, params: dict | None) -> None:
    """Register benchmark-inferred model KV geometry for workload sizing."""
    if model_id and params:
        _MODEL_PARAM_OVERRIDES[model_id] = dict(params)


def _tokens_for_text(text: str) -> int:
    """Count tokens using the served model tokenizer, fallback to char/4.

    IMPORTANT: AutoDL has no internet.  ``HF_HUB_OFFLINE=1`` is set on the
    vLLM server subprocess, but this function runs in the **benchmark client**
    process where that env var is not inherited.  We force ``local_files_only``
    and add a short timeout so a missing tokenizer never blocks the client.
    """
    global _TOKENIZER
    if _TOKENIZER is None:
        try:
            import os as _os
            _os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from transformers import AutoTokenizer
            # Try local model first (already on disk), with short timeout
            import signal as _signal
            old_handler = _signal.signal(_signal.SIGALRM, lambda *_: (_))
            try:
                _signal.alarm(5)  # 5 s timeout — tokenizer download must not block
                candidates = [
                    c for c in (
                        _TOKENIZER_MODEL,
                        "Qwen/Qwen3-4B",
                        "Qwen/Qwen3-1.7B",
                    ) if c
                ]
                last_error: Exception | None = None
                for candidate in dict.fromkeys(candidates):
                    try:
                        _TOKENIZER = AutoTokenizer.from_pretrained(
                            candidate,
                            trust_remote_code=True,
                            local_files_only=True,
                        )
                        break
                    except Exception as exc:
                        last_error = exc
                else:
                    raise last_error or RuntimeError("no tokenizer candidate")
                _signal.alarm(0)
            except Exception:
                _signal.alarm(0)
                _TOKENIZER = False
            finally:
                _signal.signal(_signal.SIGALRM, old_handler)
        except Exception:
            _TOKENIZER = False
    if _TOKENIZER and _TOKENIZER is not False:
        try:
            return len(_TOKENIZER.encode(text))
        except Exception:
            pass
    return max(1, len(text) // 4)


def _require_exact_token_ids(text: str) -> list[int]:
    """Return tokenizer IDs for a diagnostic workload, or fail closed.

    Most workload sizing deliberately has a character-count fallback because
    its only purpose is pressure estimation.  A partial-prefix diagnostic is
    different: its primer and full prompt must share an exact integer-token
    boundary.  Do not silently replace that contract with a string/character
    approximation when the served tokenizer is unavailable.
    """
    _tokens_for_text(text)  # Initializes the local-only tokenizer if possible.
    tokenizer = _TOKENIZER
    if not tokenizer or tokenizer is False:
        raise RuntimeError(
            "partial_prefix diagnostic requires the served model's local "
            "tokenizer; exact token-ID prompts are unavailable"
        )
    try:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
    except Exception as exc:
        raise RuntimeError(
            "partial_prefix diagnostic could not encode exact token IDs"
        ) from exc
    if not token_ids:
        raise RuntimeError("partial_prefix diagnostic produced an empty prompt")
    return [int(token_id) for token_id in token_ids]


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
    # Tokenizer-accurate measurement (process-group)
    current = _tokens_for_text(text)
    needed = max(target_tokens, 1)
    repeats = max(1, needed // max(current, 1) + 1)
    return (text * repeats)[:needed * 4 + 512]  # generous char margin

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

    Phase layout (matching prefix rotation pattern)::

        WARMUP:  [TARGET]                  ← SAVER saves target KV blocks
        REFERENCE:[TARGET]                 ← replay while target remains on GPU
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
                name="reference",
                prompts=[target],
                expected_cache_hits=[1],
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

    """Short-answer variant — 16 token output amplifies prefill differences.

    Borrowed from reference: short output (16 tokens) minimizes decode
    time, making TTFT differences from external KV loading more visible.
    """
    return build_prefix_reuse_workload(
        filler_tokens=filler_tokens,
        num_fillers=num_fillers,
        seed=seed,
    )

# ═══════════════════════════════════════════════════════════════════════
# W2: tier_stress — GPU → CPU → SSD full migration chain
# ═══════════════════════════════════════════════════════════════════════

def build_working_set_reuse_workload(
    *,
    context_tokens: int = 2048,
    num_prefixes: int = 1,
    seed: int = 42,
    block_size_tokens: int = 16,
    bytes_per_token: int | None = None,
    geometry_source: str | None = None,
    geometry_dtype: str | None = None,
    ssd_capacity_bytes: int | None = None,
) -> SAVERWorkload:
    """Build deterministic exact-token prefixes for the capacity diagnostic.

    Capacity evidence cannot use the normal character-length filler heuristic:
    each request must occupy the same real tokenizer length.  Prefixes are
    integer-token prompts generated by the local served tokenizer, then
    checked to ensure their first logical KV block is not shared.
    """
    if context_tokens < block_size_tokens:
        raise ValueError("context_tokens must contain at least one KV block")
    if num_prefixes <= 0:
        raise ValueError("num_prefixes must be positive")
    if block_size_tokens <= 0:
        raise ValueError("block_size_tokens must be positive")
    if bytes_per_token is not None and bytes_per_token <= 0:
        raise ValueError("bytes_per_token must be positive")
    if ssd_capacity_bytes is not None and ssd_capacity_bytes <= 0:
        raise ValueError("ssd_capacity_bytes must be positive")

    # vLLM intentionally leaves the final prompt token uncached, then aligns
    # the reusable prefix to a complete KV block.  Capacity evidence must use
    # that physical boundary instead of treating context_tokens as cacheable.
    cacheable_tokens = (
        (context_tokens - 1) // block_size_tokens
    ) * block_size_tokens
    if cacheable_tokens <= 0:
        raise ValueError("context_tokens has no cacheable complete KV block")
    cacheable_blocks = cacheable_tokens // block_size_tokens
    minimum_payload_bytes = (
        None
        if bytes_per_token is None
        else num_prefixes * cacheable_tokens * bytes_per_token
    )
    if (
        minimum_payload_bytes is not None
        and ssd_capacity_bytes is not None
        and minimum_payload_bytes > ssd_capacity_bytes
    ):
        raise ValueError(
            "working-set KV payload cannot fit configured SSD capacity: "
            f"minimum_payload_bytes={minimum_payload_bytes}, "
            f"ssd_capacity_bytes={ssd_capacity_bytes}"
        )

    def exact_prefix(index: int) -> list[int]:
        rng = random.Random(f"saver-capacity-v1:{seed}:{index}")
        nonce = f"{rng.getrandbits(96):024x}"
        marker = (
            f"{nonce} [SAVER-CAPACITY-V1 seed={seed} prefix={index}]\n"
        )
        body = _FILLER_POOL[(seed + index) % len(_FILLER_POOL)]
        source = marker + ((body + "\n") * max(2, context_tokens // 32 + 2))
        token_ids = _require_exact_token_ids(source)
        if len(token_ids) < context_tokens:
            raise RuntimeError(
                "capacity tokenizer source is shorter than the requested context"
            )
        return token_ids[:context_tokens]

    prompts = [exact_prefix(index) for index in range(num_prefixes)]

    def lcp(left: list[int], right: list[int]) -> int:
        for position, (left_id, right_id) in enumerate(zip(left, right)):
            if left_id != right_id:
                return position
        return min(len(left), len(right))

    digests = {
        hashlib.sha256(
            json.dumps(prompt, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        for prompt in prompts
    }
    if len(digests) != len(prompts):
        raise RuntimeError("capacity prefixes are not content-distinct")
    if any(
        lcp(prompts[left], prompts[right]) >= block_size_tokens
        for left in range(len(prompts))
        for right in range(left + 1, len(prompts))
    ):
        raise RuntimeError("capacity prefixes share their first logical KV block")

    phases: list[WorkloadPhase] = []
    for index, prompt in enumerate(prompts):
        phases.extend(
            [
                WorkloadPhase(
                    name=f"capacity_warmup_{index}",
                    prompts=[prompt],
                    expected_cache_hits=[0],
                ),
                WorkloadPhase(
                    name=f"reference_{index}",
                    prompts=[prompt],
                    expected_cache_hits=[1],
                    min_delay_s=0.1,
                ),
            ]
        )
    phases.append(
        WorkloadPhase(
            name="capacity_recovery",
            prompts=prompts,
            expected_cache_hits=[1] * num_prefixes,
            min_delay_s=0.5,
            validate_output=True,
        )
    )
    return SAVERWorkload(
        name="working-set-reuse",
        phases=phases,
        target_prompt=prompts[0],
        contract={
            "schema_version": "saver.working-set-geometry.v1",
            "requested_context_tokens_per_prefix": context_tokens,
            "cacheable_tokens_per_prefix": cacheable_tokens,
            "cacheable_blocks_per_prefix": cacheable_blocks,
            "block_tokens": block_size_tokens,
            "num_prefixes": num_prefixes,
            "working_set_cacheable_tokens": num_prefixes * cacheable_tokens,
            "geometry_bytes_per_token": bytes_per_token,
            "geometry_source": geometry_source,
            "geometry_dtype": geometry_dtype,
            "minimum_kv_payload_bytes": minimum_payload_bytes,
            "ssd_capacity_bytes": ssd_capacity_bytes,
            "ssd_minimum_payload_fits": (
                None
                if minimum_payload_bytes is None or ssd_capacity_bytes is None
                else minimum_payload_bytes <= ssd_capacity_bytes
            ),
            "capacity_note": (
                "minimum payload excludes record/index/filesystem overhead; "
                "runtime manifest and store terminals remain authoritative"
            ),
        },
    )


def build_tier_stress_workload(
    *,
    gpu_util: float = 0.45,
    context_len: int = 2048,
    cpu_capacity_gb: float = 0.032,
    model_id: str = "Qwen/Qwen3-1.7B",
    seed: int = 42,
    gpu_blocks: int | None = None,
) -> SAVERWorkload:
    """Force the full GPU → CPU → SSD migration chain.

    Phase layout::

        WARMUP:   [TARGET]               — save target KV to SAVER
        REFERENCE:[TARGET]               — replay while KV is still on GPU
        GPU_FILL: [F1][F2]...[FN]       — fill GPU past capacity
        CPU_FILL: [F(N+1)]...[F(N+M)]   — overflow into CPU
        SSD_FILL: [F(N+M+1)]...[F(N+M+K)] — push past CPU into SSD
        RECOVERY: [TARGET]              — recover from CPU/SSD

    Default params tuned for 8GB GPU + Qwen3-1.7B:
      - ctx=2048 gives ~128 blocks per filler → more fillers
      - gpu=0.45 gives ~240 GPU blocks → ~4 GPU fillers
      - 2GB CPU gives ~780 CPU blocks → CPU fills after ~6 more
      - SSD_FILL pushes total past CPU → forces disk writes
    """
    n_gpu, n_cpu, n_ssd = _compute_filler_counts(
        gpu_util, context_len, cpu_capacity_gb, model_id,
        gpu_mult=2.0, cpu_mult=1.5, ssd_mult=1.0,
        gpu_blocks=gpu_blocks,
    )  # tier_stress: single pass → higher multipliers

    rng = random.Random(seed)
    target = _target_prompt()
    offset = 0
    gpu_fillers = [_unique_filler(context_len, seed=seed + offset + i) for i in range(n_gpu)]
    offset += n_gpu
    cpu_fillers = [_unique_filler(context_len, seed=seed + offset + i) for i in range(n_cpu)]
    offset += n_cpu
    ssd_fillers = [_unique_filler(context_len, seed=seed + offset + i) for i in range(n_ssd)]

    filler_total = n_gpu + n_cpu + n_ssd

    return SAVERWorkload(
        name="tier-stress",
        phases=[
            WorkloadPhase(name="warmup", prompts=[target],
                          expected_cache_hits=[0]),
            WorkloadPhase(name="reference", prompts=[target],
                          expected_cache_hits=[1]),
            WorkloadPhase(name="gpu_fill", prompts=gpu_fillers,
                          expected_cache_hits=[0]*n_gpu, min_delay_s=0.3),
            WorkloadPhase(name="cpu_fill", prompts=cpu_fillers,
                          expected_cache_hits=[0]*n_cpu, min_delay_s=0.2),
            WorkloadPhase(name="ssd_fill", prompts=ssd_fillers,
                          expected_cache_hits=[0]*n_ssd, min_delay_s=0.2),
            WorkloadPhase(name="recovery", prompts=[target],
                          expected_cache_hits=[0], min_delay_s=2.0,
                          validate_output=True),
        ],
        target_prompt=target,
        reference_output="",
    )


def build_load_cancel_recovery_workload(
    *,
    gpu_util: float = 0.45,
    context_len: int = 2048,
    cpu_capacity_gb: float = 0.032,
    model_id: str = "Qwen/Qwen3-1.7B",
    seed: int = 42,
    gpu_blocks: int | None = None,
) -> SAVERWorkload:
    """Build the one-shot SSD-load-cancel recovery diagnostic.

    This is deliberately *not* the five-round ``multi_round`` workload.  It
    has one stable target and replays one bounded tier-stress pressure
    working set twice:

    ``warmup -> reference -> initial pressure -> cancel recovery``
    ``-> retry pressure -> retry recovery``.

    A runner may arm ``cancel_before_load_commit`` once.  The first recovery
    must then remain output-exact via fail-open recomputation.  Replaying the
    same pressure working set evicts that recomputed target again without
    growing SSD identity or making the diagnostic depend on spare capacity.
    The final recovery is therefore a post-cancel retry, not a duplicate
    request against the first GPU-resident fallback.
    """
    initial = build_tier_stress_workload(
        gpu_util=gpu_util,
        context_len=context_len,
        cpu_capacity_gb=cpu_capacity_gb,
        model_id=model_id,
        seed=seed,
        gpu_blocks=gpu_blocks,
    )
    target = initial.target_prompt

    def _renamed_pressure(
        source: SAVERWorkload,
        prefix: str,
    ) -> list[WorkloadPhase]:
        return [
            WorkloadPhase(
                name=f"{prefix}_{phase.name}",
                prompts=list(phase.prompts),
                expected_cache_hits=list(phase.expected_cache_hits),
                min_delay_s=phase.min_delay_s,
                validate_output=False,
                concurrent=phase.concurrent,
            )
            for phase in source.phases[2:-1]
        ]

    initial_recovery = initial.phases[-1]
    return SAVERWorkload(
        name="load-cancel-recovery",
        phases=[
            initial.phases[0],
            initial.phases[1],
            *_renamed_pressure(initial, "cancel"),
            WorkloadPhase(
                name="cancel_recovery",
                prompts=[target],
                expected_cache_hits=[0],
                min_delay_s=initial_recovery.min_delay_s,
                validate_output=True,
            ),
            *_renamed_pressure(initial, "retry"),
            WorkloadPhase(
                name="retry_recovery",
                prompts=[target],
                expected_cache_hits=[0],
                min_delay_s=initial_recovery.min_delay_s,
                validate_output=True,
            ),
        ],
        target_prompt=target,
        reference_output="",
    )


def build_shared_flight_workload(
    *,
    gpu_util: float = 0.45,
    context_len: int = 2048,
    cpu_capacity_gb: float = 0.032,
    model_id: str = "Qwen/Qwen3-1.7B",
    seed: int = 42,
    gpu_blocks: int | None = None,
) -> SAVERWorkload:
    """Build the diagnostic-only workload for one shared SSD promotion flight.

    It deliberately reuses the exact warmup/reference/three-tier pressure
    layout of :func:`build_tier_stress_workload`.  The only change is the
    final phase: two *identical* target requests are issued concurrently.
    The client runner can therefore prove request identity, equal prompt
    boundary and output equality; manager-side ownership and physical I/O
    remain separate evidence and are intentionally not claimed here.
    """
    base = build_tier_stress_workload(
        gpu_util=gpu_util,
        context_len=context_len,
        cpu_capacity_gb=cpu_capacity_gb,
        model_id=model_id,
        seed=seed,
        gpu_blocks=gpu_blocks,
    )
    recovery = base.phases[-1]
    target = base.target_prompt
    return SAVERWorkload(
        name="shared-flight",
        phases=[
            *base.phases[:-1],
            WorkloadPhase(
                name="shared_recovery",
                prompts=[target, target],
                expected_cache_hits=[0, 0],
                min_delay_s=recovery.min_delay_s,
                validate_output=True,
                concurrent=True,
            ),
        ],
        target_prompt=target,
        reference_output="",
    )


def build_partial_prefix_workload(
    *,
    gpu_util: float = 0.45,
    context_len: int = 2048,
    cpu_capacity_gb: float = 0.032,
    model_id: str = "Qwen/Qwen3-1.7B",
    seed: int = 42,
    gpu_blocks: int | None = None,
    block_size_tokens: int = 16,
) -> SAVERWorkload:
    """Build an exact-token partial-prefix diagnostic workload.

    ``primer`` contains exactly the first ``K`` complete logical KV blocks of
    ``full``.  ``full`` is an integer-token prompt with a non-empty open tail,
    so the reference and recovery requests have the same cache boundary and
    the latter must recompute a suffix.  This constructor fails rather than
    using the normal character-count fallback when the local served tokenizer
    is unavailable.
    """
    if block_size_tokens <= 0:
        raise ValueError("block_size_tokens must be positive")

    # Request more source text than necessary, then trim exact token IDs.  The
    # full prompt must have at least two complete blocks plus an open tail so
    # K is a strict prefix and the diagnostic cannot collapse into full reuse.
    minimum_tokens = max(int(context_len), block_size_tokens * 3 + 1)
    token_ids = _require_exact_token_ids(
        _unique_filler(minimum_tokens * 2, seed=seed + 70_000)
    )
    if len(token_ids) < minimum_tokens:
        raise RuntimeError(
            "partial_prefix diagnostic source is shorter than the requested "
            "exact-token context"
        )
    full_prompt = token_ids[:minimum_tokens]
    if len(full_prompt) % block_size_tokens == 0:
        full_prompt = full_prompt[:-1]
    full_blocks = len(full_prompt) // block_size_tokens
    if full_blocks < 2 or len(full_prompt) % block_size_tokens == 0:
        raise RuntimeError(
            "partial_prefix diagnostic requires two full blocks and a nonzero "
            "open tail"
        )
    # The native gate forces the manager reserve limit to one logical block.
    # Keeping the primer at that same boundary makes the APC reference and the
    # truncated external recovery directly comparable.
    prefix_blocks = 1
    primer = full_prompt[: prefix_blocks * block_size_tokens]
    if len(primer) != prefix_blocks * block_size_tokens:
        raise RuntimeError("partial_prefix diagnostic primer lost block alignment")

    pressure = build_tier_stress_workload(
        gpu_util=gpu_util,
        context_len=context_len,
        cpu_capacity_gb=cpu_capacity_gb,
        model_id=model_id,
        seed=seed,
        gpu_blocks=gpu_blocks,
    )
    # Retain tier_stress's pressure sizing and deterministic unique fillers,
    # but replace the target sequence with the exact-ID primer/full boundary.
    pressure_phases = pressure.phases
    return SAVERWorkload(
        name="partial-prefix",
        phases=[
            WorkloadPhase("primer", [primer], [0]),
            WorkloadPhase("reference", [full_prompt], [1]),
            *pressure_phases[2:-1],
            WorkloadPhase(
                "partial_recovery",
                [full_prompt],
                [0],
                min_delay_s=pressure_phases[-1].min_delay_s,
                validate_output=True,
            ),
        ],
        target_prompt=full_prompt,
        reference_output="",
    )

# ═══════════════════════════════════════════════════════════════════════
# W3: prefix_bomb — extreme prefix reuse with adversarial suffix switching
# ═══════════════════════════════════════════════════════════════════════

def build_prefix_bomb_workload(
    *,
    context_len: int = 4096,
    num_prompts: int = 32,
    shared_ratio: float = 0.90,
    seed: int = 42,
) -> SAVERWorkload:
    """Massive shared-prefix reuse with burst delivery.

    32 prompts share a 90% common prefix but have unique suffixes.  The
    burst delivery (0.1s between prompts) creates concurrent pressure on
    the GPU cache.  The last 4 prompts have completely different content
    to simulate a workload shift.

    This workload specifically tests:
    - Ghost+FTRL's ability to learn which blocks should be protected
    - Admission gating under high prefix-reuse scenarios
    - The effect of forced periodic eviction on learning
    """
    rng = random.Random(seed)
    shared_len = int(context_len * shared_ratio)
    unique_len = context_len - shared_len

    # Build shared prefix from filler pool
    shared_prefix = ""
    pool_idx = 0
    while len(shared_prefix) < shared_len * 4:  # ~4 chars/token
        shared_prefix += _FILLER_POOL[pool_idx % len(_FILLER_POOL)]
        pool_idx += 1
    shared_prefix = shared_prefix[:shared_len * 4]

    prompts = []
    for i in range(num_prompts):
        if i < num_prompts - 4:
            # Shared prefix + unique suffix
            suffix = f" [SECTION-{i}] " + _FILLER_POOL[i % len(_FILLER_POOL)][:unique_len * 4]
            prompts.append(shared_prefix + suffix)
        else:
            # Completely different (workload shift)
            prompts.append(_unique_filler(context_len, seed=seed + 100 + i))

    return SAVERWorkload(
        name="prefix-bomb",
        phases=[
            WorkloadPhase(
                name="warmup",
                prompts=[prompts[0]],
                expected_cache_hits=[0],
                min_delay_s=0.0,
                validate_output=False,
            ),
            WorkloadPhase(
                name="burst",
                prompts=prompts[1:],
                expected_cache_hits=[0] * (len(prompts) - 1),
                min_delay_s=0.1,  # burst — 100ms between prompts
                validate_output=False,
            ),
            WorkloadPhase(
                name="recovery",
                prompts=[prompts[0]],  # recover first prompt
                expected_cache_hits=[0],
                min_delay_s=1.0,
                validate_output=True,
            ),
        ],
        target_prompt=prompts[0],
        reference_output="",
    )

# ═══════════════════════════════════════════════════════════════════════
# W4: anchor_loop — embedded anchors with delayed revisit (embedded-anchor style)
# ═══════════════════════════════════════════════════════════════════════

def build_anchor_loop_workload(
    *,
    doc_tokens: int = 16384,
    filler_tokens: int = 8192,
    seed: int = 42,
) -> SAVERWorkload:
    """Long document with three embedded anchors, revisited after eviction.

    Pattern::

        FULL_DOC:  [......ANCHOR-A......ANCHOR-B......ANCHOR-C......]
        FILLER:    [8K unique filler — evicts anchors from GPU]
        RECOVER_A: [ANCHOR-A only]  — must restore from SSD
        RECOVER_B: [ANCHOR-B only]  — selective restore
        RECOVER_C: [ANCHOR-C only]  — third selective restore

    This tests selective KV recovery: after eviction, the system should
    be able to recover only the specific tokens needed for each anchor,
    not the entire document.

    Borrowed from reference's code_anchor_loop workload pattern.
    """
    rng = random.Random(seed)
    bs = 16
    doc_blocks = doc_tokens // bs
    filler_blocks = filler_tokens // bs

    # Build a long document with 3 anchors at different positions
    anchor_positions = [
        doc_blocks // 4,      # ANCHOR-A at 25%
        doc_blocks // 2,      # ANCHOR-B at 50%
        doc_blocks * 3 // 4,  # ANCHOR-C at 75%
    ]
    anchor_texts = [
        "[ANCHOR-A] The critical finding of this analysis is that KV cache eviction strategies must account for block hotness transitions over time. " * 4,
        "[ANCHOR-B] A secondary observation reveals that admission gating significantly reduces wasted storage for one-shot tokens that will never be reused. " * 4,
        "[ANCHOR-C] Finally, we demonstrate that periodic forced eviction provides essential feedback signals for online learning algorithms to converge. " * 4,
    ]

    # Build full document
    full_doc = ""
    pool_idx = 0
    current_block = 0
    for block_idx in range(doc_blocks):
        if block_idx in anchor_positions:
            anchor_idx = anchor_positions.index(block_idx)
            full_doc += anchor_texts[anchor_idx]
        else:
            chunk = _FILLER_POOL[pool_idx % len(_FILLER_POOL)]
            full_doc += chunk
            pool_idx += 1

    # Trim to approximate token count
    full_doc = full_doc[:doc_tokens * 4]

    # Recovery prompts: just the anchor text (short, targeted)
    recovery_prompts = [anchor_texts[i] for i in range(3)]

    # Filler to evict the full document from GPU
    filler = _unique_filler(filler_tokens, seed=seed)

    return SAVERWorkload(
        name="anchor-loop",
        phases=[
            WorkloadPhase(
                name="full_doc",
                prompts=[full_doc],
                expected_cache_hits=[0],
                min_delay_s=0.0,
                validate_output=False,
            ),
            WorkloadPhase(
                name="filler",
                prompts=[filler],
                expected_cache_hits=[0],
                min_delay_s=2.0,  # wait for SAVER to persist
            ),
            WorkloadPhase(
                name="recover_A",
                prompts=[recovery_prompts[0]],
                expected_cache_hits=[0],
                min_delay_s=0.5,
                validate_output=True,
            ),
            WorkloadPhase(
                name="recover_B",
                prompts=[recovery_prompts[1]],
                expected_cache_hits=[0],
                min_delay_s=0.3,
                validate_output=False,
            ),
            WorkloadPhase(
                name="recover_C",
                prompts=[recovery_prompts[2]],
                expected_cache_hits=[0],
                min_delay_s=0.3,
                validate_output=False,
            ),
        ],
        target_prompt=anchor_texts[0],
        reference_output="",
    )

# ═══════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════
# W5: prefix_fork — shared prefix with divergent branches (adversarial)
# ═══════════════════════════════════════════════════════════════════════

def build_prefix_fork_workload(
    *,
    shared_tokens: int = 2048,
    branch_tokens: int = 512,
    num_branches: int = 4,
    noise_tokens: int = 2048,
    num_noise: int = 6,
    seed: int = 42,
) -> SAVERWorkload:
    """Adversarial: shared prefix with divergent branches.

    Pattern:
        Phase 1: [SHARED + branch_A] [SHARED + branch_B] ...[SHARED + branch_D]
        Phase 2: Noise fillers (evict shared prefix from GPU)
        Phase 3: [SHARED + branch_A] — verify shared prefix KV survived

    Tests whether the system protects a shared prefix that is reused by
    multiple branches against eviction during the noise phase.
    """
    rng = random.Random(seed)
    # Build shared prefix text
    shared_text = _FILLER_POOL[0]
    while _tokens_for_text(shared_text) < shared_tokens:
        shared_text += " " + _FILLER_POOL[rng.randint(1, len(_FILLER_POOL) - 1)]
    shared_text = shared_text[:shared_tokens * 4 + 1024]

    # Build branch suffixes (unique per branch)
    branches = []
    for i in range(num_branches):
        suffix = f" [BRANCH-{chr(65+i)}] " + _FILLER_POOL[(i + 1) % len(_FILLER_POOL)]
        while _tokens_for_text(suffix) < branch_tokens:
            suffix += " " + _FILLER_POOL[(i * 3 + 7) % len(_FILLER_POOL)]
        branches.append(shared_text + suffix)

    # Noise phase
    noise = [_unique_filler(noise_tokens, seed=seed + 100 + i) for i in range(num_noise)]

    return SAVERWorkload(
        name="prefix-fork",
        phases=[
            WorkloadPhase(name="fork", prompts=branches,
                          expected_cache_hits=[0]*num_branches, min_delay_s=0.3),
            WorkloadPhase(name="noise", prompts=noise,
                          expected_cache_hits=[0]*num_noise, min_delay_s=0.2),
            WorkloadPhase(name="recover_A", prompts=[branches[0]],
                          expected_cache_hits=[0], min_delay_s=1.0,
                          validate_output=True),
        ],
        target_prompt=branches[0],
        reference_output="",
    )


# ═══════════════════════════════════════════════════════════════════════
# W6: recency_trap — old hot blocks after long noise (adversarial)
# ═══════════════════════════════════════════════════════════════════════

def build_recency_trap_workload(
    *,
    context_len: int = 2048,
    num_hot: int = 3,
    num_noise: int = 8,
    seed: int = 42,
) -> SAVERWorkload:
    """Adversarial: old hot blocks revisited after a long noise interval.

    Pattern:
        Phase 1: Access OLD_HOT blocks (establish heat)
        Phase 2: Long noise run (fill GPU, evict OLD_HOT to CPU/SSD)
        Phase 3: Re-access OLD_HOT — was it protected?

    Pure LRU evicts OLD_HOT because they appear old after the noise gap.
    Ghost+FTRL should learn to protect high-frequency blocks regardless
    of recency.
    """
    rng = random.Random(seed)
    # Phase 1: hot blocks (re-used target prompt)
    target = _target_prompt()
    hot_prompts = [target] * num_hot

    # Phase 2: noise — long run of unique fillers
    noise = [_unique_filler(context_len, seed=seed + i) for i in range(num_noise)]

    # Phase 3: re-access the old hot blocks
    recovery = [target]

    return SAVERWorkload(
        name="recency-trap",
        phases=[
            WorkloadPhase(name="hot", prompts=hot_prompts,
                          expected_cache_hits=[0]*num_hot, min_delay_s=0.3),
            WorkloadPhase(name="noise", prompts=noise,
                          expected_cache_hits=[0]*num_noise, min_delay_s=0.2),
            WorkloadPhase(name="recovery", prompts=recovery,
                          expected_cache_hits=[0], min_delay_s=1.0,
                          validate_output=True),
        ],
        target_prompt=target,
        reference_output="",
    )


# ═══════════════════════════════════════════════════════════════════════
# W7: hot_prefix_then_noise — hot prefix vs one-shot noise (adversarial)
# ═══════════════════════════════════════════════════════════════════════

def build_hot_prefix_then_noise_workload(
    *,
    context_len: int = 2048,
    num_hot_rounds: int = 3,
    num_noise: int = 6,
    seed: int = 42,
) -> SAVERWorkload:
    """Adversarial: hot prefix accessed 3×, then one-shot noise fills GPU.

    Pattern:
        Phase 1: Access HOT_PREFIX 3× (establish strong heat)
        Phase 2: ONE_TIME_NOISE fillers (never seen before or after)
        Phase 3: Re-access HOT_PREFIX — should survive the one-shot noise

    One-shot noise blocks have zero reuse probability.  The system should
    prefer evicting them over the hot prefix.
    """
    rng = random.Random(seed)
    target = _target_prompt()

    # Phase 1: hot prefix accessed multiple times
    hot_rounds = [target] * num_hot_rounds

    # Phase 2: one-shot noise (unique, never reused)
    noise = [_unique_filler(context_len, seed=seed + 500 + i) for i in range(num_noise)]

    # Phase 3: re-access hot prefix
    recovery = [target]

    return SAVERWorkload(
        name="hot-prefix-then-noise",
        phases=[
            WorkloadPhase(name="hot_rounds", prompts=hot_rounds,
                          expected_cache_hits=[0]*num_hot_rounds, min_delay_s=0.3),
            WorkloadPhase(name="noise", prompts=noise,
                          expected_cache_hits=[0]*num_noise, min_delay_s=0.2),
            WorkloadPhase(name="recovery", prompts=recovery,
                          expected_cache_hits=[0], min_delay_s=1.0,
                          validate_output=True),
        ],
        target_prompt=target,
        reference_output="",
    )


# Helpers for capacity calculation
# ═══════════════════════════════════════════════════════════════════════

_MODEL_PARAMS: dict[str, dict] = {
    "Qwen/Qwen3-0.6B": {"model_mb": 1229, "num_kv_heads": 8, "num_layers": 28, "head_dim": 128},
    "Qwen/Qwen3-1.7B": {"model_mb": 3482, "num_kv_heads": 12, "num_layers": 28, "head_dim": 128},
}

def build_multi_round_workload(
    *,
    gpu_util: float = 0.45,
    context_len: int = 2048,
    cpu_capacity_gb: float = 0.032,
    model_id: str = "Qwen/Qwen3-1.7B",
    num_rounds: int = 3,
    seed: int = 42,
    gpu_blocks: int | None = None,
) -> SAVERWorkload:
    """Multi-round tier_stress with repeated fill+recover cycles.

    Each round re-uses the same warmup prefix. After round 1, the
    warmup blocks have been evicted and re-accessed → ghost hits
    accumulate → FTRL learns which blocks to protect.

    Rounds::

        Round 1: warmup → reference → gpu_fill → cpu_fill → ssd_fill → recovery
        Round 2:         gpu_fill → cpu_fill → ssd_fill → recovery
        Round 3:         gpu_fill → cpu_fill → ssd_fill → recovery
        ...
    """
    rng = random.Random(seed)
    target = _target_prompt()
    phases: list[WorkloadPhase] = []
    # Phase 1: warmup (only first round)
    phases.append(WorkloadPhase(name="round1_warmup", prompts=[target],
                                expected_cache_hits=[0]))
    phases.append(WorkloadPhase(name="reference", prompts=[target],
                                expected_cache_hits=[1]))
    # Shared filler pools (same across rounds for consistent pressure)
    n_gpu, n_cpu, n_ssd = _compute_filler_counts(
        gpu_util, context_len, cpu_capacity_gb, model_id,
        gpu_mult=1.2, cpu_mult=1.0, ssd_mult=1.0,
        gpu_blocks=gpu_blocks,
    )  # multi_round: 5 rounds → lower per-round multipliers

    # Ghost probes: save round 1 filler prompts so they can be replayed
    # in later rounds.  Evicted filler blocks from round 1 will be
    # re-accessed → ghost hits → FTRL learns which blocks to protect.
    ghost_probe_gpu: list[str] = []
    ghost_probe_cpu: list[str] = []
    ghost_probe_ssd: list[str] = []

    for rnd in range(num_rounds):
        rnd_seed = seed + rnd * 1000
        gpu_f = [_unique_filler(context_len, seed=rnd_seed + i) for i in range(n_gpu)]
        cpu_f = [_unique_filler(context_len, seed=rnd_seed + 100 + i) for i in range(n_cpu)]
        ssd_f = [_unique_filler(context_len, seed=rnd_seed + 200 + i) for i in range(n_ssd)]

        # Capture round 1 fillers as ghost probes
        if rnd == 0:
            ghost_probe_gpu = gpu_f[:min(3, len(gpu_f))]
            ghost_probe_cpu = cpu_f[:min(3, len(cpu_f))]
            ghost_probe_ssd = ssd_f[:min(3, len(ssd_f))]
        rnd_label = f"round{rnd+1}"
        phases.append(WorkloadPhase(name=f"{rnd_label}_gpu", prompts=gpu_f,
                                    expected_cache_hits=[0]*n_gpu, min_delay_s=0.3))
        phases.append(WorkloadPhase(name=f"{rnd_label}_cpu", prompts=cpu_f,
                                    expected_cache_hits=[0]*n_cpu, min_delay_s=0.2))
        phases.append(WorkloadPhase(name=f"{rnd_label}_ssd", prompts=ssd_f,
                                    expected_cache_hits=[0]*n_ssd, min_delay_s=0.2))
        phases.append(WorkloadPhase(name=f"{rnd_label}_recovery", prompts=[target],
                                    expected_cache_hits=[0], min_delay_s=2.0,
                                    validate_output=True))
        # Ghost probe: replay round 1 fillers so evicted blocks are re-accessed.
        # This generates ghost hits for FTRL counterfactual learning without
        # affecting correctness (probes are non-validated fillers).
        if rnd > 0 and (ghost_probe_gpu or ghost_probe_cpu or ghost_probe_ssd):
            probes = ghost_probe_gpu + ghost_probe_cpu + ghost_probe_ssd
            phases.append(WorkloadPhase(name=f"{rnd_label}_ghost_probe", prompts=probes,
                                        expected_cache_hits=[0]*len(probes), min_delay_s=0.3))
    return SAVERWorkload(
        name="multi-round",
        phases=phases,
        target_prompt=target,
        reference_output="",
    )

def _compute_filler_counts(gpu_util, context_len, cpu_capacity_gb, model_id,
                           gpu_mult=1.0, cpu_mult=1.0, ssd_mult=1.0,
                           gpu_blocks: int | None = None):
    """Shared filler count calculation — adaptive to actual hardware capacity.

    Computes how many unique-filler requests are needed to **actually
    saturate** each tier.  The multipliers allow callers to control
    oversaturation::

        multi_round (5 rounds):  gpu_mult=1.2  cpu_mult=1.0  ssd_mult=1.0
        tier_stress (1 pass):    gpu_mult=2.0  cpu_mult=1.5  ssd_mult=1.0

    Fillers must consume the tier's entire capacity
    or vLLM never evicts, SAVER never saves, and the strategy engine
    has nothing to learn from.
    """
    bytes_per_token = _model_bytes_per_token(model_id)
    model_mb = _model_mb(model_id)
    gpu_mb = _gpu_mb()
    bs = 16
    ctx_blocks = context_len // bs
    gpu_cache_bytes = max(0, gpu_util * gpu_mb * 1024**2 - model_mb * 1024**2)
    if gpu_blocks is None or gpu_blocks <= 0:
        gpu_blocks = max(1, int(gpu_cache_bytes / bytes_per_token) // bs)
    cpu_bytes = int(cpu_capacity_gb * 1024**3)
    cpu_blocks = max(1, int(cpu_bytes / (bytes_per_token * bs)))
    # GPU: each filler consumes ctx_blocks.  Need enough to fill GPU once.
    n_gpu = max(2, int(gpu_blocks * gpu_mult / max(1, ctx_blocks)))
    n_cpu = max(2, int(cpu_blocks * cpu_mult / max(1, ctx_blocks)))
    n_ssd = max(2, int(cpu_blocks * ssd_mult / max(1, ctx_blocks)))
    return n_gpu, n_cpu, n_ssd

def _model_bytes_per_token(model_id: str) -> int:
    for key, params in _MODEL_PARAM_OVERRIDES.items():
        if key in model_id or model_id in key:
            return int(params["bytes_per_token"])
    for key, params in _MODEL_PARAMS.items():
        if key in model_id or model_id in key:
            return params["num_layers"] * params["num_kv_heads"] * params["head_dim"] * 2 * 2
    return 28 * 12 * 128 * 2 * 2  # default 1.7B

def _model_mb(model_id: str) -> int:
    for key, params in _MODEL_PARAM_OVERRIDES.items():
        if key in model_id or model_id in key:
            return int(params.get("model_mib", params.get("model_mb", 3482)))
    for key, params in _MODEL_PARAMS.items():
        if key in model_id or model_id in key:
            return params["model_mb"]
    return 3482

def _gpu_mb() -> int:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory // 1024**2
    except Exception:
        pass
    return 8188
