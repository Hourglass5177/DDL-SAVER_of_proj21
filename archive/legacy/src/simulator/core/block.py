"""KVBlock — atomic unit of KV Cache management.

A block is the minimum unit of allocation, migration, and eviction in
vLLM/SGLang-style paged attention.  One logical block spans all layers
of the model; physically the K/V tensors for each layer are stored
contiguously within the block.

Reference dimensions (Llama-7B, FP16, block_size=16):
    bytes_per_block = 16 × 32 layers × 32 heads × 128 dim × 2 (K+V) × 2 bytes
                    ≈ 8.4 MB
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.simulator.model.config import ModelConfig


@dataclass
class KVBlock:
    """A single KV Cache block managed across the three-tier hierarchy."""

    block_id: int
    request_id: str
    token_start: int          # starting token position within the sequence
    token_count: int          # number of tokens in this block (≤ block_size)
    layer_idx: int = 0        # 0 = cross-layer block (default); >0 for per-layer
    access_count: int = 0     # cumulative access counter for LFU-style policies
    last_access_step: int = 0 # simulation step when last accessed
    is_pinned: bool = False   # pinned blocks are never evicted (e.g. system prompt)
    chunk_hash: str | None = None  # chain-prefix hash for content identity
    parent_chunk_hash: str | None = None  # parent hash in chain-prefix sequence
    medium: str | None = None  # last known storage tier ("gpu"/"cpu"/"nvme")
    group_idx: int | None = None  # KV cache group index
    ref_count: int = 0        # number of requests sharing this block (prefix cache)
    extra_keys: list | None = None  # extended hash keys (multimodal etc.)
    kv_cache_spec_kind: str | None = None  # cache type (e.g. "FullAttention")
    kv_cache_spec_sliding_window: int | None = None  # sliding window size
    insert_step: int = 0  # simulation step when block was first created

    # ── Compression state (simulation-level) ──
    compressed: bool = False          # whether this block is currently compressed
    compression_method: str | None = None  # "per_tensor", "per_channel", etc.
    compression_bits: int | None = None    # 8, 4, or 2
    original_size_bytes_cache: int = 0     # cached uncompressed size
    compression_ratio: float = 1.0         # effective compression ratio (1.0 = no compression)
    # ── SAVER-augmented attributes ──
    content_type: str = "unknown"           # "system_prompt"|"prefix"|"query"|"decode"
    predicted_reuse: float = 0.0            # prefetch-estimated reuse probability [0,1]
    attention_importance: float = 0.5       # simulated attention importance [0,1]

    def __post_init__(self):
        """Infer pseudo-layer from token_start for per-layer policy differentiation.

        Position-based layering matches how real KV cache behaves:
        - Early tokens (prefix/system prompt) → "shallow" layers
        - Late tokens (decode/tail) → "deep" layers
        This gives SAVEREviction 3 distinct groups even with cross-layer blocks.
        """
        if self.layer_idx > 0:
            return  # already set explicitly
        if self.token_start < 256:
            self.layer_idx = 0     # prefix/shallow — protect these
            self.content_type = "prefix"
            self.attention_importance = 0.8
        elif self.token_start < 1024:
            self.layer_idx = 1     # body/mid
            self.content_type = "body"
            self.attention_importance = 0.5
        else:
            self.layer_idx = 2     # decode/deep — evict first
            self.content_type = "decode"
            self.attention_importance = 0.2

    def record_access(self, step: int) -> None:
        """Update access metadata when this block is read."""
        self.access_count += 1
        self.last_access_step = step

    def size_bytes(self, model_cfg: "ModelConfig") -> int:
        """Compute the byte size of this block for the given model configuration.

        When the block is compressed, returns the effective compressed size.
        """
        tokens = self.token_count or model_cfg.block_size
        if self.layer_idx > 0:
            # Per-layer block: one layer's KV
            dtype_bytes = {"fp16": 2, "fp32": 4, "int8": 1}[model_cfg.dtype]
            raw = tokens * model_cfg.num_kv_heads * model_cfg.head_dim * 2 * dtype_bytes
        else:
            # Cross-layer block: all layers
            raw = tokens * model_cfg.bytes_per_token

        if self.compressed and self.compression_ratio > 1.0:
            self.original_size_bytes_cache = raw
            return max(1, int(raw / self.compression_ratio))
        return raw

    def __hash__(self) -> int:
        return hash(self.block_id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KVBlock):
            return NotImplemented
        return self.block_id == other.block_id
