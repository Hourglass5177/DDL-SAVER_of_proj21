"""Model architecture configurations for KV Cache size calculation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class ModelConfig:
    """Model architecture parameters that determine KV Cache block size."""

    name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype: str = "fp16"  # "fp16" | "fp32" | "int8"
    block_size: int = 16  # tokens per block (vLLM default)
    gpu_tflops: float = 150.0  # GPU compute throughput for recompute cost (default: A100-class)
    hidden_dim: int | None = None  # hidden dimension; defaults to num_kv_heads * head_dim

    def __post_init__(self) -> None:
        if self.hidden_dim is None:
            self.hidden_dim = self.num_kv_heads * self.head_dim

    @property
    def bytes_per_token(self) -> int:
        """Number of bytes a single token's KV cache occupies across all layers."""
        dtype_bytes = {"fp16": 2, "fp32": 4, "int8": 1}[self.dtype]
        # K + V, all layers, all KV heads
        return self.num_layers * self.num_kv_heads * self.head_dim * 2 * dtype_bytes

    @property
    def bytes_per_block(self) -> int:
        """Number of bytes a single KV block occupies."""
        return self.block_size * self.bytes_per_token

    @property
    def blocks_per_gpu_gb(self) -> int:
        """Approximate number of KV blocks that fit in 1 GB of GPU memory."""
        return int(1e9 // self.bytes_per_block)

    @property
    def recompute_flops_per_token(self) -> float:
        """Estimated FLOPs to recompute one token's KV cache (full forward pass).

        Recomputing K and V requires running the full transformer forward
        pass up to that token.  We estimate total forward-pass FLOPs per
        token as 2 × num_parameters, where parameters are approximated from
        the attention and MLP weight-matrix dimensions.

        Per layer:
          - Attention: Q, K, V, O projections ≈ 2·d² + 2·d·d_kv  params
          - MLP (4× expansion): ≈ 8·d²  params
        Total FLOPs ≈ 2 × num_layers × (10·d² + 2·d·d_kv)
        """
        d = self.hidden_dim or (self.num_kv_heads * self.head_dim)
        d_kv = self.num_kv_heads * self.head_dim
        params_per_layer = 10.0 * d * d + 2.0 * d * d_kv
        total_params = self.num_layers * params_per_layer
        # 2 FLOPs per parameter per token (multiply-add)
        return 2.0 * total_params

    def recompute_cost_us(self, num_tokens: int) -> float:
        """Estimated microseconds to recompute *num_tokens* tokens of KV cache.

        Args:
            num_tokens: Number of tokens to recompute.

        Returns:
            Recompute time in microseconds.
        """
        if self.gpu_tflops <= 0:
            return float("inf")
        total_flops = float(num_tokens) * self.recompute_flops_per_token
        # gpu_tflops * 1e12 = FLOPs/second → divide by 1e6 for μs
        gpu_flops_per_us = self.gpu_tflops * 1e6
        return total_flops / gpu_flops_per_us


# Preset model configurations (FP16)
PRESETS: Dict[str, ModelConfig] = {
    "llama-7b": ModelConfig(
        name="Llama-2-7B",
        num_layers=32,
        num_kv_heads=32,
        head_dim=128,
        dtype="fp16",
        hidden_dim=4096,
    ),
    "llama-13b": ModelConfig(
        name="Llama-2-13B",
        num_layers=40,
        num_kv_heads=40,
        head_dim=128,
        dtype="fp16",
        hidden_dim=5120,
    ),
    "llama-70b": ModelConfig(
        name="Llama-2-70B",
        num_layers=80,
        num_kv_heads=8,  # GQA: 64 Q heads, 8 KV heads
        head_dim=128,
        dtype="fp16",
        hidden_dim=8192,
    ),
    "qwen2.5-7b": ModelConfig(
        name="Qwen2.5-7B",
        num_layers=28,
        num_kv_heads=28,
        head_dim=128,
        dtype="fp16",
        hidden_dim=3584,
    ),
    "qwen2.5-1.5b": ModelConfig(
        name="Qwen2.5-1.5B",
        num_layers=28,
        num_kv_heads=12,
        head_dim=128,
        dtype="fp16",
        hidden_dim=1536,
    ),
    "qwen2.5-0.5b": ModelConfig(
        name="Qwen2.5-0.5B",
        num_layers=24,
        num_kv_heads=14,
        head_dim=64,
        dtype="fp16",
        hidden_dim=896,
    ),
    "chatglm3-6b": ModelConfig(
        name="ChatGLM3-6B",
        num_layers=28,
        num_kv_heads=28,
        head_dim=128,
        dtype="fp16",
        hidden_dim=4096,
    ),
}


def get_model_config(name: str) -> ModelConfig:
    """Get a preset model configuration by name.

    Args:
        name: Model preset key (e.g. 'llama-7b', 'qwen2.5-7b').

    Returns:
        ModelConfig: The corresponding model configuration.

    Raises:
        KeyError: If the model name is not found in presets.
    """
    key = name.lower()
    if key not in PRESETS:
        available = ", ".join(PRESETS.keys())
        raise KeyError(
            f"Unknown model '{name}'. Available presets: {available}"
        )
    return PRESETS[key]


def list_models() -> Dict[str, str]:
    """List all available model presets with human-readable names."""
    return {key: cfg.name for key, cfg in PRESETS.items()}
