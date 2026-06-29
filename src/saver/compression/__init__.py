"""SAVER KV cache compression — PyTorch-native quantization and quality tools.

Phase 1: Real-tensor cosine similarity validation (this module).
Phase 2: Integration into CpuTensorPayloadStore / TieredStorageManager (future).

Note: The quantize module requires PyTorch.  The quality module and
dataclass definitions can be imported without it.
"""

try:
    from src.saver.compression.quantize import (
        CompressionConfig,
        QuantMethod,
        QuantizedTensor,
        compress_tensor,
        decompress_tensor,
    )
    _HAS_QUANTIZE = True
except ImportError:
    _HAS_QUANTIZE = False

from src.saver.compression.quality import (
    cosine_sim_per_token,
    cosine_sim_stats,
    safety_classify,
)

__all__ = [
    "CompressionConfig",
    "QuantMethod",
    "QuantizedTensor",
    "compress_tensor",
    "decompress_tensor",
    "cosine_sim_per_token",
    "cosine_sim_stats",
    "safety_classify",
]
