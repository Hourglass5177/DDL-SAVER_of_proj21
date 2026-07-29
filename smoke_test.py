"""Test: streaming backend with vLLM — via FLASH_ATTN override."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Module-level setup: runs in EVERY process (main + subprocess).
# This is CORRECT — the subprocess needs the FLASH_ATTN override too.
# Only ``LLM(...)`` must be guarded (would trigger recursive spawn).
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
register_backend(
    AttentionBackendEnum.FLASH_ATTN,
    "src.saver.streaming.backend.SAVERStreamingBackend",
)

from src.saver.streaming import set_config, init_overflow_buffers
import torch
set_config(enable=True, max_gpu_blocks=32)
init_overflow_buffers(max_tokens_per_layer=4096, num_kv_heads=2, head_size=64, dtype=torch.float16)


def main():
    from vllm import LLM, SamplingParams
    from vllm.config import AttentionConfig

    print("Loading LLM...", flush=True)
    llm = LLM(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        max_model_len=512,
        gpu_memory_utilization=0.85,
        enforce_eager=True,
        max_num_seqs=1,
        trust_remote_code=True,
        num_gpu_blocks_override=32,
        attention_config=AttentionConfig(backend="FLASH_ATTN"),
    )
    print("LLM loaded OK", flush=True)

    params = SamplingParams(temperature=0.0, max_tokens=5)
    out = llm.generate(["Hello world"], params)
    print("Output tokens:", out[0].outputs[0].token_ids, flush=True)
    print("Output text:", repr(out[0].outputs[0].text), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
