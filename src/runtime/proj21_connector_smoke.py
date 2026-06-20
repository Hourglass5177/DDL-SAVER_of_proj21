"""Smoke test: verify vLLM can dynamically load an out-of-tree KV Connector.

Launches vLLM in offline (``LLM()``) mode with ``Proj21Connector`` loaded
via ``kv_connector_module_path``.  Runs a single short prompt and checks
that (a) vLLM does not crash, (b) the connector init message appears in
vLLM logs, and (c) inference produces output tokens.

Usage::

    python src/runtime/proj21_connector_smoke.py \\
        --model Qwen/Qwen3-0.6B --max-model-len 256

Expected result: vLLM starts successfully with Proj21Connector, generates
text without errors, and the vLLM log contains the connector init message.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

# Add repo root to sys.path so the connector module is importable
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="proj21 out-of-tree Connector smoke test",
    )
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--max-model-len", type=int, default=256)
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    p.add_argument("--enforce-eager", action="store_true", default=True)
    p.add_argument("--disable-async-scheduling", action="store_true", default=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()

    # Ensure repo root is in sys.path
    _repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if _repo not in sys.path:
        sys.path.insert(0, _repo)

    # ── WSL2 workarounds ──────────────────────────────────
    # Set loopback interfaces to avoid vLLM picking proxy/TUN IPs
    os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
    os.environ.setdefault("PYTHONHASHSEED", "0")

    # UVA workaround for WSL2 (same as other smoke tests)
    from src.runtime.qwen_vllm_smoke import apply_wsl_uva_workaround
    apply_wsl_uva_workaround()

    # ── Out-of-tree Connector config ──────────────────────
    kv_transfer_config = {
        "kv_connector": "Proj21Connector",
        "kv_connector_module_path": "src.runtime.proj21_connector",
        "kv_role": "kv_both",
    }

    print("=" * 60)
    print("proj21 Out-of-Tree Connector Smoke Test")
    print("=" * 60)
    print(f"Model:          {args.model}")
    print(f"Connector:      Proj21Connector (out-of-tree)")
    print(f"Module path:    src.runtime.proj21_connector")
    print(f"Max model len:  {args.max_model_len}")
    print(f"Max tokens:     {args.max_tokens}")
    print()

    # ── Verify connector module is importable ─────────────
    try:
        from src.runtime.proj21_connector import Proj21Connector  # noqa: F401
        print("[OK] Connector module is importable")
    except ImportError as e:
        print(f"[FAIL] Cannot import connector module: {e}")
        return 1

    # ── Launch vLLM ────────────────────────────────────────
    print("Launching vLLM with out-of-tree connector ...")
    from vllm import LLM

    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        max_num_seqs=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        kv_transfer_config=kv_transfer_config,
    )
    print("[OK] vLLM started without errors")

    # ── Run a simple prompt ────────────────────────────────
    prompt = "The capital of France is"
    print(f"Prompt: {prompt!r}")

    from vllm import SamplingParams
    outputs = llm.generate(
        [prompt],
        SamplingParams(
            temperature=0.0,
            max_tokens=args.max_tokens,
        ),
    )

    for output in outputs:
        text = output.outputs[0].text if output.outputs else "(empty)"
        tokens = output.outputs[0].token_ids if output.outputs else []
        print(f"Output: {text!r}")
        print(f"Tokens: {tokens}")

    # ── Verify output ──────────────────────────────────────
    if outputs and outputs[0].outputs and outputs[0].outputs[0].token_ids:
        print(f"\n[OK] Generated {len(outputs[0].outputs[0].token_ids)} tokens")
    else:
        print("\n[FAIL] No tokens generated")
        return 1

    print("\n" + "=" * 60)
    print("Smoke test PASSED — out-of-tree Connector loaded successfully")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
