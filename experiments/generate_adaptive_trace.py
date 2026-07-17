#!/usr/bin/env python3
"""Materialize a versioned adaptive serving trace with a local tokenizer."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.runtime.adaptive_trace import (  # noqa: E402
    SCENARIOS,
    build_manifest,
    generate_trace,
    write_trace_bundle,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, default="rag")
    parser.add_argument("--num-prompts", type=int, default=64)
    parser.add_argument("--context-len", type=int, default=2048)
    parser.add_argument("--suffix-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=32)
    parser.add_argument("--request-rate", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, local_files_only=True
    )
    requests = generate_trace(
        tokenizer,
        scenario=args.scenario,
        request_count=args.num_prompts,
        context_len=args.context_len,
        suffix_len=args.suffix_len,
        output_len=args.output_len,
        request_rate=args.request_rate,
        seed=args.seed,
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        text=True,
        capture_output=True,
        check=False,
    ).stdout.strip()
    manifest = build_manifest(
        requests,
        tokenizer=tokenizer,
        workload_scenario=args.scenario,
        request_rate=args.request_rate,
        seed=args.seed,
        generator_commit=commit,
    )
    trace_path, manifest_path = write_trace_bundle(
        Path(args.output_dir), requests, manifest
    )
    print(f"trace={trace_path}")
    print(f"manifest={manifest_path}")
    print(f"sha256={manifest['trace_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
