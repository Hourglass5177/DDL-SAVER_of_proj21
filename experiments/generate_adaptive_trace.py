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
    ARRIVAL_PROFILES,
    FORMAL_V2_REQUEST_COUNT,
    FORMAL_V2_SCENARIOS,
    FORMAL_V3_REQUEST_COUNT,
    LAYOUT_VARIANT_CANONICAL,
    LAYOUT_VARIANTS,
    SCENARIOS,
    SyntheticEngineeringContentAdapter,
    build_manifest,
    generate_trace,
    write_trace_bundle,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--trace-version", choices=("v1", "v2", "v3"), default="v1")
    parser.add_argument(
        "--layout-variant",
        choices=LAYOUT_VARIANTS,
        default=LAYOUT_VARIANT_CANONICAL,
    )
    parser.add_argument(
        "--scenario",
        choices=tuple(dict.fromkeys((*SCENARIOS, *FORMAL_V2_SCENARIOS))),
    )
    parser.add_argument("--num-prompts", type=int)
    parser.add_argument("--context-len", type=int, default=2048)
    parser.add_argument("--suffix-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=32)
    parser.add_argument("--request-rate", type=float, default=1.0)
    parser.add_argument(
        "--arrival-profile", choices=tuple(ARRIVAL_PROFILES), default="poisson"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    scenario = args.scenario or (
        "mixed" if args.trace_version in {"v2", "v3"} else "rag"
    )
    request_count = args.num_prompts
    if request_count is None:
        request_count = (
            FORMAL_V3_REQUEST_COUNT
            if args.trace_version == "v3"
            else FORMAL_V2_REQUEST_COUNT
            if args.trace_version == "v2"
            else 64
        )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, local_files_only=True
    )
    content_adapter = SyntheticEngineeringContentAdapter()
    requests = generate_trace(
        tokenizer,
        scenario=scenario,
        request_count=request_count,
        context_len=args.context_len,
        suffix_len=args.suffix_len,
        output_len=args.output_len,
        request_rate=args.request_rate,
        seed=args.seed,
        trace_version=args.trace_version,
        arrival_profile=args.arrival_profile,
        content_adapter=content_adapter,
        layout_variant=args.layout_variant,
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
        workload_scenario=scenario,
        request_rate=args.request_rate,
        seed=args.seed,
        generator_commit=commit,
        trace_version=args.trace_version,
        arrival_profile=args.arrival_profile,
        content_identity=content_adapter.identity(),
        layout_variant=args.layout_variant,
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
