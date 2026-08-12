"""CLI for the canonical DDL-SAVER policy workload suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .model import WORKLOAD_SUITE_SCHEMA_VERSION
from .materialize import write_canonical_bundle, write_json
from .scenarios import (
    build_active_kv_workloads,
    build_capacity_point,
    build_native_workloads,
    build_regret2_point,
    build_regret2_workloads,
)


def _path(value: str) -> Path:
    return Path(value)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate policy-discriminative DDL-SAVER workloads"
    )
    parser.add_argument("--output-dir", type=_path)
    parser.add_argument(
        "--point",
        default="all",
        help=(
            "workload point ID; active-kv-long, active-kv-boundary, "
            "active-kv-capacity, active-kv-shared-branch, and "
            "active-kv-tier-growing and regret2 mechanism/smoke/long/extension "
            "are explicit-only, while all preserves the default native suite"
        ),
    )
    parser.add_argument("--format", choices=("canonical",), default="canonical")
    parser.add_argument("--model-path", type=_path)
    parser.add_argument("--request-rate", type=float)
    parser.add_argument("--capacity-blocks", type=int, action="append", default=[])
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    default_points = (
        tuple(build_capacity_point(value) for value in args.capacity_blocks)
        if args.capacity_blocks
        else build_native_workloads()
    )
    available_points = (
        default_points
        if args.capacity_blocks
        else (
            *default_points,
            *build_active_kv_workloads(),
            *build_regret2_workloads(),
        )
    )
    if args.list:
        print("\n".join(point.point_id for point in available_points))
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required unless --list is used")
    if args.model_path is None:
        parser.error("--model-path is required")
    if args.request_rate is None or args.request_rate <= 0:
        parser.error("--request-rate must be positive")
    if args.point == "all":
        selected = list(default_points)
    elif args.point.startswith("regret2-"):
        try:
            selected = [build_regret2_point(args.point)]
        except KeyError:
            selected = []
    else:
        selected = [point for point in available_points if point.point_id == args.point]
    if not selected:
        parser.error(f"unknown workload point: {args.point}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
    )

    summaries = []
    for point in selected:
        point_dir = args.output_dir / point.point_id
        trace_path, manifest_path, _ = write_canonical_bundle(
            point,
            point_dir,
            tokenizer,
            request_rate=args.request_rate,
        )
        summaries.append(
            {
                "point_id": point.point_id,
                "format": args.format,
                "trace": str(trace_path),
                "manifest": str(manifest_path),
            }
        )
    suite_manifest = {
        "schema_version": WORKLOAD_SUITE_SCHEMA_VERSION,
        "suite_id": "ddl-saver-native-fixed-points.v2",
        "points": summaries,
    }
    write_json(args.output_dir / "suite.json", suite_manifest)
    print(json.dumps(suite_manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
