"""CLI for the fixed DDL-SAVER policy workload suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.policy_replay.contracts import write_json
from experiments.policy_replay.workload_quality import write_workload_quality

from .contracts import WORKLOAD_SUITE_SCHEMA_VERSION
from .materialize import write_canonical_bundle, write_lookup_bundle
from .scenarios import (
    build_policy_workload_suite,
    build_tier_aware_native_point,
    build_tier_weighted_native_point,
)


def _path(value: str) -> Path:
    return Path(value)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate policy-discriminative DDL-SAVER workloads"
    )
    parser.add_argument("--output-dir", type=_path)
    parser.add_argument("--point", default="all")
    parser.add_argument(
        "--format",
        choices=("lookup-hash", "canonical"),
        default="lookup-hash",
    )
    parser.add_argument("--model-path", type=_path)
    parser.add_argument("--request-rate", type=float)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    suite = build_policy_workload_suite()
    available_points = (
        *suite.points,
        build_tier_aware_native_point(),
        build_tier_weighted_native_point(),
    )
    if args.list:
        print("\n".join(point.point_id for point in available_points))
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required unless --list is used")
    if args.format == "canonical":
        if args.model_path is None:
            parser.error("--model-path is required with --format canonical")
        if args.request_rate is None or args.request_rate <= 0:
            parser.error(
                "--request-rate must be positive with --format canonical"
            )
    selected = (
        list(suite.points)
        if args.point == "all"
        else [point for point in available_points if point.point_id == args.point]
    )
    if not selected:
        parser.error(f"unknown workload point: {args.point}")

    tokenizer = None
    if args.format == "canonical":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            local_files_only=True,
        )

    summaries = []
    for point in selected:
        point_dir = args.output_dir / point.point_id
        if args.format == "canonical":
            assert tokenizer is not None and args.request_rate is not None
            trace_path, manifest_path, manifest = write_canonical_bundle(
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
                    "trace_sha256": manifest["trace_sha256"],
                }
            )
        else:
            trace_path, manifest_path, manifest = write_lookup_bundle(
                point, point_dir
            )
            quality_path = point_dir / "quality.json"
            quality_summary = write_workload_quality(
                trace_path=trace_path,
                manifest_path=manifest_path,
                output_path=quality_path,
            )
            summaries.append(
                {
                    "point_id": point.point_id,
                    "trace": str(trace_path),
                    "manifest": str(manifest_path),
                    "quality": str(quality_path),
                    "trace_sha256": manifest["trace_sha256"],
                    "calibration_go": quality_summary["calibration_go"],
                }
            )
    suite_manifest = {
        "schema_version": WORKLOAD_SUITE_SCHEMA_VERSION,
        "suite_id": suite.suite_id,
        "points": summaries,
    }
    write_json(args.output_dir / "suite.json", suite_manifest)
    print(json.dumps(suite_manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
