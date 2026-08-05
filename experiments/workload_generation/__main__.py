"""CLI for the fixed DDL-SAVER policy workload suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.policy_replay.contracts import write_json
from experiments.policy_replay.workload_quality import write_workload_quality

from .contracts import WORKLOAD_SUITE_SCHEMA_VERSION
from .materialize import write_lookup_bundle
from .scenarios import build_policy_workload_suite


def _path(value: str) -> Path:
    return Path(value)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate policy-discriminative DDL-SAVER workloads"
    )
    parser.add_argument("--output-dir", type=_path)
    parser.add_argument("--point", default="all")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    suite = build_policy_workload_suite()
    if args.list:
        print("\n".join(point.point_id for point in suite.points))
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required unless --list is used")
    selected = (
        list(suite.points)
        if args.point == "all"
        else [point for point in suite.points if point.point_id == args.point]
    )
    if not selected:
        parser.error(f"unknown workload point: {args.point}")

    summaries = []
    for point in selected:
        point_dir = args.output_dir / point.point_id
        trace_path, manifest_path, manifest = write_lookup_bundle(point, point_dir)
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
