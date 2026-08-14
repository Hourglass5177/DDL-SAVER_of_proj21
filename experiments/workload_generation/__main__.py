"""CLI for the registered DDL-SAVER business-workload v3 suite."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .business_catalog import (
    BUSINESS_WORKLOAD_CATALOG,
    DEFAULT_AXES,
    TIER_PROFILE_REGISTRY,
    WORKING_SET_SWEEP_REGISTRY,
)
from .business_ir import BUSINESS_WORKLOAD_SUITE_SCHEMA_VERSION
from .business_workloads import build_business_workload
from .materialize import write_canonical_bundle, write_json


def _path(value: str) -> Path:
    return Path(value)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate the registered DDL-SAVER business-workload v3 suite"
    )
    parser.add_argument("--output-dir", type=_path)
    parser.add_argument(
        "--catalog",
        default="all",
        choices=("all", *BUSINESS_WORKLOAD_CATALOG),
        help="registered business catalog ID; all emits the formal 8+2 suite",
    )
    parser.add_argument("--tier-profile", choices=tuple(TIER_PROFILE_REGISTRY))
    parser.add_argument(
        "--working-set-blocks",
        type=int,
        choices=tuple(
            dict.fromkeys(
                point.working_set_blocks
                for point in WORKING_SET_SWEEP_REGISTRY.values()
            )
        ),
    )
    parser.add_argument(
        "--context-limit", type=int, choices=DEFAULT_AXES.context_limits
    )
    parser.add_argument(
        "--trace-request-count",
        type=int,
        choices=DEFAULT_AXES.trace_request_counts,
    )
    parser.add_argument(
        "--pressure-intensity",
        type=float,
        choices=DEFAULT_AXES.pressure_intensities,
    )
    parser.add_argument("--format", choices=("canonical",), default="canonical")
    parser.add_argument("--model-path", type=_path)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        print("\n".join(BUSINESS_WORKLOAD_CATALOG))
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required unless --list is used")
    if args.model_path is None:
        parser.error("--model-path is required")
    catalog_ids = (
        tuple(BUSINESS_WORKLOAD_CATALOG)
        if args.catalog == "all"
        else (args.catalog,)
    )
    try:
        selected = [
            build_business_workload(
                catalog_id,
                tier_profile_id=args.tier_profile,
                working_set_blocks=args.working_set_blocks,
                context_limit=args.context_limit,
                trace_request_count=args.trace_request_count,
                pressure_intensity=args.pressure_intensity,
            )
            for catalog_id in catalog_ids
        ]
    except ValueError as exc:
        parser.error(str(exc))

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
        )
        summaries.append(
            {
                "point_id": point.point_id,
                "format": args.format,
                "trace": str(trace_path),
                "manifest": str(manifest_path),
                "axis_selection": asdict(point.business_workload.selection),
            }
        )
    suite_manifest = {
        "schema_version": BUSINESS_WORKLOAD_SUITE_SCHEMA_VERSION,
        "suite_id": "ddl-saver-business-workloads-8-plus-2.v3",
        "points": summaries,
    }
    write_json(args.output_dir / "suite.json", suite_manifest)
    print(json.dumps(suite_manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
