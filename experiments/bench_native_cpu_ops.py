#!/usr/bin/env python3
"""Microbenchmark Python versus native CPU KV page pack/unpack."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.saver.dataplane.native_cpu_ops import NativeCpuPageOps


_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def _measure(function, *, warmups: int, repeats: int) -> dict[str, float]:
    for _ in range(warmups):
        function()
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        function()
        samples.append((time.perf_counter_ns() - started) / 1_000.0)
    return {
        "mean_us": statistics.mean(samples),
        "p50_us": _percentile(samples, 0.50),
        "p95_us": _percentile(samples, 0.95),
    }


def _python_pack_geometry(
    staging: torch.Tensor,
    cpu_layers: list[torch.Tensor],
    cpu_blocks: list[int],
    *,
    page_sizes: list[int],
    block_size: int,
    heads: int,
    head_size: int,
    dtype: torch.dtype,
    layout: str,
) -> None:
    for block_offset, cpu_id in enumerate(cpu_blocks):
        start = block_offset * block_size
        end = start + block_size
        for layer_index, cpu in enumerate(cpu_layers):
            raw = cpu[cpu_id, : page_sizes[layer_index]].view(dtype)
            if layout == "NHD":
                raw = raw.view(2, block_size, heads, head_size)
            else:
                raw = raw.view(2, heads, block_size, head_size).permute(0, 2, 1, 3)
            staging[:, layer_index, start:end].copy_(
                raw.reshape(2, block_size, heads * head_size)
            )


def _python_unpack(
    staging: torch.Tensor,
    cpu_layers: list[torch.Tensor],
    cpu_blocks: list[int],
    *,
    page_sizes: list[int],
    block_size: int,
    heads: int,
    head_size: int,
    dtype: torch.dtype,
    layout: str,
) -> None:
    for block_offset, cpu_id in enumerate(cpu_blocks):
        start = block_offset * block_size
        end = start + block_size
        for layer_index, cpu in enumerate(cpu_layers):
            raw = staging[:, layer_index, start:end]
            if layout == "NHD":
                target = raw.reshape(2, block_size, heads, head_size)
            else:
                target = raw.view(2, block_size, heads, head_size).permute(0, 2, 1, 3)
            cpu[cpu_id, : page_sizes[layer_index]].view(dtype).copy_(
                target.contiguous().view(-1)
            )


def _run_point(args: argparse.Namespace, num_blocks: int) -> dict[str, object]:
    dtype = _DTYPES[args.dtype]
    page_bytes = (
        2 * args.block_size * args.heads * args.head_size * dtype.itemsize
    )
    row_stride = page_bytes + args.row_padding_bytes
    cpu_rows = max(args.cpu_rows, num_blocks + 1)
    cpu_layers: list[torch.Tensor] = []
    generator = torch.Generator().manual_seed(args.seed)
    for _ in range(args.layers):
        backing = torch.randint(
            -128,
            128,
            (cpu_rows, row_stride),
            dtype=torch.int8,
            generator=generator,
        )
        cpu_layers.append(
            torch.as_strided(
                backing,
                size=(cpu_rows, page_bytes),
                stride=(row_stride, 1),
            )
        )
    page_sizes = [page_bytes] * args.layers
    cpu_blocks = list(range(num_blocks - 1, -1, -1))
    staging = torch.empty(
        (
            2,
            args.layers,
            num_blocks * args.block_size,
            args.heads * args.head_size,
        ),
        dtype=dtype,
        pin_memory=args.pin_memory,
    )
    reference = torch.empty_like(staging)
    native = NativeCpuPageOps(
        cpu_layers,
        page_sizes=page_sizes,
        block_size=args.block_size,
        num_heads=args.heads,
        head_size=args.head_size,
        dtype=dtype,
        layout=args.layout,
        mode="on",
    )
    python_pack = lambda: _python_pack_geometry(
        reference,
        cpu_layers,
        cpu_blocks,
        page_sizes=page_sizes,
        block_size=args.block_size,
        heads=args.heads,
        head_size=args.head_size,
        dtype=dtype,
        layout=args.layout,
    )
    native_pack = lambda: native.pack(staging, cpu_blocks)
    python_unpack = lambda: _python_unpack(
        reference,
        cpu_layers,
        cpu_blocks,
        page_sizes=page_sizes,
        block_size=args.block_size,
        heads=args.heads,
        head_size=args.head_size,
        dtype=dtype,
        layout=args.layout,
    )
    native_unpack = lambda: native.unpack(reference, cpu_blocks)

    python_pack()
    native_pack()
    if not torch.equal(reference.view(torch.int8), staging.view(torch.int8)):
        raise RuntimeError("native pack output differs from Python reference")

    timings = {
        "python_pack": _measure(
            python_pack, warmups=args.warmups, repeats=args.repeats
        ),
        "native_pack": _measure(
            native_pack, warmups=args.warmups, repeats=args.repeats
        ),
        "python_unpack": _measure(
            python_unpack, warmups=args.warmups, repeats=args.repeats
        ),
        "native_unpack": _measure(
            native_unpack, warmups=args.warmups, repeats=args.repeats
        ),
    }
    timings["pack_speedup"] = (
        timings["python_pack"]["mean_us"] / timings["native_pack"]["mean_us"]
    )
    timings["unpack_speedup"] = (
        timings["python_unpack"]["mean_us"]
        / timings["native_unpack"]["mean_us"]
    )
    return {
        "num_blocks": num_blocks,
        "payload_bytes": num_blocks * args.layers * page_bytes,
        **timings,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--head-size", type=int, default=128)
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="bfloat16")
    parser.add_argument("--layout", choices=["NHD", "HND"], default="NHD")
    parser.add_argument("--blocks", default="1,8,32")
    parser.add_argument("--cpu-rows", type=int, default=64)
    parser.add_argument("--row-padding-bytes", type=int, default=4096)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    block_counts = [int(value) for value in args.blocks.split(",") if value]
    result = {
        "schema_version": 1,
        "config": vars(args) | {"output": str(args.output) if args.output else None},
        "points": [_run_point(args, blocks) for blocks in block_counts],
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
