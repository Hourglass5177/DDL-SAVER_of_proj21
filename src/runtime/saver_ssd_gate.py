"""SSD I/O gate for SAVER cold-tier decisions.

Measures file read latency and compares chunk-read time with a supplied
single-token decode latency.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from statistics import median


def decision_from_ratio(ratio: float | None) -> str:
    if ratio is None:
        return "decode_missing"
    if ratio <= 0.5:
        return "performance_path"
    if ratio <= 1.0:
        return "cold_layer_only"
    return "backing_store_only"


def write_test_file(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pattern = bytes((i % 251 for i in range(1024 * 1024)))
    remaining = size
    with path.open("wb", buffering=0) as handle:
        while remaining > 0:
            chunk = pattern[: min(remaining, len(pattern))]
            handle.write(chunk)
            remaining -= len(chunk)
        handle.flush()
        os.fsync(handle.fileno())


def timed_read(path: Path, *, size: int, offset: int) -> float:
    start = time.perf_counter_ns()
    with path.open("rb", buffering=0) as handle:
        handle.seek(offset)
        data = handle.read(size)
    if len(data) != size:
        raise IOError(f"short read: expected {size}, got {len(data)}")
    return (time.perf_counter_ns() - start) / 1000.0


def run(args: argparse.Namespace) -> dict:
    test_file = Path(args.test_file)
    file_size = max(args.file_size, args.sequential_size, args.chunk_size * args.repeat * 2)
    write_test_file(test_file, file_size)
    rng = random.Random(args.seed)

    block_samples = []
    chunk_samples = []
    for _ in range(args.repeat):
        block_offset = rng.randrange(0, max(1, (file_size - args.block_size) // args.block_size + 1))
        chunk_offset = rng.randrange(0, max(1, (file_size - args.chunk_size) // args.chunk_size + 1))
        block_samples.append(
            timed_read(test_file, size=args.block_size, offset=block_offset * args.block_size)
        )
        chunk_samples.append(
            timed_read(test_file, size=args.chunk_size, offset=chunk_offset * args.chunk_size)
        )

    seq_start = time.perf_counter_ns()
    with test_file.open("rb", buffering=0) as handle:
        data = handle.read(args.sequential_size)
    seq_elapsed_s = (time.perf_counter_ns() - seq_start) / 1_000_000_000.0
    if len(data) != args.sequential_size:
        raise IOError(f"short sequential read: expected {args.sequential_size}, got {len(data)}")

    chunk_us = median(chunk_samples)
    decode_us = args.single_token_decode_us
    ratio = None if decode_us is None or decode_us <= 0 else chunk_us / decode_us
    result = {
        "schema_version": "saver.ssd_gate.v1",
        "test_file": str(test_file),
        "repeat": args.repeat,
        "block_size_bytes": args.block_size,
        "chunk_size_bytes": args.chunk_size,
        "sequential_size_bytes": args.sequential_size,
        "ssd_random_read_us_per_block": median(block_samples),
        "ssd_chunk_read_us": chunk_us,
        "ssd_seq_read_bandwidth": args.sequential_size / max(seq_elapsed_s, 1e-9),
        "single_token_decode_us": decode_us,
        "ratio": ratio,
        "decision": decision_from_ratio(ratio),
        "block_read_samples_us": block_samples,
        "chunk_read_samples_us": chunk_samples,
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", default="tmp/saver_ssd_gate/payload.bin")
    parser.add_argument("--output", default="")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--block-size", type=int, default=256 * 1024)
    parser.add_argument("--chunk-size", type=int, default=4 * 1024 * 1024)
    parser.add_argument("--sequential-size", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--file-size", type=int, default=128 * 1024 * 1024)
    parser.add_argument("--single-token-decode-us", type=float, default=None)
    parser.add_argument("--seed", type=int, default=21)
    args = parser.parse_args()
    result = run(args)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
