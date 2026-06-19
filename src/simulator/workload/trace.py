"""Trace I/O — export and import KV Cache access traces.

The trace format is line-delimited JSON (JSONL) in LMCache-compatible
lookup-hash format.  Each line is a JSON object with the following fields::

    {"timestamp": float,
     "request_id": str,
     "model_name": str,
     "chunk_size": int,
     "seq_len": int,
     "output_len": int,          # simulation extension
     "dtypes": [str, ...],
     "shapes": [[int, int, int]],
     "chunk_hashes": [str, ...]}

Chunk hashes use chain-prefix hashing so that two requests sharing a
content prefix produce identical hashes for the shared portion, enabling
prefix cache hit detection in the simulator.
"""

from __future__ import annotations

import json
from typing import Iterator, List, Optional, TextIO


class TraceWriter:
    """Write LMCache-like trace records to a JSONL trace file."""

    def __init__(self, path: str) -> None:
        self._file: Optional[TextIO] = None
        self._path = path

    def open(self) -> None:
        self._file = open(self._path, "w", encoding="utf-8")

    def close(self) -> None:
        if self._file:
            self._file.close()
            self._file = None

    def __enter__(self) -> "TraceWriter":
        self.open()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def write_record(self, record: dict) -> None:
        """Write a single trace record as a JSON line."""
        if self._file is None:
            raise RuntimeError("TraceWriter not opened")
        self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._file.flush()

    # Convenience aliases
    write_event = write_record


class TraceReader:
    """Read LMCache-like trace records from a JSONL trace file."""

    def __init__(self, path: str) -> None:
        self._path = path

    def records(self) -> Iterator[dict]:
        """Yield trace records one at a time."""
        with open(self._path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)

    def load_all(self) -> List[dict]:
        """Load all records into memory."""
        return list(self.records())

    # Convenience aliases for backward compatibility
    events = records
