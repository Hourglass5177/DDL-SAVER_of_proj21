"""Trace I/O — export and import KV Cache access traces.

The trace format is line-delimited JSON (JSONL).  Each line is a
JSON object with the following fields:

    {"type": "prefill"|"decode"|"finish",
     "step": int,
     "request_id": str,
     "block_ids": [int, ...],   # blocks allocated (prefill) or accessed (decode)
     "prompt_len": int,         # prefill only
     "output_len": int}         # prefill only

This format is designed to be easy to produce from a patched vLLM or
to generate synthetically, and easy to replay in the simulator.
"""

from __future__ import annotations

import json
from typing import Iterator, List, Optional, TextIO


class TraceWriter:
    """Write simulation events to a JSONL trace file."""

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

    def write_event(self, event: dict) -> None:
        """Write a single event as a JSON line."""
        if self._file is None:
            raise RuntimeError("TraceWriter not opened")
        self._file.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._file.flush()

    def write_prefill(self, step: int, request_id: str, block_ids: List[int],
                      prompt_len: int, output_len: int) -> None:
        self.write_event({
            "type": "prefill",
            "step": step,
            "request_id": request_id,
            "block_ids": list(block_ids),
            "prompt_len": prompt_len,
            "output_len": output_len,
        })

    def write_decode(self, step: int, request_id: str, block_ids: List[int]) -> None:
        self.write_event({
            "type": "decode",
            "step": step,
            "request_id": request_id,
            "block_ids": list(block_ids),
        })

    def write_finish(self, step: int, request_id: str) -> None:
        self.write_event({
            "type": "finish",
            "step": step,
            "request_id": request_id,
        })


class TraceReader:
    """Read a JSONL trace file and yield events."""

    def __init__(self, path: str) -> None:
        self._path = path

    def events(self) -> Iterator[dict]:
        """Yield events one at a time."""
        with open(self._path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)

    def load_all(self) -> List[dict]:
        """Load all events into memory."""
        return list(self.events())
