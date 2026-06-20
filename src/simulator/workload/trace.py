"""Trace I/O — export and import KV Cache access traces.

The trace format is line-delimited JSON (JSONL) using the proj21 unified
KV event schema (see ``src/events`` and ``docs/kv-event-schema.md``).
Each line is a JSON object with a ``type`` discriminator field and
event-specific payload.  The ``TraceWriter`` and ``TraceReader`` classes
delegate to ``src.events`` for format-agnostic I/O.
"""

from __future__ import annotations

import json
from typing import Iterator, List, Optional, TextIO, Union

from src.events import KVEvent, RequestEnqueued, event_from_dict


class TraceWriter:
    """Write proj21 KV events to a JSONL trace file.

    Accepts both ``KVEvent`` instances and legacy dicts (which are
    wrapped as unspecified events).
    """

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

    def write_record(self, record: Union[KVEvent, dict]) -> None:
        """Write a single event (or legacy dict) as a JSON line."""
        if self._file is None:
            raise RuntimeError("TraceWriter not opened")
        if isinstance(record, KVEvent):
            d = record.to_dict()
        else:
            d = record
        self._file.write(json.dumps(d, ensure_ascii=False) + "\n")
        self._file.flush()

    # Convenience aliases
    write_event = write_record


class TraceReader:
    """Read proj21 KV events from a JSONL trace file.

    Returns ``KVEvent`` instances (auto-dispatching by ``type`` field).
    Legacy records without a ``type`` field are treated as
    ``RequestEnqueued`` for backward compatibility.
    """

    def __init__(self, path: str) -> None:
        self._path = path

    def records(self) -> Iterator[KVEvent]:
        """Yield KVEvent instances one at a time."""
        with open(self._path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                yield event_from_dict(d)

    def load_all(self) -> List[KVEvent]:
        """Load all events into memory."""
        return list(self.records())

    # Convenience aliases for backward compatibility
    events = records
