"""Inference request state machine.

Models the lifecycle of one LLM inference request through its prefill
and decode phases, tracking which KV blocks are allocated to it.
"""

from __future__ import annotations

from enum import Enum
from dataclasses import dataclass, field
from typing import List


class Phase(Enum):
    """Lifecycle phase of an inference request."""
    PREFILL = "prefill"    # processing the input prompt tokens
    DECODE = "decode"      # generating output tokens one-by-one
    FINISHED = "finished"  # generation complete, blocks can be freed


@dataclass
class Request:
    """State for a single inference request in the simulation.

    A request arrives with a prompt of `prompt_len` tokens and generates
    up to `max_output_len` output tokens.  During decode, every new token
    requires attending to *all* previous tokens' KV cache entries, which
    is the central access pattern driving the caching problem.
    """

    request_id: str
    prompt_len: int
    max_output_len: int
    arrival_step: int = 0                # simulation step when the request arrived
    current_step: int = 0                # decode tokens generated so far
    phase: Phase = Phase.PREFILL
    allocated_blocks: List[int] = field(default_factory=list)
    finished_step: int = -1              # step when request completed
    chunk_hashes: List[str] = field(default_factory=list)  # LMCache chain-prefix hashes
    group_idx: int | None = None  # KV cache group index
    stall_until_step: int = 0     # if >0, request pauses decode until this step

    @property
    def total_tokens(self) -> int:
        """Total tokens in the sequence so far (prompt + generated)."""
        return self.prompt_len + self.current_step

    @property
    def total_output_tokens(self) -> int:
        """Total tokens this request will produce (prompt + max output)."""
        return self.prompt_len + self.max_output_len

    @property
    def needed_blocks(self, block_size: int) -> int:
        """Number of KV blocks currently needed for this request."""
        return (self.total_tokens + block_size - 1) // block_size

    def is_active(self) -> bool:
        """Whether this request is still being processed."""
        return self.phase != Phase.FINISHED

    def advance_decode(self) -> None:
        """Advance one decode step.  Called after generating one token."""
        self.current_step += 1

    def finish(self, step: int) -> None:
        """Mark the request as finished and record the completion step."""
        self.phase = Phase.FINISHED
        self.finished_step = step

    def __hash__(self) -> int:
        return hash(self.request_id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Request):
            return NotImplemented
        return self.request_id == other.request_id
