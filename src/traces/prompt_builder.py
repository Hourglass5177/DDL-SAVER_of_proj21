"""Prompt builder — map simulator trace content_ids to deterministic token IDs.

Ensures that identical (content_id, num_tokens) segments produce identical
token ID sequences, regardless of surrounding context.  This is what makes
vLLM's 16-token block hash matching work for prefix cache hit detection.

Usage::

    from transformers import AutoTokenizer
    from src.traces.prompt_builder import PromptBuilder
    from src.simulator.workload.traces import generate_trace

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    builder = PromptBuilder(tokenizer)

    events = generate_trace("rag_long_doc", block_size=16)
    prompt_ids = builder.from_trace_events(events)
    # prompt_ids[0] and prompt_ids[1] share prefix → vLLM will cache-hit
"""

from __future__ import annotations

import hashlib
from typing import List

from src.traces.corpus import CORPUS


class PromptBuilder:
    """Build token-precise prompts from simulator trace content segments.

    Each content_id maps to a corpus text.  The text is tokenized once,
    cached, and truncated/padded to exact token counts aligned to
    *chunk_size* (default 16 = vLLM block size).
    """

    def __init__(self, tokenizer, chunk_size: int = 16):
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self._cache: dict[int, list[int]] = {}

    def _get_token_ids(self, content_id: int, num_tokens: int) -> list[int]:
        """Return exactly *num_tokens* token IDs for *content_id*.

        For fixed content_ids (0-99) uses the CORPUS text.  For dynamic
        content_ids (>=100) generates a deterministic pseudo-text from
        the content_id itself, so identical content_ids always produce
        identical token sequences.
        """
        key = (content_id, num_tokens)
        if key in self._cache:
            return self._cache[key]

        if content_id in CORPUS:
            text = CORPUS[content_id]
        else:
            # Dynamic content_id: generate deterministic filler text
            text = _dynamic_text(content_id)

        ids = self.tokenizer.encode(text, add_special_tokens=False)

        # Align to chunk_size for vLLM block hash matching
        aligned = (num_tokens // self.chunk_size) * self.chunk_size
        if aligned <= 0:
            aligned = self.chunk_size

        if len(ids) >= aligned:
            result = ids[:aligned]
        else:
            # Repeat to fill
            repeats = (aligned // max(1, len(ids))) + 1
            result = (ids * repeats)[:aligned]

        self._cache[key] = result
        return result

    def build_prompt_ids(
        self, segments: list[tuple[int, int]]
    ) -> list[int]:
        """Build token IDs from (content_id, num_tokens) segments.

        Returns a flat list of token IDs.  Two calls with identical
        *segments* produce identical token IDs.
        """
        token_ids: list[int] = []
        for content_id, num_tokens in segments:
            if num_tokens >= self.chunk_size:
                token_ids.extend(
                    self._get_token_ids(content_id, num_tokens)
                )
        return token_ids

    def from_trace_events(
        self, events
    ) -> list[list[int]]:
        """Convert trace events to per-request token ID lists.

        When events have chunk_hashes (from simulator traces), maps each
        hash to a deterministic content_id so that shared chunks produce
        identical token prefixes.

        Falls back to prompt_tokens with a request-unique cid when
        chunk_hashes are empty.
        """
        results: list[list[int]] = []
        # Find the dominant chunk_size from the first event that has one
        chunk_sz = 256
        for ev in events:
            if hasattr(ev, 'chunk_size') and ev.chunk_size:
                chunk_sz = ev.chunk_size
                break

        for ev in events:
            n_chunks = (
                len(ev.chunk_hashes)
                if hasattr(ev, 'chunk_hashes') and ev.chunk_hashes
                else 0
            )
            n_prompt = (
                ev.prompt_tokens if ev.prompt_tokens > 0
                else ev.seq_len if hasattr(ev, 'seq_len')
                else 0
            )

            if n_chunks > 0:
                segments: list[tuple[int, int]] = []
                for i, ch in enumerate(ev.chunk_hashes):
                    cid = _hash_to_cid(ch)
                    segments.append((cid, chunk_sz))
                results.append(self.build_prompt_ids(segments))
            elif n_prompt > 0:
                cid = (
                    hash(ev.request_id) % 100000 + 100
                    if hasattr(ev, 'request_id')
                    else 999
                )
                results.append(
                    self.build_prompt_ids([(cid, n_prompt)])
                )

        return results


def _dynamic_text(content_id: int) -> str:
    """Generate deterministic pseudo-text from a content_id.

    Uses SHA-256 to produce a stable text that tokenizes consistently.
    """
    h = hashlib.sha256(f"proj21-dynamic-{content_id}".encode()).hexdigest()
    # Produce a paragraph of pseudo-words from the hash
    words = []
    for i in range(0, 64, 8):
        chunk = h[i:i+8]
        word = f"token_{chunk}"
        words.append(word)
    # Repeat to ensure enough tokens for typical segment sizes
    return " ".join(words * 20)


def _hash_to_cid(chunk_hash: str) -> int:
    """Convert a chunk_hash string to a content_id."""
    if not chunk_hash:
        return 999
    # Strip "0x" prefix if present
    h = chunk_hash[2:] if chunk_hash.startswith("0x") else chunk_hash
    try:
        return int(h[:8], 16) % 100 + 100  # dynamic range 100-199
    except ValueError:
        return 999
