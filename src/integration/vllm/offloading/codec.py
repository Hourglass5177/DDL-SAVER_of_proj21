"""The SSD tier's fixed-size identity codec."""

from __future__ import annotations

from dataclasses import dataclass


Payload = bytes | bytearray | memoryview


@dataclass(frozen=True)
class IdentityCodec:
    """Keep a complete KV block byte-for-byte."""

    name: str = "identity-v1"

    def encode(self, payload: Payload) -> Payload:
        return payload

    def decode(self, payload: Payload, *, logical_size: int) -> Payload:
        if len(payload) != logical_size:
            raise ValueError("identity payload size mismatch")
        return payload
