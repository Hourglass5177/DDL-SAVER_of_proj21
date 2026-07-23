"""Block codec contract for SAVER's whole-block SSD objects.

The production data plane starts with a deliberately boring codec: identity.
Keeping the contract here makes a later variable-size codec opt-in instead of
letting compression leak into the SSD transaction and recovery state machine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


Payload = bytes | bytearray | memoryview


@dataclass(frozen=True)
class IdentityCodec:
    """Fixed-size, zero-copy codec used by the current SAVER data path.

    ``encode`` and ``decode`` intentionally return the supplied buffer.  The
    caller owns its lifetime, which lets the restart-object writer pass the
    primary-KV memoryview directly to ``writev`` and lets the reader validate
    data in job-scoped staging without an additional whole-block copy.

    Existing on-disk objects used ``none`` for both codec fields and had no
    codec version or encoded-size field.  They are treated as identity-v0 so
    current readers can recover them safely.
    """

    requested: str = "identity"
    effective: str = "identity"
    version: int = 1
    fixed_size: bool = True

    _LEGACY_REQUESTED = "none"
    _LEGACY_EFFECTIVE = "none"
    _LEGACY_VERSION = 0

    @property
    def namespace_identity(self) -> dict[str, object]:
        """Stable, JSON-safe identity that participates in new namespaces."""
        return {
            "requested": self.requested,
            "effective": self.effective,
            "version": self.version,
        }

    def header_fields(self, *, encoded_size: int) -> dict[str, object]:
        if isinstance(encoded_size, bool) or not isinstance(encoded_size, int):
            raise ValueError("encoded SSD payload size must be an integer")
        if encoded_size < 0:
            raise ValueError("encoded SSD payload size must be non-negative")
        return {
            "codec_requested": self.requested,
            "codec_effective": self.effective,
            "codec_version": self.version,
            "encoded_size": int(encoded_size),
        }

    def encode(self, payload: Payload) -> Payload:
        """Return the caller-owned payload without copying it."""
        return payload

    def decode(self, payload: Payload, *, logical_size: int) -> Payload:
        """Validate identity geometry and return the caller-owned buffer."""
        if len(payload) != logical_size:
            raise ValueError("identity codec payload geometry mismatch")
        return payload

    def validate_header(
        self,
        header: Mapping[str, object],
        *,
        logical_size: int,
    ) -> int:
        """Validate codec metadata and return the physical encoded size.

        Unknown codec combinations and malformed lengths fail closed before a
        payload can be admitted to the CPU staging area.
        """
        requested = header.get("codec_requested")
        effective = header.get("codec_effective")
        if not isinstance(requested, str) or not isinstance(effective, str):
            raise ValueError("SSD block codec metadata is missing")

        raw_version = header.get("codec_version", self._LEGACY_VERSION)
        if isinstance(raw_version, bool) or not isinstance(raw_version, int):
            raise ValueError("unsupported SSD codec version")
        version = raw_version
        if version < 0:
            raise ValueError("unsupported SSD codec version")

        is_current = (
            requested == self.requested
            and effective == self.effective
            and version == self.version
        )
        is_legacy_identity = (
            requested == self._LEGACY_REQUESTED
            and effective == self._LEGACY_EFFECTIVE
            and version == self._LEGACY_VERSION
        )
        if not (is_current or is_legacy_identity):
            raise ValueError("unsupported SSD codec identity or version")

        raw_encoded_size = header.get("encoded_size", header.get("payload_size"))
        if isinstance(raw_encoded_size, bool) or not isinstance(
            raw_encoded_size, int
        ):
            raise ValueError("invalid SSD encoded payload size")
        encoded_size = raw_encoded_size
        if encoded_size < 0:
            raise ValueError("invalid SSD encoded payload size")
        if encoded_size != logical_size:
            raise ValueError("identity codec payload geometry mismatch")
        return encoded_size
