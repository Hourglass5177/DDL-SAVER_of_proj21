"""Fixed-rate codecs for complete SSD KV blocks."""

from __future__ import annotations

from dataclasses import dataclass

import torch


Payload = bytes | bytearray | memoryview
MutablePayload = bytearray | memoryview


@dataclass(frozen=True)
class IdentityCodec:
    """Keep a complete KV block byte-for-byte."""

    name: str = "identity-v1"
    slot_version: int = 1

    @staticmethod
    def encoded_size(logical_size: int) -> int:
        return logical_size

    def encode(self, payload: Payload) -> Payload:
        return payload

    def decode(self, payload: Payload, *, logical_size: int) -> Payload:
        if len(payload) != logical_size:
            raise ValueError("identity payload size mismatch")
        return payload

    def decode_into(
        self,
        payload: Payload,
        destination: MutablePayload,
        *,
        logical_size: int,
    ) -> None:
        destination[:] = self.decode(payload, logical_size=logical_size)


@dataclass(frozen=True)
class KVInt4Codec:
    """Affine group-32 INT4 encoding of a raw BF16 KV block row."""

    name: str = "kv-int4-v1"
    slot_version: int = 2

    _GROUP_SIZE = 32
    _METADATA_BYTES_PER_GROUP = 4  # FP16 minimum and FP16 scale.

    @classmethod
    def encoded_size(cls, logical_size: int) -> int:
        group_bytes = cls._GROUP_SIZE * 2
        if logical_size % group_bytes:
            raise ValueError("kv-int4-v1 requires complete BF16 groups of 32")
        packed_bytes = logical_size // 4
        groups = logical_size // group_bytes
        return packed_bytes + groups * cls._METADATA_BYTES_PER_GROUP

    @classmethod
    def _sizes(cls, logical_size: int) -> tuple[int, int, int]:
        groups = logical_size // (cls._GROUP_SIZE * 2)
        packed_bytes = logical_size // 4
        return groups, packed_bytes, cls.encoded_size(logical_size)

    def encode(self, payload: Payload) -> bytearray:
        logical_size = len(payload)
        groups, packed_bytes, encoded_size = self._sizes(logical_size)
        values = torch.frombuffer(payload, dtype=torch.bfloat16).view(
            groups, self._GROUP_SIZE
        )
        values_fp32 = values.float()

        raw_minimum = values_fp32.amin(dim=1)
        raw_maximum = values_fp32.amax(dim=1)
        minimum = raw_minimum.to(torch.float16)
        scale = ((raw_maximum - raw_minimum) / 15.0).to(torch.float16)
        minimum_fp32 = minimum.float()
        scale_fp32 = scale.float()
        inverse_scale = torch.where(
            scale_fp32 > 0,
            scale_fp32.reciprocal(),
            torch.zeros_like(scale_fp32),
        )
        quantized = (
            torch.round(
                (values_fp32 - minimum_fp32[:, None]) * inverse_scale[:, None]
            )
            .clamp_(0, 15)
            .to(torch.uint8)
        )

        encoded = bytearray(encoded_size)
        packed = torch.frombuffer(
            encoded,
            dtype=torch.uint8,
            count=packed_bytes,
        ).view(groups, self._GROUP_SIZE // 2)
        packed.copy_(quantized[:, 0::2] | (quantized[:, 1::2] << 4))
        metadata = torch.frombuffer(
            encoded,
            dtype=torch.float16,
            count=groups * 2,
            offset=packed_bytes,
        ).view(groups, 2)
        metadata[:, 0].copy_(minimum)
        metadata[:, 1].copy_(scale)
        return encoded

    def decode(self, payload: Payload, *, logical_size: int) -> bytearray:
        decoded = bytearray(logical_size)
        self.decode_into(payload, decoded, logical_size=logical_size)
        return decoded

    def decode_into(
        self,
        payload: Payload,
        destination: MutablePayload,
        *,
        logical_size: int,
    ) -> None:
        groups, packed_bytes, encoded_size = self._sizes(logical_size)
        if len(payload) != encoded_size or len(destination) != logical_size:
            raise ValueError("kv-int4-v1 payload size mismatch")

        packed = torch.frombuffer(
            payload,
            dtype=torch.uint8,
            count=packed_bytes,
        ).view(groups, self._GROUP_SIZE // 2)
        metadata = torch.frombuffer(
            payload,
            dtype=torch.float16,
            count=groups * 2,
            offset=packed_bytes,
        ).view(groups, 2)
        quantized = torch.empty(
            (groups, self._GROUP_SIZE),
            dtype=torch.uint8,
        )
        quantized[:, 0::2] = packed & 0x0F
        quantized[:, 1::2] = packed >> 4
        values = quantized.float()
        values.mul_(metadata[:, 1].float()[:, None])
        values.add_(metadata[:, 0].float()[:, None])
        torch.frombuffer(destination, dtype=torch.bfloat16).copy_(values.reshape(-1))
