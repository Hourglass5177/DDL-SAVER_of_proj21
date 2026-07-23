import pytest

from src.integration.vllm.offloading.codec import IdentityCodec


def test_identity_codec_is_fixed_size_and_zero_copy():
    codec = IdentityCodec()
    payload = memoryview(bytearray(b"saver"))
    try:
        encoded = codec.encode(payload)
        decoded = codec.decode(encoded, logical_size=len(payload))
        assert encoded is payload
        assert decoded is payload
        assert codec.namespace_identity == {
            "requested": "identity",
            "effective": "identity",
            "version": 1,
        }
        assert codec.header_fields(encoded_size=len(payload)) == {
            "codec_requested": "identity",
            "codec_effective": "identity",
            "codec_version": 1,
            "encoded_size": len(payload),
        }
    finally:
        payload.release()


def test_identity_codec_accepts_existing_none_header_and_rejects_mismatch():
    codec = IdentityCodec()
    legacy_header = {
        "codec_requested": "none",
        "codec_effective": "none",
        "payload_size": 16,
    }
    assert codec.validate_header(legacy_header, logical_size=16) == 16

    with pytest.raises(ValueError, match="codec identity or version"):
        codec.validate_header(
            {
                "codec_requested": "identity",
                "codec_effective": "identity",
                "codec_version": 2,
                "payload_size": 16,
                "encoded_size": 16,
            },
            logical_size=16,
        )
    with pytest.raises(ValueError, match="geometry"):
        codec.validate_header(
            {
                "codec_requested": "identity",
                "codec_effective": "identity",
                "codec_version": 1,
                "payload_size": 16,
                "encoded_size": 8,
            },
            logical_size=16,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("codec_version", True, "codec version"),
        ("codec_version", 1.0, "codec version"),
        ("codec_version", "1", "codec version"),
        ("codec_version", -1, "codec version"),
        ("encoded_size", True, "encoded payload size"),
        ("encoded_size", 16.0, "encoded payload size"),
        ("encoded_size", "16", "encoded payload size"),
        ("encoded_size", -1, "encoded payload size"),
    ],
)
def test_identity_codec_rejects_noncanonical_integer_metadata(
    field,
    value,
    message,
):
    codec = IdentityCodec()
    header = {
        "codec_requested": "identity",
        "codec_effective": "identity",
        "codec_version": 1,
        "payload_size": 16,
        "encoded_size": 16,
    }
    header[field] = value

    with pytest.raises(ValueError, match=message):
        codec.validate_header(header, logical_size=16)
