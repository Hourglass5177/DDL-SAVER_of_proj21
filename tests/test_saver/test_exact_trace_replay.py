import pytest

from experiments.replay_adaptive_trace import _scaled_arrival_offsets


def test_scaled_arrivals_preserve_materialized_order_and_change_only_rate():
    requests = [
        {"arrival_offset_ms": 100.0},
        {"arrival_offset_ms": 300.0},
        {"arrival_offset_ms": 900.0},
    ]
    manifest = {"arrival_process": {"request_rate": 2.0}}

    offsets, scale = _scaled_arrival_offsets(requests, manifest, 4.0)

    assert scale == pytest.approx(0.5)
    assert offsets == pytest.approx([0.05, 0.15, 0.45])


@pytest.mark.parametrize(
    ("requests", "manifest", "offered_rate"),
    [
        ([{"arrival_offset_ms": 0}], {"arrival_process": {}}, 1.0),
        ([{"arrival_offset_ms": 0}], {"arrival_process": {"request_rate": 1}}, 0),
        (
            [{"arrival_offset_ms": 2}, {"arrival_offset_ms": 1}],
            {"arrival_process": {"request_rate": 1}},
            1,
        ),
    ],
)
def test_scaled_arrivals_reject_invalid_rate_or_order(
    requests, manifest, offered_rate
):
    with pytest.raises(ValueError):
        _scaled_arrival_offsets(requests, manifest, offered_rate)
