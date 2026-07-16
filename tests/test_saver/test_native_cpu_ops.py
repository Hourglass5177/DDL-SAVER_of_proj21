from __future__ import annotations

import shutil

import pytest
import torch

import src.saver.dataplane.native_cpu_ops as native_module
from src.saver.dataplane.native_cpu_ops import (
    NativeCpuOpsError,
    NativeCpuPageOps,
    build_native_cpu_ops,
    load_native_cpu_ops,
)


def _cpu_pages(
    *,
    layout: str,
    dtype: torch.dtype,
    layers: int = 3,
    rows: int = 6,
    block_size: int = 4,
    heads: int = 2,
    head_size: int = 3,
) -> tuple[list[torch.Tensor], list[int]]:
    page_bytes = 2 * block_size * heads * head_size * dtype.itemsize
    row_stride = page_bytes + 64
    pages: list[torch.Tensor] = []
    for layer_index in range(layers):
        backing = torch.full((rows, row_stride), -7, dtype=torch.int8)
        page = torch.as_strided(
            backing,
            size=(rows, page_bytes),
            stride=(row_stride, 1),
        )
        logical_shape = (
            (2, block_size, heads, head_size)
            if layout == "NHD"
            else (2, heads, block_size, head_size)
        )
        for row in range(rows):
            values = torch.arange(
                2 * block_size * heads * head_size,
                dtype=torch.float32,
            ).to(dtype)
            values = values + (layer_index * 100 + row * 10)
            page[row].copy_(values.reshape(logical_shape).view(torch.int8).reshape(-1))
        pages.append(page)
    return pages, [page_bytes] * layers


def _python_pack(
    pages: list[torch.Tensor],
    cpu_blocks: list[int],
    *,
    layout: str,
    dtype: torch.dtype,
    block_size: int,
    heads: int,
    head_size: int,
) -> torch.Tensor:
    staging = torch.empty(
        (2, len(pages), len(cpu_blocks) * block_size, heads * head_size),
        dtype=dtype,
    )
    for block_offset, cpu_id in enumerate(cpu_blocks):
        start = block_offset * block_size
        end = start + block_size
        for layer_index, page in enumerate(pages):
            if layout == "NHD":
                logical = page[cpu_id].view(dtype).view(
                    2, block_size, heads, head_size
                )
            else:
                logical = page[cpu_id].view(dtype).view(
                    2, heads, block_size, head_size
                ).permute(0, 2, 1, 3)
            staging[:, layer_index, start:end].copy_(
                logical.reshape(2, block_size, heads * head_size)
            )
    return staging


@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_native_pack_unpack_matches_python(layout: str, dtype: torch.dtype):
    if shutil.which("c++") is None:
        pytest.skip("C++ compiler unavailable")
    block_size, heads, head_size = 4, 2, 3
    pages, page_sizes = _cpu_pages(
        layout=layout,
        dtype=dtype,
        block_size=block_size,
        heads=heads,
        head_size=head_size,
    )
    cpu_blocks = [4, 1, 5]
    expected = _python_pack(
        pages,
        cpu_blocks,
        layout=layout,
        dtype=dtype,
        block_size=block_size,
        heads=heads,
        head_size=head_size,
    )
    native = NativeCpuPageOps(
        pages,
        page_sizes=page_sizes,
        block_size=block_size,
        num_heads=heads,
        head_size=head_size,
        dtype=dtype,
        layout=layout,
        mode="on",
    )
    actual = torch.empty_like(expected)
    native.pack(actual, cpu_blocks)
    assert torch.equal(actual.view(torch.int8), expected.view(torch.int8))

    guards = [page.clone() for page in pages]
    for page in pages:
        for block in cpu_blocks:
            page[block].zero_()
    native.unpack(expected, cpu_blocks)
    roundtrip = _python_pack(
        pages,
        cpu_blocks,
        layout=layout,
        dtype=dtype,
        block_size=block_size,
        heads=heads,
        head_size=head_size,
    )
    assert torch.equal(roundtrip.view(torch.int8), expected.view(torch.int8))
    for page, guard in zip(pages, guards):
        assert torch.equal(page[0], guard[0])
        assert torch.equal(page[2], guard[2])
        assert torch.equal(page[3], guard[3])


def test_native_loader_off_does_not_build():
    assert load_native_cpu_ops("off") is None


def test_native_build_is_cached():
    if shutil.which("c++") is None:
        pytest.skip("C++ compiler unavailable")
    first = build_native_cpu_ops()
    second = build_native_cpu_ops()
    assert first == second
    assert first.is_file()


def test_native_auto_falls_back_but_on_is_strict(monkeypatch):
    monkeypatch.setattr(native_module, "_LIBRARY", None)
    monkeypatch.setattr(native_module, "_LOAD_ERROR", None)

    def fail_build(*, force: bool = False):
        del force
        raise NativeCpuOpsError("compiler unavailable for test")

    monkeypatch.setattr(native_module, "build_native_cpu_ops", fail_build)
    assert native_module.load_native_cpu_ops("auto") is None
    with pytest.raises(NativeCpuOpsError, match="compiler unavailable"):
        native_module.load_native_cpu_ops("on")
