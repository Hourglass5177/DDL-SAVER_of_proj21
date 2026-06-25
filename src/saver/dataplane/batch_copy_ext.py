"""C-level batch copy — compiled C++ extension for 224 copies in one call.

Usage::

    from src.saver.dataplane.batch_copy_ext import BatchCopyExt
    copier = BatchCopyExt()
    copier.copy_batch(dst_tensors, src_tensors)
"""

from __future__ import annotations

import atexit
import os
from pathlib import Path

import torch


class BatchCopyExt:
    """Single C++ call replaces 224 Python copy_() iterations.

    The C++ extension is compiled on first use via
    ``torch.utils.cpp_extension.load_inline`` (no external build tools).
    """

    _module = None

    @classmethod
    def _get_module(cls):
        if cls._module is not None:
            return cls._module

        cpp_path = Path(__file__).parent / "batch_copy_cuda.cpp"
        source = cpp_path.read_text()

        from torch.utils.cpp_extension import load_inline

        cls._module = load_inline(
            name="batch_copy_cuda_ext",
            cpp_sources=[source],
            extra_cflags=["-O3"],
            verbose=False,
        )
        return cls._module

    def copy_batch(
        self,
        dsts: list[torch.Tensor],
        srcs: list[torch.Tensor],
    ) -> int:
        """Non-blocking batch CPU→GPU copy via cudaMemcpyAsync."""
        mod = self._get_module()
        mod.batched_copy_to_gpu(dsts, srcs)
        return len(dsts)

    def wait(self) -> None:
        """Block until all queued batch copies complete."""
        mod = self._get_module()
        mod.batched_copy_wait()
