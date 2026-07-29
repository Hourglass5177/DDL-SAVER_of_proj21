"""P0.5 — Streaming Attention Benchmark Suite.

Five-path overhead decomposition + parameter sweeps + correctness regression,
plus a minimal cross-layer first-chunk prefetch experiment.

Modes
-----
  Native ………… Single SDPA over all KV on GPU (speed-of-light).
  Chunked-GPU … Chunked exact attention, all KV GPU-resident (no H2D).
  Sync ………… Chunked exact attention, H2D per chunk on default stream (P0.1/2).
  Serial-2S …  Two-stream copy+compute, NO overlap — copy chunk i, wait, compute
                chunk i, then copy chunk i+1.  Isolates stream/event overhead.
  Async-2S …… Two-stream double-buffer with full H2D/compute overlap (P0.3).
  XL-Prefetch … While layer L computes, prefetch only overflow chunk 0 of
                 layer L+1; remaining chunks stay serialized.

Overhead decomposition
----------------------
  Δ_chunk = Chunked-GPU − Native        → online-softmax-merge + kernel-launch tax
  Δ_h2d   = Sync − Chunked-GPU           → H2D cost (no stream/event overhead)
  Δ_event = Serial-2S − Sync             → stream + event overhead (no overlap)
  Δ_overlap = Async-2S − Serial-2S       → true overlap benefit (negative = gain)

Usage
-----
  # Step 1 — correctness regression
  python benchmark_micro.py --correctness-regression

  # Step 2/5 — parameter sweep (default)
  python benchmark_micro.py

  # Step 4 — profiler
  python benchmark_micro.py --profile --overflow-chunks 4

  # Custom sweeps
  python benchmark_micro.py --sweep chunks --chunk-sizes 256 512 1024 2048
  python benchmark_micro.py --sweep overflow --overflow-chunks 1 2 4 8 16
  python benchmark_micro.py --sweep tq --tq-values 1 2 4 8
  python benchmark_micro.py --sweep resident --gpu-tokens-list 128 256 512 1024
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn.functional as F
import torch.profiler

from src.saver.streaming.chunked_attention import (
    DEFAULT_CHUNK_SIZE,
    online_softmax_merge,
    partial_attention,
)

# ═══════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════


@dataclass
class BenchConfig:
    # ── Real Qwen2.5-0.5B-Instruct shapes ──
    num_heads: int = 14
    num_kv_heads: int = 2
    head_size: int = 64
    dtype: torch.dtype = torch.float16

    gpu_tokens: int = 512            # resident GPU KV
    chunk_size: int = DEFAULT_CHUNK_SIZE
    overflow_tokens: int = 4096      # default for fixed-overflow sweeps

    tq: int = 1                      # query tokens (1 = decode)
    num_layers: int = 24             # layers in one simulated decode step

    num_warmup: int = 20
    num_iter: int = 30

    correctness_threshold: float = 5e-3  # fp16

    seed: int = 42


# ═══════════════════════════════════════════════════════════════════
# Five-path Benchmark
# ═══════════════════════════════════════════════════════════════════

class StreamingBenchmark:
    """All resources pre-allocated; five modes share the same data."""

    def __init__(self, cfg: BenchConfig):
        self.cfg = cfg
        self.device = torch.device("cuda")
        self.dtype = cfg.dtype
        self.scale = float(1.0 / math.sqrt(cfg.head_size))
        self.num_q_per_kv = cfg.num_heads // cfg.num_kv_heads

        # Over-allocate for max possible overflow.
        self._max_overflow = max(cfg.overflow_tokens, cfg.chunk_size * 32)

        torch.manual_seed(cfg.seed)
        self._alloc_all()

    # ── Allocation ─────────────────────────────────────────────────

    def _alloc_all(self):
        cfg = self.cfg
        dev = self.device
        dt = self.dtype
        n_kv = cfg.num_kv_heads
        hd = cfg.head_size
        cs = cfg.chunk_size
        mx = self._max_overflow

        # Query.
        self.query = torch.randn(cfg.tq, cfg.num_heads, hd,
                                  device=dev, dtype=dt)

        # GPU-resident KV.
        self.k_gpu = torch.randn(cfg.gpu_tokens, n_kv, hd,
                                  device=dev, dtype=dt)
        self.v_gpu = torch.randn(cfg.gpu_tokens, n_kv, hd,
                                  device=dev, dtype=dt)

        # Pinned CPU overflow KV.
        self.k_ov_cpu = torch.randn(mx, n_kv, hd, dtype=dt).pin_memory()
        self.v_ov_cpu = torch.randn(mx, n_kv, hd, dtype=dt).pin_memory()

        # Sync scratch (one pair).
        self._sk_sync = torch.empty(cs, n_kv, hd, device=dev, dtype=dt)
        self._sv_sync = torch.empty(cs, n_kv, hd, device=dev, dtype=dt)

        # Async double-buffer scratch.
        self._scr = [
            (torch.empty(cs, n_kv, hd, device=dev, dtype=dt),
             torch.empty(cs, n_kv, hd, device=dev, dtype=dt))
            for _ in range(2)
        ]

        # Dedicated ping-pong buffers for the first overflow chunk of the
        # current/next layer.  These are intentionally separate from _scr:
        # only chunk 0 crosses a layer boundary; later chunks remain Serial-2S.
        self._prefetch_scr = [
            (torch.empty(cs, n_kv, hd, device=dev, dtype=dt),
             torch.empty(cs, n_kv, hd, device=dev, dtype=dt))
            for _ in range(2)
        ]

        # Streams & events.
        self._cs = torch.cuda.Stream(device=dev)  # copy
        self._xs = torch.cuda.Stream(device=dev)  # compute

        self._copy_done = [
            torch.cuda.Event(enable_timing=False) for _ in range(2)]
        self._buf_free = [
            torch.cuda.Event(enable_timing=False) for _ in range(2)]
        self._prefetch_done = [
            torch.cuda.Event(enable_timing=False) for _ in range(2)]
        self._prefetch_free = [
            torch.cuda.Event(enable_timing=False) for _ in range(2)]
        self._inputs_ready = torch.cuda.Event(enable_timing=False)
        self._compute_done = torch.cuda.Event(enable_timing=False)
        for ev in (*self._buf_free, *self._prefetch_free):
            ev.record()

        # Populated only by measure_copy_wait(); normal timing has no extra
        # timing-event overhead.
        self._copy_wait_pairs = None

        # A stable lightweight "LM head" used only for logits consistency.
        self._logit_proj = (
            torch.randn(cfg.num_heads * hd, 128, device=dev, dtype=torch.float32)
            / math.sqrt(cfg.num_heads * hd)
        )

    def _ensure_chunk_scratch(self, chunk_size: int):
        """Re-allocate if chunk_size exceeds current scratch capacity."""
        if self._sk_sync.shape[0] >= chunk_size:
            return
        dev = self.device
        dt = self.dtype
        cfg = self.cfg
        shape = (chunk_size, cfg.num_kv_heads, cfg.head_size)
        self._sk_sync = torch.empty(*shape, device=dev, dtype=dt)
        self._sv_sync = torch.empty(*shape, device=dev, dtype=dt)
        for i in range(2):
            self._scr[i] = (
                torch.empty(*shape, device=dev, dtype=dt),
                torch.empty(*shape, device=dev, dtype=dt),
            )
            self._prefetch_scr[i] = (
                torch.empty(*shape, device=dev, dtype=dt),
                torch.empty(*shape, device=dev, dtype=dt),
            )

    # ── Helpers ────────────────────────────────────────────────────

    @staticmethod
    def _make_accum(dev, dt, n_heads, tq, hd):
        out = torch.zeros(n_heads, tq, hd, device=dev, dtype=dt)
        lse = torch.full((n_heads, tq, 1), float("-inf"), device=dev, dtype=dt)
        return out, lse

    def _process_gpu_kv_chunked(self, out, lse, k, v, chunk_size):
        """Mutate out/lse with chunked attention over k,v (on current stream)."""
        gpu_pos = 0
        while gpu_pos < k.shape[0]:
            end = min(gpu_pos + chunk_size, k.shape[0])
            co, cl = partial_attention(
                self.query, k[gpu_pos:end], v[gpu_pos:end],
                self.scale, self.num_q_per_kv,
            )
            out, lse = online_softmax_merge(out, lse, co, cl)
            gpu_pos = end
        return out, lse

    def _wait_for_copy(self, event):
        """Make compute wait for H2D, optionally measuring the actual stall."""
        if self._copy_wait_pairs is None:
            self._xs.wait_event(event)
            return
        before = torch.cuda.Event(enable_timing=True)
        after = torch.cuda.Event(enable_timing=True)
        before.record(stream=self._xs)
        self._xs.wait_event(event)
        after.record(stream=self._xs)
        self._copy_wait_pairs.append((before, after))

    # ═══════════════════════════════════════════════════════════════
    # MODE 1 — Native GPU attention (speed-of-light)
    # ═══════════════════════════════════════════════════════════════

    @torch.no_grad()
    def mode_native(self, k_full, v_full):
        q4 = self.query.unsqueeze(0).transpose(1, 2)          # [1,H,Tq,hd]
        k4 = k_full.unsqueeze(0).transpose(1, 2)              # [1,kv,T,hd]
        v4 = v_full.unsqueeze(0).transpose(1, 2)
        if self.num_q_per_kv > 1:
            k4 = k4.repeat_interleave(self.num_q_per_kv, dim=1)
            v4 = v4.repeat_interleave(self.num_q_per_kv, dim=1)
        out = F.scaled_dot_product_attention(q4, k4, v4, scale=self.scale)
        return out.squeeze(0).transpose(0, 1).reshape(self.cfg.tq, -1)

    # ═══════════════════════════════════════════════════════════════
    # MODE 2 — GPU-only chunked (chunked over GPU KV, no H2D)
    # ═══════════════════════════════════════════════════════════════

    @torch.no_grad()
    def mode_gpu_chunked(self, k_full, v_full, chunk_size):
        cfg = self.cfg
        dev = k_full.device
        dt = k_full.dtype
        out, lse = self._make_accum(dev, dt, cfg.num_heads, cfg.tq, cfg.head_size)
        out, lse = self._process_gpu_kv_chunked(
            out, lse, k_full, v_full, chunk_size,
        )
        return out.permute(1, 0, 2).reshape(cfg.tq, -1).clone()

    # ═══════════════════════════════════════════════════════════════
    # MODE 3 — Single-stream Sync (H2D then compute per chunk)
    # ═══════════════════════════════════════════════════════════════

    @torch.no_grad()
    def mode_sync(self, k_gpu, v_gpu, n_overflow, chunk_size):
        cfg = self.cfg
        dev = k_gpu.device
        dt = k_gpu.dtype
        out, lse = self._make_accum(dev, dt, cfg.num_heads, cfg.tq, cfg.head_size)

        out, lse = self._process_gpu_kv_chunked(
            out, lse, k_gpu, v_gpu, chunk_size,
        )

        if n_overflow > 0:
            sk = self._sk_sync
            sv = self._sv_sync
            ko = self.k_ov_cpu
            vo = self.v_ov_cpu
            processed = 0
            while processed < n_overflow:
                start = processed
                end = min(processed + chunk_size, n_overflow)
                n = end - start
                sk[:n].copy_(ko[start:end], non_blocking=True)
                sv[:n].copy_(vo[start:end], non_blocking=True)
                co, cl = partial_attention(
                    self.query, sk[:n], sv[:n],
                    self.scale, self.num_q_per_kv,
                )
                out, lse = online_softmax_merge(out, lse, co, cl)
                processed = end

        return out.permute(1, 0, 2).reshape(cfg.tq, -1).clone()

    # ═══════════════════════════════════════════════════════════════
    # MODE 4 — Two-stream Serialized (copy→compute, sequential, no overlap)
    # ═══════════════════════════════════════════════════════════════

    def _reset_stream_events(self):
        """Re-record all ``_buf_free`` events on the default stream.

        This guarantees they start in a known "completed" state so that
        ``wait_event`` calls in the copy stream pass through on first use.
        Call this at the START of every mode that uses the two-stream
        infrastructure — state leaks across mode invocations.
        """
        for ev in (*self._buf_free, *self._prefetch_free):
            ev.record()

    @torch.no_grad()
    def mode_serial_2s(self, k_gpu, v_gpu, n_overflow, chunk_size):
        """Two streams but serial: copy chunk i, wait, compute chunk i, wait,
        then copy chunk i+1.  No overlap — just measures stream/event overhead."""
        cfg = self.cfg
        dev = k_gpu.device
        dt = k_gpu.dtype
        out, lse = self._make_accum(dev, dt, cfg.num_heads, cfg.tq, cfg.head_size)

        self._reset_stream_events()
        self._inputs_ready.record()
        self._xs.wait_event(self._inputs_ready)

        # Process GPU KV on compute stream.
        with torch.cuda.stream(self._xs):
            out, lse = self._process_gpu_kv_chunked(
                out, lse, k_gpu, v_gpu, chunk_size,
            )

        # Serial overflow: per chunk, copy → wait → compute → wait
        if n_overflow > 0:
            ko = self.k_ov_cpu
            vo = self.v_ov_cpu
            processed = 0
            while processed < n_overflow:
                start = processed
                end = min(processed + chunk_size, n_overflow)
                n = end - start
                buf_idx = (processed // chunk_size) % 2

                # Wait for buffer free, then H2D on copy stream.
                self._cs.wait_event(self._buf_free[buf_idx])
                sk, sv = self._scr[buf_idx]
                with torch.cuda.stream(self._cs):
                    sk[:n].copy_(ko[start:end], non_blocking=True)
                    sv[:n].copy_(vo[start:end], non_blocking=True)
                self._copy_done[buf_idx].record(stream=self._cs)

                # Wait for copy done, then compute on compute stream.
                self._wait_for_copy(self._copy_done[buf_idx])
                with torch.cuda.stream(self._xs):
                    co, cl = partial_attention(
                        self.query, sk[:n], sv[:n],
                        self.scale, self.num_q_per_kv,
                    )
                    out, lse = online_softmax_merge(out, lse, co, cl)
                self._buf_free[buf_idx].record(stream=self._xs)

                processed = end

        self._compute_done.record(stream=self._xs)
        torch.cuda.current_stream().wait_event(self._compute_done)

        return out.permute(1, 0, 2).reshape(cfg.tq, -1).clone()

    # ═══════════════════════════════════════════════════════════════
    # MODE 5 — Two-stream Async (full double-buffer overlap, P0.3)
    # ═══════════════════════════════════════════════════════════════

    @torch.no_grad()
    def mode_async_2s(self, k_gpu, v_gpu, n_overflow, chunk_size):
        cfg = self.cfg
        dev = k_gpu.device
        dt = k_gpu.dtype
        out, lse = self._make_accum(dev, dt, cfg.num_heads, cfg.tq, cfg.head_size)
        cs = self._cs
        xs = self._xs
        ko = self.k_ov_cpu
        vo = self.v_ov_cpu

        self._reset_stream_events()
        self._inputs_ready.record()

        # Prime: H2D overflow chunk 0 on copy stream.
        n_chunks = 0
        if n_overflow > 0:
            n0 = min(chunk_size, n_overflow)
            k0, v0 = self._scr[0]
            # The same benchmark object is invoked repeatedly.  Do not let
            # the next invocation's prime copy overwrite buffer 0 while the
            # previous invocation is still consuming it.
            cs.wait_event(self._buf_free[0])
            with torch.cuda.stream(cs):
                k0[:n0].copy_(ko[:n0], non_blocking=True)
                v0[:n0].copy_(vo[:n0], non_blocking=True)
            self._copy_done[0].record(stream=cs)
            n_chunks = (n_overflow + chunk_size - 1) // chunk_size

        # GPU KV on compute stream.
        xs.wait_event(self._inputs_ready)
        with torch.cuda.stream(xs):
            out, lse = self._process_gpu_kv_chunked(
                out, lse, k_gpu, v_gpu, chunk_size,
            )

        # Double-buffer pipeline.
        if n_overflow > 0:
            prev_n = n0
            for i in range(1, n_chunks):
                ov_start = i * chunk_size
                ov_end = min(ov_start + chunk_size, n_overflow)
                ni = ov_end - ov_start
                buf = i % 2

                cs.wait_event(self._buf_free[buf])
                kw, vw = self._scr[buf]
                with torch.cuda.stream(cs):
                    kw[:ni].copy_(ko[ov_start:ov_end], non_blocking=True)
                    vw[:ni].copy_(vo[ov_start:ov_end], non_blocking=True)
                self._copy_done[buf].record(stream=cs)

                prev_buf = 1 - buf
                self._wait_for_copy(self._copy_done[prev_buf])
                kr, vr = self._scr[prev_buf]
                with torch.cuda.stream(xs):
                    co, cl = partial_attention(
                        self.query, kr[:prev_n], vr[:prev_n],
                        self.scale, self.num_q_per_kv,
                    )
                    out, lse = online_softmax_merge(out, lse, co, cl)
                self._buf_free[prev_buf].record(stream=xs)
                prev_n = ni

            # Flush last chunk.
            last_buf = (n_chunks - 1) % 2
            n_last = min(chunk_size,
                         n_overflow - (n_chunks - 1) * chunk_size)
            self._wait_for_copy(self._copy_done[last_buf])
            kr, vr = self._scr[last_buf]
            with torch.cuda.stream(xs):
                co, cl = partial_attention(
                    self.query, kr[:n_last], vr[:n_last],
                    self.scale, self.num_q_per_kv,
                )
                out, lse = online_softmax_merge(out, lse, co, cl)

        self._compute_done.record(stream=xs)
        torch.cuda.current_stream().wait_event(self._compute_done)

        return out.permute(1, 0, 2).reshape(cfg.tq, -1).clone()

    # ═══════════════════════════════════════════════════════════════
    # MODE 6 — Minimal cross-layer first-chunk prefetch
    # ═══════════════════════════════════════════════════════════════

    @torch.no_grad()
    def mode_serial_2s_step(
        self, k_gpu, v_gpu, n_overflow, chunk_size, num_layers,
    ):
        """One decode step made of independent Serial-2S layers."""
        outputs = [
            self.mode_serial_2s(k_gpu, v_gpu, n_overflow, chunk_size)
            for _ in range(num_layers)
        ]
        return torch.stack(outputs)

    @torch.no_grad()
    def mode_async_2s_step(
        self, k_gpu, v_gpu, n_overflow, chunk_size, num_layers,
    ):
        """One decode step made of independent Async-2S layers."""
        outputs = [
            self.mode_async_2s(k_gpu, v_gpu, n_overflow, chunk_size)
            for _ in range(num_layers)
        ]
        return torch.stack(outputs)

    @torch.no_grad()
    def mode_cross_layer_prefetch(
        self, k_gpu, v_gpu, n_overflow, chunk_size, num_layers,
    ):
        """Prefetch only layer L+1 overflow chunk 0 during layer L compute.

        The first chunk uses dedicated layer-ping-pong storage.  Overflow
        chunks 1..N use the ordinary Serial-2S copy→wait→compute sequence.
        """
        if n_overflow <= 0:
            outputs = [
                self.mode_serial_2s(k_gpu, v_gpu, 0, chunk_size)
                for _ in range(num_layers)
            ]
            return torch.stack(outputs)

        cfg = self.cfg
        cs = self._cs
        xs = self._xs
        ko = self.k_ov_cpu
        vo = self.v_ov_cpu
        n0 = min(chunk_size, n_overflow)

        self._reset_stream_events()
        self._inputs_ready.record()
        xs.wait_event(self._inputs_ready)

        # Bootstrap layer 0's first overflow chunk.
        cs.wait_event(self._prefetch_free[0])
        pk0, pv0 = self._prefetch_scr[0]
        with torch.cuda.stream(cs):
            pk0[:n0].copy_(ko[:n0], non_blocking=True)
            pv0[:n0].copy_(vo[:n0], non_blocking=True)
        self._prefetch_done[0].record(stream=cs)

        outputs = []
        for layer in range(num_layers):
            out, lse = self._make_accum(
                k_gpu.device, k_gpu.dtype,
                cfg.num_heads, cfg.tq, cfg.head_size,
            )
            cur = layer % 2

            # Resident KV compute can overlap the incoming first chunk.
            with torch.cuda.stream(xs):
                out, lse = self._process_gpu_kv_chunked(
                    out, lse, k_gpu, v_gpu, chunk_size,
                )

            # Consume the already-prefetched first chunk.
            self._wait_for_copy(self._prefetch_done[cur])
            pkr, pvr = self._prefetch_scr[cur]
            with torch.cuda.stream(xs):
                co, cl = partial_attention(
                    self.query, pkr[:n0], pvr[:n0],
                    self.scale, self.num_q_per_kv,
                )
                out, lse = online_softmax_merge(out, lse, co, cl)
            self._prefetch_free[cur].record(stream=xs)

            # Queue exactly one chunk for the next layer.  It is put ahead of
            # this layer's remaining serial copies on the copy stream.
            if layer + 1 < num_layers:
                nxt = 1 - cur
                cs.wait_event(self._prefetch_free[nxt])
                pkw, pvw = self._prefetch_scr[nxt]
                with torch.cuda.stream(cs):
                    pkw[:n0].copy_(ko[:n0], non_blocking=True)
                    pvw[:n0].copy_(vo[:n0], non_blocking=True)
                self._prefetch_done[nxt].record(stream=cs)

            # Chunks 1..N retain Serial-2S behavior.
            processed = n0
            while processed < n_overflow:
                start = processed
                end = min(processed + chunk_size, n_overflow)
                n = end - start
                buf_idx = (processed // chunk_size) % 2

                cs.wait_event(self._buf_free[buf_idx])
                sk, sv = self._scr[buf_idx]
                with torch.cuda.stream(cs):
                    sk[:n].copy_(ko[start:end], non_blocking=True)
                    sv[:n].copy_(vo[start:end], non_blocking=True)
                self._copy_done[buf_idx].record(stream=cs)

                self._wait_for_copy(self._copy_done[buf_idx])
                with torch.cuda.stream(xs):
                    co, cl = partial_attention(
                        self.query, sk[:n], sv[:n],
                        self.scale, self.num_q_per_kv,
                    )
                    out, lse = online_softmax_merge(out, lse, co, cl)
                self._buf_free[buf_idx].record(stream=xs)
                processed = end

            with torch.cuda.stream(xs):
                outputs.append(
                    out.permute(1, 0, 2).reshape(cfg.tq, -1).clone()
                )

        self._compute_done.record(stream=xs)
        torch.cuda.current_stream().wait_event(self._compute_done)
        return torch.stack(outputs)

    # ── Timing ─────────────────────────────────────────────────────

    def _time_fn(self, fn, *args, **kwargs):
        N = self.cfg.num_iter
        W = self.cfg.num_warmup

        for _ in range(W):
            fn(*args, **kwargs)
        torch.cuda.synchronize()

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(N)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(N)]

        result = None
        for i in range(N):
            starts[i].record()
            result = fn(*args, **kwargs)
            ends[i].record()

        ends[-1].synchronize()
        times = [starts[i].elapsed_time(ends[i]) for i in range(N)]
        return result, times

    def measure_copy_wait(self, fn, *args, repeats=3):
        """Median device-side time spent stalled at copy-event waits."""
        totals = []
        for _ in range(repeats):
            self._copy_wait_pairs = []
            fn(*args)
            torch.cuda.synchronize()
            totals.append(sum(
                before.elapsed_time(after)
                for before, after in self._copy_wait_pairs
            ))
            self._copy_wait_pairs = None
        return float(statistics.median(totals))

    @staticmethod
    def _stats(ms_list):
        s = sorted(ms_list)
        n = len(s)
        return (
            float(s[n // 2]),           # median
            float(sum(s) / n),           # mean
            float(s[0]),                 # min
            float(s[-1]),                # max
            float(statistics.pstdev(s)),  # std
        )

    # ── Correctness ────────────────────────────────────────────────

    def check_correctness(self, n_overflow, chunk_size):
        """Verify all 5 modes produce identical results (fp16-compatible)."""
        k_gpu = self.k_gpu
        v_gpu = self.v_gpu
        k_full = torch.cat(
            [k_gpu, self.k_ov_cpu[:n_overflow].cuda()], dim=0)
        v_full = torch.cat(
            [v_gpu, self.v_ov_cpu[:n_overflow].cuda()], dim=0)

        results = dict(
            native=self.mode_native(k_full, v_full),
            gpu_chunked=self.mode_gpu_chunked(k_full, v_full, chunk_size),
            sync=self.mode_sync(k_gpu, v_gpu, n_overflow, chunk_size),
            serial_2s=self.mode_serial_2s(k_gpu, v_gpu, n_overflow, chunk_size),
            async_2s=self.mode_async_2s(k_gpu, v_gpu, n_overflow, chunk_size),
        )

        ref = results["native"]
        errors = {}
        for name, val in results.items():
            if name == "native":
                continue
            err = (ref - val).abs().max().item()
            errors[name] = err

        threshold = self.cfg.correctness_threshold
        bad = {k: v for k, v in errors.items() if v > threshold}
        return errors, bad

    def check_cross_layer_correctness(
        self, n_overflow, chunk_size, num_layers,
    ):
        """Compare attention outputs and projected logits for step modes."""
        args = (self.k_gpu, self.v_gpu, n_overflow, chunk_size, num_layers)
        results = {
            "serial_2s": self.mode_serial_2s_step(*args),
            "async_2s": self.mode_async_2s_step(*args),
            "xl_prefetch": self.mode_cross_layer_prefetch(*args),
        }
        torch.cuda.synchronize()
        ref = results["serial_2s"]
        output_errors = {
            name: (ref - value).abs().max().item()
            for name, value in results.items()
            if name != "serial_2s"
        }
        ref_logits = ref[-1].float() @ self._logit_proj
        logit_errors = {}
        argmax_equal = {}
        for name, value in results.items():
            if name == "serial_2s":
                continue
            logits = value[-1].float() @ self._logit_proj
            logit_errors[name] = (ref_logits - logits).abs().max().item()
            argmax_equal[name] = bool(torch.equal(
                ref_logits.argmax(dim=-1), logits.argmax(dim=-1),
            ))
        return output_errors, logit_errors, argmax_equal

    def run_cross_layer_matrix_point(
        self, n_overflow, chunk_size, num_layers,
    ):
        """Time the three requested step modes and collect wait telemetry."""
        self._ensure_chunk_scratch(chunk_size)
        args = (self.k_gpu, self.v_gpu, n_overflow, chunk_size, num_layers)
        modes = {
            "serial_2s": self.mode_serial_2s_step,
            "async_2s": self.mode_async_2s_step,
            "xl_prefetch": self.mode_cross_layer_prefetch,
        }
        output_errors, logit_errors, argmax_equal = (
            self.check_cross_layer_correctness(
                n_overflow, chunk_size, num_layers,
            )
        )
        timings = {}
        waits = {}
        for name, fn in modes.items():
            _, samples = self._time_fn(fn, *args)
            timings[name] = self._stats(samples)
            waits[name] = self.measure_copy_wait(fn, *args)
        return {
            "timings": timings,
            "copy_wait_ms": waits,
            "output_errors": output_errors,
            "logit_errors": logit_errors,
            "argmax_equal": argmax_equal,
        }

    # ── Run one config ─────────────────────────────────────────────

    def run_five(self, n_overflow, chunk_size, label=""):
        """Run all 5 modes; return dict of timing stats + decomposition."""
        self._ensure_chunk_scratch(chunk_size)
        k_gpu = self.k_gpu
        v_gpu = self.v_gpu
        k_full = torch.cat(
            [k_gpu, self.k_ov_cpu[:n_overflow].cuda()], dim=0)
        v_full = torch.cat(
            [v_gpu, self.v_ov_cpu[:n_overflow].cuda()], dim=0)

        # Correctness.
        errors, bad = self.check_correctness(n_overflow, chunk_size)
        if bad:
            for name, err in bad.items():
                print(f"  ⚠  {name}: err={err:.2e}", file=sys.stderr)

        # Timing.
        _, t_native = self._time_fn(self.mode_native, k_full, v_full)
        _, t_gpu_chunked = self._time_fn(
            self.mode_gpu_chunked, k_full, v_full, chunk_size)
        _, t_sync = self._time_fn(
            self.mode_sync, k_gpu, v_gpu, n_overflow, chunk_size)
        _, t_serial = self._time_fn(
            self.mode_serial_2s, k_gpu, v_gpu, n_overflow, chunk_size)
        _, t_async = self._time_fn(
            self.mode_async_2s, k_gpu, v_gpu, n_overflow, chunk_size)

        s = self._stats
        med = lambda x: s(x)[0]

        # Decomposition.
        d_chunk = med(t_gpu_chunked) - med(t_native)
        d_h2d = med(t_sync) - med(t_gpu_chunked)
        d_event = med(t_serial) - med(t_sync)
        d_overlap = med(t_async) - med(t_serial)

        return dict(
            label=label,
            n_overflow=n_overflow,
            chunk_size=chunk_size,
            native=s(t_native),
            gpu_chunked=s(t_gpu_chunked),
            sync=s(t_sync),
            serial_2s=s(t_serial),
            async_2s=s(t_async),
            d_chunk=d_chunk,
            d_h2d=d_h2d,
            d_event=d_event,
            d_overlap=d_overlap,
            sync_vs_async=med(t_sync) / med(t_async) if med(t_async) > 0 else 0,
            errors=errors,
        )

    # ── Profiler ──────────────────────────────────────────────────

    @contextmanager
    def _profiler(self, name="streaming_attention"):
        """PyTorch profiler context — use for a single iteration."""
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
            with_stack=True,
            with_flops=True,
        ) as prof:
            yield prof
        print(prof.key_averages().table(
            sort_by="cuda_time_total", row_limit=30))


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

SEP = "─" * 100


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Streaming attention benchmark (P0.5).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Sweep type.
    p.add_argument("--sweep", choices=["chunks", "overflow", "resident", "tq"],
                   default="overflow",
                   help="Sweep dimension (default: overflow)")

    # Sweep parameters.
    p.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p.add_argument("--chunk-sizes", type=int, nargs="*",
                   default=[256, 512, 1024, 2048])
    p.add_argument("--overflow-chunks", type=int, nargs="*",
                   default=[1, 2, 4, 8, 16])
    p.add_argument("--overflow-tokens", type=int, default=4096)
    p.add_argument("--gpu-tokens", type=int, default=512)
    p.add_argument("--gpu-tokens-list", type=int, nargs="*",
                   default=[128, 256, 512, 1024])
    p.add_argument("--tq", type=int, default=1)
    p.add_argument("--tq-values", type=int, nargs="*",
                   default=[1, 2, 4, 8])

    # Misc.
    p.add_argument("--num-warmup", type=int, default=20)
    p.add_argument("--num-iter", type=int, default=30)
    p.add_argument("--num-layers", type=int, default=24)
    p.add_argument("--correctness-regression", action="store_true")
    p.add_argument("--cross-layer-matrix", action="store_true",
                   help="Run Serial-2S/Async-2S/first-chunk-prefetch matrix")
    p.add_argument("--matrix-chunks", type=int, nargs="*",
                   default=[1, 2, 4, 8])
    p.add_argument("--matrix-tq-values", type=int, nargs="*",
                   default=[1, 32, 64, 128])
    p.add_argument("--profile", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def _print_row(r):
    s = r
    d_chunk = s['d_chunk']
    d_h2d = s['d_h2d']
    d_event = s['d_event']
    d_overlap = s['d_overlap']
    sa = s['sync_vs_async']
    arrow = "▲" if sa > 1.03 else ("▼" if sa < 0.97 else "≈")

    print(
        f"  {s['label']:32s} "
        f"N={s['native'][0]:7.3f} "
        f"GC={s['gpu_chunked'][0]:7.3f} "
        f"Sy={s['sync'][0]:7.3f} "
        f"S2={s['serial_2s'][0]:7.3f} "
        f"A2={s['async_2s'][0]:7.3f}  "
        f"|ΔC={d_chunk:+6.3f} ΔH={d_h2d:+6.3f} ΔE={d_event:+6.3f} ΔO={d_overlap:+6.3f}"
        f"  S/A={sa:.2f}x {arrow}",
    )


def main():
    args = parse_args()
    cfg = BenchConfig(
        chunk_size=args.chunk_size,
        overflow_tokens=args.overflow_tokens,
        gpu_tokens=args.gpu_tokens,
        tq=args.tq,
        num_layers=args.num_layers,
        num_warmup=args.num_warmup,
        num_iter=args.num_iter,
        seed=args.seed,
    )

    bm = StreamingBenchmark(cfg)

    # ── Minimal cross-layer first-chunk prefetch matrix ──────────

    if args.cross_layer_matrix:
        print("Cross-layer first-chunk prefetch matrix")
        print(f"  layers={cfg.num_layers}  chunk_size={cfg.chunk_size}"
              f"  GPU KV={cfg.gpu_tokens}  {cfg.dtype}")
        print(f"  warmup={cfg.num_warmup}  iter={cfg.num_iter}")
        print(SEP)
        print(
            f"  {'chunks':>6s} {'Tq':>4s} "
            f"{'Serial ms':>10s} {'Async ms':>10s} {'XL-pref ms':>10s} "
            f"{'wait S':>9s} {'wait A':>9s} {'wait XL':>9s} "
            f"{'XL/S':>7s} {'correct':>9s}"
        )
        print("  " + "─" * 104)

        all_ok = True
        for nc in args.matrix_chunks:
            n_ov = nc * cfg.chunk_size
            for tq in args.matrix_tq_values:
                cfg.tq = tq
                bm.query = torch.randn(
                    tq, cfg.num_heads, cfg.head_size,
                    device=bm.device, dtype=bm.dtype,
                )
                r = bm.run_cross_layer_matrix_point(
                    n_ov, cfg.chunk_size, cfg.num_layers,
                )
                tm = r["timings"]
                wt = r["copy_wait_ms"]
                correct = (
                    max(r["output_errors"].values(), default=0.0)
                    <= cfg.correctness_threshold
                    and max(r["logit_errors"].values(), default=0.0)
                    <= cfg.correctness_threshold
                    and all(r["argmax_equal"].values())
                )
                all_ok &= correct
                ratio = (
                    tm["xl_prefetch"][0] / tm["serial_2s"][0]
                    if tm["serial_2s"][0] > 0 else float("nan")
                )
                print(
                    f"  {nc:6d} {tq:4d} "
                    f"{tm['serial_2s'][0]:10.3f} "
                    f"{tm['async_2s'][0]:10.3f} "
                    f"{tm['xl_prefetch'][0]:10.3f} "
                    f"{wt['serial_2s']:9.3f} "
                    f"{wt['async_2s']:9.3f} "
                    f"{wt['xl_prefetch']:9.3f} "
                    f"{ratio:7.3f} "
                    f"{'OK' if correct else 'FAIL':>9s}"
                )
                if not correct:
                    print(
                        f"    output={r['output_errors']} "
                        f"logits={r['logit_errors']} "
                        f"argmax={r['argmax_equal']}",
                        file=sys.stderr,
                    )

        print("  " + "─" * 104)
        print("  RESULT:", "ALL PASSED" if all_ok else "FAILURES DETECTED")
        return

    # ── Step 1: Correctness regression ───────────────────────────

    if args.correctness_regression:
        print("Correctness Regression")
        print(f"  Tq={cfg.tq}  H={cfg.num_heads}  KV={cfg.num_kv_heads}"
              f"  hd={cfg.head_size}  {cfg.dtype}")
        print(f"  GPU KV={cfg.gpu_tokens}  chunk_size={cfg.chunk_size}")
        print(f"  threshold={cfg.correctness_threshold}")
        print(SEP)

        all_ok = True
        for nc in [0, 1, 2, 3, 4, 8, 16]:
            n = nc * cfg.chunk_size
            for rep in range(3):
                torch.manual_seed(cfg.seed + rep)
                errors, bad = bm.check_correctness(n, cfg.chunk_size)
                status = "OK" if not bad else f"FAIL {bad}"
                if bad:
                    all_ok = False
                err_str = " ".join(
                    f"{k}={v:.1e}" for k, v in errors.items())
                print(f"  rep={rep}  {nc:2d} chunks ({n:5d} tokens)  "
                      f"{status:10s}  {err_str}")

        print(SEP)
        print("  RESULT:", "ALL PASSED" if all_ok else "FAILURES DETECTED")
        return

    # ── Step 4: Profiler ──────────────────────────────────────────

    if args.profile:
        k_gpu = bm.k_gpu
        v_gpu = bm.v_gpu
        n_ov = cfg.overflow_tokens
        k_full = torch.cat(
            [k_gpu, bm.k_ov_cpu[:n_ov].cuda()], dim=0)
        v_full = torch.cat(
            [v_gpu, bm.v_ov_cpu[:n_ov].cuda()], dim=0)

        print("Profiling sync...")
        with bm._profiler("sync"):
            bm.mode_sync(k_gpu, v_gpu, n_ov, cfg.chunk_size)

        print("\nProfiling async...")
        with bm._profiler("async"):
            bm.mode_async_2s(k_gpu, v_gpu, n_ov, cfg.chunk_size)
        return

    # ── Sweep ─────────────────────────────────────────────────────

    sweep = args.sweep
    if sweep == "chunks":
        configs = [
            (cfg.overflow_tokens, cs, f"chunk={cs}")
            for cs in args.chunk_sizes
        ]
        title = (f"Chunk-size sweep — overflow={cfg.overflow_tokens}"
                 f"  Tq={cfg.tq}  GPU KV={cfg.gpu_tokens}")
    elif sweep == "overflow":
        configs = [
            (nc * cfg.chunk_size, cfg.chunk_size,
             f"{nc:2d} chunks ({nc * cfg.chunk_size:5d} tokens)")
            for nc in args.overflow_chunks
        ]
        title = (f"Overflow sweep — chunk_size={cfg.chunk_size}"
                 f"  Tq={cfg.tq}  GPU KV={cfg.gpu_tokens}")
    elif sweep == "resident":
        configs = [
            (cfg.overflow_tokens, cfg.chunk_size,
             f"GPU KV={gt}")
            for gt in args.gpu_tokens_list
        ]
        # Need to re-alloc GPU KV for each resident size.
        title = (f"Resident sweep — overflow={cfg.overflow_tokens}"
                 f"  chunk={cfg.chunk_size}  Tq={cfg.tq}")
    elif sweep == "tq":
        configs = [
            (cfg.overflow_tokens, cfg.chunk_size, f"Tq={tqv}")
            for tqv in args.tq_values
        ]
        title = (f"Tq sweep — overflow={cfg.overflow_tokens}"
                 f"  chunk={cfg.chunk_size}  GPU KV={cfg.gpu_tokens}")

    print()
    print(f"  {title}")
    print(f"  H={cfg.num_heads}  KV={cfg.num_kv_heads}  hd={cfg.head_size}"
          f"  {cfg.dtype}  GQA={cfg.num_heads // cfg.num_kv_heads}")
    print(f"  warmup={cfg.num_warmup}  iter={cfg.num_iter}")
    print(SEP)

    hdr = (f"  {'Config':32s} {'Native':>7s} {'ChunkG':>7s} "
           f"{'Sync':>7s} {'Ser2S':>7s} {'Async':>7s}  "
           f"{'ΔChunk':>7s} {'ΔH2D':>7s} {'ΔEvent':>7s} {'ΔOvrlp':>7s}"
           f"  {'S/A':>6s}")
    print(hdr)
    print("  " + "─" * 130)

    results = []
    for n_ov, cs, label in configs:
        if sweep == "resident":
            # Rebuild with new GPU KV size.
            gt = int(label.split("=")[1])
            # Mutate bm's GPU KV tensors (same ref — just re-generate).
            bm.k_gpu = torch.randn(
                gt, cfg.num_kv_heads, cfg.head_size,
                device=bm.device, dtype=bm.dtype)
            bm.v_gpu = torch.randn(
                gt, cfg.num_kv_heads, cfg.head_size,
                device=bm.device, dtype=bm.dtype)
        elif sweep == "tq":
            tqv = int(label.split("=")[1])
            bm.query = torch.randn(
                tqv, cfg.num_heads, cfg.head_size,
                device=bm.device, dtype=bm.dtype)
            cfg.tq = tqv

        r = bm.run_five(n_ov, cs, label=label)
        results.append(r)
        _print_row(r)

    print("  " + "─" * 130)

    # Summary.
    valid = [r for r in results if r["n_overflow"] > 0]
    if valid:
        best_sa = max(valid, key=lambda r: r["sync_vs_async"])
        worst_sa = min(valid, key=lambda r: r["sync_vs_async"])
        print(f"  Sync/Async range: {worst_sa['sync_vs_async']:.2f}x"
              f" – {best_sa['sync_vs_async']:.2f}x")
        print(f"  Δ_overlap range: "
              f"{min(r['d_overlap'] for r in valid):+.3f} ms"
              f" – {max(r['d_overlap'] for r in valid):+.3f} ms"
              f"  (negative = async overlap gain)")

    print()


if __name__ == "__main__":
    main()
