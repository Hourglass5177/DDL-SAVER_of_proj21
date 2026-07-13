"""Background-thread KV payload saver for SAVERConnector.

Offloads ``torch.save``, manifest updates and tier-storage writes to a
dedicated thread-pool so they do not block the attention forward pass.
The GPU→CPU ``detach().cpu().contiguous()`` transfer stays synchronous
(the tensor must be materialised before handing off), but everything
after that is fire-and-forget.

Usage in ``SAVERConnector.save_kv_layer``::

    from src.integration.vllm.async_saver import AsyncSaver
    saver = AsyncSaver(max_workers=2)
    saver.submit(block_tensor, storage_key_base, layer_name, payload_store, storage, ...)
    # ... at end of forward ...
    saver.wait_all()
"""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor, wait
from collections.abc import Callable

logger = logging.getLogger(__name__)


class AsyncSaver:
    """Fire-and-forget KV block persistence with a background thread pool."""

    def __init__(self, max_workers: int = 2, max_pending: int = 64):
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="saver-async",
        )
        self._futures: list[Future] = []
        self._max_pending = max_pending

    def submit_batch(
        self,
        entries: list[
            tuple[
                "torch.Tensor",   # block_tensor (already .cpu().contiguous())
                str,               # storage_key_base
                str,               # layer_name
                "FilePayloadStore", # payload_store
                "TieredStorageManager", # storage
                int,               # token_start
                "Callable[[str, str, int], None] | None",  # on_success
            ]
        ],
    ) -> None:
        """Enqueue multiple (block, layer) pairs at once."""
        for entry in entries:
            if len(self._futures) >= self._max_pending:
                self._drain_completed()
                if len(self._futures) >= self._max_pending:
                    logger.warning(
                        "AsyncSaver: pool full during batch — blocking"
                    )
                    self.wait_all()
            block_tensor, skb, ln, ps, st, ts, cb = entry
            fut = self._executor.submit(
                _persist_one_block,
                block_tensor, skb, ln, ps, st, ts, cb,
            )
            self._futures.append(fut)

    def submit(
        self,
        block_tensor: "torch.Tensor",          # already .cpu().contiguous()
        storage_key_base: str,
        layer_name: str,
        payload_store: "FilePayloadStore",
        storage: "TieredStorageManager",
        token_start: int,
        on_success: Callable[[str, str, int], None] | None = None,
    ) -> None:
        """Enqueue one (block, layer) pair for background persistence."""
        if len(self._futures) >= self._max_pending:
            drained = self._drain_completed()
            if len(self._futures) >= self._max_pending:
                logger.warning(
                    "AsyncSaver: pool full (%d pending) after draining %d — blocking",
                    len(self._futures), drained,
                )
                self.wait_all()
        fut = self._executor.submit(
            _persist_one_block,
            block_tensor,
            storage_key_base,
            layer_name,
            payload_store,
            storage,
            token_start,
            on_success,
        )
        self._futures.append(fut)

    def wait_all(self) -> int:
        """Block until all submitted saves complete.  Returns count."""
        if not self._futures:
            return 0
        done, not_done = wait(self._futures)
        count = 0
        for f in done:
            try:
                if f.result():
                    count += 1
            except Exception:
                logger.debug("Async persist future failed", exc_info=True)
        self._futures.clear()
        return count

    def pending_count(self) -> int:
        return sum(1 for f in self._futures if not f.done())

    def _drain_completed(self) -> int:
        """Remove and count completed futures without blocking."""
        count = 0
        remaining: list[Future] = []
        for f in self._futures:
            if f.done():
                try:
                    if f.result():
                        count += 1
                except Exception:
                    logger.debug("Async persist future failed", exc_info=True)
            else:
                remaining.append(f)
        self._futures = remaining
        return count

    def is_full(self) -> bool:
        return len(self._futures) >= self._max_pending

    def available_slots(self) -> int:
        return max(0, self._max_pending - len(self._futures))

    def shutdown(self, *, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)
        self._futures.clear()


def _persist_one_block(
    block_tensor: "torch.Tensor",
    storage_key_base: str,
    layer_name: str,
    payload_store: "FilePayloadStore",
    storage: "TieredStorageManager",
    token_start: int,
    on_success: Callable[[str, str, int], None] | None,
) -> bool:
    """Persist one (block, layer) KV tensor.  Runs in background thread."""
    ok = False
    try:
        storage_key = f"{storage_key_base}|{layer_name}"
        payload = _serialize_kv_block(layer_name, block_tensor)
        if not payload:
            return False

        from src.saver.storage.base import Tier

        # V2's tensor store is the sole CPU payload owner. It serializes only
        # when a complete logical block is handed to SSD. V1 keeps the legacy
        # CPU tier mirror because its file payload path still depends on it.
        if not hasattr(type(payload_store), "stats"):
            if storage.register_block(storage_key, len(payload), preferred_tier=Tier.CPU):
                storage.write_payload(storage_key, payload)

        # File payload store (critical — this is the load-path data)
        ok = payload_store.save_block_layer(storage_key_base, layer_name, block_tensor)
        if ok:
            try:
                from src.saver.telemetry.metrics_collector import SAVERMetrics
                SAVERMetrics.record_save(storage_key_base, layer_name, len(payload))
            except Exception:
                pass
        return ok
    except Exception:
        logger.debug("Async persist failed: %s|%s", storage_key_base, layer_name, exc_info=True)
        return False
    finally:
        # Callback runs regardless (after ok check) to avoid conflating
        # callback errors with persistence failures
        if ok and on_success is not None:
            try:
                on_success(storage_key_base, layer_name, int(token_start))
            except Exception:
                logger.debug("on_success callback failed", exc_info=True)


def _serialize_kv_block(layer_name: str, block_tensor: "torch.Tensor") -> bytes:
    """Same logic as SAVERConnector._serialize_kv_block (lives here to
    avoid coupling the background thread to the connector object)."""
    import torch

    try:
        header = f"{layer_name}|{block_tensor.dtype}|{tuple(block_tensor.shape)}\n".encode()
        try:
            body = block_tensor.numpy().tobytes()
        except TypeError:
            body = block_tensor.view(torch.uint8).numpy().tobytes()
        return header + body
    except (ValueError, RuntimeError, TypeError) as exc:
        logger.debug("Serialize failed for %s: %s", layer_name, exc)
        return b""
