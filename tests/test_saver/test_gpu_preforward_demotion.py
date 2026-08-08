"""Focused tests for native-order pre-forward GPU to CPU demotion."""

from __future__ import annotations

from types import SimpleNamespace

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.v1.core.block_pool import BlockPool

from src.integration.vllm.offloading.connector import (
    SAVEROffloadingConnector,
    _PreforwardPending,
)
from src.integration.vllm.offloading.policy import (
    SAVERGPUAPCHook,
    SAVERPolicyCoordinator,
)


def _key(seed: int) -> bytes:
    return bytes([seed]) * 16 + (0).to_bytes(4, "big")


class _NativeHook:
    admission_enabled = False

    def __init__(self) -> None:
        self.prepared = []
        self.closed = []

    def prepare_native_victims(
        self, request_id, candidates, native, *, eligible
    ):
        self.prepared.append(
            (request_id, tuple(candidates), tuple(native), eligible)
        )
        return "native-token"

    def close_native_victims(self, request_id, token, selected, applied):
        self.closed.append(
            (request_id, token, tuple(selected), tuple(applied))
        )


def _cached_pool(hook=None):
    pool = BlockPool(num_gpu_blocks=6, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(4)
    for block, key in zip(blocks[:3], (_key(1), _key(2), _key(3))):
        block.block_hash = key
        pool.cached_block_hash_to_block.insert(key, block)
    pool.free_blocks(blocks, prepend=True)
    pool.set_gpu_apc_hook(hook)
    return pool


def test_hook_on_and_off_preserve_native_block_id_order() -> None:
    native_pool = _cached_pool()
    hooked = _NativeHook()
    hooked_pool = _cached_pool(hooked)

    native_ids = [block.block_id for block in native_pool.get_new_blocks(3)]
    hooked_ids = [
        block.block_id for block in hooked_pool.get_new_blocks(3, "owner")
    ]

    assert hooked_ids == native_ids
    candidates = hooked.prepared[0][1]
    selected = hooked.prepared[0][2]
    assert tuple(handle for handle, _block_id, _key_value in candidates) == (0, 1, 2)
    assert candidates[0][1] != candidates[0][0]
    assert selected == candidates
    assert hooked.closed[0][3] == candidates


def test_counterfactual_handle_and_dma_block_id_stay_separate(monkeypatch) -> None:
    coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="chain")
    high = _key(8)
    observed = {}

    def high_value(candidates, native, request_id):
        observed["counterfactual"] = (tuple(candidates), tuple(native), request_id)
        return (high,)

    monkeypatch.setattr(
        coordinator, "gpu_preforward_high_value_keys", high_value
    )

    class DemotionManager:
        def prepare_gpu_demotion(self, block_id, key, request_id):
            observed["dma"] = (block_id, key, request_id)
            return SimpleNamespace(key=key)

        def close_gpu_demotions(self, prepared, applied):
            observed["close"] = (tuple(prepared), tuple(applied))
            return len(prepared)

    hook = SAVERGPUAPCHook(coordinator, DemotionManager())
    token = hook.prepare_native_victims(
        "owner",
        ((0, 91, high), (1, 37, _key(9))),
        ((0, 91, high),),
        eligible=True,
    )
    assert "dma" not in observed
    hook.close_native_victims(
        "owner", token, ((0, 91, high),), ((0, 91, high),)
    )

    assert observed["counterfactual"] == (
        ((0, high), (1, _key(9))),
        ((0, high),),
        "owner",
    )
    assert observed["dma"] == (91, high, "owner")
    assert observed["close"][0][0].key == high
    assert observed["close"][1] == ((91, high),)


def test_counterfactual_compares_window_handle_not_physical_block_id() -> None:
    coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="chain")
    coordinator._chain_generations["owner"] = 7
    coordinator.gpu_eviction_engine = SimpleNamespace(
        preflight_lru_fallback_reason=lambda **_kwargs: None,
        select_victims=lambda *_args, **_kwargs: SimpleNamespace(
            lru_fallback=False,
            physical_keys=(1,),
        ),
    )
    high, low = _key(12), _key(13)

    selected = coordinator.gpu_preforward_high_value_keys(
        ((0, high), (1, low)),
        ((0, high),),
        "owner",
    )

    assert selected == (high,)


def test_fallback_counterfactual_does_not_prepare_demotion(monkeypatch) -> None:
    coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="chain")
    monkeypatch.setattr(
        coordinator, "gpu_preforward_high_value_keys", lambda *_args: ()
    )
    manager = SimpleNamespace(
        prepare_gpu_demotion=lambda *_args: (_ for _ in ()).throw(
            AssertionError("fallback must keep native eviction only")
        )
    )

    token = SAVERGPUAPCHook(coordinator, manager).prepare_native_victims(
        "owner",
        ((0, 44, _key(10)),),
        ((0, 44, _key(10)),),
        eligible=True,
    )

    assert token.intents == ()


def test_selected_but_not_applied_victim_does_not_touch_cpu(monkeypatch) -> None:
    coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="chain")
    victim = _key(14)
    monkeypatch.setattr(
        coordinator,
        "gpu_preforward_high_value_keys",
        lambda *_args: (victim,),
    )
    prepared = []
    manager = SimpleNamespace(
        prepare_gpu_demotion=lambda *args: prepared.append(args),
        close_gpu_demotions=lambda *_args: 0,
    )
    hook = SAVERGPUAPCHook(coordinator, manager)

    token = hook.prepare_native_victims(
        "owner",
        ((0, 51, victim),),
        ((0, 51, victim),),
        eligible=True,
    )
    hook.close_native_victims(
        "owner", token, ((0, 51, victim),), ()
    )

    assert prepared == []


def test_structural_fallback_closes_gpu_state_without_training_ghost() -> None:
    coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="chain")
    victim = _key(15)
    coordinator.begin_request("large-owner")
    coordinator.mark_gpu_resident(victim, True)
    hook = SAVERGPUAPCHook(coordinator)

    token = hook.prepare_native_victims(
        "large-owner",
        (),
        ((-1, 77, victim),),
        eligible=False,
    )
    hook.close_native_victims(
        "large-owner",
        token,
        ((-1, 77, victim),),
        ((-1, 77, victim),),
    )

    assert coordinator.snapshot(victim).gpu_resident is False
    assert coordinator.gpu_eviction_engine is not None
    assert coordinator.gpu_eviction_engine.state_summary()["ghost"]["count"] == 0


def test_preforward_metadata_defaults_do_not_change_normal_jobs() -> None:
    metadata = OffloadingConnectorMetadata(load_jobs={}, store_jobs={})
    assert metadata.preforward_store_jobs == {}
    assert metadata.jobs_to_flush is None


def test_worker_submits_and_waits_preforward_jobs_before_forward() -> None:
    calls = []

    class Worker:
        def transfer_async(self, job_id, transfer_spec):
            calls.append(("transfer", job_id, transfer_spec))
            return True

        def wait(self, job_ids):
            calls.append(("wait", set(job_ids)))

    worker = object.__new__(OffloadingConnectorWorker)
    worker.worker = Worker()
    worker._unsubmitted_store_jobs = []
    metadata = OffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={},
        preforward_store_jobs={
            -1: TransferJob("__saver_gpu_demotion__", ("gpu", "cpu"))
        },
    )

    worker.handle_preemptions(metadata)

    assert calls == [
        ("transfer", -1, ("gpu", "cpu")),
        ("wait", {-1}),
    ]


def test_connector_counts_preforward_completion_across_workers(monkeypatch) -> None:
    completed = []
    connector = object.__new__(SAVEROffloadingConnector)
    connector.connector_scheduler = SimpleNamespace(
        manager=SimpleNamespace(
            complete_gpu_demotion=lambda keys, success: completed.append(
                (tuple(keys), success)
            )
        )
    )
    connector._preforward_pending = {
        -1: _PreforwardPending((_key(11),), pending_count=2)
    }
    monkeypatch.setattr(
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector."
        "OffloadingConnector.update_connector_output",
        lambda _self, _output: None,
    )

    first = SimpleNamespace(
        kv_connector_worker_meta=OffloadingWorkerMetadata({-1: 1})
    )
    connector.update_connector_output(first)
    assert completed == []
    assert first.kv_connector_worker_meta.completed_jobs == {}

    second = SimpleNamespace(
        kv_connector_worker_meta=OffloadingWorkerMetadata({-1: 1})
    )
    connector.update_connector_output(second)
    assert completed == [((_key(11),), True)]
    assert connector._preforward_pending == {}
