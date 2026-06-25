import torch

from src.saver.dataplane.gpu_copy import PerLayerCopyAdapter, PinnedStreamCopyAdapter


def test_pinned_stream_copy_adapter_falls_back_on_cpu_and_converts_dtype():
    adapter = PinnedStreamCopyAdapter()
    kv_cache = torch.zeros(2, 2, dtype=torch.float32)
    source = torch.ones(2, dtype=torch.float16)

    assert adapter.copy_batch([(kv_cache, 1, source)]) == 1
    adapter.wait()

    assert kv_cache[0].sum().item() == 0.0
    assert torch.equal(kv_cache[1], torch.ones(2, dtype=torch.float32))


def test_per_layer_copy_adapter_converts_dtype_and_device():
    adapter = PerLayerCopyAdapter()
    kv_cache = torch.zeros(1, 2, dtype=torch.float32)
    source = torch.ones(2, dtype=torch.float16)

    assert adapter.copy_one(kv_cache, 0, source)

    assert torch.equal(kv_cache[0], torch.ones(2, dtype=torch.float32))
