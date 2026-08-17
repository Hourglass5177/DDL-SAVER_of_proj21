from src.integration.vllm.offloading import spec as spec_module


def test_saver_worker_region_disables_eager_population(monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    class FakeRegion:
        def __init__(self, **kwargs: object) -> None:
            calls.append(kwargs)

    monkeypatch.setattr(spec_module, "SharedOffloadRegion", FakeRegion)

    region = spec_module._create_saver_mmap_region(
        instance_id="failed-worker-path",
        num_blocks=192,
        rank=0,
        kv_bytes_per_block=2_359_296,
        cpu_page_size=2_359_296,
    )

    assert isinstance(region, FakeRegion)
    assert calls == [
        {
            "instance_id": "failed-worker-path",
            "num_blocks": 192,
            "rank": 0,
            "kv_bytes_per_block": 2_359_296,
            "cpu_page_size": 2_359_296,
            "populate_write": False,
        }
    ]
