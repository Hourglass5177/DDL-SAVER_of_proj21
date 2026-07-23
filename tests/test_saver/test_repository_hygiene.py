from scripts.check_repository_hygiene import hygiene_violations, tracked_paths


def test_hygiene_rejects_generated_and_local_only_paths():
    assert hygiene_violations(
        [
            "AGENTS.md",
            "experiments/final_result/result.json",
            "experiments/results/run/result.json",
            "experiments/run_ablation.py",
            "src/events/__init__.py",
            "src/runtime/saver_pressure_bench.py",
            "src/saver/lmcache_plugin/backend.py",
            "tmp/run/server.log",
        ]
    ) == [
        "AGENTS.md",
        "experiments/final_result/result.json",
        "experiments/results/run/result.json",
        "experiments/run_ablation.py",
        "src/events/__init__.py",
        "src/runtime/saver_pressure_bench.py",
        "src/saver/lmcache_plugin/backend.py",
        "tmp/run/server.log",
    ]


def test_hygiene_keeps_result_placeholder_and_active_sources():
    assert hygiene_violations(
        [
            "experiments/results/.gitkeep",
            "src/integration/vllm/offloading/spec.py",
            "tests/test_saver/test_offloading_policy.py",
        ]
    ) == []


def test_current_tracked_tree_has_no_hygiene_violations():
    assert hygiene_violations(tracked_paths()) == []
