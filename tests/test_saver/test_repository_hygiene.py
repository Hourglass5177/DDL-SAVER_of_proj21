from scripts.check_repository_hygiene import hygiene_violations, tracked_paths


def test_current_tracked_tree_has_no_hygiene_violations():
    assert hygiene_violations(tracked_paths()) == []


def test_hygiene_rule_families_reject_exact_and_prefix_but_keep_placeholders():
    assert hygiene_violations(
        [
            "AGENTS.md",
            "experiments/results/run/result.json",
            "tmp/run/server.log",
            "experiments/results/.gitkeep",
            "src/integration/vllm/offloading/spec.py",
        ]
    ) == [
        "AGENTS.md",
        "experiments/results/run/result.json",
        "tmp/run/server.log",
    ]
