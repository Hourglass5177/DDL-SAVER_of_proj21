from scripts.check_module_boundaries import (
    ALLOWED_IMPORTS,
    AllowedImport,
    boundary_violations,
    dynamic_boundary_modules,
    imported_modules,
    repository_boundary_violations,
)


def test_current_active_tree_obeys_module_boundaries():
    assert repository_boundary_violations() == []


def test_representative_forbidden_imports_are_rejected():
    violations = boundary_violations(
        {
            "src/integration/vllm/offloading/spec.py": (
                "from src.integration.vllm.connector_v2 import SAVERConnectorV2\n"
                "from src.saver.compression import quantize\n"
            ),
            "src/saver/runtime/policy_engine.py": (
                "from src.integration.vllm.offloading.spec import SAVEROffloadingSpec\n"
            ),
            "experiments/run_native_data_gates.py": (
                "import src.saver.runtime.catalog\n"
            ),
        }
    )

    assert {(violation.source, violation.rule, violation.target) for violation in violations} == {
        (
            "src/integration/vllm/offloading/spec.py",
            "main-data-plane-must-not-import-legacy-data-plane",
            "src.integration.vllm.connector_v2",
        ),
        (
            "src/integration/vllm/offloading/spec.py",
            "main-data-plane-must-not-import-offline-compression-before-codec-adapter",
            "src.saver.compression",
        ),
        (
            "experiments/run_native_data_gates.py",
            "formal-runner-must-not-import-legacy-data-plane",
            "src.saver.runtime.catalog",
        ),
        (
            "src/saver/runtime/policy_engine.py",
            "shared-policy-must-not-import-main-data-plane",
            "src.integration.vllm.offloading.spec",
        ),
    }


def test_boundary_parsers_cover_relative_dynamic_and_documented_allowlist_contracts():
    assert imported_modules(
        "src/integration/vllm/offloading/spec.py",
        "from . import ssd_tier\nfrom .. import connector\n",
    ) == {
        "src.integration.vllm.connector",
        "src.integration.vllm.offloading.ssd_tier",
    }
    target = "src.integration.vllm.connector_v2"
    assert dynamic_boundary_modules(
        f'config = {{"kv_connector_module_path": "{target}"}}\n'
    ) == {target}
    assert ALLOWED_IMPORTS == ()
    assert AllowedImport.__dataclass_fields__["reason"]
    assert AllowedImport.__dataclass_fields__["remove_when"]


def test_remaining_boundary_rule_families_are_rejected():
    dynamic_target = "src.integration.vllm.connector_v2"
    violations = boundary_violations(
        {
            "experiments/run_competition_metrics.py": (
                "import src.saver.compression.quality\n"
            ),
            "experiments/run_native_data_gates.py": (
                "import generated.trace_fixture\n"
            ),
            "src/integration/vllm/connector.py": (
                "from src.integration.vllm.offloading.spec import SAVEROffloadingSpec\n"
            ),
            "src/runtime/saver_bench.py": (
                "import archive.legacy.src.runtime.proj21_bench_runner\n"
                f'config = {{"kv_connector_module_path": "{dynamic_target}"}}\n'
            ),
            "src/saver/compression/quantize.py": (
                "from src.integration.vllm.offloading import spec\n"
            ),
        }
    )

    assert {(item.source, item.rule, item.target) for item in violations} == {
        (
            "experiments/run_competition_metrics.py",
            "formal-runner-must-not-import-offline-compression-before-codec-adapter",
            "src.saver.compression.quality",
        ),
        (
            "experiments/run_native_data_gates.py",
            "active-source-must-not-import-archived-or-generated-code",
            "generated.trace_fixture",
        ),
        (
            "src/integration/vllm/connector.py",
            "legacy-regression-path-must-not-import-main-data-plane",
            "src.integration.vllm.offloading.spec",
        ),
        (
            "src/runtime/saver_bench.py",
            "active-source-must-not-import-archived-or-generated-code",
            "archive.legacy.src.runtime.proj21_bench_runner",
        ),
        (
            "src/runtime/saver_bench.py",
            "formal-runner-must-not-import-legacy-data-plane",
            dynamic_target,
        ),
        (
            "src/saver/compression/quantize.py",
            "compression-must-not-import-main-data-plane-before-codec-contract",
            "src.integration.vllm.offloading",
        ),
    }
