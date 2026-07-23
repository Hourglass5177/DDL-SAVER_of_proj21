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


def test_main_data_plane_rejects_synthetic_legacy_import():
    violations = boundary_violations(
        {
            "src/integration/vllm/offloading/spec.py": (
                "from src.integration.vllm.connector_v2 import SAVERConnectorV2\n"
            )
        }
    )

    assert [(violation.rule, violation.target) for violation in violations] == [
        ("main-data-plane-must-not-import-legacy-data-plane", "src.integration.vllm.connector_v2")
    ]


def test_shared_policy_and_formal_runner_reject_synthetic_vllm_or_legacy_imports():
    violations = boundary_violations(
        {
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


def test_relative_import_resolution_and_compression_boundary():
    assert imported_modules(
        "src/integration/vllm/offloading/spec.py",
        "from . import ssd_tier\nfrom .. import connector\n",
    ) == {
        "src.integration.vllm.connector",
        "src.integration.vllm.offloading.ssd_tier",
    }

    violations = boundary_violations(
        {
            "src/saver/compression/quantize.py": (
                "from src.integration.vllm.offloading import spec\n"
            )
        }
    )
    assert [(violation.rule, violation.target) for violation in violations] == [
        (
            "compression-must-not-import-main-data-plane-before-codec-contract",
            "src.integration.vllm.offloading",
        )
    ]


def test_main_and_formal_runner_cannot_import_offline_compression():
    violations = boundary_violations(
        {
            "src/integration/vllm/offloading/spec.py": (
                "from src.saver.compression import quantize\n"
            ),
            "experiments/run_competition_metrics.py": (
                "import src.saver.compression.quality\n"
            ),
        }
    )

    assert {
        (violation.source, violation.rule, violation.target)
        for violation in violations
    } == {
        (
            "experiments/run_competition_metrics.py",
            "formal-runner-must-not-import-offline-compression-before-codec-adapter",
            "src.saver.compression.quality",
        ),
        (
            "src/integration/vllm/offloading/spec.py",
            "main-data-plane-must-not-import-offline-compression-before-codec-adapter",
            "src.saver.compression",
        ),
    }


def test_legacy_regression_path_cannot_depend_on_main_data_plane():
    violations = boundary_violations(
        {
            "src/integration/vllm/connector.py": (
                "from src.integration.vllm.offloading.spec import SAVEROffloadingSpec\n"
            )
        }
    )

    assert [(violation.rule, violation.target) for violation in violations] == [
        ("legacy-regression-path-must-not-import-main-data-plane", "src.integration.vllm.offloading.spec")
    ]


def test_allowlist_is_documented_and_effective():
    assert ALLOWED_IMPORTS == ()
    assert AllowedImport.__dataclass_fields__["reason"]
    assert AllowedImport.__dataclass_fields__["remove_when"]


def test_active_sources_cannot_import_archived_or_generated_code():
    violations = boundary_violations(
        {
            "src/runtime/saver_bench.py": "import archive.legacy.src.runtime.proj21_bench_runner\n",
            "experiments/run_native_data_gates.py": "import generated.trace_fixture\n",
        }
    )

    assert {(violation.rule, violation.target) for violation in violations} == {
        (
            "active-source-must-not-import-archived-or-generated-code",
            "archive.legacy.src.runtime.proj21_bench_runner",
        ),
        (
            "active-source-must-not-import-archived-or-generated-code",
            "generated.trace_fixture",
        ),
    }


def test_formal_runner_rejects_dynamic_legacy_connector_module_path():
    target = "src.integration.vllm.connector_v2"
    assert dynamic_boundary_modules(
        f'config = {{"kv_connector_module_path": "{target}"}}\n'
    ) == {target}
    violations = boundary_violations(
        {
            "src/runtime/saver_bench.py": (
                f'config = {{"kv_connector_module_path": "{target}"}}\n'
            )
        }
    )
    assert [(item.rule, item.target) for item in violations] == [
        ("formal-runner-must-not-import-legacy-data-plane", target)
    ]
