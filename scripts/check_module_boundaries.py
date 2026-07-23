#!/usr/bin/env python3
"""Enforce the active SAVER module dependency boundaries with AST imports.

This is deliberately a small static guard, not a Python type/import resolver.  It
only needs to answer whether a tracked active source file declares a dependency
on a retired, archived, or otherwise forbidden layer.  Parsing the syntax rather
than importing modules keeps the check side-effect free and usable without the
vLLM runtime installed.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping


REPO = Path(__file__).resolve().parents[1]

# The offloading connector is the only evolving production data plane.  These
# modules remain only for legacy correctness regressions and must not leak back
# into it or into formal benchmark orchestration.
LEGACY_MODULE_PREFIXES = (
    "src.integration.vllm.connector",
    "src.integration.vllm.connector_v2",
    "src.integration.vllm.scheduler_patch",
    "src.integration.vllm.async_saver",
    "src.integration.vllm.payload_store",
    "src.saver.dataplane.memory_payload_store",
    "src.saver.engine.coordinator",
    "src.saver.runtime.catalog",
    "src.saver.runtime.movement",
    "src.saver.runtime.runtime",
    "src.saver.storage.cpu_tier",
    "src.saver.storage.gpu_tier",
    "src.saver.storage.ssd_tier",
    "src.saver.storage.tiered_manager",
)

MAIN_PREFIX = "src.integration.vllm.offloading"
SHARED_POLICY_PREFIXES = (
    "src.saver.engine.eviction",
    "src.saver.runtime.admission",
    "src.saver.runtime.policy_engine",
    "src.saver.scoring",
    "src.saver.storage.base",
)
COMPRESSION_PREFIX = "src.saver.compression"
FORMAL_RUNNER_PREFIXES = (
    "src.runtime.saver_bench",
    "src.runtime.competition_metrics",
    "experiments.run_native_data_gates",
    "experiments.native_gates",
    "experiments.run_competition_metrics",
    "experiments.run_persistence_gate",
    "experiments.generate_adaptive_trace",
    "experiments.replay_adaptive_trace",
)
ARCHIVED_OR_GENERATED_PREFIXES = (
    "archive.",
    "generated.",
    "src.generated.",
    "experiments.generated.",
)


@dataclass(frozen=True)
class AllowedImport:
    """A temporary exception with an explicit ownership and removal condition."""

    source_prefix: str
    target_prefix: str
    reason: str
    remove_when: str


# Empty by default.  Any future exception must identify ownership and an
# explicit removal condition instead of becoming a permanent layer shortcut.
ALLOWED_IMPORTS: tuple[AllowedImport, ...] = ()


@dataclass(frozen=True)
class BoundaryViolation:
    """One declared import which crosses an active architecture boundary."""

    source: str
    target: str
    rule: str

    def render(self) -> str:
        return f"{self.source}: {self.rule}: {self.target}"


def _normalise_relative_path(path: str | Path, *, root: Path = REPO) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        try:
            return candidate.resolve().relative_to(root.resolve())
        except ValueError:
            return candidate
    return candidate


def module_name_for_path(path: str | Path, *, root: Path = REPO) -> str | None:
    """Return a dotted module name for a Python repository-relative path."""

    relative = _normalise_relative_path(path, root=root)
    if relative.suffix != ".py":
        return None
    parts = list(relative.with_suffix("").parts)
    if not parts:
        return None
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) or None


def _module_prefix_matches(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(f"{prefix}.")


def _matches_any_prefix(module: str, prefixes: Iterable[str]) -> bool:
    return any(_module_prefix_matches(module, prefix.rstrip(".")) for prefix in prefixes)


def _source_package(source_module: str, source_path: str | Path) -> tuple[str, ...]:
    path = Path(source_path)
    if path.name == "__init__.py":
        return tuple(source_module.split("."))
    return tuple(source_module.split(".")[:-1])


def imported_modules(source_path: str | Path, text: str, *, root: Path = REPO) -> set[str]:
    """Parse direct imports and resolve relative imports to repository modules."""

    source_module = module_name_for_path(source_path, root=root)
    if source_module is None:
        return set()
    tree = ast.parse(text, filename=str(source_path))
    package = _source_package(source_module, source_path)
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
            continue
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level == 0:
            if node.module:
                imports.add(node.module)
            continue
        if node.level > len(package):
            # Invalid relative imports are left to Python itself; they cannot
            # resolve into a repository module and therefore cannot bypass this
            # architecture guard.
            continue
        base = package[: len(package) - node.level + 1]
        if node.module:
            imports.add(".".join((*base, node.module)))
        else:
            imports.update(".".join((*base, alias.name)) for alias in node.names)
    return imports


def dynamic_boundary_modules(text: str) -> set[str]:
    """Return module-path string literals that target guarded code.

    vLLM connector modules are configured by dotted strings rather than Python
    imports.  Scanning only guarded prefixes prevents ordinary prose and model
    identifiers from becoming false positives.
    """

    tree = ast.parse(text)
    guarded = (*LEGACY_MODULE_PREFIXES, *ARCHIVED_OR_GENERATED_PREFIXES)
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and _matches_any_prefix(node.value, guarded)
    }


def _is_allowed(source: str, target: str) -> bool:
    return any(
        _module_prefix_matches(source, allowed.source_prefix)
        and _module_prefix_matches(target, allowed.target_prefix)
        for allowed in ALLOWED_IMPORTS
    )


def _rules_for_import(source: str, target: str) -> tuple[str, ...]:
    """Return every boundary rule violated by one declared dependency."""

    rules: list[str] = []
    if _matches_any_prefix(target, ARCHIVED_OR_GENERATED_PREFIXES):
        rules.append("active-source-must-not-import-archived-or-generated-code")
    if _module_prefix_matches(source, MAIN_PREFIX):
        if _matches_any_prefix(target, LEGACY_MODULE_PREFIXES):
            rules.append("main-data-plane-must-not-import-legacy-data-plane")
        if _module_prefix_matches(target, COMPRESSION_PREFIX):
            rules.append(
                "main-data-plane-must-not-import-offline-compression-before-codec-adapter"
            )
        if _module_prefix_matches(target, "src.runtime"):
            rules.append("main-data-plane-must-not-import-runner-internals")
    if _matches_any_prefix(source, SHARED_POLICY_PREFIXES):
        if _module_prefix_matches(target, MAIN_PREFIX):
            rules.append("shared-policy-must-not-import-main-data-plane")
        if _matches_any_prefix(target, LEGACY_MODULE_PREFIXES):
            rules.append("shared-policy-must-not-import-legacy-data-plane")
        if _module_prefix_matches(target, "src.saver.dataplane"):
            rules.append("shared-policy-must-not-import-data-plane")
        if _module_prefix_matches(target, "src.integration.vllm") and not _module_prefix_matches(
            target, MAIN_PREFIX
        ):
            rules.append("shared-policy-must-not-import-vllm-integration")
    if _matches_any_prefix(source, FORMAL_RUNNER_PREFIXES):
        if _matches_any_prefix(target, LEGACY_MODULE_PREFIXES):
            rules.append("formal-runner-must-not-import-legacy-data-plane")
        if _module_prefix_matches(target, COMPRESSION_PREFIX):
            rules.append(
                "formal-runner-must-not-import-offline-compression-before-codec-adapter"
            )
    if _module_prefix_matches(source, COMPRESSION_PREFIX):
        if _module_prefix_matches(target, MAIN_PREFIX):
            rules.append("compression-must-not-import-main-data-plane-before-codec-contract")
        if _matches_any_prefix(target, LEGACY_MODULE_PREFIXES):
            rules.append("compression-must-not-import-legacy-data-plane")
    if _matches_any_prefix(source, LEGACY_MODULE_PREFIXES) and _module_prefix_matches(
        target, MAIN_PREFIX
    ):
        rules.append("legacy-regression-path-must-not-import-main-data-plane")
    return tuple(rules)


def boundary_violations(
    sources: Mapping[str | Path, str], *, root: Path = REPO
) -> list[BoundaryViolation]:
    """Return deterministic architecture-boundary violations for source texts."""

    violations: list[BoundaryViolation] = []
    for raw_path, text in sorted(sources.items(), key=lambda item: str(item[0])):
        relative = _normalise_relative_path(raw_path, root=root)
        source = module_name_for_path(relative, root=root)
        if source is None:
            continue
        targets = imported_modules(relative, text, root=root)
        if (
            _module_prefix_matches(source, MAIN_PREFIX)
            or _matches_any_prefix(source, FORMAL_RUNNER_PREFIXES)
        ):
            targets.update(dynamic_boundary_modules(text))
        for target in sorted(targets):
            if _is_allowed(source, target):
                continue
            violations.extend(
                BoundaryViolation(relative.as_posix(), target, rule)
                for rule in _rules_for_import(source, target)
            )
    return sorted(violations, key=lambda violation: (violation.source, violation.target, violation.rule))


def active_python_sources(*, root: Path = REPO) -> dict[Path, str]:
    """Load active executable sources without treating archived history as code."""

    sources: dict[Path, str] = {}
    for directory in ("src", "experiments", "scripts"):
        base = root / directory
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            relative = path.relative_to(root)
            if _matches_any_prefix(
                module_name_for_path(relative, root=root) or "",
                ARCHIVED_OR_GENERATED_PREFIXES,
            ):
                continue
            sources[relative] = path.read_text(encoding="utf-8")
    return sources


def repository_boundary_violations(*, root: Path = REPO) -> list[BoundaryViolation]:
    return boundary_violations(active_python_sources(root=root), root=root)


def main() -> None:
    violations = repository_boundary_violations()
    if violations:
        rendered = "\n".join(f"- {violation.render()}" for violation in violations)
        raise SystemExit(f"module boundary violations:\n{rendered}")
    print("module boundaries: passed")


if __name__ == "__main__":
    main()
