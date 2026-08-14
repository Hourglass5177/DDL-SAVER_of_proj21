"""Code-owned v3 design, profile, pressure, and workload registries."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from types import MappingProxyType

from .business_ir import (
    ArrivalProcessSpec,
    AxisSelectionSpec,
    BusinessTemplateSpec,
    DesignReferenceSpec,
    ExperimentAxesSpec,
    PressureInjectionSpec,
    PromptSegmentSpec,
    RegistryBindingSpec,
    TenantIdentitySpec,
    TierProfileSpec,
    WindowContractSpec,
    WindowSpec,
    WorkingSetAnchorSpec,
    WorkingSetSweepPointSpec,
)

BUSINESS_WORKLOAD_FAMILY = "business-workload-v3"
BUSINESS_CATALOG_REVISION = "2026-08-14.v3-audit-grid"
BUSINESS_WORKLOAD_SEED = 20260814
BASE_TRACE_REQUEST_COUNT = 800


def registry_digest(payload: object) -> str:
    def normalize(value: object) -> object:
        if is_dataclass(value):
            return normalize(asdict(value))
        if isinstance(value, dict):
            return {str(key): normalize(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [normalize(item) for item in value]
        return value

    encoded = json.dumps(
        normalize(payload), ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _opaque(prefix: str, *parts: object) -> str:
    material = "\0".join(str(part) for part in parts)
    digest = hashlib.sha256(
        f"{BUSINESS_WORKLOAD_SEED}\0{prefix}\0{material}".encode()
    ).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _reference(
    reference_id: str, revision: str, url: str, semantic_use: str
) -> DesignReferenceSpec:
    reference = DesignReferenceSpec(
        reference_id=reference_id,
        revision=revision,
        url=url,
        semantic_use=semantic_use,
        registry_digest=registry_digest(
            (reference_id, revision, url, semantic_use, "design-reference-only")
        ),
        artifact_sha256=None,
    )
    reference.validate()
    return reference


_REFERENCE_ROWS = (
    (
        "lmsys-conversation",
        "lmsys-chat-1m@2024-04-17",
        "https://huggingface.co/datasets/lmsys/lmsys-chat-1m",
        "Conversation roles and turn-taking design only; no serving parameters.",
    ),
    (
        "swebench-repository",
        "SWE-bench@2.0",
        "https://github.com/princeton-nlp/SWE-bench",
        "Repository issue, edit, test, and rollback semantics only.",
    ),
    (
        "beir-retrieval",
        "BEIR@1.0.1",
        "https://github.com/beir-cellar/beir",
        "Retrieved-document roles and query composition design only.",
    ),
    (
        "scrolls-long-document",
        "SCROLLS@gov_report",
        "https://huggingface.co/datasets/tau/scrolls",
        "Long-document review and evidence synthesis semantics only.",
    ),
    (
        "toolbench-agent",
        "ToolBench@2023-05",
        "https://github.com/OpenBMB/ToolBench",
        "Tool plans, observations, failures, retries, and branches only.",
    ),
    (
        "spider-analytics",
        "Spider@1.0",
        "https://github.com/taoyds/spider",
        "Structured schemas used as shared-prefix design references only.",
    ),
)
DESIGN_REFERENCE_REGISTRY: Mapping[str, DesignReferenceSpec] = MappingProxyType(
    {row[0]: _reference(*row) for row in _REFERENCE_ROWS}
)


def _tier_profile(
    tier_profile_id: str,
    block_tokens: int,
    max_model_len: int,
    tier_blocks: tuple[int, int, int],
) -> TierProfileSpec:
    profile = TierProfileSpec(
        tier_profile_id,
        block_tokens,
        max_model_len,
        32,
        tier_blocks,
        "ddl_saver_fixed_native_tier_geometry",
    )
    profile.validate()
    return profile


# Hardware geometry and workload pressure are intentionally separate axes.
TIER_PROFILE_REGISTRY: Mapping[str, TierProfileSpec] = MappingProxyType(
    {
        "tier-b16-g160-c192-s224": _tier_profile(
            "tier-b16-g160-c192-s224", 16, 8192, (160, 192, 224)
        ),
        "tier-b16-g512-c1024-s2048": _tier_profile(
            "tier-b16-g512-c1024-s2048", 16, 16384, (512, 1024, 2048)
        ),
    }
)

WORKING_SET_ANCHOR_REGISTRY: Mapping[
    tuple[str, int], WorkingSetAnchorSpec
] = MappingProxyType(
    {
        (anchor.tier_profile_id, anchor.working_set_blocks): anchor
        for anchor in (
            WorkingSetAnchorSpec(
                "tier-b16-g160-c192-s224", "gpu-boundary", 160, "gpu"
            ),
            WorkingSetAnchorSpec(
                "tier-b16-g160-c192-s224", "gpu-cpu-boundary", 352, "gpu_cpu"
            ),
            WorkingSetAnchorSpec(
                "tier-b16-g160-c192-s224",
                "gpu-cpu-ssd-boundary",
                576,
                "gpu_cpu_ssd",
            ),
            WorkingSetAnchorSpec(
                "tier-b16-g160-c192-s224", "tier-overflow", 704, "overflow"
            ),
            WorkingSetAnchorSpec(
                "tier-b16-g512-c1024-s2048", "gpu-boundary", 512, "gpu"
            ),
            WorkingSetAnchorSpec(
                "tier-b16-g512-c1024-s2048",
                "gpu-cpu-boundary",
                1536,
                "gpu_cpu",
            ),
            WorkingSetAnchorSpec(
                "tier-b16-g512-c1024-s2048",
                "gpu-cpu-ssd-boundary",
                3584,
                "gpu_cpu_ssd",
            ),
            WorkingSetAnchorSpec(
                "tier-b16-g512-c1024-s2048", "tier-overflow", 3840, "overflow"
            ),
        )
    }
)
for _anchor in WORKING_SET_ANCHOR_REGISTRY.values():
    _anchor.validate()
for (_tier_profile_id, _working_set_blocks), _anchor in (
    WORKING_SET_ANCHOR_REGISTRY.items()
):
    _tier_blocks = TIER_PROFILE_REGISTRY[_tier_profile_id].tier_blocks
    _limits = (_tier_blocks[0], sum(_tier_blocks[:2]), sum(_tier_blocks))
    _expected_boundary = (
        "gpu"
        if _working_set_blocks <= _limits[0]
        else "gpu_cpu"
        if _working_set_blocks <= _limits[1]
        else "gpu_cpu_ssd"
        if _working_set_blocks <= _limits[2]
        else "overflow"
    )
    if _anchor.expected_boundary != _expected_boundary:
        raise ValueError("working-set anchors disagree with fixed tier boundaries")


def _sweep_point(
    tier_profile_id: str,
    working_set_blocks: int,
    boundary_relation: str,
    anchor_id: str | None = None,
) -> WorkingSetSweepPointSpec:
    gpu, cpu, ssd = TIER_PROFILE_REGISTRY[tier_profile_id].tier_blocks
    pressure_zone = (
        "gpu"
        if working_set_blocks <= gpu
        else "gpu_cpu"
        if working_set_blocks <= gpu + cpu
        else "gpu_cpu_ssd"
        if working_set_blocks <= gpu + cpu + ssd
        else "overflow"
    )
    point = WorkingSetSweepPointSpec(
        tier_profile_id,
        working_set_blocks,
        pressure_zone,
        boundary_relation,
        anchor_id,
    )
    point.validate()
    return point


# Boundary anchors identify fixed geometry; this denser sweep is the capacity axis.
_SWEEP_ROWS = {
    "tier-b16-g160-c192-s224": (
        (144, "before", None),
        (160, "at", "gpu-boundary"),
        (176, "after", None),
        (336, "before", None),
        (352, "at", "gpu-cpu-boundary"),
        (368, "after", None),
        (560, "before", None),
        (576, "at", "gpu-cpu-ssd-boundary"),
        (592, "after", None),
        (704, "overflow", "tier-overflow"),
    ),
    "tier-b16-g512-c1024-s2048": (
        (480, "before", None),
        (512, "at", "gpu-boundary"),
        (544, "after", None),
        (1472, "before", None),
        (1536, "at", "gpu-cpu-boundary"),
        (1600, "after", None),
        (3456, "before", None),
        (3584, "at", "gpu-cpu-ssd-boundary"),
        (3712, "after", None),
        (3840, "overflow", "tier-overflow"),
    ),
}
WORKING_SET_SWEEP_REGISTRY: Mapping[
    tuple[str, int], WorkingSetSweepPointSpec
] = MappingProxyType(
    {
        (tier_profile_id, blocks): _sweep_point(
            tier_profile_id, blocks, relation, anchor_id
        )
        for tier_profile_id, rows in _SWEEP_ROWS.items()
        for blocks, relation, anchor_id in rows
    }
)
if not set(WORKING_SET_ANCHOR_REGISTRY).issubset(WORKING_SET_SWEEP_REGISTRY):
    raise ValueError("every fixed working-set anchor must be a capacity sweep point")

_TRACE_REQUEST_COUNTS = (160, 800, 1600, 2400, 3000)
_PRESSURE_INTENSITIES = (0.5, 1.0, 2.0)
_LARGE_8192_FULL_GRID_TOPOLOGIES = {
    "longdoc",
    "tool-agent",
    "coding-repository-agent",
    "symmetric-guard",
    "no-reuse-guard",
}


def _feasible_axis_selections(topology_id: str | None = None) -> tuple[AxisSelectionSpec, ...]:
    result = []
    for tier_profile_id, profile in TIER_PROFILE_REGISTRY.items():
        sweep = tuple(
            point.working_set_blocks
            for point in WORKING_SET_SWEEP_REGISTRY.values()
            if point.tier_profile_id == tier_profile_id
        )
        contexts = (2048, 8192) if profile.tier_blocks[0] == 160 else (8192, 16384)
        for context_limit in contexts:
            for working_set_blocks in sweep:
                if tier_profile_id == "tier-b16-g160-c192-s224":
                    feasible = context_limit == 8192 or working_set_blocks <= 576
                else:
                    feasible = (
                        context_limit == 16384
                        or working_set_blocks <= 1536
                        or topology_id in _LARGE_8192_FULL_GRID_TOPOLOGIES
                    )
                if not feasible:
                    continue
                result.extend(
                    AxisSelectionSpec(
                        tier_profile_id,
                        working_set_blocks,
                        context_limit,
                        trace_request_count,
                        pressure_intensity,
                    )
                    for trace_request_count in _TRACE_REQUEST_COUNTS
                    for pressure_intensity in _PRESSURE_INTENSITIES
                )
    return tuple(result)


FEASIBLE_AXIS_SELECTIONS = _feasible_axis_selections()
DEFAULT_AXIS_SELECTION = AxisSelectionSpec(
    "tier-b16-g160-c192-s224",
    576,
    2048,
    800,
    1.0,
)
DEFAULT_AXES = ExperimentAxesSpec(
    feasible_selections=FEASIBLE_AXIS_SELECTIONS,
    default_selection=DEFAULT_AXIS_SELECTION,
    minimum_reportable_trace_request_count=800,
)
DEFAULT_AXES.validate()

BASE_WINDOW_CONTRACT = WindowContractSpec(
    tuple(
        WindowSpec(
            f"w{index:02d}",
            "warmup" if index < 2 else "cooldown" if index == 7 else "score",
            count,
        )
        for index, count in enumerate((80, 90, 110, 130, 120, 110, 90, 70))
    )
)
BASE_WINDOW_CONTRACT.validate()


def scale_windows(trace_request_count: int) -> WindowContractSpec:
    if trace_request_count not in DEFAULT_AXES.trace_request_counts:
        raise ValueError("trace length is outside the registered v3 axis")
    if trace_request_count % 2:
        raise ValueError("registered v3 traces need complete request pairs")
    weights = [window.request_count for window in BASE_WINDOW_CONTRACT.windows]
    pair_count = trace_request_count // 2
    raw = [pair_count * weight / BASE_TRACE_REQUEST_COUNT for weight in weights]
    counts = [int(value) for value in raw]
    remainder = pair_count - sum(counts)
    order = sorted(
        range(len(raw)), key=lambda index: (raw[index] - counts[index], -index), reverse=True
    )
    for index in order[:remainder]:
        counts[index] += 1
    result = WindowContractSpec(
        tuple(
            WindowSpec(window.window_id, window.role, count * 2)
            for window, count in zip(BASE_WINDOW_CONTRACT.windows, counts, strict=True)
        )
    )
    result.validate()
    return result


def _identities(template_id: str) -> tuple[TenantIdentitySpec, ...]:
    shared = _opaque("sh", template_id, "shared")
    return tuple(
        TenantIdentitySpec(
            _opaque("tn", template_id, index),
            _opaque("ss", template_id, index),
            _opaque("pi", template_id, index),
            shared,
        )
        for index in range(8)
    )


def _arrival(kind: str) -> ArrivalProcessSpec:
    if kind == "fixed":
        return ArrivalProcessSpec(kind="fixed", fixed_interval_ms=250.0)
    if kind == "session-think":
        return ArrivalProcessSpec(
            kind="session-think", session_think_ms=(180.0, 420.0, 900.0, 260.0)
        )
    if kind == "fanout":
        return ArrivalProcessSpec(
            kind="fanout", fanout_size=8, fanout_interval_ms=1800.0,
            intra_fanout_ms=12.0,
        )
    return ArrivalProcessSpec(
        kind="explicit",
        explicit_offsets_ms=tuple(index * 190.0 + (index % 5) * 11.0 for index in range(800)),
    )


def _template(
    template_id: str,
    description: str,
    references: tuple[str, ...],
    system_text: str,
    context_text: str,
    task_text: str,
    arrival_kind: str,
    pressure_id: str,
) -> BusinessTemplateSpec:
    primary, secondary = references[0], references[-1]
    template = BusinessTemplateSpec(
        template_id,
        description,
        references,
        (
            PromptSegmentSpec(
                "system-policy", "system_policy", system_text, "public_shared", primary
            ),
            PromptSegmentSpec(
                "business-context", "business_context", context_text,
                "tenant_shared", secondary,
            ),
            PromptSegmentSpec(
                "current-task", "user_task", task_text, "request_private", primary
            ),
        ),
        _identities(template_id),
        pressure_id,
        _arrival(arrival_kind),
    )
    template.validate()
    return template


_TEMPLATE_ROWS = (
    (
        "longdoc", "Popular and drifting long-document review.",
        ("scrolls-long-document", "beir-retrieval"),
        "Retain definitions across a long report and distinguish quotation, extraction, and synthesis.",
        "Document sections carry dated findings, methods, exceptions, and recommendations with explicit provenance.",
        "Answer the current question using the requested review operation and only evidence from the selected document.",
        "explicit", "scan-drift-return",
    ),
    (
        "multi-doc-rag", "Ordered multi-document retrieval composition.",
        ("beir-retrieval", "scrolls-long-document"),
        "Compose retrieved documents in the stated order and keep contradictory evidence attributable to its source.",
        "The retrieval corpus contains recurring authoritative passages and one-shot supporting or conflicting passages.",
        "Synthesize the ordered retrieval chain; changing document order may change the prefix-compatible cache path.",
        "fanout", "reuse-probability-cost",
    ),
    (
        "multi-turn-rag", "Full-history retrieval sessions with paused returns.",
        ("lmsys-conversation", "beir-retrieval"),
        "Preserve the complete session history while retrieved evidence can be added, replaced, or reordered.",
        "Each session records previous questions, grounded answers, document revisions, and unresolved caveats.",
        "Continue the active session from its exact history and identify how the latest retrieval changes the answer.",
        "session-think", "tenant-burst-delayed-branch",
    ),
    (
        "long-chat", "Concurrent long chats with sleep and wake cycles.",
        ("lmsys-conversation",),
        "Apply the shared assistant policy while keeping every conversation history private to its tenant.",
        "A conversation grows by short turns, pauses intermittently, and later resumes from its last committed state.",
        "Respond to the current private turn without importing identity or facts from another session.",
        "session-think", "tenant-burst-delayed-branch",
    ),
    (
        "tool-agent", "Concurrent tool plans with failures and recovery branches.",
        ("toolbench-agent", "lmsys-conversation"),
        "Never claim an external action before observing success; failed plans require explicit retry or rollback.",
        "Agent state records plans, tool waits, observations, failures, retry constraints, and final evidence.",
        "Select the next dependency-safe action and explain whether to retry, roll back, or answer.",
        "fanout", "reuse-probability-cost",
    ),
    (
        "coding-repository-agent", "Repository work with compile/test rollback branches.",
        ("swebench-repository",),
        "Preserve repository interfaces and use file, compile, and test evidence before accepting an edit.",
        "Repository state includes searches, file reads, edits, compiler output, failing tests, and reverted branches.",
        "Choose the smallest verifiable repository action and revisit earlier evidence when a branch fails.",
        "fixed", "scan-drift-return",
    ),
    (
        "shared-prefix-fanout", "Schema and few-shot fanout across a version transition.",
        ("spider-analytics", "lmsys-conversation"),
        "Follow the declared system contract, structured schema, and few-shot examples before private requests.",
        "A long shared prefix has old and new registered versions with different schema and instruction extensions.",
        "Apply the active prefix version to a private suffix without revealing another tenant's request.",
        "fanout", "reuse-probability-cost",
    ),
    (
        "mixed-production", "Deterministic mixed workload in one resource pool.",
        ("lmsys-conversation", "beir-retrieval", "toolbench-agent", "swebench-repository"),
        "Route chat, retrieval, tool, and repository work while preserving each subgraph's dependency rules.",
        "One resource pool receives changing deterministic proportions and bursts from several production task families.",
        "Execute the current family-specific operation without flattening its history, evidence order, or rollback state.",
        "explicit", "tenant-burst-delayed-branch",
    ),
)
BUSINESS_TEMPLATE_REGISTRY: Mapping[str, BusinessTemplateSpec] = MappingProxyType(
    {row[0]: _template(*row) for row in _TEMPLATE_ROWS}
)


def _pressure(
    injection_id: str,
    mechanism: str,
    description: str,
    *,
    guardrail: bool = False,
    seed: int | None = None,
) -> PressureInjectionSpec:
    pressure = PressureInjectionSpec(
        injection_id,
        mechanism,
        description,
        _PRESSURE_INTENSITIES,
        (("schedule_version", "v3"),),
        guardrail,
        seed,
    )
    pressure.validate()
    return pressure


PRESSURE_INJECTION_REGISTRY: Mapping[str, PressureInjectionSpec] = MappingProxyType(
    {
        pressure.injection_id: pressure
        for pressure in (
            _pressure("scan-drift-return", "scan-drift-return", "Inject one-shot scans around stable returns."),
            _pressure("reuse-probability-cost", "reuse-probability-cost", "Inject cold evidence at controlled reuse pressure."),
            _pressure("tenant-burst-delayed-branch", "tenant-burst-delayed-branch", "Inject tenant-local bursts and delayed dependencies."),
            _pressure("symmetric", "symmetric", "Balanced two-sided topology guard.", guardrail=True),
            _pressure("seeded-random", "seeded-random", "Pinned no-reuse random-order guard.", guardrail=True, seed=BUSINESS_WORKLOAD_SEED),
        )
    }
)


@dataclass(frozen=True)
class BusinessCatalogEntrySpec:
    catalog_id: str
    template_id: str
    topology_id: str
    pressure_injection_id: str
    role: str
    axes: ExperimentAxesSpec
    base_windows: WindowContractSpec
    registry_binding: RegistryBindingSpec

    @property
    def point_id(self) -> str:
        return f"{BUSINESS_WORKLOAD_FAMILY}-{self.catalog_id}"

    def validate(self) -> None:
        if (
            self.role not in {"adaptability", "guardrail"}
            or self.template_id not in BUSINESS_TEMPLATE_REGISTRY
            or self.pressure_injection_id not in PRESSURE_INJECTION_REGISTRY
            or not self.topology_id
        ):
            raise ValueError("catalog entry identity is invalid")
        self.axes.validate()
        self.base_windows.validate()
        self.registry_binding.validate()
        pressure = PRESSURE_INJECTION_REGISTRY[self.pressure_injection_id]
        if pressure.guardrail != (self.role == "guardrail"):
            raise ValueError("catalog role and guardrail pressure disagree")


def _entry(row: tuple[str, str, str, str, str]) -> BusinessCatalogEntrySpec:
    catalog_id, template_id, topology_id, pressure_id, role = row
    template = BUSINESS_TEMPLATE_REGISTRY[template_id]
    axes = ExperimentAxesSpec(
        feasible_selections=_feasible_axis_selections(topology_id),
        default_selection=DEFAULT_AXIS_SELECTION,
        minimum_reportable_trace_request_count=800,
    )
    axes.validate()
    design_digest = registry_digest(
        {
            "template": template,
            "references": [
                DESIGN_REFERENCE_REGISTRY[item] for item in template.design_reference_ids
            ],
            "pressure": PRESSURE_INJECTION_REGISTRY[pressure_id],
        }
    )
    shape_digest = registry_digest(
        {
            "catalog_id": catalog_id,
            "topology_id": topology_id,
            "compiler_contract": "scenario-graph-token-chain-v3",
            "axes": axes,
            "windows": BASE_WINDOW_CONTRACT,
        }
    )
    entry = BusinessCatalogEntrySpec(
        catalog_id,
        template_id,
        topology_id,
        pressure_id,
        role,
        axes,
        BASE_WINDOW_CONTRACT,
        RegistryBindingSpec(BUSINESS_CATALOG_REVISION, design_digest, shape_digest),
    )
    entry.validate()
    return entry


_CATALOG_ROWS = tuple(
    (key, key, key, template.default_pressure_injection_id, "adaptability")
    for key, template in BUSINESS_TEMPLATE_REGISTRY.items()
) + (
    ("guardrail-symmetric", "shared-prefix-fanout", "symmetric-guard", "symmetric", "guardrail"),
    ("guardrail-seeded-no-reuse", "long-chat", "no-reuse-guard", "seeded-random", "guardrail"),
)
BUSINESS_WORKLOAD_CATALOG: Mapping[str, BusinessCatalogEntrySpec] = MappingProxyType(
    {row[0]: _entry(row) for row in _CATALOG_ROWS}
)
BUSINESS_SCENARIO_IDS = tuple(row[0] for row in _CATALOG_ROWS if row[4] == "adaptability")
BUSINESS_GUARDRAIL_IDS = tuple(row[0] for row in _CATALOG_ROWS if row[4] == "guardrail")


__all__ = [
    "BASE_TRACE_REQUEST_COUNT",
    "BASE_WINDOW_CONTRACT",
    "BUSINESS_CATALOG_REVISION",
    "BUSINESS_GUARDRAIL_IDS",
    "BUSINESS_SCENARIO_IDS",
    "BUSINESS_TEMPLATE_REGISTRY",
    "BUSINESS_WORKLOAD_CATALOG",
    "BUSINESS_WORKLOAD_FAMILY",
    "BUSINESS_WORKLOAD_SEED",
    "DEFAULT_AXES",
    "DEFAULT_AXIS_SELECTION",
    "DESIGN_REFERENCE_REGISTRY",
    "FEASIBLE_AXIS_SELECTIONS",
    "PRESSURE_INJECTION_REGISTRY",
    "TIER_PROFILE_REGISTRY",
    "WORKING_SET_ANCHOR_REGISTRY",
    "WORKING_SET_SWEEP_REGISTRY",
    "BusinessCatalogEntrySpec",
    "registry_digest",
    "scale_windows",
]
