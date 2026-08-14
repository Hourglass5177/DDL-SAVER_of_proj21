"""Bind registered scenario graphs to canonical v3 workload rows."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import replace

from .business_catalog import (
    BUSINESS_TEMPLATE_REGISTRY,
    BUSINESS_WORKLOAD_CATALOG,
    BUSINESS_WORKLOAD_FAMILY,
    BUSINESS_WORKLOAD_SEED,
    PRESSURE_INJECTION_REGISTRY,
    TIER_PROFILE_REGISTRY,
    WORKING_SET_SWEEP_REGISTRY,
    BusinessCatalogEntrySpec,
    scale_windows,
)
from .business_graph import ScenarioGraph, inject_pressure
from .business_ir import (
    ArmIdentitySpec,
    AxisSelectionSpec,
    BusinessTemplateSpec,
    BusinessWorkloadContractSpec,
    PromptSegmentSpec,
    TierProfileSpec,
    WindowContractSpec,
)
from .business_scenarios import build_scenario_graph
from .model import (
    ContentNode,
    RequestAnalysisSpec,
    RequestSpec,
    ResourcePoolSpec,
    TierCapacitySpec,
    WorkloadPointSpec,
)

_OPAQUE_REQUEST = re.compile(r"rq_[0-9a-f]{24}\Z")
_OPAQUE_CONTENT = re.compile(r"cn_[0-9a-f]{24}\Z")


def _opaque(prefix: str, *parts: object) -> str:
    material = "\0".join(str(part) for part in parts)
    digest = hashlib.sha256(
        f"{BUSINESS_WORKLOAD_SEED}\0{prefix}\0{material}".encode()
    ).hexdigest()[:24]
    return f"{prefix}_{digest}"


def _weighted_partition(total: int, weights: tuple[int, ...]) -> tuple[int, ...]:
    if total < len(weights) or not weights or any(weight <= 0 for weight in weights):
        raise ValueError("working set is too small for the registered scenario graph")
    remaining = total - len(weights)
    weight_sum = sum(weights)
    raw = [remaining * weight / weight_sum for weight in weights]
    values = [1 + int(value) for value in raw]
    remainder = total - sum(values)
    order = sorted(
        range(len(weights)),
        key=lambda index: (raw[index] - int(raw[index]), -index),
        reverse=True,
    )
    for index in order[:remainder]:
        values[index] += 1
    return tuple(values)


def _segment_scopes(scope: str) -> set[str]:
    if scope == "public_shared":
        return {"public_shared"}
    if scope == "tenant_shared":
        return {"public_shared", "tenant_shared"}
    return {"public_shared", "tenant_shared", "tenant_private"}


def _arrival_for(
    template: BusinessTemplateSpec, windows: WindowContractSpec
):
    arrival = template.arrival_process
    if arrival.kind != "explicit" or len(arrival.explicit_offsets_ms) == windows.request_count:
        return arrival
    return replace(
        arrival,
        explicit_offsets_ms=tuple(
            ordinal * 190.0 + (ordinal % 5) * 11.0
            for ordinal in range(windows.request_count)
        ),
    )


def _compile_graph(
    entry: BusinessCatalogEntrySpec,
    template: BusinessTemplateSpec,
    graph: ScenarioGraph,
    profile: TierProfileSpec,
    windows: WindowContractSpec,
    selection: AxisSelectionSpec,
) -> tuple[
    tuple[ContentNode, ...],
    tuple[RequestSpec, ...],
    tuple[RequestAnalysisSpec, ...],
    object,
]:
    stable = [node for node in graph.nodes if node.stable]
    stable_blocks = _weighted_partition(
        selection.working_set_blocks, tuple(node.weight for node in stable)
    ) if stable else ()
    block_by_key = dict(zip((node.key for node in stable), stable_blocks, strict=True))
    for node in graph.nodes:
        if not node.stable:
            block_by_key[node.key] = (
                max(1, round(selection.pressure_intensity * 2))
                if node.pressure_only
                else 1
            )

    point_seed = (
        f"{entry.point_id}:{entry.topology_id}:{selection.tier_profile_id}:"
        f"w{selection.working_set_blocks}:c{selection.context_limit}:"
        f"n{selection.trace_request_count}"
    )
    identity_by_key = {
        node.key: _opaque("cn", point_seed, node.key)
        for node in graph.nodes
    }
    content_nodes: list[ContentNode] = []
    for index, node in enumerate(graph.nodes):
        identity = template.tenant_identities[node.tenant_index % len(template.tenant_identities)]
        semantic = PromptSegmentSpec(
            f"graph-segment-{index:04d}",
            node.semantic_role,
            node.text,
            node.sharing_scope,
            node.design_reference_id,
        )
        content_nodes.append(
            ContentNode(
                content_id=identity_by_key[node.key],
                parent_id=identity_by_key.get(node.parent_key),
                block_count=block_by_key[node.key],
                sharing_scope=node.sharing_scope,
                prompt_segments=tuple(
                    segment
                    for segment in template.prompt_segments
                    if segment.sharing_scope in _segment_scopes(node.sharing_scope)
                ) + (semantic,),
                owner_tenant_id=(
                    identity.tenant_id if node.sharing_scope == "tenant_private" else None
                ),
                shared_identity_id=(
                    identity.shared_identity_id
                    if node.sharing_scope == "tenant_shared" else None
                ),
            )
        )
    nodes_by_key = graph.node_map()
    for node in graph.nodes:
        path_blocks = 0
        current = node
        while True:
            path_blocks += block_by_key[current.key]
            if current.parent_key is None:
                break
            current = nodes_by_key[current.parent_key]
        if path_blocks * profile.block_tokens + 1 >= selection.context_limit:
            raise ValueError(
                f"scenario path {node.key} does not fit selected context/profile axes"
            )

    effective_identities = []
    for request in graph.requests:
        node = nodes_by_key[request.leaf_key]
        tenant_index = node.tenant_index if node.sharing_scope == "tenant_private" else request.tenant_index
        effective_identities.append(
            template.tenant_identities[tenant_index % len(template.tenant_identities)]
        )
    arrival = _arrival_for(template, windows)
    offsets = arrival.offsets(
        len(graph.requests),
        session_ids=tuple(identity.session_id for identity in effective_identities),
    )
    requests: list[RequestSpec] = []
    analysis: list[RequestAnalysisSpec] = []
    parent_sources = {
        access.parent_index
        for access in graph.requests
        if access.parent_index is not None
    }
    for ordinal, (access, identity, offset) in enumerate(
        zip(graph.requests, effective_identities, offsets, strict=True)
    ):
        request_id = _opaque("rq", point_seed, ordinal)
        request_segment = PromptSegmentSpec(
            f"request-segment-{ordinal:04d}",
            access.semantic_role,
            access.text,
            "request_private",
            nodes_by_key[access.leaf_key].design_reference_id,
        )
        requests.append(
            RequestSpec(
                request_id=request_id,
                timestamp=offset,
                leaf_id=identity_by_key[access.leaf_key],
                suffix_blocks=0,
                suffix_tokens=(
                    1 if ordinal in parent_sources else max(1, profile.block_tokens - 1)
                ),
                output_tokens=profile.output_tokens * access.output_scale,
                phase=windows.window_ids[access.window_index],
                scenario=BUSINESS_WORKLOAD_FAMILY,
                tenant_id=identity.tenant_id,
                session_id=identity.session_id,
                shared_identity_id=identity.shared_identity_id,
                parent_request_id=(
                    _opaque("rq", point_seed, access.parent_index)
                    if access.parent_index is not None else None
                ),
                depends_on_request_id=(
                    _opaque("rq", point_seed, access.dependency_index)
                    if access.dependency_index is not None else None
                ),
                epoch=access.window_index,
                score_window=windows.window_ids[access.window_index],
                prompt_segments=(request_segment,) + tuple(
                    segment for segment in template.prompt_segments
                    if segment.sharing_scope == "request_private"
                ),
            )
        )
        labels = dict(access.labels)
        labels.update(
            {
                "business_template": template.template_id,
                "topology": graph.topology_id,
                "window": windows.window_ids[access.window_index],
                "window_role": windows.windows[access.window_index].role,
                "tenant_scope": nodes_by_key[access.leaf_key].sharing_scope,
            }
        )
        analysis.append(RequestAnalysisSpec(request_id, tuple(sorted(labels.items()))))
    return tuple(content_nodes), tuple(requests), tuple(analysis), arrival


_ARMS = (
    ArmIdentitySpec("lru", "baseline", "lru", "none", ()),
    ArmIdentitySpec(
        "regret2-two-expert", "baseline", "regret2", "recovery_cost_v2",
        ("lru", "reuse_prefix"), (("expected_recovery_mode", "off"),),
    ),
    ArmIdentitySpec(
        "regret2-three-expert", "candidate", "regret2", "physical_hit_cost_v3",
        ("lru", "reuse_prefix", "expected_recovery_cost"),
        (("expected_recovery_mode", "online"),),
    ),
)
def _selection(
    entry: BusinessCatalogEntrySpec,
    tier_profile_id: str | None,
    working_set_blocks: int | None,
    context_limit: int | None,
    trace_request_count: int | None,
    pressure_intensity: float | None,
) -> AxisSelectionSpec:
    axes = entry.axes
    default = axes.default_selection
    result = AxisSelectionSpec(
        tier_profile_id or default.tier_profile_id,
        working_set_blocks or default.working_set_blocks,
        context_limit or default.context_limit,
        trace_request_count or default.trace_request_count,
        pressure_intensity or default.pressure_intensity,
    )
    if result not in axes.feasible_selections:
        raise ValueError("workload selection is outside the feasibility table")
    return result


def _point_id(entry: BusinessCatalogEntrySpec, selection: AxisSelectionSpec) -> str:
    if selection == entry.axes.default_selection:
        return entry.point_id
    return (
        f"{entry.point_id}-{selection.tier_profile_id}-"
        f"w{selection.working_set_blocks}-c{selection.context_limit}-"
        f"n{selection.trace_request_count}-"
        f"p{selection.pressure_intensity:g}"
    )


def _registered_graph(
    entry: BusinessCatalogEntrySpec,
    windows: WindowContractSpec,
    selection: AxisSelectionSpec,
) -> ScenarioGraph:
    template = BUSINESS_TEMPLATE_REGISTRY[entry.template_id]
    pressure = PRESSURE_INJECTION_REGISTRY[entry.pressure_injection_id]
    graph = build_scenario_graph(entry.topology_id, windows, template)
    return inject_pressure(graph, windows, pressure, selection.pressure_intensity)


def _expected_zones(
    graph: ScenarioGraph,
    nodes: tuple[ContentNode, ...],
    windows: WindowContractSpec,
    profile: TierProfileSpec,
) -> tuple[tuple[str, str], ...]:
    graph_nodes = graph.node_map()
    blocks = {node.key: compiled.block_count for node, compiled in zip(graph.nodes, nodes, strict=True)}
    seen: set[str] = set()
    limits = (profile.tier_blocks[0], sum(profile.tier_blocks[:2]), sum(profile.tier_blocks))
    result = []
    for window_index, window in enumerate(windows.windows):
        for request in graph.requests:
            if request.window_index != window_index:
                continue
            key: str | None = request.leaf_key
            while key is not None:
                seen.add(key)
                key = graph_nodes[key].parent_key
        count = sum(blocks[key] for key in seen)
        zone = "gpu" if count <= limits[0] else "cpu" if count <= limits[1] else "ssd" if count <= limits[2] else "overflow"
        result.append((window.window_id, zone))
    return tuple(result)


def validate_business_workload_point(point: WorkloadPointSpec) -> None:
    point.validate()
    contract = point.business_workload
    if contract is None:
        raise ValueError("business point needs a v3 contract")
    try:
        entry = BUSINESS_WORKLOAD_CATALOG[contract.catalog_id]
    except KeyError as exc:
        raise ValueError("business point is not in the code registry") from exc
    template = BUSINESS_TEMPLATE_REGISTRY[entry.template_id]
    pressure = PRESSURE_INJECTION_REGISTRY[entry.pressure_injection_id]
    selection = contract.selection
    if (
        contract.template_id != entry.template_id
        or contract.topology_id != entry.topology_id
        or contract.pressure_injection_id != entry.pressure_injection_id
        or contract.design_reference_ids != template.design_reference_ids
        or contract.registry_binding != entry.registry_binding
        or point.point_id != _point_id(entry, selection)
        or point.role != entry.role
        or selection.pressure_intensity not in pressure.intensity_levels
        or contract.reportable
        != (selection.trace_request_count >= entry.axes.minimum_reportable_trace_request_count)
    ):
        raise ValueError("business point differs from its external code registry")
    if contract.tier_profile != TIER_PROFILE_REGISTRY[selection.tier_profile_id]:
        raise ValueError("business tier profile differs from its code registry")
    if (
        selection.tier_profile_id,
        selection.working_set_blocks,
    ) not in WORKING_SET_SWEEP_REGISTRY:
        raise ValueError("business working set is not a registered sweep point")
    graph = _registered_graph(entry, scale_windows(selection.trace_request_count), selection)
    node_indices = {node.content_id: index for index, node in enumerate(point.nodes)}
    request_indices = {request.request_id: index for index, request in enumerate(point.requests)}
    if len(graph.nodes) != len(point.nodes) or len(graph.requests) != len(point.requests):
        raise ValueError("compiled point differs from registered scenario shape")
    for index, (expected, actual) in enumerate(zip(graph.nodes, point.nodes, strict=True)):
        expected_parent = None if expected.parent_key is None else graph.nodes.index(graph.node_map()[expected.parent_key])
        actual_parent = None if actual.parent_id is None else node_indices[actual.parent_id]
        point_seed = (
            f"{entry.point_id}:{entry.topology_id}:{selection.tier_profile_id}:"
            f"w{selection.working_set_blocks}:c{selection.context_limit}:"
            f"n{selection.trace_request_count}"
        )
        if (
            expected_parent != actual_parent
            or actual.content_id != _opaque("cn", point_seed, expected.key)
        ):
            raise ValueError("content graph differs from registered topology")
    for expected, actual in zip(graph.requests, point.requests, strict=True):
        if (
            node_indices[actual.leaf_id] != graph.nodes.index(graph.node_map()[expected.leaf_key])
            or (None if actual.parent_request_id is None else request_indices[actual.parent_request_id]) != expected.parent_index
            or (None if actual.depends_on_request_id is None else request_indices[actual.depends_on_request_id]) != expected.dependency_index
        ):
            raise ValueError("request graph differs from registered topology")
    if any(not _OPAQUE_CONTENT.fullmatch(node.content_id) for node in point.nodes) or any(
        not _OPAQUE_REQUEST.fullmatch(request.request_id) for request in point.requests
    ):
        raise ValueError("v3 request/content IDs must be opaque")
    stable_blocks = sum(
        actual.block_count for expected, actual in zip(graph.nodes, point.nodes, strict=True)
        if expected.stable
    )
    if stable_blocks != contract.expected_repeated_working_set_blocks:
        raise ValueError("registered repeated working set does not match compiled blocks")
    counts = Counter(request.score_window for request in point.requests)
    if counts != {window.window_id: window.request_count for window in contract.windows.windows}:
        raise ValueError("business point differs from explicit window counts")


def build_business_workload(
    catalog_id: str,
    *,
    tier_profile_id: str | None = None,
    working_set_blocks: int | None = None,
    context_limit: int | None = None,
    trace_request_count: int | None = None,
    pressure_intensity: float | None = None,
) -> WorkloadPointSpec:
    try:
        entry = BUSINESS_WORKLOAD_CATALOG[catalog_id]
    except KeyError as exc:
        raise ValueError(f"unknown business catalog ID: {catalog_id}") from exc
    selection = _selection(
        entry,
        tier_profile_id,
        working_set_blocks,
        context_limit,
        trace_request_count,
        pressure_intensity,
    )
    profile = TIER_PROFILE_REGISTRY[selection.tier_profile_id]
    if selection.context_limit > profile.max_model_len:
        raise ValueError("selected context exceeds the capacity profile limit")
    windows = scale_windows(selection.trace_request_count)
    template = BUSINESS_TEMPLATE_REGISTRY[entry.template_id]
    graph = _registered_graph(entry, windows, selection)
    nodes, requests, analysis, arrival = _compile_graph(
        entry, template, graph, profile, windows, selection
    )
    bound_windows = windows.bind(
        {
            window.window_id: tuple(
                request.request_id for request in requests
                if request.score_window == window.window_id
            )
            for window in windows.windows
        }
    )
    stable_expected = (
        selection.working_set_blocks if any(node.stable for node in graph.nodes) else 0
    )
    probe = next(
        request for request, access in reversed(tuple(zip(requests, graph.requests, strict=True)))
        if graph.node_map()[access.leaf_key].stable and request.score_window in windows.score_windows
    ) if stable_expected else requests[-1]
    point = WorkloadPointSpec(
        point_id=_point_id(entry, selection),
        role=entry.role,
        block_tokens=profile.block_tokens,
        nodes=nodes,
        requests=requests,
        resource_pool=ResourcePoolSpec(
            f"{BUSINESS_WORKLOAD_FAMILY}-{profile.tier_profile_id}-pool",
            sum(profile.tier_blocks),
            ("model-a",),
        ),
        description=template.description,
        tier_capacity=TierCapacitySpec(
            *profile.tier_blocks,
            _expected_zones(graph, nodes, windows, profile),
        ),
        score_phases=windows.score_windows,
        output_probe=bool(stable_expected),
        output_probe_request_id=probe.request_id if stable_expected else None,
        output_probe_expected_source="any_reused" if stable_expected else None,
        trace_kind=BUSINESS_WORKLOAD_FAMILY,
        session_count=len(template.tenant_identities),
        epoch_count=len(windows.windows),
        scored_window_phases=windows.score_windows,
        arrival_process=arrival,
        business_workload=BusinessWorkloadContractSpec(
            catalog_id=entry.catalog_id,
            template_id=entry.template_id,
            topology_id=entry.topology_id,
            pressure_injection_id=entry.pressure_injection_id,
            design_reference_ids=template.design_reference_ids,
            selection=selection,
            tier_profile=profile,
            windows=bound_windows,
            arrival=arrival,
            analysis_mapping=analysis,
            registry_binding=entry.registry_binding,
            arm_identities=_ARMS,
            expected_repeated_working_set_blocks=stable_expected,
            reportable=(
                selection.trace_request_count >= entry.axes.minimum_reportable_trace_request_count
            ),
        ),
    )
    validate_business_workload_point(point)
    return point


def build_business_workloads() -> tuple[WorkloadPointSpec, ...]:
    return tuple(build_business_workload(catalog_id) for catalog_id in BUSINESS_WORKLOAD_CATALOG)


__all__ = [
    "build_business_workload",
    "build_business_workloads",
    "validate_business_workload_point",
]
