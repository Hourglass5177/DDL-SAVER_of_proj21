"""Data model for canonical native workloads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .business_ir import (
        ArrivalProcessSpec,
        BusinessWorkloadContractSpec,
        PromptSegmentSpec,
    )


@dataclass(frozen=True)
class ContentNode:
    content_id: str
    parent_id: str | None
    block_count: int
    namespace: str = "model-a"
    sharing_scope: str = "content_shared"
    block_bytes: int = 1
    prompt_segments: tuple[PromptSegmentSpec, ...] = ()
    owner_tenant_id: str | None = None
    shared_identity_id: str | None = None


@dataclass(frozen=True)
class RequestSpec:
    request_id: str
    timestamp: float
    leaf_id: str
    suffix_blocks: int
    output_tokens: int
    phase: str
    scenario: str
    tenant_id: str = "shared"
    namespace: str = "model-a"
    model_route: str = "model-a"
    parent_request_id: str | None = None
    depends_on_request_id: str | None = None
    suffix_tokens: int | None = None
    epoch: int | None = None
    score_window: str | None = None
    session_id: str | None = None
    shared_identity_id: str | None = None
    prompt_segments: tuple[PromptSegmentSpec, ...] = ()


@dataclass(frozen=True)
class RequestAnalysisSpec:
    request_id: str
    labels: tuple[tuple[str, str], ...]

    def label_map(self) -> dict[str, str]:
        result = dict(self.labels)
        if len(result) != len(self.labels):
            raise ValueError("request analysis labels must be unique")
        return result


@dataclass(frozen=True)
class ResourcePoolSpec:
    pool_id: str
    capacity_bytes: int
    shared_namespaces: tuple[str, ...]


@dataclass(frozen=True)
class TierCapacitySpec:
    gpu_blocks: int
    cpu_blocks: int
    ssd_blocks: int
    expected_zone_by_phase: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class WorkloadPointSpec:
    point_id: str
    role: str
    block_tokens: int
    nodes: tuple[ContentNode, ...]
    requests: tuple[RequestSpec, ...]
    resource_pool: ResourcePoolSpec
    description: str
    tier_capacity: TierCapacitySpec | None = None
    score_phases: tuple[str, ...] = ()
    output_probe: bool = False
    output_probe_request_id: str | None = None
    output_probe_expected_source: str | None = None
    trace_kind: str = "canonical"
    session_count: int | None = None
    epoch_count: int | None = None
    scored_window_phases: tuple[str, ...] = ()
    arrival_process: ArrivalProcessSpec | None = None
    business_workload: BusinessWorkloadContractSpec | None = None

    def node_map(self) -> dict[str, ContentNode]:
        return {node.content_id: node for node in self.nodes}

    def content_path(self, leaf_id: str) -> tuple[ContentNode, ...]:
        nodes = self.node_map()
        path: list[ContentNode] = []
        seen: set[str] = set()
        current = leaf_id
        while current:
            if current in seen:
                raise ValueError(f"content graph contains a cycle at {current}")
            seen.add(current)
            try:
                node = nodes[current]
            except KeyError as exc:
                raise ValueError(
                    f"request references unknown content node {current}"
                ) from exc
            path.append(node)
            current = node.parent_id or ""
        path.reverse()
        return tuple(path)

    def validate(self) -> None:
        if not self.point_id or self.role not in {
            "calibration",
            "guardrail",
            "adaptability",
        }:
            raise ValueError("workload point needs a valid identity and role")
        if self.block_tokens <= 0 or self.resource_pool.capacity_bytes <= 0:
            raise ValueError("workload geometry and capacity must be positive")
        if not self.nodes or not self.requests:
            raise ValueError("workload point must contain content and requests")
        node_ids = [node.content_id for node in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("content node IDs must be unique")
        request_ids = [request.request_id for request in self.requests]
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("request IDs must be unique")
        if [request.timestamp for request in self.requests] != sorted(
            request.timestamp for request in self.requests
        ):
            raise ValueError("request timestamps must be nondecreasing")
        namespaces = set(self.resource_pool.shared_namespaces)
        if not namespaces:
            raise ValueError("resource pool must name its shared namespaces")
        if self.tier_capacity is not None:
            capacities = (
                self.tier_capacity.gpu_blocks,
                self.tier_capacity.cpu_blocks,
                self.tier_capacity.ssd_blocks,
            )
            if any(capacity <= 0 for capacity in capacities):
                raise ValueError("nominal tier capacities must be positive")
            if sum(capacities) != self.resource_pool.capacity_bytes:
                raise ValueError("tier capacities must sum to the resource pool")
            phases = {request.phase for request in self.requests}
            expected = dict(self.tier_capacity.expected_zone_by_phase)
            if set(expected) != phases or len(expected) != len(
                self.tier_capacity.expected_zone_by_phase
            ):
                raise ValueError("tier pressure phases need one expected zone each")
            if not set(expected.values()).issubset(
                {"gpu", "cpu", "ssd", "overflow"}
            ):
                raise ValueError(
                    "tier pressure zone must be gpu, cpu, ssd, or overflow"
                )
        block_bytes_by_namespace: dict[str, int] = {}
        for node in self.nodes:
            if not node.content_id or node.block_count <= 0 or node.block_bytes <= 0:
                raise ValueError("content node identity and geometry must be positive")
            if node.namespace not in namespaces:
                raise ValueError("content node namespace is outside the resource pool")
            if node.sharing_scope not in {
                "content_shared",
                "public_shared",
                "tenant_shared",
                "tenant_private",
            }:
                raise ValueError("content node sharing scope is invalid")
            if node.sharing_scope == "tenant_private" and not node.owner_tenant_id:
                raise ValueError("private content needs an owner tenant")
            if node.sharing_scope == "tenant_shared" and not node.shared_identity_id:
                raise ValueError("tenant-shared content needs a shared identity")
            for segment in node.prompt_segments:
                segment.validate()
            previous_block_bytes = block_bytes_by_namespace.setdefault(
                node.namespace, node.block_bytes
            )
            if previous_block_bytes != node.block_bytes:
                raise ValueError("one namespace cannot mix block byte geometries")
            if node.parent_id is not None:
                parent_path = self.content_path(node.parent_id)
                if parent_path[-1].namespace != node.namespace:
                    raise ValueError("content parent and child must share a namespace")
        requests_by_id: dict[str, RequestSpec] = {}
        for request in self.requests:
            path = self.content_path(request.leaf_id)
            if (
                request.suffix_blocks < 0
                or request.suffix_tokens is not None
                and request.suffix_tokens < 0
                or request.output_tokens <= 0
            ):
                raise ValueError(
                    "request suffix must be nonnegative and output length positive"
                )
            if request.namespace not in namespaces:
                raise ValueError("request namespace is outside the resource pool")
            if any(node.namespace != request.namespace for node in path):
                raise ValueError("request namespace disagrees with its content path")
            leaf = path[-1]
            if (
                leaf.sharing_scope == "tenant_private"
                and leaf.owner_tenant_id != request.tenant_id
            ):
                raise ValueError("request cannot cross a tenant-private identity")
            if (
                leaf.sharing_scope == "tenant_shared"
                and leaf.shared_identity_id != request.shared_identity_id
            ):
                raise ValueError("request cannot cross a tenant-shared identity")
            for segment in request.prompt_segments:
                segment.validate()
            if request.parent_request_id is not None:
                parent_request = requests_by_id.get(request.parent_request_id)
                if parent_request is None:
                    raise ValueError("request parent must precede its child")
                leaf = path[-1]
                if leaf.parent_id != parent_request.leaf_id:
                    raise ValueError(
                        "request parent must match the content parent lineage"
                    )
                if parent_request.namespace != request.namespace:
                    raise ValueError("request parent and child must share a namespace")
            dependency_id = (
                request.depends_on_request_id or request.parent_request_id
            )
            if dependency_id is not None and dependency_id not in requests_by_id:
                raise ValueError("request dependency must precede the request")
            requests_by_id[request.request_id] = request
        phases = {request.phase for request in self.requests}
        if not set(self.score_phases).issubset(phases):
            raise ValueError("score phases must name workload phases")
        if self.output_probe_request_id not in {None, *request_ids}:
            raise ValueError("output probe target must name a workload request")
        if self.session_count is not None and self.session_count <= 0:
            raise ValueError("workload session count must be positive")
        if self.epoch_count is not None and self.epoch_count <= 0:
            raise ValueError("workload epoch count must be positive")
        if self.arrival_process is not None:
            self.arrival_process.validate(len(self.requests))
            expected_offsets = self.arrival_process.offsets(
                len(self.requests),
                session_ids=tuple(
                    request.session_id or request.tenant_id
                    for request in self.requests
                ),
            )
            if tuple(request.timestamp for request in self.requests) != expected_offsets:
                raise ValueError("request timestamps disagree with the arrival contract")
        if self.business_workload is not None:
            self.business_workload.validate(tuple(request_ids))
            if self.business_workload.arrival != self.arrival_process:
                raise ValueError("business and point arrival contracts disagree")
            tier_profile = self.business_workload.tier_profile
            if self.block_tokens != tier_profile.block_tokens:
                raise ValueError("business block geometry disagrees with the point")
            if self.tier_capacity is None or (
                self.tier_capacity.gpu_blocks,
                self.tier_capacity.cpu_blocks,
                self.tier_capacity.ssd_blocks,
            ) != tier_profile.tier_blocks:
                raise ValueError("business tier geometry disagrees with the point")
        window_ids = {
            request.score_window or request.phase for request in self.requests
        }
        if not set(self.scored_window_phases).issubset(window_ids):
            raise ValueError("scored windows must name workload analysis windows")
