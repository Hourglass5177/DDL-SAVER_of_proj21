"""Pure contracts for policy-discriminative workload descriptions."""

from __future__ import annotations

from dataclasses import dataclass


WORKLOAD_SUITE_SCHEMA_VERSION = "saver.policy-workload-suite.v1"
WORKLOAD_MANIFEST_SCHEMA_VERSION = "saver.policy-workload-manifest.v1"
WORKLOAD_CANONICAL_SCHEMA_VERSION = "saver.policy-workload-canonical.v1"
WORKLOAD_QUALITY_SCHEMA_VERSION = "saver.policy-workload-quality.v1"


@dataclass(frozen=True)
class ContentNode:
    content_id: str
    parent_id: str | None
    block_count: int
    namespace: str = "model-a"
    sharing_scope: str = "content_shared"
    block_bytes: int = 1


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


@dataclass(frozen=True)
class ResourcePoolSpec:
    pool_id: str
    capacity_bytes: int
    shared_namespaces: tuple[str, ...]


@dataclass(frozen=True)
class WorkloadPointSpec:
    point_id: str
    role: str
    block_tokens: int
    nodes: tuple[ContentNode, ...]
    requests: tuple[RequestSpec, ...]
    resource_pool: ResourcePoolSpec
    description: str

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
        block_bytes_by_namespace: dict[str, int] = {}
        for node in self.nodes:
            if not node.content_id or node.block_count <= 0 or node.block_bytes <= 0:
                raise ValueError("content node identity and geometry must be positive")
            if node.namespace not in namespaces:
                raise ValueError("content node namespace is outside the resource pool")
            previous_block_bytes = block_bytes_by_namespace.setdefault(
                node.namespace, node.block_bytes
            )
            if previous_block_bytes != node.block_bytes:
                raise ValueError("one namespace cannot mix block byte geometries")
            if node.parent_id is not None:
                parent_path = self.content_path(node.parent_id)
                if parent_path[-1].namespace != node.namespace:
                    raise ValueError("content parent and child must share a namespace")
        for request in self.requests:
            path = self.content_path(request.leaf_id)
            if request.suffix_blocks <= 0 or request.output_tokens <= 0:
                raise ValueError("request suffix and output length must be positive")
            if request.namespace not in namespaces:
                raise ValueError("request namespace is outside the resource pool")
            if any(node.namespace != request.namespace for node in path):
                raise ValueError("request namespace disagrees with its content path")


@dataclass(frozen=True)
class WorkloadSuiteSpec:
    suite_id: str
    points: tuple[WorkloadPointSpec, ...]

    def validate(self) -> None:
        if not self.suite_id or len(self.points) != 8:
            raise ValueError("policy workload suite must contain exactly eight points")
        point_ids = [point.point_id for point in self.points]
        if len(point_ids) != len(set(point_ids)):
            raise ValueError("workload point IDs must be unique")
        if sum(point.role == "calibration" for point in self.points) != 1:
            raise ValueError("workload suite must contain one calibration point")
        for point in self.points:
            point.validate()
