"""Scenario graph IR and topology-independent pressure transforms."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .business_ir import PressureInjectionSpec, WindowContractSpec


@dataclass(frozen=True)
class ScenarioNode:
    key: str
    parent_key: str | None
    weight: int
    sharing_scope: str
    tenant_index: int
    semantic_role: str
    text: str
    design_reference_id: str
    stable: bool = True
    pressure_only: bool = False


@dataclass(frozen=True)
class ScenarioRequest:
    leaf_key: str
    window_index: int
    tenant_index: int
    semantic_role: str
    text: str
    labels: tuple[tuple[str, str], ...]
    parent_index: int | None = None
    dependency_index: int | None = None
    output_scale: int = 1
    pressure_only: bool = False


@dataclass(frozen=True)
class ScenarioGraph:
    topology_id: str
    nodes: tuple[ScenarioNode, ...]
    requests: tuple[ScenarioRequest, ...]

    def node_map(self) -> dict[str, ScenarioNode]:
        return {node.key: node for node in self.nodes}

    def validate(self, windows: WindowContractSpec) -> None:
        nodes = self.node_map()
        if len(nodes) != len(self.nodes) or not self.nodes or not self.requests:
            raise ValueError("scenario graph must have unique nodes and requests")
        for node in self.nodes:
            if (
                node.weight <= 0
                or node.sharing_scope
                not in {"public_shared", "tenant_shared", "tenant_private"}
                or len(node.text.strip()) < 32
                or node.design_reference_id == ""
            ):
                raise ValueError("scenario node is incomplete")
            if node.parent_key is not None and node.parent_key not in nodes:
                raise ValueError("scenario node parent is missing")
        counts = [0] * len(windows.windows)
        observations: dict[str, int] = {node.key: 0 for node in self.nodes}
        for index, request in enumerate(self.requests):
            if request.leaf_key not in nodes or not 0 <= request.window_index < len(counts):
                raise ValueError("scenario request target is invalid")
            if len(request.text.strip()) < 32:
                raise ValueError("scenario request needs real semantic text")
            for relation in (request.parent_index, request.dependency_index):
                if relation is not None and not 0 <= relation < index:
                    raise ValueError("scenario request relation must point backward")
            if request.parent_index is not None:
                parent = self.requests[request.parent_index]
                if nodes[request.leaf_key].parent_key != parent.leaf_key:
                    raise ValueError("request parent must match graph lineage")
                if parent.tenant_index != request.tenant_index:
                    raise ValueError("request parent must remain in one tenant/session")
            if request.dependency_index is not None and (
                self.requests[request.dependency_index].tenant_index
                != request.tenant_index
            ):
                raise ValueError("request dependency must remain in one tenant/session")
            counts[request.window_index] += 1
            if windows.windows[request.window_index].role == "score":
                key: str | None = request.leaf_key
                while key is not None:
                    observations[key] += 1
                    key = nodes[key].parent_key
        if counts != [window.request_count for window in windows.windows]:
            raise ValueError("scenario requests do not match variable window counts")
        missing_reuse = [
            node.key
            for node in self.nodes
            if node.stable and observations[node.key] < 2
        ]
        if missing_reuse:
            raise ValueError(
                "every stable token-chain component must repeat in score: "
                + ", ".join(missing_reuse)
            )
        if any(observations[node.key] > 1 for node in self.nodes if not node.stable):
            raise ValueError("cold scenario components must not be reused")


class GraphAssembly:
    def __init__(self, topology_id: str, windows: WindowContractSpec) -> None:
        self.topology_id = topology_id
        self.windows = windows
        self.nodes: list[ScenarioNode] = []
        self.requests: list[ScenarioRequest] = []
        self._counts = [0] * len(windows.windows)
        self._nodes_by_key: dict[str, ScenarioNode] = {}

    def node(self, node: ScenarioNode) -> None:
        if node.key in self._nodes_by_key:
            raise ValueError(f"duplicate scenario node: {node.key}")
        self.nodes.append(node)
        self._nodes_by_key[node.key] = node

    def request(self, request: ScenarioRequest) -> int:
        if self._counts[request.window_index] >= self.windows.windows[
            request.window_index
        ].request_count:
            raise ValueError("scenario core exceeds its registered window")
        index = len(self.requests)
        self.requests.append(request)
        self._counts[request.window_index] += 1
        return index

    def remaining(self, window_index: int) -> int:
        return (
            self.windows.windows[window_index].request_count
            - self._counts[window_index]
        )

    def fill(
        self,
        window_index: int,
        leaves: tuple[str, ...],
        *,
        role: str,
        labels: tuple[tuple[str, str], ...] = (),
        tenant_offset: int = 0,
        pressure_reference: str | None = None,
        pressure_tenants: tuple[int, ...] = tuple(range(8)),
    ) -> None:
        pressure_slots = (
            min(
                self.remaining(window_index),
                max(1, self.windows.windows[window_index].request_count // 40),
            )
            if pressure_reference is not None
            else 0
        )
        for slot in range(self.remaining(window_index) - pressure_slots):
            leaf = leaves[(slot + window_index) % len(leaves)]
            node = self._nodes_by_key[leaf]
            tenant_index = (
                node.tenant_index
                if node.sharing_scope == "tenant_private"
                else (slot + tenant_offset) % 8
            )
            self.request(
                ScenarioRequest(
                    leaf,
                    window_index,
                    tenant_index,
                    role,
                    f"Continue the {role.replace('_', ' ')} operation using its exact retained graph state and current evidence.",
                    labels + (("access", "steady_revisit"),),
                )
            )
        if pressure_reference is not None:
            self.reserve_pressure(
                window_index, pressure_reference, tenant_indices=pressure_tenants
            )

    def reserve_pressure(
        self,
        window_index: int,
        reference: str,
        *,
        tenant_indices: tuple[int, ...] = tuple(range(8)),
    ) -> None:
        if not tenant_indices:
            raise ValueError("pressure slots need at least one eligible tenant")
        slot_count = self.remaining(window_index)
        for slot in range(slot_count):
            tenant_index = tenant_indices[(window_index + slot) % len(tenant_indices)]
            key = f"pressure-slot-{window_index}-{slot}"
            self.node(
                ScenarioNode(
                    key,
                    None,
                    1,
                    "tenant_private",
                    tenant_index,
                    "reserved_pressure_slot",
                    "This reserved pressure-only slot carries independent one-shot evidence and never replaces a business operation.",
                    reference,
                    stable=False,
                    pressure_only=True,
                )
            )
            self.request(
                ScenarioRequest(
                    key,
                    window_index,
                    tenant_index,
                    "reserved_pressure_slot",
                    "Consume the pressure-only slot without changing any business graph operation or dependency.",
                    (("slot_kind", "pressure_only"),),
                    pressure_only=True,
                )
            )

    def finish(self) -> ScenarioGraph:
        graph = ScenarioGraph(self.topology_id, tuple(self.nodes), tuple(self.requests))
        graph.validate(self.windows)
        return graph


def inject_pressure(
    graph: ScenarioGraph,
    windows: WindowContractSpec,
    pressure: PressureInjectionSpec,
    intensity: float,
) -> ScenarioGraph:
    """Bind reserved pressure-only slots without replacing business operations."""
    if pressure.guardrail:
        return graph
    nodes = list(graph.nodes)
    requests = list(graph.requests)
    for window_index, window in enumerate(windows.windows):
        candidates = [
            index
            for index, request in enumerate(requests)
            if request.window_index == window_index and request.pressure_only
        ]
        for cold_ordinal, request_index in enumerate(candidates):
            original = requests[request_index]
            key = original.leaf_key
            node_index = next(
                index for index, node in enumerate(nodes) if node.key == key
            )
            nodes[node_index] = replace(
                nodes[node_index],
                semantic_role="one_shot_pressure_evidence",
                text="One-shot pressure evidence records a new fact bundle deliberately unrelated to reusable business history.",
            )
            labels = dict(original.labels)
            labels.update(
                {
                    "pressure_injection": pressure.injection_id,
                    "pressure_access": "one_shot_cold",
                    "pressure_intensity": f"{intensity:g}",
                }
            )
            dependency = None
            if pressure.mechanism == "tenant-burst-delayed-branch" and window_index >= 2:
                prior = [
                    index
                    for index, candidate in enumerate(requests)
                    if candidate.window_index == window_index - 2
                    and candidate.tenant_index == original.tenant_index
                    and not candidate.pressure_only
                ]
                dependency = prior[-1] if prior else None
                if dependency is not None:
                    labels["pressure_delay_windows"] = "2"
            requests[request_index] = replace(
                original,
                semantic_role="pressure_evidence",
                text="Inspect the newly injected one-shot evidence without changing the underlying business scenario semantics.",
                labels=tuple(sorted(labels.items())),
                parent_index=None,
                dependency_index=dependency,
            )
    result = ScenarioGraph(graph.topology_id, tuple(nodes), tuple(requests))
    result.validate(windows)
    return result


__all__ = [
    "GraphAssembly",
    "ScenarioGraph",
    "ScenarioNode",
    "ScenarioRequest",
    "inject_pressure",
]
