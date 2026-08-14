"""Declarative business workload v3 contracts.

This module contains no catalog data and no compiler.  Numeric limits are
profile values selected from registered axes, never schema-wide constants.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from string import hexdigits
from urllib.parse import urlparse

from .model import RequestAnalysisSpec

BUSINESS_WORKLOAD_ROW_SCHEMA_VERSION = "saver.business-workload-row.v3"
BUSINESS_WORKLOAD_TRACE_SCHEMA_VERSION = "saver.business-workload-trace.v3"
BUSINESS_WORKLOAD_SUITE_SCHEMA_VERSION = "saver.business-workload-suite.v3"
_PLACEHOLDER = re.compile(
    r"(?:\b(?:lorem ipsum|placeholder|todo|tbd)\b|<placeholder>)",
    re.IGNORECASE,
)
_OPAQUE_ID = re.compile(r"(?:tn|ss|pi|sh)_[0-9a-f]{16,24}\Z")


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in hexdigits for character in value)


@dataclass(frozen=True)
class PromptSegmentSpec:
    segment_id: str
    semantic_role: str
    text: str
    sharing_scope: str
    design_reference_id: str

    def validate(self) -> None:
        if not self.segment_id or not self.semantic_role or not self.design_reference_id:
            raise ValueError("prompt segment identity must be complete")
        if self.sharing_scope not in {
            "public_shared",
            "tenant_shared",
            "tenant_private",
            "request_private",
        }:
            raise ValueError("prompt segment sharing scope is invalid")
        if len(self.text.strip()) < 32 or _PLACEHOLDER.search(self.text):
            raise ValueError("prompt segment must contain real semantic content")


@dataclass(frozen=True)
class DesignReferenceSpec:
    """A pinned design reference, not a claim about downloaded artifact bytes."""

    reference_id: str
    revision: str
    url: str
    semantic_use: str
    registry_digest: str
    artifact_sha256: str | None = None

    def validate(self) -> None:
        parsed = urlparse(self.url)
        if (
            not self.reference_id
            or not self.revision
            or parsed.scheme != "https"
            or not parsed.netloc
            or not self.semantic_use
            or not _is_sha256(self.registry_digest)
        ):
            raise ValueError("design reference provenance is incomplete")
        if self.artifact_sha256 is not None and not _is_sha256(self.artifact_sha256):
            raise ValueError("declared artifact hash must be sha256")


@dataclass(frozen=True)
class TenantIdentitySpec:
    tenant_id: str
    session_id: str
    private_identity_id: str
    shared_identity_id: str

    def validate(self) -> None:
        identities = (
            self.tenant_id,
            self.session_id,
            self.private_identity_id,
            self.shared_identity_id,
        )
        if any(not _OPAQUE_ID.fullmatch(identity) for identity in identities):
            raise ValueError("tenant private/shared identities must be opaque")
        if len(set(identities[:3])) != 3:
            raise ValueError("tenant private identities must be distinct")


@dataclass(frozen=True)
class ArrivalProcessSpec:
    kind: str
    fixed_interval_ms: float | None = None
    explicit_offsets_ms: tuple[float, ...] = ()
    session_think_ms: tuple[float, ...] = ()
    fanout_size: int | None = None
    fanout_interval_ms: float | None = None
    intra_fanout_ms: float = 0.0

    def validate(self, request_count: int | None = None) -> None:
        if self.kind not in {"fixed", "explicit", "session-think", "fanout"}:
            raise ValueError("arrival process kind is invalid")
        if self.kind == "fixed":
            if self.fixed_interval_ms is None or self.fixed_interval_ms <= 0:
                raise ValueError("fixed arrival needs a positive interval")
        elif self.kind == "explicit":
            if not self.explicit_offsets_ms:
                raise ValueError("explicit arrival needs offsets")
            if request_count is not None and len(self.explicit_offsets_ms) != request_count:
                raise ValueError("explicit arrival must cover every request")
            if tuple(sorted(self.explicit_offsets_ms)) != self.explicit_offsets_ms:
                raise ValueError("explicit arrival offsets must be nondecreasing")
        elif self.kind == "session-think":
            if not self.session_think_ms or any(
                delay <= 0 for delay in self.session_think_ms
            ):
                raise ValueError("session-think arrival needs positive delays")
        elif (
            self.fanout_size is None
            or self.fanout_size <= 1
            or self.fanout_interval_ms is None
            or self.fanout_interval_ms <= 0
            or self.intra_fanout_ms < 0
            or self.intra_fanout_ms * (self.fanout_size - 1)
            >= self.fanout_interval_ms
        ):
            raise ValueError("fanout arrival geometry is invalid")

    def offsets(
        self,
        request_count: int,
        *,
        session_ids: tuple[str, ...] = (),
    ) -> tuple[float, ...]:
        self.validate(request_count)
        if request_count <= 0:
            raise ValueError("arrival process needs requests")
        if self.kind == "fixed":
            interval = float(self.fixed_interval_ms or 0.0)
            return tuple(index * interval for index in range(request_count))
        if self.kind == "explicit":
            return self.explicit_offsets_ms
        if self.kind == "fanout":
            size = int(self.fanout_size or 0)
            interval = float(self.fanout_interval_ms or 0.0)
            return tuple(
                (index // size) * interval + (index % size) * self.intra_fanout_ms
                for index in range(request_count)
            )
        if len(session_ids) != request_count:
            raise ValueError("session-think arrival needs one session per request")
        next_ready: dict[str, float] = {}
        offsets: list[float] = []
        floor = 0.0
        for index, session_id in enumerate(session_ids):
            offset = max(floor, next_ready.get(session_id, 0.0))
            offsets.append(offset)
            next_ready[session_id] = offset + self.session_think_ms[
                index % len(self.session_think_ms)
            ]
            floor = offset
        return tuple(offsets)

    def manifest(self, request_count: int) -> dict[str, object]:
        payload: dict[str, object] = {
            "kind": self.kind,
            "authoritative": True,
            "request_count": request_count,
        }
        if self.kind == "fixed":
            payload["fixed_interval_ms"] = self.fixed_interval_ms
        elif self.kind == "explicit":
            payload["explicit_offsets_ms"] = list(self.explicit_offsets_ms)
        elif self.kind == "session-think":
            payload["session_think_ms"] = list(self.session_think_ms)
        else:
            payload.update(
                {
                    "fanout_size": self.fanout_size,
                    "fanout_interval_ms": self.fanout_interval_ms,
                    "intra_fanout_ms": self.intra_fanout_ms,
                }
            )
        return payload


@dataclass(frozen=True)
class WindowSpec:
    window_id: str
    role: str
    request_count: int
    request_ids: tuple[str, ...] = ()

    def validate(self) -> None:
        if not self.window_id or self.role not in {"warmup", "score", "cooldown"}:
            raise ValueError("window identity and role are invalid")
        if self.request_count <= 0:
            raise ValueError("window request count must be positive")
        if self.request_ids and len(self.request_ids) != self.request_count:
            raise ValueError("window request IDs disagree with its count")
        if len(set(self.request_ids)) != len(self.request_ids):
            raise ValueError("window request IDs must be unique")


@dataclass(frozen=True)
class WindowContractSpec:
    windows: tuple[WindowSpec, ...]

    @property
    def window_ids(self) -> tuple[str, ...]:
        return tuple(window.window_id for window in self.windows)

    @property
    def score_windows(self) -> tuple[str, ...]:
        return tuple(window.window_id for window in self.windows if window.role == "score")

    @property
    def request_count(self) -> int:
        return sum(window.request_count for window in self.windows)

    def validate(self, *, require_bound_ids: bool = False) -> None:
        if not self.windows:
            raise ValueError("window contract must not be empty")
        for window in self.windows:
            window.validate()
        if len(set(self.window_ids)) != len(self.windows) or not self.score_windows:
            raise ValueError("window IDs must be unique and include scored windows")
        roles = tuple(window.role for window in self.windows)
        order = {"warmup": 0, "score": 1, "cooldown": 2}
        if roles != tuple(sorted(roles, key=order.get)):
            raise ValueError("warmup/score/cooldown windows must be ordered")
        bound = tuple(
            request_id for window in self.windows for request_id in window.request_ids
        )
        if require_bound_ids and any(not window.request_ids for window in self.windows):
            raise ValueError("materialized windows must bind explicit request IDs")
        if bound and len(set(bound)) != len(bound):
            raise ValueError("window request IDs must be globally unique")

    def bind(self, request_ids_by_window: dict[str, tuple[str, ...]]) -> WindowContractSpec:
        if set(request_ids_by_window) != set(self.window_ids):
            raise ValueError("window binding must name every window")
        result = WindowContractSpec(
            tuple(
                replace(window, request_ids=request_ids_by_window[window.window_id])
                for window in self.windows
            )
        )
        result.validate(require_bound_ids=True)
        return result


@dataclass(frozen=True)
class TierProfileSpec:
    tier_profile_id: str
    block_tokens: int
    max_model_len: int
    output_tokens: int
    tier_blocks: tuple[int, int, int]
    parameter_origin: str

    def validate(self) -> None:
        values = (
            self.block_tokens,
            self.max_model_len,
            self.output_tokens,
            *self.tier_blocks,
        )
        if not self.tier_profile_id or any(value <= 0 for value in values):
            raise ValueError("tier profile values must be positive")
        if self.output_tokens >= self.max_model_len:
            raise ValueError("tier profile output length must fit its model limit")
        if not self.parameter_origin:
            raise ValueError("tier profile parameter origin must be declared")


@dataclass(frozen=True)
class WorkingSetAnchorSpec:
    tier_profile_id: str
    anchor_id: str
    working_set_blocks: int
    expected_boundary: str

    def validate(self) -> None:
        if (
            not self.tier_profile_id
            or not self.anchor_id
            or self.working_set_blocks <= 0
            or self.expected_boundary
            not in {"gpu", "gpu_cpu", "gpu_cpu_ssd", "overflow"}
        ):
            raise ValueError("working-set anchor is invalid")


@dataclass(frozen=True)
class WorkingSetSweepPointSpec:
    tier_profile_id: str
    working_set_blocks: int
    pressure_zone: str
    boundary_relation: str
    anchor_id: str | None = None

    def validate(self) -> None:
        if (
            not self.tier_profile_id
            or self.working_set_blocks <= 0
            or self.pressure_zone
            not in {"gpu", "gpu_cpu", "gpu_cpu_ssd", "overflow"}
            or self.boundary_relation not in {"before", "at", "after", "overflow"}
            or (self.boundary_relation == "at" and self.anchor_id is None)
        ):
            raise ValueError("working-set sweep point is invalid")


@dataclass(frozen=True)
class AxisSelectionSpec:
    tier_profile_id: str
    working_set_blocks: int
    context_limit: int
    trace_request_count: int
    pressure_intensity: float


@dataclass(frozen=True)
class ExperimentAxesSpec:
    feasible_selections: tuple[AxisSelectionSpec, ...]
    default_selection: AxisSelectionSpec
    minimum_reportable_trace_request_count: int

    @property
    def tier_profile_ids(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(item.tier_profile_id for item in self.feasible_selections)
        )

    @property
    def working_set_blocks(self) -> tuple[int, ...]:
        return tuple(
            dict.fromkeys(item.working_set_blocks for item in self.feasible_selections)
        )

    @property
    def context_limits(self) -> tuple[int, ...]:
        return tuple(
            dict.fromkeys(item.context_limit for item in self.feasible_selections)
        )

    @property
    def trace_request_counts(self) -> tuple[int, ...]:
        return tuple(
            dict.fromkeys(item.trace_request_count for item in self.feasible_selections)
        )

    @property
    def pressure_intensities(self) -> tuple[float, ...]:
        return tuple(
            dict.fromkeys(item.pressure_intensity for item in self.feasible_selections)
        )

    def validate(self) -> None:
        if (
            not self.feasible_selections
            or len(set(self.feasible_selections)) != len(self.feasible_selections)
            or self.default_selection not in self.feasible_selections
            or self.minimum_reportable_trace_request_count
            not in self.trace_request_counts
        ):
            raise ValueError("experiment axes or defaults are invalid")
        for selection in self.feasible_selections:
            if (
                not selection.tier_profile_id
                or selection.working_set_blocks <= 0
                or selection.context_limit <= 0
                or selection.trace_request_count <= 0
                or selection.pressure_intensity <= 0
            ):
                raise ValueError("feasible axis selection is invalid")


@dataclass(frozen=True)
class BusinessTemplateSpec:
    template_id: str
    description: str
    design_reference_ids: tuple[str, ...]
    prompt_segments: tuple[PromptSegmentSpec, ...]
    tenant_identities: tuple[TenantIdentitySpec, ...]
    default_pressure_injection_id: str
    arrival_process: ArrivalProcessSpec

    def validate(self) -> None:
        if (
            not self.template_id
            or not self.description
            or not self.design_reference_ids
            or len(set(self.design_reference_ids)) != len(self.design_reference_ids)
            or not self.prompt_segments
            or not self.tenant_identities
            or not self.default_pressure_injection_id
        ):
            raise ValueError("business template is incomplete")
        for segment in self.prompt_segments:
            segment.validate()
            if segment.design_reference_id not in self.design_reference_ids:
                raise ValueError("segment references an unregistered design source")
        for identity in self.tenant_identities:
            identity.validate()
        if len({item.tenant_id for item in self.tenant_identities}) != len(
            self.tenant_identities
        ):
            raise ValueError("template tenant identities must be unique")
        self.arrival_process.validate()


@dataclass(frozen=True)
class PressureInjectionSpec:
    injection_id: str
    mechanism: str
    description: str
    intensity_levels: tuple[float, ...]
    parameters: tuple[tuple[str, str], ...]
    guardrail: bool = False
    seed: int | None = None

    def validate(self) -> None:
        mechanisms = {
            "scan-drift-return",
            "reuse-probability-cost",
            "tenant-burst-delayed-branch",
            "symmetric",
            "seeded-random",
            "none",
        }
        if (
            not self.injection_id
            or self.mechanism not in mechanisms
            or not self.description
            or not self.intensity_levels
            or any(value <= 0 for value in self.intensity_levels)
            or len(dict(self.parameters)) != len(self.parameters)
        ):
            raise ValueError("pressure injection is invalid")
        if self.mechanism == "seeded-random" and self.seed is None:
            raise ValueError("random pressure must pin a seed")


@dataclass(frozen=True)
class RegistryBindingSpec:
    catalog_revision: str
    design_digest: str
    shape_contract_digest: str

    def validate(self) -> None:
        if (
            not self.catalog_revision
            or not _is_sha256(self.design_digest)
            or not _is_sha256(self.shape_contract_digest)
        ):
            raise ValueError("external registry binding is incomplete")


@dataclass(frozen=True)
class ArmIdentitySpec:
    arm_id: str
    role: str
    policy: str
    loss_semantics: str
    expert_roster: tuple[str, ...]
    frozen_options: tuple[tuple[str, str], ...] = ()

    def validate(self) -> None:
        if (
            not self.arm_id
            or self.role not in {"baseline", "candidate"}
            or not self.policy
            or not self.loss_semantics
            or len(set(self.expert_roster)) != len(self.expert_roster)
            or len(dict(self.frozen_options)) != len(self.frozen_options)
        ):
            raise ValueError("arm identity is incomplete")


@dataclass(frozen=True)
class BusinessWorkloadContractSpec:
    catalog_id: str
    template_id: str
    topology_id: str
    pressure_injection_id: str
    design_reference_ids: tuple[str, ...]
    selection: AxisSelectionSpec
    tier_profile: TierProfileSpec
    windows: WindowContractSpec
    arrival: ArrivalProcessSpec
    analysis_mapping: tuple[RequestAnalysisSpec, ...]
    registry_binding: RegistryBindingSpec
    arm_identities: tuple[ArmIdentitySpec, ...]
    expected_repeated_working_set_blocks: int
    reportable: bool
    schema_version: str = BUSINESS_WORKLOAD_TRACE_SCHEMA_VERSION

    def validate(self, request_ids: tuple[str, ...]) -> None:
        if (
            self.schema_version != BUSINESS_WORKLOAD_TRACE_SCHEMA_VERSION
            or not self.catalog_id
            or not self.template_id
            or not self.topology_id
            or not self.pressure_injection_id
            or not self.design_reference_ids
            or self.selection.tier_profile_id != self.tier_profile.tier_profile_id
            or self.selection.context_limit > self.tier_profile.max_model_len
            or self.expected_repeated_working_set_blocks < 0
        ):
            raise ValueError("business workload contract identity is invalid")
        self.tier_profile.validate()
        self.windows.validate(require_bound_ids=True)
        self.arrival.validate(len(request_ids))
        bound_ids = {
            request_id
            for window in self.windows.windows
            for request_id in window.request_ids
        }
        if self.windows.request_count != len(request_ids) or bound_ids != set(request_ids):
            raise ValueError("window contract must bind every request")
        self.registry_binding.validate()
        arm_ids = [arm.arm_id for arm in self.arm_identities]
        if len(arm_ids) != len(set(arm_ids)) or not arm_ids:
            raise ValueError("arm identities must be nonempty and unique")
        for arm in self.arm_identities:
            arm.validate()
        analysis_by_id = {item.request_id: item for item in self.analysis_mapping}
        if len(analysis_by_id) != len(self.analysis_mapping):
            raise ValueError("analysis request IDs must be unique")
        if set(analysis_by_id) != set(request_ids):
            raise ValueError("analysis mapping must cover every request")
        for item in self.analysis_mapping:
            item.label_map()


__all__ = [
    "BUSINESS_WORKLOAD_ROW_SCHEMA_VERSION",
    "BUSINESS_WORKLOAD_SUITE_SCHEMA_VERSION",
    "BUSINESS_WORKLOAD_TRACE_SCHEMA_VERSION",
    "ArmIdentitySpec",
    "ArrivalProcessSpec",
    "AxisSelectionSpec",
    "BusinessTemplateSpec",
    "BusinessWorkloadContractSpec",
    "DesignReferenceSpec",
    "ExperimentAxesSpec",
    "PressureInjectionSpec",
    "PromptSegmentSpec",
    "RegistryBindingSpec",
    "TenantIdentitySpec",
    "TierProfileSpec",
    "WindowContractSpec",
    "WindowSpec",
    "WorkingSetAnchorSpec",
    "WorkingSetSweepPointSpec",
]
