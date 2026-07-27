"""Diagnostic-only vLLM connector for same-boundary preload attestation.

This adapter deliberately lives on the public connector boundary.  It passes
the scheduler's authoritative GPU-local token count to the SAVER manager
before the ordinary offloading lookup runs; requests without the reserved
diagnostic contract retain the upstream connector behavior unchanged.  The
capacity adapter in this module uses the same public callback but records a
mixed GPU/CPU/SSD boundary instead of imposing the SSD-only same-boundary gate.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)

from .manager import SAVERTieringOffloadingManager


_DIAGNOSTIC_SCHEMA = "saver.same-boundary-preload.v1"
_DIAGNOSTIC_ROLE = "candidate"
_DIAGNOSTIC_MODE = "same-boundary-v1"
_CONTRACT_FIELD = "saver_diagnostic_gate"
_CONTRACT_KEYS = {
    "schema",
    "role",
    "probe_nonce",
    "pair_nonce",
    "pair_index",
    "require_gpu_local_absent",
}
_CAPACITY_SCHEMA = "saver.capacity-boundary.v1"
_CAPACITY_MODE = "capacity-boundary-v1"
_CAPACITY_CONTRACT_FIELD = "saver_capacity_probe"
_CAPACITY_CONTRACT_KEYS = {
    "schema",
    "run_nonce",
    "prefix_index",
    "role",
    "prompt_tokens",
    "prompt_token_ids_sha256",
}
_CAPACITY_ROLES = {"materialize", "reference", "recovery", "progress"}


def _strict_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return value


def _nonempty_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _prompt_token_evidence(request: Any) -> tuple[int, str]:
    token_ids = getattr(request, "prompt_token_ids", None)
    if not isinstance(token_ids, list) or not token_ids:
        raise ValueError("capacity request prompt_token_ids are unavailable")
    if any(isinstance(token, bool) or not isinstance(token, int) for token in token_ids):
        raise ValueError("capacity request prompt_token_ids must be integers")
    digest = hashlib.sha256(
        json.dumps(token_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return len(token_ids), digest


class SaverSameBoundaryOffloadingConnector(OffloadingConnector):
    """Bind a candidate request to a scheduler-observed local-absence proof."""

    def __init__(self, vllm_config, role, kv_cache_config) -> None:
        extra_config = getattr(
            getattr(vllm_config, "kv_transfer_config", None),
            "kv_connector_extra_config",
            None,
        )
        if not isinstance(extra_config, dict):
            raise ValueError(
                "same-boundary diagnostic connector requires extra config"
            )
        self._diagnostic_probe_nonce = _nonempty_string(
            extra_config.get("diagnostic_probe_nonce"),
            "diagnostic_probe_nonce",
        )
        self._diagnostic_pair_nonce = _nonempty_string(
            extra_config.get("diagnostic_pair_nonce"),
            "diagnostic_pair_nonce",
        )
        self._diagnostic_pair_index = _strict_int(
            extra_config.get("diagnostic_pair_index"),
            "diagnostic_pair_index",
        )
        self._diagnostic_expected_gpu_local_tokens = _strict_int(
            extra_config.get("diagnostic_expected_gpu_local_tokens"),
            "diagnostic_expected_gpu_local_tokens",
        )
        if extra_config.get("diagnostic_gate_mode") != _DIAGNOSTIC_MODE:
            raise ValueError(
                "diagnostic_gate_mode must be 'same-boundary-v1'"
            )
        if self._diagnostic_expected_gpu_local_tokens != 0:
            raise ValueError(
                "same-boundary diagnostic requires zero expected GPU-local tokens"
            )
        super().__init__(vllm_config, role, kv_cache_config)
        if self.connector_scheduler is not None and not isinstance(
            self.connector_scheduler.manager,
            SAVERTieringOffloadingManager,
        ):
            raise TypeError(
                "same-boundary diagnostic connector requires "
                "SAVERTieringOffloadingManager"
            )

    def _candidate_contract(self, request: Any) -> dict[str, object] | None:
        transfer_params = getattr(request, "kv_transfer_params", None)
        if not isinstance(transfer_params, dict):
            return None
        contract = transfer_params.get(_CONTRACT_FIELD)
        if contract is None:
            return None
        if not isinstance(contract, dict):
            raise ValueError("saver_diagnostic_gate must be an object")
        if set(contract) != _CONTRACT_KEYS:
            raise ValueError("saver_diagnostic_gate fields do not match schema")
        if contract.get("schema") != _DIAGNOSTIC_SCHEMA:
            raise ValueError("unsupported diagnostic gate schema")
        if contract.get("role") != _DIAGNOSTIC_ROLE:
            raise ValueError("diagnostic gate role must be candidate")
        if (
            contract.get("require_gpu_local_absent") is not True
            or not isinstance(contract.get("require_gpu_local_absent"), bool)
        ):
            raise ValueError("require_gpu_local_absent must be true")
        probe_nonce = _nonempty_string(
            contract.get("probe_nonce"), "probe_nonce"
        )
        pair_nonce = _nonempty_string(contract.get("pair_nonce"), "pair_nonce")
        pair_index = _strict_int(contract.get("pair_index"), "pair_index")
        if (
            probe_nonce != self._diagnostic_probe_nonce
            or pair_nonce != self._diagnostic_pair_nonce
            or pair_index != self._diagnostic_pair_index
        ):
            raise ValueError("diagnostic gate identity does not match server config")
        return contract

    def get_num_new_matched_tokens(
        self, request: Any, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        manager = self.connector_scheduler.manager
        request_id = str(getattr(request, "request_id", ""))
        try:
            contract = self._candidate_contract(request)
        except Exception as exc:
            # The request-provided contract did not authenticate itself against
            # this server.  It must not contribute probe/pair identity to a
            # diagnostic failure event.
            manager.reject_diagnostic_candidate(
                request_id=request_id,
                reason=f"adapter_{type(exc).__name__}",
            )
            return 0, False
        if contract is None:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)
        try:
            local_tokens = _strict_int(
                num_computed_tokens, "num_computed_tokens"
            )
            binding_active = manager.bind_diagnostic_candidate(
                request_id=request_id,
                schema=str(contract["schema"]),
                probe_nonce=str(contract["probe_nonce"]),
                pair_nonce=str(contract["pair_nonce"]),
                pair_index=int(contract["pair_index"]),
                gpu_local_tokens=local_tokens,
                require_gpu_local_absent=True,
            )
            # The real manager returns ``False`` only for an identical replay
            # of a request that already reached a terminal diagnostic failure.
            # Keep test doubles returning ``None`` compatible with the normal
            # upstream path, but never re-enter upstream lookup for terminal
            # same-boundary evidence.
            if binding_active is False:
                return 0, False
        except Exception as exc:
            manager.reject_diagnostic_candidate(
                request_id=request_id,
                reason=f"adapter_{type(exc).__name__}",
                trusted_contract=contract,
            )
            return 0, False
        return super().get_num_new_matched_tokens(request, num_computed_tokens)


class SaverCapacityBoundaryOffloadingConnector(OffloadingConnector):
    """Attest scheduler-local tokens for a per-request capacity oracle.

    Unlike :class:`SaverSameBoundaryOffloadingConnector`, this adapter accepts
    a nonzero GPU-local prefix and does not require an SSD-only source.  It
    authenticates exact token IDs and delegates ordinary external lookup to
    the unchanged upstream connector.
    """

    def __init__(self, vllm_config, role, kv_cache_config) -> None:
        extra_config = getattr(
            getattr(vllm_config, "kv_transfer_config", None),
            "kv_connector_extra_config",
            None,
        )
        if not isinstance(extra_config, dict):
            raise ValueError("capacity boundary connector requires extra config")
        if extra_config.get("diagnostic_gate_mode") != _CAPACITY_MODE:
            raise ValueError(
                "diagnostic_gate_mode must be 'capacity-boundary-v1'"
            )
        self._capacity_run_nonce = _nonempty_string(
            extra_config.get("capacity_run_nonce"),
            "capacity_run_nonce",
        )
        super().__init__(vllm_config, role, kv_cache_config)
        if self.connector_scheduler is not None and not isinstance(
            self.connector_scheduler.manager,
            SAVERTieringOffloadingManager,
        ):
            raise TypeError(
                "capacity boundary connector requires "
                "SAVERTieringOffloadingManager"
            )

    def _capacity_contract(self, request: Any) -> dict[str, object] | None:
        transfer_params = getattr(request, "kv_transfer_params", None)
        if not isinstance(transfer_params, dict):
            return None
        contract = transfer_params.get(_CAPACITY_CONTRACT_FIELD)
        if contract is None:
            return None
        if not isinstance(contract, dict):
            raise ValueError("saver_capacity_probe must be an object")
        if set(contract) != _CAPACITY_CONTRACT_KEYS:
            raise ValueError("saver_capacity_probe fields do not match schema")
        if contract.get("schema") != _CAPACITY_SCHEMA:
            raise ValueError("unsupported capacity probe schema")
        run_nonce = _nonempty_string(contract.get("run_nonce"), "run_nonce")
        if run_nonce != self._capacity_run_nonce:
            raise ValueError("capacity run nonce does not match server config")
        prefix_index = _strict_int(
            contract.get("prefix_index"), "prefix_index"
        )
        if prefix_index < 0:
            raise ValueError("prefix_index must be nonnegative")
        role = _nonempty_string(contract.get("role"), "role")
        if role not in _CAPACITY_ROLES:
            raise ValueError(
                "capacity role must be materialize, reference, recovery, or progress"
            )
        prompt_tokens = _strict_int(
            contract.get("prompt_tokens"), "prompt_tokens"
        )
        if prompt_tokens <= 0:
            raise ValueError("prompt_tokens must be positive")
        prompt_digest = _nonempty_string(
            contract.get("prompt_token_ids_sha256"),
            "prompt_token_ids_sha256",
        )
        actual_tokens, actual_digest = _prompt_token_evidence(request)
        if actual_tokens != prompt_tokens or actual_digest != prompt_digest:
            raise ValueError("capacity prompt token identity mismatch")
        return contract

    def get_num_new_matched_tokens(
        self, request: Any, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        manager = self.connector_scheduler.manager
        request_id = str(getattr(request, "request_id", ""))
        try:
            contract = self._capacity_contract(request)
        except Exception as exc:
            manager.reject_capacity_probe(
                request_id=request_id,
                reason=f"adapter_{type(exc).__name__}",
            )
            return 0, False
        if contract is None:
            return super().get_num_new_matched_tokens(
                request, num_computed_tokens
            )
        try:
            binding_active = manager.bind_capacity_probe(
                request_id=request_id,
                schema=str(contract["schema"]),
                run_nonce=str(contract["run_nonce"]),
                prefix_index=int(contract["prefix_index"]),
                capacity_role=str(contract["role"]),
                prompt_tokens=int(contract["prompt_tokens"]),
                prompt_token_ids_sha256=str(
                    contract["prompt_token_ids_sha256"]
                ),
                gpu_local_tokens=_strict_int(
                    num_computed_tokens, "num_computed_tokens"
                ),
            )
            if binding_active is False:
                return 0, False
            if contract["role"] == "progress":
                # Progress is a deliberately sub-block request used only to
                # drive scheduler-end work.  Never recurse into ordinary
                # lookup for the progress request itself.
                return 0, False
        except Exception as exc:
            manager.reject_capacity_probe(
                request_id=request_id,
                reason=f"adapter_{type(exc).__name__}",
                trusted_contract=contract,
            )
            return 0, False
        return super().get_num_new_matched_tokens(request, num_computed_tokens)
