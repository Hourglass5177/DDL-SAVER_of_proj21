from types import SimpleNamespace

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)

from src.integration.vllm.offloading.diagnostic_connector import (
    SaverSameBoundaryOffloadingConnector,
)
from src.integration.vllm.offloading.manager import (
    SAVERTieringOffloadingManager,
)
from src.runtime import saver_bench


class _Manager:
    def __init__(self):
        self.calls = []

    def bind_diagnostic_candidate(self, **kwargs):
        self.calls.append(("bind", kwargs))

    def reject_diagnostic_candidate(self, **kwargs):
        self.calls.append(("reject", kwargs))


class _TerminalManager(_Manager):
    def bind_diagnostic_candidate(self, **kwargs):
        self.calls.append(("bind", kwargs))
        return False


class _RecordingMetrics:
    def __init__(self):
        self.events = []
        self._timestamp_ns = 100

    def record(self, event, **fields):
        self.events.append(
            {
                "event": event,
                "run_id": "probe-run",
                "timestamp_ns": self._timestamp_ns,
                **fields,
            }
        )
        self._timestamp_ns += 1


def _real_manager_for_adapter_rejection():
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager._diagnostic_candidates = {}
    manager._promotion_bypass = set()
    manager._saver_metrics = _RecordingMetrics()
    return manager


def _connector(manager):
    connector = object.__new__(SaverSameBoundaryOffloadingConnector)
    connector._diagnostic_probe_nonce = "probe"
    connector._diagnostic_pair_nonce = "pair"
    connector._diagnostic_pair_index = 5
    connector._diagnostic_expected_gpu_local_tokens = 0
    connector.connector_scheduler = SimpleNamespace(manager=manager)
    return connector


def _request(contract=None):
    params = {}
    if contract is not None:
        params["saver_diagnostic_gate"] = contract
    return SimpleNamespace(
        request_id="candidate",
        kv_transfer_params=params,
    )


def _contract(**updates):
    value = {
        "schema": "saver.same-boundary-preload.v1",
        "role": "candidate",
        "probe_nonce": "probe",
        "pair_nonce": "pair",
        "pair_index": 5,
        "require_gpu_local_absent": True,
    }
    value.update(updates)
    return value


def test_diagnostic_connector_attests_before_upstream_lookup(monkeypatch):
    manager = _Manager()
    connector = _connector(manager)

    def upstream(_self, request, num_computed_tokens):
        manager.calls.append(
            ("upstream", request.request_id, num_computed_tokens)
        )
        return 32, False

    monkeypatch.setattr(
        OffloadingConnector,
        "get_num_new_matched_tokens",
        upstream,
    )

    assert connector.get_num_new_matched_tokens(
        _request(_contract()), 0
    ) == (32, False)
    assert manager.calls[0][0] == "bind"
    assert manager.calls[0][1]["gpu_local_tokens"] == 0
    assert manager.calls[0][1]["probe_nonce"] == "probe"
    assert manager.calls[1] == ("upstream", "candidate", 0)


def test_diagnostic_connector_leaves_unmarked_requests_unchanged(monkeypatch):
    manager = _Manager()
    connector = _connector(manager)
    monkeypatch.setattr(
        OffloadingConnector,
        "get_num_new_matched_tokens",
        lambda _self, _request, _tokens: (7, True),
    )

    assert connector.get_num_new_matched_tokens(_request(), 16) == (7, True)
    assert manager.calls == []


def test_diagnostic_connector_fails_closed_on_identity_or_local_token_mismatch(
    monkeypatch,
):
    manager = _Manager()
    connector = _connector(manager)
    upstream_calls = []
    monkeypatch.setattr(
        OffloadingConnector,
        "get_num_new_matched_tokens",
        lambda *_args: upstream_calls.append(True),
    )

    assert connector.get_num_new_matched_tokens(
        _request(_contract(pair_nonce="wrong")), 0
    ) == (0, False)
    assert manager.calls[-1][0] == "reject"
    assert "trusted_contract" not in manager.calls[-1][1]
    assert upstream_calls == []

    assert connector.get_num_new_matched_tokens(
        _request(_contract()), True
    ) == (0, False)
    assert manager.calls[-1][0] == "reject"
    assert manager.calls[-1][1]["trusted_contract"] == _contract()
    assert upstream_calls == []


def test_diagnostic_connector_real_reject_event_attests_only_trusted_contract(
    monkeypatch,
):
    manager = _real_manager_for_adapter_rejection()
    connector = _connector(manager)
    monkeypatch.setattr(
        OffloadingConnector,
        "get_num_new_matched_tokens",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("adapter failure must not call upstream")
        ),
    )

    assert connector.get_num_new_matched_tokens(
        _request(_contract()), True
    ) == (0, False)

    event = manager._saver_metrics.events[-1]
    assert event["event"] == "diagnostic_adapter_attested"
    assert event["failure_code"] == "adapter_ValueError"
    assert event["probe_nonce"] == "probe"
    assert event["pair_nonce"] == "pair"
    assert event["pair_index"] == 5
    chain = saver_bench._saver_same_boundary_diagnostic_chain(
        manager._saver_metrics.events,
        candidate_request_id="candidate",
        expected_run_id="probe-run",
        gate_params={"saver_diagnostic_gate": _contract()},
    )
    assert chain["failed_terminal_events"][0]["event"] == event

    untrusted_manager = _real_manager_for_adapter_rejection()
    untrusted_connector = _connector(untrusted_manager)
    assert untrusted_connector.get_num_new_matched_tokens(
        _request(_contract(pair_nonce="wrong")), 0
    ) == (0, False)
    untrusted_event = untrusted_manager._saver_metrics.events[-1]
    assert "probe_nonce" not in untrusted_event
    assert "pair_nonce" not in untrusted_event
    assert "pair_index" not in untrusted_event
    untrusted_chain = saver_bench._saver_same_boundary_diagnostic_chain(
        untrusted_manager._saver_metrics.events,
        candidate_request_id="candidate",
        expected_run_id="probe-run",
        gate_params={"saver_diagnostic_gate": _contract()},
    )
    assert untrusted_chain["failed_adapter_attestations"] == []


def test_diagnostic_connector_does_not_reenter_upstream_after_terminal_replay(
    monkeypatch,
):
    manager = _TerminalManager()
    connector = _connector(manager)
    upstream_calls = []
    monkeypatch.setattr(
        OffloadingConnector,
        "get_num_new_matched_tokens",
        lambda *_args: upstream_calls.append(True),
    )

    assert connector.get_num_new_matched_tokens(
        _request(_contract()), 0
    ) == (0, False)
    assert [call[0] for call in manager.calls] == ["bind"]
    assert upstream_calls == []
