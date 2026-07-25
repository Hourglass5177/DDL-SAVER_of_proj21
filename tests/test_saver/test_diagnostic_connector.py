from types import SimpleNamespace

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)

from src.integration.vllm.offloading.diagnostic_connector import (
    SaverSameBoundaryOffloadingConnector,
)


class _Manager:
    def __init__(self):
        self.calls = []

    def bind_diagnostic_candidate(self, **kwargs):
        self.calls.append(("bind", kwargs))

    def reject_diagnostic_candidate(self, **kwargs):
        self.calls.append(("reject", kwargs))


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
    assert upstream_calls == []

    assert connector.get_num_new_matched_tokens(
        _request(_contract()), True
    ) == (0, False)
    assert manager.calls[-1][0] == "reject"
    assert upstream_calls == []
