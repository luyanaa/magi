from copy import deepcopy

import pytest

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m3_ibl_transport_continuation as run


@pytest.fixture
def initial():
    return {"protocol_sha256": contract.PROTOCOL_SHA256,
            "animals": [{"subject": run.SUBJECT, "engineering_pass": False,
                         "issue": "[SSL: UNEXPECTED_EOF_WHILE_READING]"},
                        {"subject": "other", "engineering_pass": True}],
            "transport": {"http_gets": 26, "bytes_received": 71067453}}


def test_only_remaining_transport_budget_is_available(initial):
    snapshot = deepcopy(initial)
    budget = run._remaining(initial, contract.load_protocol())
    assert budget == {"max_http_gets": 34, "max_total_bytes": 197368003, "http_timeout_s": 18}
    assert initial == snapshot


@pytest.mark.parametrize("issue", ["Clock check failed", "Unexpected object checksum"])
def test_does_not_continue_a_scientific_or_identity_failure(initial, issue):
    initial["animals"][0]["issue"] = issue
    with pytest.raises(ValueError, match="pre-scoring CSH TLS miss"):
        run._remaining(initial, contract.load_protocol())


def test_does_not_continue_a_changed_roster(initial):
    initial["animals"][1].update(engineering_pass=False, issue=initial["animals"][0]["issue"])
    with pytest.raises(ValueError, match="pre-scoring CSH TLS miss"):
        run._remaining(initial, contract.load_protocol())


def test_does_not_refill_spent_budget(initial):
    initial["transport"]["http_gets"] = 60
    with pytest.raises(ValueError, match="No transport budget remains"):
        run._remaining(initial, contract.load_protocol())
