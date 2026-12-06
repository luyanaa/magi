from tools.audit_c0v2_1_single_source import choose_best_eligible_source


def test_best_shared_channel_tie_uses_numeric_subject_id():
    candidates = [
        {"source_subject": "7", "shared_channel_count": 54, "prefit_gate_pass": True},
        {"source_subject": "10", "shared_channel_count": 54, "prefit_gate_pass": True},
        {"source_subject": "5", "shared_channel_count": 54, "prefit_gate_pass": True},
    ]

    assert choose_best_eligible_source(candidates)["source_subject"] == "5"


def test_ineligible_maximum_does_not_override_frozen_prefit_gates():
    candidates = [
        {"source_subject": "2", "shared_channel_count": 51, "prefit_gate_pass": False},
        {"source_subject": "8", "shared_channel_count": 42, "prefit_gate_pass": True},
    ]

    assert choose_best_eligible_source(candidates)["source_subject"] == "8"


def test_no_eligible_source_returns_no_candidate():
    candidates = [
        {"source_subject": "3", "shared_channel_count": 31, "prefit_gate_pass": False},
    ]

    assert choose_best_eligible_source(candidates) is None
