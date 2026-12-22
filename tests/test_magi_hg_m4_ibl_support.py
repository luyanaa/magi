"""Exercise the paired mouse gate and width-aware transition reporting."""
from math import isclose

from experiments.magi_hg_round import m4_ibl_support as runner


def test_crossing_does_not_interpolate_across_target_widths():
    curve = {str(h): {"equal_mouse_relative_gain": y} for h, y in
             [(500, .1), (1000, -.1), (2000, .2), (3000, -.2), (4000, 0), (5000, -.1)]}
    result = runner._crossings(curve)
    assert result == {"exact_zero_knots_ms": [4000], "positive_to_negative_brackets": [
        {"lo_ms": 500, "hi_ms": 1000, "linear_ms": None},
        {"lo_ms": 2000, "hi_ms": 3000, "linear_ms": 2500.0},
    ]}


def test_gate_requires_wins_and_equal_mouse_relative_gain():
    cfg = runner.contract.pinned_json(runner.PROTOCOL)
    rows = []
    for i, subject in enumerate(cfg["cohort"]):
        reference = 10.0 ** (i-3)
        ratios = {2: 1.0, 4: 1.0, 8: .9 if i < 5 else 1.05,
                  16: .5 if i < 4 else 1.001, 40: .999 if i < 5 else 1.01}
        design = {str(d): {r: {str(h): ratio * reference for h in cfg["support_2a"]["horizons_ms"]}
                          for r in cfg["support_2a"]["regularizers"]} for d, ratio in ratios.items()}
        transition = {str(h): {"mse_1s_hz2": reference, "mse_250ms_hz2": reference}
                      for h in cfg["transition_2b"]["horizons_ms"]}
        rows.append({"subject": subject,
                     "support": {str(length): design for length in cfg["split"]["training_lengths_s"]},
                     "transition": {name: transition for name in cfg["transition_2b"]["conditions"]}})
    result = runner._summarize(cfg, rows)
    assert result["support_gate_by_dimension"] == {"8": True, "16": False, "40": False}
    d8 = result["support_by_length_s"]["1200"]["8"]["ridge"]["5000"]
    assert d8["strict_wins"] == 5 and isclose(d8["equal_mouse_relative_gain"], .45 / 6)
    assert result["transition_by_condition"]["old_180"]["exact_zero_knots_ms"] == [500, 1000, 2000, 3000, 4000, 5000]


def test_source_rejection_writes_no_pooled_decision(tmp_path, monkeypatch):
    import json
    import sys

    cfg = runner.contract.pinned_json(runner.PROTOCOL)
    out = tmp_path / "m4_support.json"
    cfg["artifacts"]["result"] = str(out)
    read_pin = runner.contract.pinned_json

    def rejected(*_):
        raise runner.IntakeError("no eligible right anchor for a frozen panel")

    monkeypatch.setattr(sys, "argv", ["m4_ibl_support.py"])
    monkeypatch.setattr(runner.contract, "pinned_json", lambda pin: cfg if pin == runner.PROTOCOL else read_pin(pin))
    monkeypatch.setattr(runner.intake, "iter_mice", rejected)
    monkeypatch.setattr(runner, "_runtime", lambda _: {})
    runner.main()
    result = json.loads(out.read_bytes())
    assert result["engineering_complete"] is False
    assert result["failure"]["issue"] == "no eligible right anchor for a frozen panel"
    assert result["summary"] is None and not result["animals"]
