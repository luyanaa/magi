"""A partial preflight cannot become a BOLD forecasting result."""
from experiments.magi_hg_round import h0_t_msc as runner


def test_partial_preflight_archives_failure_without_scoring(tmp_path, monkeypatch):
    cfg = runner.contract.pinned_json(runner.PROTOCOL)
    preflight = {"pass": False, "failure": "only one 100-parcel run qualified"}

    def no_score(*_):
        raise AssertionError("one admitted BOLD run cannot reach Stage 1")

    monkeypatch.setattr(runner.intake, "admit", lambda *_: ([{"subject": "sub-MSC01"}], preflight, None))
    monkeypatch.setattr(runner.intake, "extract_observations", no_score)
    admission, runs, summary, failure = runner._execute(cfg, tmp_path)
    assert admission == preflight
    assert runs == [] and summary is None
    assert failure == {"stage": "preflight", "issue": "only one 100-parcel run qualified"}


def test_holdout_insufficiency_does_not_pool_completed_run(tmp_path, monkeypatch):
    import json

    import numpy as np

    cfg = runner.contract.pinned_json(runner.PROTOCOL)
    out = tmp_path / "h0_t.json"
    cfg["artifacts"]["result"] = str(out)
    read_pin = runner.contract.pinned_json
    roster = [{"subject": subject} for subject in cfg["sources"]["msc"]["candidate_order"][:2]]
    full = 100 + np.random.default_rng(20261704).standard_normal((818, 100))
    sparse = full.copy()
    sparse[490 + 7 * 20:] = np.nan

    def observations(run, *_):
        return (full if run is roster[0] else sparse), {}

    monkeypatch.setattr(runner.contract, "pinned_json", lambda pin: cfg if pin == runner.PROTOCOL else read_pin(pin))
    monkeypatch.setattr(runner.intake, "admit", lambda *_: (roster, {"pass": True}, object()))
    monkeypatch.setattr(runner.intake, "extract_observations", observations)
    monkeypatch.setattr(runner, "_runtime", lambda _: {})
    runner.main()
    result = json.loads(out.read_bytes())
    assert result["engineering_complete"] is False
    assert result["failure"]["stage"] == "holdout" and result["failure"]["subject"] == roster[1]["subject"]
    assert result["stage1"]["summary"] is None
    assert [r["subject"] for r in result["stage1"]["runs"]] == [roster[0]["subject"]]
