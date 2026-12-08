"""Metadata-only guards for the longitudinal launch."""
from __future__ import annotations

import json

import pytest

from experiments.magi_hg_round import launch_contract as lock, longitudinal_inventory as inv


def blob(path: str) -> dict:
    return {"type": "blob", "mode": "120000", "path": path}


def test_hcptrt_public_identity_task_day_and_atlas_scope() -> None:
    cfg = lock.load_protocol()["metadata"]
    def f(subject, session, run):
        return f"{subject}/{session}/func/{subject}_{session}_task-motor_run-{run:02d}"
    days = [f("sub-01", f"ses-{i:03}", 1) for i in range(1, 4)]
    stems = days + [f("sub-01", "ses-001", 2), f("sub-04", "ses-001", 1)]
    raw = {"tree": [blob(x + "_bold.nii.gz") for x in stems] + [blob(stems[0] + "_bold__dup-01.nii.gz")]}
    deriv = {"tree": [blob(x + "_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz") for x in stems[:2]]}
    regional = {"tree": [blob(f"timeseries/schaefer1000/{s}/{s}_task-hcptrt_timeseries.h5")
                         for s in ("sub-01", "sub-04")]}
    out = inv.h0_inventory(raw, deriv, regional, cfg)
    assert out["canonical_bold_runs"] == 4 and out["excluded_duplicate_aliases"] == 1
    assert out["subject_session_pairs"] == 3 and out["history_support_upper_bound"]["motor"]["subjects_with_nominal_support"]["2"] == 0
    assert out["history_support_upper_bound"]["motor"]["subjects_with_nominal_support"]["1"] == 1
    assert out["fmriprep_space_matched_runs"] == {"MNI152NLin2009cAsym": 2}
    assert out["regional_subjects_by_representation"] == {"schaefer1000": ["sub-01"]}
    assert "sub-04" not in json.dumps(out)
    assert not out["strict_scoring_ready"] and not out["schaefer100_container_listed"]


def test_kondo_counts_task_and_rest_separately_on_one_shared_day() -> None:
    def asset(day, regime, kind):
        s = f"sub-M#1_ses-2023-01-{day:02d}-{regime}-day{day}_widefield+behavior"
        return {"path": f"sub-M#1/{s}/{s}.{kind}", "asset_id": f"{day}{regime}{kind}", "size": 420}
    rows = [asset(1, "task", "nwb"), asset(1, "task", "tiff"), asset(1, "resting-state", "nwb"),
            asset(2, "task", "nwb"), asset(3, "task", "nwb")]
    c = lock.load_protocol()["metadata"]
    out = inv.kondo_inventory(rows, c)
    assert out["n_mice"] == 1 and out["n_nwb"] == 4 and out["distinct_mouse_dates"] == 3
    assert out["nwb_by_regime"] == {"resting-state": 1, "task": 3}
    assert out["history_support_upper_bound"]["task"]["subjects_with_nominal_support"]["1"] == 1
    assert any(x["date"] == "2023-01-01" and x["same_directory_imaging_assets"] == 1 for x in out["sessions"])
    assert not out["strict_scoring_ready"]


def test_catalog_exact_pagination_and_rejects_cross_origin() -> None:
    class FakeCatalog:
        def __init__(self, bad):
            self.bad = bad
            self.calls = []
        def get(self, host, endpoint):
            assert host == inv.DANDI and "/assets/" in endpoint
            self.calls.append(endpoint)
            if len(self.calls) == 1:
                target = "example.org" if self.bad else host
                return {"count": 2, "results": [{"path": "first", "asset_id": "first"}],
                        "next": f"https://{target}/api/dandisets/001425/versions/x/assets/?page=2&page_size=1"}
            return {"count": 2, "results": [{"path": "second", "asset_id": "second"}], "next": None}
    cfg = {"dandiset": "001425", "release": "x", "page_size": 1, "expected_assets": 2}
    assert [a["path"] for a in inv.get_assets(FakeCatalog(False), cfg)] == ["first", "second"]
    foreign = FakeCatalog(True)
    with pytest.raises(ValueError, match="continuation"):
        inv.get_assets(foreign, cfg)
    assert len(foreign.calls) == 1


def test_frozen_receipt_is_never_overwritten(tmp_path, monkeypatch) -> None:
    p = lock.load_protocol()
    p["artifacts"]["metadata"] = "new.json"
    monkeypatch.setattr(lock, "ROOT", tmp_path)
    receipt = lock.write_artifact(p, "metadata", {"signals": False})
    with pytest.raises(FileExistsError):
        lock.write_artifact(p, "metadata", {"signals": True})
    assert json.loads(receipt.read_bytes())["signals"] is False
