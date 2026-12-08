"""Fail-closed tests for the independent M0-Stim enrollment boundary."""
from __future__ import annotations

from hashlib import sha256
import json
from uuid import UUID

import numpy as np
import pytest

from experiments.magi_hg_round import m0_stim_replication as rep


def _asset(num: int, subject: int, size: int) -> dict:
    return {"asset_id": str(UUID(int=num)), "size": size, "blob": str(UUID(int=100 + num)), "zarr": None,
            "path": f"sub-{subject}/sub-{subject}_ses-{20210101 + num}_behavior+ecephys.nwb"}


@pytest.mark.parametrize("previous_status", ["ineligible", "blocked"])
def test_stops_at_first_eligible_different_mouse_or_unknown_earlier_asset(tmp_path, monkeypatch, previous_status) -> None:
    protocol, base = rep.load_protocol()
    pilot = int(protocol["pilot"]["excluded_subject"].split("-")[-1])
    excluded, unknown, eligible, later = _asset(1, pilot, 10), _asset(2, 5, 20), _asset(3, 6, 20), _asset(4, 3, 30)
    raw = json.dumps({"results": [eligible, excluded, later, unknown], "count": 4, "next": None}).encode()
    inventory = tmp_path / "inventory.json"
    inventory.write_bytes(raw)
    protocol["release"].update(inventory_count=4, inventory_sha256=sha256(raw).hexdigest())
    protocol["artifacts"]["enrollment"] = "locked.json"
    monkeypatch.setattr(rep, "ROOT", tmp_path)
    seen = []

    def source(candidate, _):
        seen.append(candidate["asset_id"])
        return {**candidate, "metadata_sha256": "audit"}

    def screen(src, *_):
        if src["asset_id"] == unknown["asset_id"]:
            if previous_status == "blocked":
                raise OSError("no response to metadata range")
            return {"status": "ineligible", "reason": "no VAL units"}
        return {"status": "eligible", "schema_contract": {"n": 48}, "metadata": {"spike_times_read": False}}

    monkeypatch.setattr(rep, "asset_source", source)
    monkeypatch.setattr(rep, "metadata_screen", screen)
    rep.enroll(inventory, protocol, base)
    lock = json.loads((tmp_path / "locked.json").read_bytes())
    if previous_status == "ineligible":
        assert lock["status"] == "locked_candidate"
        assert lock["candidate"]["source"]["asset_id"] == eligible["asset_id"]
        assert seen == [unknown["asset_id"], eligible["asset_id"]]
    else:
        assert lock["status"] == "blocked_enrollment" and lock["candidate"] is None
        assert seen == [unknown["asset_id"]]
    with pytest.raises(FileExistsError):
        rep.enroll(inventory, protocol, base)
    assert lock["dispositions"][0]["status"] == "excluded_pilot_animal"


@pytest.mark.parametrize(("probe_count", "third_covers"), [(2, True), (3, True), (3, False)])
def test_metadata_witness_does_not_index_outcomes_and_checks_all_clocks(tmp_path, monkeypatch, probe_count, third_covers) -> None:
    h5py = pytest.importorskip("h5py")
    _, base = rep.load_protocol()
    s, c = base["selection"], base["schema_contract"]
    s.update(n_pulses=3, n_fit=1, n_embargo=1, n_test=1, eeg_channels=2, min_units_per_region=1, units_per_region=1)
    start = np.array([2., 5., 8.])
    path = tmp_path / "metadata.nwb"
    with h5py.File(path, "w") as h:
        h.attrs["nwb_version"] = "2.5.0"
        h["timestamps_reference_time"] = "2021-02-11T13:00:00+00:00"
        trials = h.create_group(c["trials"])
        trials["id"], trials["start_time"], trials["stop_time"] = [2, 7, 9], start, start + .0004
        trials["is_valid"] = [True] * 3
        trials["is_running"] = [True] * 3
        for key, val in s["trial"].items():
            if isinstance(val, str):
                trials[key] = [val] * 3
        trials["estim_current"] = ["60"] * 3
        eeg = h.create_group(c["eeg"])
        eeg["data"] = np.zeros((11, 2), np.int16)
        eeg["data"].attrs.update(unit="volts", conversion=1e-6, offset=0.)
        eeg["electrodes"] = [0, 1]
        eeg["timestamps"] = np.arange(11.)
        eeg["timestamps"].attrs["unit"] = "seconds"
        elec = h.create_group(c["electrodes"])
        elec["id"], elec["is_data_valid"], elec["location"] = [2, 4], [True, True], ["A", "B"]
        u = h.create_group(c["units"])
        u["id"], u["spike_times_index"], u["spike_times"] = [8, 1], [1, 2], [2.02, 2.03]
        u["presence_ratio"], u["amplitude_cutoff"], u["isi_violations"], u["location"] = [.99, .99], [.02, .05], [.01, .03], ["MOs", "VAL"]
        names = ("LFPprobeX", "LFPprobeY", "LFPprobeZ")[:probe_count]
        for name in names:
            q = h.create_group("/acquisition/" + name)
            q["timestamps"] = [0., 9.0 if name == "LFPprobeZ" and not third_covers else 12.]
            q["timestamps"].attrs["unit"] = "seconds"
    read = h5py.Dataset.__getitem__

    def guarded(dataset, key):
        if dataset.name in {c["eeg"] + "/data", c["units"] + "/spike_times", c["trials"] + "/is_running"}:
            pytest.fail(f"Decoded non-metadata before enrollment: {dataset.name}")
        return read(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", guarded)
    with h5py.File(path, "r") as h:
        if probe_count == 3:
            with pytest.raises(rep.Ineligible, match="expected two released probe clocks, found 3"):
                rep.metadata_witness(h, base)
        if not third_covers:
            with pytest.raises(ValueError, match="does not cover the locked assay in /acquisition/LFPprobeZ"):
                rep.metadata_witness(h, base, min_probe_clocks=2)
            return
        schema, witness = rep.metadata_witness(h, base, min_probe_clocks=2 if probe_count == 3 else None)
    assert witness["trials"]["selected_trial_ids"] == [2, 7, 9]
    assert witness["units"]["VAL"]["unit_ids"] == [1]
    assert schema["probe_clock_series"] == ["/acquisition/" + name for name in names]
    assert set(witness["probe_clock_support"]) == set(schema["probe_clock_series"])


def test_clock_amendment_carries_other_exclusions_without_changing_assay() -> None:
    strict, pilot = rep.load_protocol()
    amended, again = rep.load_protocol(clock_compatible=True)
    assert again == pilot
    assert amended["release"] == strict["release"]
    assert amended["analysis"] == strict["analysis"]
    assert amended["enrollment"]["min_probe_clocks"] == 2
    assert len(amended["carried_dispositions"]) == 11
    assert all("expected two released probe clocks" not in d.get("reason", "")
               for d in amended["carried_dispositions"].values())


def test_score_rejects_changed_enrollment_before_opening_an_excerpt(tmp_path, monkeypatch) -> None:
    p, base = rep.load_protocol()
    monkeypatch.setattr(rep, "ROOT", tmp_path)
    p["artifacts"].update(results="result.json", enrollment="lock.json", excerpt="data.npz")
    (tmp_path / "lock.json").write_text('{"status":"replaced"}')
    with pytest.raises(ValueError, match="Immutable M0-Stim input changed: lock.json"):
        rep.run("score", tmp_path, p, base, sha256(b"{}").hexdigest(), "not-read")
    assert not (tmp_path / "result.json").exists()
