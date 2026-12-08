"""Run the locked IBL supplement without rerunning or rewriting v1 evidence."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryFile
from urllib.error import URLError

import numpy as np

from . import m0_ibl as v1, m0_ibl_ranges as ranges, m0_ibl_sources as src
from .m0_ibl_sources import IntakeError

PROTOCOL = v1.ROOT / "results/magi_hg/m0_ibl_range_v1_protocol.json"
PROTOCOL_SHA256 = "42ac2d0589e1f176844211f549a0eb4abdca8614ce5e38912f16852cb102e25b"


def _pinned_json(path: Path, digest: str) -> dict:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise IntakeError(f"Evidence lock mismatch: {path.name}")
    return json.loads(raw)


def _parent(spec: dict) -> tuple[dict, dict, dict]:
    protocol = v1.load_protocol()
    if v1.PROTOCOL_SHA256 != spec["protocol_sha256"]:
        raise IntakeError("Supplement does not match the in-use v1 protocol")
    archive = _pinned_json(v1.ROOT / spec["results_path"], spec["results_sha256"])
    code_hashes = _source_hashes(v1.__file__, src.__file__)
    if code_hashes != archive["source_sha256"]:
        raise IntakeError("Inherited v1 scoring and intake code do not match the original run")
    prior = [s["subject"] for s in archive["sessions"] if s["pass"]]
    if (archive["protocol_sha256"] != spec["protocol_sha256"] or archive["coverage_verified"]
            or prior != spec["accepted_subjects"] or archive["chosen_units_per_region"] != spec["units_per_region"]):
        raise IntakeError("Supplement's declared prior intake does not reconcile with v1")
    blocked = {s["pid"]: s for s in archive["shortlist"] if s.get("preflight_issue") == "passing: object exceeds size cap"}
    return protocol, blocked, code_hashes


def _source_hashes(*files: str) -> dict[str, str]:
    paths = [Path(file).resolve() for file in files]
    return {str(path.relative_to(v1.ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _preflight(client: src.PublicSources, release: dict, units: dict, pin: dict, prior: dict, tier: int):
    prefix = v1._prefix(release)
    # This is a cap on the logical listed object only. Never fetch it with client.asset.
    list_budget = dict(prior["budget"], max_passing_spikes_bytes=pin["passing"]["size"])
    objects = src.session_assets(release, prefix, client.manifest(prefix), prior["sources"], list_budget)
    if objects["passing"] != src.Asset(**pin["passing"]):
        raise IntakeError("Listed sorting object differs from the locked Range candidate")
    rms = np.load(client.asset(objects["rms"]), allow_pickle=False)
    qualified, quality = src.ap_quality(rms, units, prior["sampling"]["ap_snr_proxy_min"])
    complete = all(row["ratio_unchecked"] == 0 for row in quality.values())
    enough = all(len(members) >= tier for members in qualified.values())
    outcome = "eligible" if complete and enough else ("ap_under_tier" if complete else "ap_unverified")
    return objects, qualified, {"disposition": outcome, "ap": quality}


def _score_session(client: src.PublicSources, objects: dict, units: dict, pin: dict,
                   prior: dict, transport: dict, tier: int, evidence: dict) -> None:
    def arr(key):
        return np.load(client.asset(objects[key]), allow_pickle=False)

    evidence["stage"] = "unit_join"
    v1._join_units(units, [r["uuids"] for r in src.csv_rows(client.asset(objects["uuids"]))],
                   arr("cluster_channels"), arr("ccf"), arr("raw_ind"))
    evidence["stage"] = "clock"
    gate = prior["clock_gate"]
    fs = v1._sample_rate(client.asset(objects["ap_meta"]).read_text(encoding="utf-8"))
    knots = arr("sync")
    trials = v1._read_trials(client.asset(objects["trial"]))
    evidence["clock"] = clock = v1._bpod_alignment(trials["intervals_0"], arr("bpod"), gate)
    if not clock["bpod_pass"]:
        raise IntakeError("Published Bpod clock gate failed")
    with TemporaryFile(dir=client.root) as spool:
        evidence["stage"] = "range_clocks"
        projection = ranges.SpikeProjection(client, objects["passing"], spool, transport,
                                            pin["footer_sha256"], pin["upper_bytes"])
        evidence["row_groups_in_object"] = len(projection.groups)
        times, samples = projection.read_clocks()
        evidence["stage"] = "clock"
        clock.update(v1._ap_alignment(times, samples, fs, knots, gate))
        del samples
        if not clock["ap_pass"]:
            raise IntakeError("Published AP clock consistency gate failed")
        evidence["stage"] = "window"
        edges, wheel_delta, events = v1._window_inputs(times, knots, arr("wheel_t"), arr("wheel_x"), trials, prior)
        left, right = map(int, np.searchsorted(times, (edges[0], edges[-1]), side="left"))
        evidence["score_window_rows_half_open"] = [left, right]
        evidence["stage"] = "range_clusters"
        clusters = projection.read_clusters(left, right)
    evidence["stage"] = "fit_support"
    rates, panel = v1._counts(times[left:right], clusters, units, edges, tier, prior)
    evidence.update({"stage": "baseline", "selected_panel": panel, "bin_edges_session_s": edges.tolist(),
                     "region_rates_hz_per_unit": rates.tolist(), "wheel_delta_rad": wheel_delta.tolist(),
                     "overlap_trials": events, "baseline": v1._score(rates, prior["baseline"]), "pass": True})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    protocol = _pinned_json(PROTOCOL, PROTOCOL_SHA256)
    output = v1.ROOT / protocol["output"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite the locked IBL supplement: {output.name}")

    from pyarrow import ArrowInvalid

    stamp = datetime.now(timezone.utc).isoformat()
    parent, transport = protocol["parent"], protocol["transport"]
    prior, blocked, code = _parent(parent)
    tier = parent["units_per_region"]
    budget = dict(prior["budget"], max_http_gets=transport["max_http_gets"], max_total_bytes=transport["max_total_bytes"])
    client = src.PublicSources(args.cache, prior["sources"]["bucket"], budget)
    candidates, metadata = v1._registry(client, prior)
    by_pid = {row["pid"]: (row, units) for row, units in candidates}
    audit, session = [], None
    locked = protocol["metadata_feasibility"]["eligible_in_order"]
    ids = {pin["pid"] for pin in locked}
    if [pid for pid in blocked if pid in ids] != [pin["pid"] for pin in locked] or set(blocked) - ids != {
            pid for pid, row in blocked.items() if row["subject"] in protocol["metadata_feasibility"]["excluded_by_budget"]}:
        raise IntakeError("Locked metadata order does not reconcile with the v1 exclusions")
    for pin in locked:
        pid = pin["pid"]
        row, units = by_pid[pid]
        identity = {field: row[field] for field in ("eid", "pid", "subject", "lab", "date", "probe_name")}
        if (identity["subject"] != pin["subject"] or identity["eid"] != pin["eid"]
                or identity["subject"] in parent["accepted_subjects"]):
            raise IntakeError("Supplement candidate disagrees with the pinned independent identity")
        try:
            objects, qualified, info = _preflight(client, row, units, pin, prior, tier)
        except (IntakeError, URLError, TimeoutError) as exc:
            audit.append({**identity, "disposition": "sources_unverified", "issue": str(exc)})
            continue
        audit.append({**identity, **info})
        if info["disposition"] != "eligible":
            continue
        session = {**identity, "pass": False}
        try:
            _score_session(client, objects, qualified, pin, prior, transport, tier, session)
        except (IntakeError, URLError, TimeoutError, ArrowInvalid) as exc:
            session["issue"] = str(exc)
        break  # One session ever enters trace intake, even if a gate then fails.
    subjects = parent["accepted_subjects"] + ([session["subject"]] if session and session["pass"] else [])
    sorted_reads = [entry for entry in client.ledger if "byte_range_half_open" in entry]
    result = {"schema": "magi_hg.m0_ibl.range_supplement.results.v1", "protocol_sha256": PROTOCOL_SHA256,
              "parent_results_sha256": parent["results_sha256"], "started_at_utc": stamp,
              "versions": {key: version(key) for key in ("numpy", "pyarrow")},
              "source_sha256": {**code, **_source_hashes(__file__, ranges.__file__)},
              "registry": metadata, "pre_signal_audit": audit, "session": session,
              "regions_in_column_order": prior["sampling"]["parent_regions"], "units_per_region": tier,
              "supplement_acceptance": len(subjects) >= prior["sampling"]["target_distinct_mice"],
              "accepted_distinct_subjects_including_v1": subjects,
              "sorted_bytes_verified": sum(entry["bytes"] for entry in sorted_reads),
              "remote": {"get_count": client.request_count, "bytes_received": client.bytes_received,
                         "objects": client.ledger}}
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with output.open("x", encoding="utf-8") as file:
        file.write(text)
    print(f"[M0 IBL supplement] {len(subjects)} distinct mice including v1; wrote {output.relative_to(v1.ROOT)}")


if __name__ == "__main__":
    main()
