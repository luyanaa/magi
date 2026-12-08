"""Enroll a different DANDI mouse without outcomes, then replay the frozen M0-Stim assay."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import http.client
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys
from uuid import UUID

import numpy as np

from . import m0_stim as assay, m0_stim_nwb as nwb

ROOT = assay.ROOT
PROTOCOL = ROOT / "results/magi_hg/m0_stim_replication_v1_protocol.json"
PROTOCOL_SHA256 = "bfa54a01f6a18b94e00c97bf4f3ba6b3e8871f629a931e2c11ccd1a83b5c128a"
PROTOCOL_COMMIT = "fb37491498aef577fa80db0a3d7bd76068d3ba25"
AMENDMENT = ROOT / "results/magi_hg/m0_stim_replication_v2_protocol.json"
AMENDMENT_SHA256 = "b8d86a288edfc44c3ded27c28d1c6681615b290dcd27e5c4d443a63e22e4a43f"
AMENDMENT_COMMIT = "542ea9fcb26c4fb52cbdc78599fc6fee37ca5a4b"
NWB_PATH = re.compile(r"(sub-[0-9]+)/\1_ses-([0-9]+)_behavior\+ecephys\.nwb")


class Ineligible(ValueError):
    """A classified mismatch in outcome-free source metadata."""


def checked_json(path: Path, digest: str) -> dict:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Immutable M0-Stim input changed: {path.name}")
    return json.loads(raw)


def load_protocol(clock_compatible: bool = False) -> tuple[dict, dict]:
    protocol = checked_json(PROTOCOL, PROTOCOL_SHA256)
    pilot = protocol["pilot"]
    base = checked_json(ROOT / pilot["protocol"], pilot["protocol_sha256"])
    for path, expected in pilot["assay_code_sha256"].items():
        if sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen assay source changed: {path}")
    protocol["pin"] = {"protocol_commit": PROTOCOL_COMMIT, "protocol_sha256": PROTOCOL_SHA256}
    if clock_compatible:
        amendment = checked_json(AMENDMENT, AMENDMENT_SHA256)
        audit = amendment["exact_two_probe_audit"]
        original = checked_json(ROOT / audit["path"], audit["sha256"])
        protocol["carried_dispositions"] = {
            x["asset_id"]: x for x in original["dispositions"]
            if not re.fullmatch(r"expected two released probe clocks, found ([3-9]|[1-9][0-9]+)", x.get("reason", ""))
        }
        protocol["enrollment"]["min_probe_clocks"] = amendment["clock_compatibility"]["min_released_probe_clocks"]
        protocol["artifacts"] = amendment["artifacts"]
        protocol["pin"] = {"protocol_commit": AMENDMENT_COMMIT, "protocol_sha256": AMENDMENT_SHA256}
    return protocol, base


def roster(inventory: dict, protocol: dict) -> list[dict]:
    rows = inventory["results"]
    if inventory["next"] is not None or inventory["count"] != len(rows) or len(rows) != protocol["release"]["inventory_count"]:
        raise ValueError("Incomplete locked DANDI inventory")
    out = []
    ids = set()
    for x in sorted(rows, key=lambda a: (a["size"], a["path"], a["asset_id"])):
        asset_id = x["asset_id"]
        fields = NWB_PATH.fullmatch(x["path"])
        if (str(UUID(asset_id)) != asset_id or asset_id in ids or not fields
                or x["size"] <= 0 or not x["blob"] or x["zarr"] is not None):
            raise ValueError("Unexpected or duplicate asset in the locked release")
        ids.add(asset_id)
        subject, session = fields.groups()
        out.append({"rank": len(out) + 1, "asset_id": asset_id, "path": x["path"], "size_bytes": x["size"],
                    "subject": subject, "session": session})
    return out


def asset_source(candidate: dict, base: dict) -> dict:
    asset_id = candidate["asset_id"]
    path = f"/api/assets/{asset_id}/"
    connection = http.client.HTTPSConnection("api.dandiarchive.org", timeout=16)
    try:
        connection.request("GET", path, headers={"Accept": "application/json"})
        with connection.getresponse() as response:
            if response.status != 200 or response.getheader("Content-Type", "").split(";")[0] != "application/json":
                raise OSError(f"DANDI asset metadata: unexpected HTTP {response.status} or media type")
            raw = response.read(1024**2 + 1)
    finally:
        connection.close()
    if len(raw) > 1024**2:
        raise ValueError("DANDI asset metadata exceeded the bounded response")
    m = json.loads(raw)
    dig = m["digest"]
    urls = [u for u in m["contentUrl"] if re.fullmatch(r"https://dandiarchive\.s3\.amazonaws\.com/blobs/[a-f0-9/\-]+", u)]
    if (m["identifier"] != asset_id or m["path"] != candidate["path"] or m["contentSize"] != candidate["size_bytes"]
            or m["encodingFormat"] != "application/x-nwb" or len(urls) != 1
            or not re.fullmatch(r"[a-f0-9]{32}(-[0-9]+)?", dig["dandi:dandi-etag"])
            or not re.fullmatch(r"[a-f0-9]{64}", dig["dandi:sha2-256"])
            or not any(a["status"] == "dandi:OpenAccess" for a in m["access"])
            or not any(a.get("identifier") == candidate["subject"].removeprefix("sub-")
                       and a.get("species", {}).get("identifier", "").endswith("/NCBITaxon_10090")
                       for a in m["wasAttributedTo"] if a.get("schemaKey") == "Participant")
            or not any(a.get("identifier") == candidate["session"] for a in m["wasGeneratedBy"]
                       if a.get("schemaKey") == "Session")):
        raise ValueError("Released identity, modality, open access or digest did not reconcile with inventory")
    return {**candidate, **{k: base["source"][k] for k in ("dandiset", "version", "doi", "license", "transport")},
            "url": urls[0], "dandi_etag": dig["dandi:dandi-etag"], "published_sha256": dig["dandi:sha2-256"],
            "metadata_url": "https://api.dandiarchive.org" + path, "metadata_sha256": sha256(raw).hexdigest()}


def metadata_witness(h, base: dict, min_probe_clocks: int | None = None) -> tuple[dict, dict]:
    """Inspect only decoded metadata; never index EEG/data or Units/spike_times."""
    c, s = base["schema_contract"].copy(), base["selection"]
    eg, el, u, t = (c[k] for k in ("eeg", "electrodes", "units", "trials"))
    def a(path):
        return nwb._array(h, path)

    probes = sorted("/acquisition/" + k for k in h["/acquisition"] if k.startswith("LFPprobe"))
    if min_probe_clocks is None:
        if len(probes) != len(c["probe_clock_series"]):
            raise Ineligible(f"expected two released probe clocks, found {len(probes)}")
    elif len(probes) < min_probe_clocks:
        raise Ineligible(f"fewer than {min_probe_clocks} released probe clocks")
    c.update(trial_rows=a(f"{t}/id").size, eeg_shape=list(a(f"{eg}/data").shape),
             electrode_rows=a(f"{el}/id").size, unit_rows=a(f"{u}/id").size,
             flat_spike_times=a(f"{u}/spike_times").size, probe_clock_series=probes)
    centers, _, trial_meta = nwb.select_trials(h, c, s)
    low = float(centers.min() + s["baseline_ms"][0] / 1000)
    high = float(centers.max() + s["post_ms"][1] / 1000)
    ref = a("/timestamps_reference_time").asstr()[()]
    if not ref:
        raise Ineligible("missing NWB reference clock")
    t = a(f"{eg}/timestamps")
    data = a(f"{eg}/data")
    valid = a(f"{el}/is_data_valid")[:]
    rows = a(f"{eg}/electrodes")[:]
    electrode_ids = a(f"{el}/id")[:]
    if (data.ndim != 2 or t.shape != (data.shape[0],) or t.size == 0 or data.dtype != np.int16
            or data.attrs.get("unit") != "volts" or t.attrs.get("unit") != "seconds"
            or electrode_ids.shape != (c["electrode_rows"],) or valid.shape != electrode_ids.shape
            or valid.dtype.kind != "b" or rows.dtype.kind not in "iu" or rows.shape != (data.shape[1],)
            or np.unique(rows).size != rows.size or np.any(rows < 0) or np.any(rows >= valid.size)
            or not np.isfinite(data.attrs.get("conversion", np.nan)) or data.attrs["conversion"] <= 0
            or not np.isfinite(data.attrs.get("offset", np.nan)) or not float(t[0]) <= low < high <= float(t[-1])):
        raise Ineligible("EEG schema, voltage units or timestamp endpoint support fails the pilot contract")
    locs = a(f"{el}/location")
    if locs.shape != electrode_ids.shape:
        raise Ineligible("EEG electrode location metadata missing")
    chans = np.flatnonzero(valid[rows])
    if chans.size < s["eeg_channels"]:
        raise Ineligible(f"only {chans.size} release-valid EEG channels")
    cols = chans[np.linspace(0, chans.size - 1, s["eeg_channels"]).astype(int)]
    if "channel_conversion" in h[eg]:
        per = a(f"{eg}/channel_conversion")[cols]
        if per.shape != cols.shape or not np.all(np.isfinite(per) & (per > 0)):
            raise Ineligible("invalid per-channel EEG conversion metadata")
    ids, index = a(f"{u}/id")[:], a(f"{u}/spike_times_index")[:].astype(np.int64)
    location = a(f"{u}/location").asstr()[:]
    p, amp, isi = (a(f"{u}/{x}")[:] for x in ("presence_ratio", "amplitude_cutoff", "isi_violations"))
    n = c["unit_rows"]
    if (n == 0 or any(x.shape != (n,) for x in (ids, index, location, p, amp, isi)) or np.unique(ids).size != n
            or a(f"{u}/spike_times").ndim != 1 or index[0] < 0 or index[-1] != c["flat_spike_times"]
            or np.any(np.diff(index) < 0)):
        raise Ineligible("invalid sorted-unit table or ragged metadata")
    good = (np.isfinite(p) & np.isfinite(amp) & np.isfinite(isi) & (p >= s["min_presence_ratio"])
            & (amp < s["max_amplitude_cutoff_strict"]) & (isi < s["max_isi_violations_strict"]))
    units = {}
    for j, region in enumerate(s["unit_locations"]):
        k = np.flatnonzero((location == region) & good)
        order = k[np.argsort(ids[k])]
        take = np.sort(np.random.default_rng([s["unit_seed"], j]).permutation(order)[:s["units_per_region"]])
        units[region] = {"eligible_units": int(k.size), "unit_ids": ids[take].tolist()}
    if any(x["eligible_units"] < s["min_units_per_region"] for x in units.values()):
        raise Ineligible("insufficient release-QC unit support: " + repr({k: v["eligible_units"] for k, v in units.items()}))
    return c, {"trials": trial_meta, "recording_span_s": [low, high], "clock_reference": ref,
               "nwb_version": str(h.attrs["nwb_version"]), "probe_clock_support": nwb.bound_probe_clocks(h, c, low, high),
               "eeg": {"columns": cols.tolist(), "electrode_ids": electrode_ids[rows[cols]].tolist(),
                       "valid_source_channels": int(chans.size)}, "units": units}


def transport(online: nwb.RangeNWB, *, ledger: bool = False) -> dict:
    out = {"etag": online.etag, "bytes": online.bytes_received, "requests": len(online.ledger),
           "http_requests_including_disconnects": online.request_count}
    if ledger:
        out["range_ledger"] = online.ledger
        out["full_file_downloaded"] = False
    return out


def metadata_screen(source: dict, base: dict, policy: dict, min_probe_clocks: int | None) -> dict:
    import h5py

    with nwb.RangeNWB({**source, "transport": policy}) as online:
        with h5py.File(online, "r") as h:
            try:
                schema, witness = metadata_witness(h, base, min_probe_clocks)
            except (KeyError, ValueError) as exc:
                return {"status": "ineligible", "reason": str(exc), "transport": transport(online)}
        return {"status": "eligible", "schema_contract": schema, "metadata": witness, "transport": transport(online)}


def write_json(path: Path, content: dict) -> None:
    with path.open("x", encoding="utf-8") as f:
        f.write(json.dumps(content, indent=2, allow_nan=False) + "\n")


def enroll(inventory_path: Path, protocol: dict, base: dict) -> None:
    release, pilot = protocol["release"], protocol["pilot"]
    candidates = roster(checked_json(inventory_path, release["inventory_sha256"]), protocol)
    dest = ROOT / protocol["artifacts"]["enrollment"]
    assay._require_new(dest)
    skipped = set(release["prior_schema_exclusions_no_units"])
    carried = protocol.get("carried_dispositions", {})
    dispositions = []
    chosen = None
    status = "no_eligible_session"
    for c in candidates:
        asset_id = c["asset_id"]
        if asset_id in carried:
            note = {**carried[asset_id], "from_exact_two_probe_audit": True}
        elif c["subject"] == pilot["excluded_subject"] or asset_id == pilot["excluded_asset"]:
            note = {"status": "excluded_pilot_animal"}
        elif asset_id in skipped:
            note = {"status": "excluded_previous_schema_no_units"}
        else:
            try:
                src = asset_source(c, base)
                policy = protocol["enrollment"]
                note = metadata_screen(src, base, policy["per_nwb_transport"], policy.get("min_probe_clocks"))
            except (OSError, ValueError, KeyError, http.client.HTTPException) as exc:
                dispositions.append({**c, "status": "blocked", "reason": str(exc)})
                status = "blocked_enrollment"
                break
            note["metadata_sha256"] = src["metadata_sha256"]
            if note["status"] == "eligible":
                status = "locked_candidate"
                chosen = {"source": src, "schema_contract": note.pop("schema_contract"), "metadata": note.pop("metadata")}
        dispositions.append({**c, **note})
        if chosen is not None:
            break
    write_json(dest, {"schema": "magi_hg.m0_stim.replication.enrollment.v1", "status": status,
                      **protocol["pin"],
                      "inventory_sha256": release["inventory_sha256"], "created_utc": datetime.now(timezone.utc).isoformat(),
                      "inventory": candidates, "dispositions": dispositions, "candidate": chosen})
    print("[M0-Stim replication enrollment]", status, [(x["rank"], x["status"], x.get("reason")) for x in dispositions], flush=True)


def verify_witness(ingest: dict, metadata: dict) -> None:
    fields = ("trials", "recording_span_s", "clock_reference", "probe_clock_support")
    if (any(ingest[k] != metadata[k] for k in fields)
            or any(ingest["eeg"][k] != v for k, v in metadata["eeg"].items())
            or any(ingest["units"][r][k] != v for r, row in metadata["units"].items() for k, v in row.items())):
        raise ValueError("Outcome extraction differs from the locked metadata support or selection")


def run(stage: str, cache: Path, protocol: dict, base: dict, enrollment_sha: str, enrollment_commit: str) -> bool:
    dest = ROOT / protocol["artifacts"]["results"]
    assay._require_new(dest)
    lock = checked_json(ROOT / protocol["artifacts"]["enrollment"], enrollment_sha)
    if (any(lock[k] != v for k, v in protocol["pin"].items())
            or lock["inventory_sha256"] != protocol["release"]["inventory_sha256"]):
        raise ValueError("Enrollment does not match the pre-screen protocol")
    header = {"schema": "magi_hg.m0_stim.replication.results.v1", **protocol["pin"],
              "enrollment_commit": enrollment_commit, "enrollment_sha256": enrollment_sha,
              "assay_code_sha256": protocol["pilot"]["assay_code_sha256"], "pilot": protocol["pilot"]["result_commit"],
              "replication_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    if lock["status"] != "locked_candidate":
        write_json(dest, {**header, "status": lock["status"], "engineering_pass": False, "score": None})
        return False
    candidate = lock["candidate"]
    source = candidate["source"]
    if (source["subject"] == protocol["pilot"]["excluded_subject"] or source["asset_id"] == protocol["pilot"]["excluded_asset"]
            or source["transport"] != base["source"]["transport"]):
        raise ValueError("Enrollment changed subject isolation or projection ceiling")
    replay = {**base, "source": source, "schema_contract": candidate["schema_contract"]}
    excerpt = cache / protocol["artifacts"]["excerpt"]
    if stage == "extract":
        import h5py

        cache.mkdir(parents=True, exist_ok=True)
        assay._require_new(excerpt)
        with nwb.RangeNWB(source) as online:
            with h5py.File(online, "r", rdcc_nbytes=16 * 1024**2) as h:
                try:
                    pre, post, centers, ingest = nwb.extract(h, replay)
                    verify_witness(ingest, candidate["metadata"])
                    if str(h.attrs["nwb_version"]) != candidate["metadata"]["nwb_version"]:
                        raise ValueError("NWB version differs from locked enrollment")
                except ValueError as exc:
                    write_json(dest, {**header, "status": "engineering_gate_failed", "engineering_pass": False,
                                      "source": source, "reason": str(exc), "transport": transport(online, ledger=True),
                                      "score": None})
                    print("[M0-Stim replication extract] engineering gate failed:", exc, flush=True)
                    return False
            ingest.update(nwb_version=candidate["metadata"]["nwb_version"], transport=transport(online, ledger=True))
        witness = {"header": header, "source": source, "ingest": ingest,
                   "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "h5py": version("h5py")}}
        with excerpt.open("xb") as f:
            np.savez_compressed(f, pre=pre, post=post, centers_s=centers, audit=json.dumps(witness, allow_nan=False))
        print("[M0-Stim replication extract]", source["path"], ingest["transport"]["bytes"], "bytes", flush=True)
    else:
        if excerpt.is_symlink():
            raise ValueError("The excerpt must be the local frozen projection")
        raw = excerpt.read_bytes()
        from io import BytesIO

        with np.load(BytesIO(raw), allow_pickle=False) as z:
            witness = json.loads(z["audit"].item())
            if witness["header"] != header or witness["source"] != source:
                raise ValueError("Excerpt does not match the exact enrollment and assay revision")
            ingest = witness["ingest"]
            verify_witness(ingest, candidate["metadata"])
            centers = z["centers_s"]
            score = assay.score_arrays(z["pre"], z["post"], centers, replay)
        write_json(dest, {**header, "status": "scored", "engineering_pass": True, "source": source, "ingest": ingest,
                          "centers_s": centers.tolist(), "excerpt": {"file": excerpt.name, "bytes": len(raw),
                                                                      "sha256": sha256(raw).hexdigest()},
                          "extraction_runtime": witness["runtime"], "scoring_runtime": {"python": sys.version.split()[0],
                                                                                          "numpy": np.__version__},
                          "score": score})
        print("[M0-Stim replication score]", {k: v["response_gate_pass"] for k, v in score["readouts"].items()}, flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clock-compatible", action="store_true", help="Apply the separately frozen v2 clock-only amendment")
    phases = parser.add_subparsers(dest="stage", required=True)
    phases.add_parser("enroll").add_argument("--inventory", type=Path, required=True)
    for name in ("extract", "score"):
        p = phases.add_parser(name)
        p.add_argument("--cache", type=Path, required=True)
        p.add_argument("--enrollment-sha256", required=True)
        p.add_argument("--enrollment-commit", required=True)
    args = parser.parse_args()
    protocol, base = load_protocol(args.clock_compatible)
    if args.stage == "enroll":
        enroll(args.inventory, protocol, base)
    elif not run(args.stage, args.cache.resolve(), protocol, base, args.enrollment_sha256, args.enrollment_commit):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
