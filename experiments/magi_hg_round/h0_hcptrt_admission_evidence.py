"""Audit public evidence for the fixed H0 date, anatomy, and receiving-clock gates."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
import re
from urllib.parse import urlsplit

from . import h0_hcptrt_feasibility as prior
from .h0_hcptrt_projection import _need
from .launch_contract import ROOT, pinned_json
from .longitudinal_inventory import Catalog, GITHUB

PROTOCOL = {"path": "results/magi_hg/h0_hcptrt_admission_evidence_v1_protocol.json",
            "sha256": "2ae722a26aa0f5347e10b721405a393985b3e38a841501c459bc727be403d92b",
            "commit": "2273604a5bb9ba64b4a58f2b4ef98d7b91385cbf"}
TIMING_NAME = re.compile(r"physio|trigger|receiver|ingest|arrival|clock|release|timing|volume.?log", re.I)


class MetadataReader(prior.PublicReader):
    def __init__(self, limits, parent):
        super().__init__(limits)
        self.gets = self.bytes = 0
        self.known_missing = {r["url"] for r in parent["transport"]["receipts"]
                              if r["status"] == 404 and r["url"].endswith(".tsv")}
        self.inherited_misses = set()

    def get(self, url, limit, **opts):
        loc = urlsplit(url)
        _need(loc.netloc in {"raw.githubusercontent.com", "sftp.conp.ca"}
              and not opts.get("dest") and not opts.get("first_bytes_of"), "Only public metadata and Git pointers are allowed")
        if loc.netloc == "sftp.conp.ca":
            _need(loc.path.endswith((".tsv", ".json")), "No annex image or timing-signal payload is allowed")
            if url in self.known_missing:
                self.inherited_misses.add(url)
                raise prior.HttpMiss(404)
        if loc.path.endswith(".nii.gz"):
            limit = min(limit, 1024)  # small Git symlink, never an annex image object
        return super().get(url, limit, **opts)


def note_error(exc):
    if isinstance(exc, prior.HttpMiss):
        return {"state": "http_unavailable", "status": exc.status}
    if isinstance(exc, prior.AuditError):
        return {"state": "inadmissible", "reason": str(exc)}
    return {"state": "metadata_unavailable_or_invalid", "error_type": type(exc).__name__}


def raw_binding(reader, source, target):
    key = prior.AnnexKey.parse(reader.git(source, target["path"]))
    return (key.algorithm, key.bytes, key.digest) == ("sha256", target["bytes"], target["sha256"])


def historical_axis(reader, source, pair):
    binding, rows, times = [], [], []
    for target in pair:
        row = {"session": target["session"], "same_raw_bold_object": False}
        try:
            row["same_raw_bold_object"] = raw_binding(reader, source, target)
        except prior.INPUT_ERRORS as exc:
            row["issue"] = note_error(exc)
        binding.append(row)
    if not all(r["same_raw_bold_object"] for r in binding):
        return {"bindings": binding, "date_rows_attempted": False, "runs": [],
                "decision": {"pass": False, "reason": "frozen_pair_not_bound_to_this_release"}}
    for target in pair:
        row = {"session": target["session"], "exact_timestamp_row": False}
        try:
            value = prior._acquisition(reader, source, target["path"])
        except prior.INPUT_ERRORS as exc:
            row["issue"] = note_error(exc)
            value = None
        row["exact_timestamp_row"] = value is not None
        rows.append(row)
        times.append(value)
    return {"bindings": binding, "date_rows_attempted": True, "runs": rows, "decision": prior.chronology(times)}


def decide_days(axes):
    complete = [a for a in axes if len(a["runs"]) == 2 and all(r["exact_timestamp_row"] for r in a["runs"])]
    if not complete:
        return {"pass": False, "reason": "no_complete_same_release_pair"}
    results = {(a["decision"]["pass"], a["decision"].get("release_axis_day_difference")) for a in complete}
    if len(results) != 1:
        return {"pass": False, "reason": "complete_released_axes_disagree"}
    first = complete[0]
    return {**first["decision"], "release": first["tag"]}


def source_anatomy(reader, source, candidate):
    row = {"path": candidate["path"], "git_pointer_verified": False, "exact_acquisition_row": False}
    try:
        key = prior.AnnexKey.parse(reader.git(source, candidate["path"], blob=candidate["git_blob"]))
        row.update(git_pointer_verified=True, compressed_object_bytes=key.bytes)
        prior._acquisition(reader, source, candidate["path"])
        row["exact_acquisition_row"] = True
    except prior.INPUT_ERRORS as exc:
        row["issue"] = note_error(exc)
    return row


def strings(val):
    if isinstance(val, str):
        return (val,) if val else ()
    return tuple(x for x in val if isinstance(x, str) and x) if isinstance(val, list) else ()


def association(target, bold, fmap):
    path = PurePosixPath(target)
    explicit = {target, path.relative_to(path.parts[0]).as_posix(),
                path.relative_to(path.parents[1]).as_posix(), f"bids::{target}"}
    if explicit.intersection(strings(fmap.get("IntendedFor"))):
        return "exact_IntendedFor"
    if set(strings(bold.get("B0FieldSource"))).intersection(strings(fmap.get("B0FieldIdentifier"))):
        return "exact_B0_field_source"
    return None


def positive_number(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def timing_fields(bold, frames, tr_s):
    vol = bold.get("VolumeTiming")
    onsets_valid = (isinstance(vol, list) and len(vol) == frames
                    and all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in vol)
                    and all(b > a for a, b in zip(vol, vol[1:])))
    nominal = bold.get("RepetitionTime")
    return {"tr_matches_frozen_header": positive_number(nominal) and abs(nominal - tr_s) <= 1e-6,
            "slice_timing_entries": len(bold["SliceTiming"]) if isinstance(bold.get("SliceTiming"), list) else 0,
            "volume_acquisition_onsets_present": "VolumeTiming" in bold,
            "volume_acquisition_onsets_valid": onsets_valid,
            "scan_time_field_present": any(k in bold for k in ("AcquisitionTime", "AcquisitionDateTime"))}


def contents(catalog, source, path):
    return catalog.get(GITHUB, f'/repos/{source["repo"]}/contents/{path}?ref={source["revision"]}')


def fieldmap_order(reader, raw, bold_path, fieldmaps):
    parent = bold_path.parents[1]
    key = "_".join(parent.parts)
    descriptor = json.loads(reader.metadata_file(raw, f"{parent}/{key}_scans.json"))
    _need(isinstance(descriptor.get("acq_time"), dict) and descriptor["acq_time"].get("Description"),
          "No scans.json definition for acq_time")
    table = reader.metadata_file(raw, f"{parent}/{key}_scans.tsv")
    start = prior.locked_time(table, bold_path.relative_to(parent).as_posix())
    for item in fieldmaps:
        try:
            other = prior.locked_time(table, "fmap/" + item["name"].removesuffix(".json") + ".nii.gz")
        except prior.INPUT_ERRORS as exc:
            item["acquisition_order_issue"] = note_error(exc)
        else:
            if other.utcoffset() == start.utcoffset():
                item["acquisition_start_before_bold"] = other < start
            else:
                item["acquisition_order_issue"] = {"state": "unaligned_acquisition_offsets"}


def run_manifest(catalog, reader, raw, target, known, max_fmaps):
    path = PurePosixPath(target["path"])
    parent = path.parents[1]
    entity = path.name.removesuffix("_bold.nii.gz")
    session_prefix = "_".join(parent.parts) + "_"
    row = {"session": target["session"], "timing": {}, "bids_timing_artifact_count": None,
           "receiver_clock_status": "no_verified_receiver_receipt", "fieldmap_sidecar_count": None, "fieldmaps": []}
    try:
        bold = json.loads(reader.git(raw, target["path"].removesuffix(".nii.gz") + ".json"))
        row["timing"] = timing_fields(bold, known["shape"][-1], known["tr_s"])
    except prior.INPUT_ERRORS as exc:
        row["timing_issue"] = note_error(exc)
        bold = {}
    try:
        entries = [x for d in (str(parent), str(path.parent)) for x in contents(catalog, raw, d)]
        row["bids_timing_artifact_count"] = sum(bool(TIMING_NAME.search(x["name"])) for x in entries
                                                if x["name"].startswith(session_prefix)
                                                and ("_task-" not in x["name"] or x["name"].startswith(entity + "_")))
    except (OSError, ValueError) as exc:
        row["clock_catalog_issue"] = note_error(exc)
    try:
        fmap = contents(catalog, raw, f"{parent}/fmap")
        leaves = {x["name"]: x for x in fmap if re.fullmatch(r"[A-Za-z0-9_-]+_epi\.(?:json|nii\.gz)", x["name"])}
        named = sorted(k for k in leaves if k.endswith(".json") and k.removesuffix(".json") + ".nii.gz" in leaves)
        row["fieldmap_sidecar_count"] = len(named)
        _need(len(named) <= max_fmaps, "The session fieldmap catalog exceeds the frozen cap")
        for name in named:
            f = {"name": name, "links_exact_run": None, "phase_encoding_matches_axis": None,
                 "positive_total_readout_time": None, "acquisition_start_before_bold": None}
            try:
                meta = json.loads(reader.git(raw, f"{parent}/fmap/{name}", blob=leaves[name]["sha"]))
                p, ref = meta.get("PhaseEncodingDirection"), bold.get("PhaseEncodingDirection")
                valid = ("i", "i-", "j", "j-", "k", "k-")
                f.update(links_exact_run=association(target["path"], bold, meta),
                         phase_encoding_matches_axis=p in valid and ref in valid and p[0] == ref[0],
                         opposite_polarity_to_bold=p in valid and ref in valid and p[0] == ref[0] and p != ref,
                         positive_total_readout_time=positive_number(meta.get("TotalReadoutTime")))
            except prior.INPUT_ERRORS as exc:
                f["issue"] = note_error(exc)
            row["fieldmaps"].append(f)
    except (prior.AuditError, OSError, ValueError) as exc:
        row["fieldmap_catalog_issue"] = note_error(exc)
    linked = [f for f in row["fieldmaps"] if f["links_exact_run"]]
    if linked:
        try:
            fieldmap_order(reader, raw, path, linked)
        except prior.INPUT_ERRORS as exc:
            row["fieldmap_acquisition_order_issue"] = note_error(exc)
    return row


def execute(protocol):
    inherit = protocol["parents"]
    previous = pinned_json(inherit["raw_result"])
    pair = pinned_json(inherit["raw_protocol"])["pair"]
    raw = pinned_json(inherit["nomination"])["sources"]["raw"]
    _need([p["path"] for p in pair] == [r["path"] for r in previous["runs"]]
          and [p["session"] for p in pair] == ["ses-001", "ses-002"], "Parent audit does not have the frozen H0 pair")
    limits, sources = protocol["limits"], protocol["public_sources"]
    reader = MetadataReader(limits, previous)
    catalog = Catalog({"max_gets": limits["catalog_max_gets"], "total_bytes": limits["catalog_max_total_bytes"],
                       "per_http_response_bytes": limits["catalog_max_decoded_bytes_per_get"],
                       "socket_timeout_s": limits["socket_timeout_s"]})
    official = sources["cneuromod_release"]
    latest = {"tag": official["tag"], "matches_primary_gitlink": None}
    try:
        d = contents(catalog, official, "hcptrt")
        latest["matches_primary_gitlink"] = any(x["name"] == "bids" and x["sha"] == raw["revision"] for x in d)
    except (OSError, ValueError) as exc:
        latest["issue"] = note_error(exc)
    axes = []
    for h in sources["historic_chronology"]:
        axis = {**h, "catalog_gitlink_verified": False, "runs": [], "date_rows_attempted": False}
        try:
            historical = contents(catalog, {"repo": sources["CONP_catalog"], "revision": h["catalog_revision"]}, "hcptrt")
            _need(historical["sha"] == h["revision"] and historical["submodule_git_url"] == f'git@github.com:{raw["repo"]}.git',
                  "Public historical catalog did not bind the frozen release submodule")
            axis.update(catalog_gitlink_verified=True, **historical_axis(reader, {**raw, "revision": h["revision"]}, pair))
        except (prior.AuditError, OSError, ValueError) as exc:
            axis["issue"] = note_error(exc)
        axes.append(axis)
    days = decide_days(axes)
    anatomy_source = sources["same_subject_anatomy"]
    anatomy = [source_anatomy(reader, anatomy_source, c) for c in anatomy_source["candidates"]]
    runs = [run_manifest(catalog, reader, raw, p, w["volume_clock"], limits["max_fieldmap_json_per_session"])
            for p, w in zip(pair, previous["runs"], strict=True)]
    return {"schema": "magi_hg.h0_hcptrt.admission_evidence.result.v1", "protocol": PROTOCOL,
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "parents": inherit,
            "latest_catalog": latest, "chronology": {"historic_axes": axes, "decision": days},
            "anatomy": {"candidates": anatomy, "documented_shared_cross_dataset_date_axis": False,
                        "pre_origin_availability_proven": False, "derivative_admitted": False,
                        "published_derivative_input_policy": "average of T1w and T2w of the first two anatomical sessions after coregistration"},
            "runs": runs, "gates": {"confirmed_cross_day": days["pass"],
                "native_raw_prefix_pass_both_prior": previous["gates"]["native_raw_prefix_pass_both"],
                "schaefer100_pass_both_prior": previous["gates"]["schaefer_raw_prefix_and_coarse_geometry_pass_both"],
                "individual_geometry_validated_this_round": False, "distortion_corrected_this_round": False,
                "receiver_clock_verified_both": False, "forecast_admission": False, "forecast_scoring_run": False},
            "transport": {"metadata_gets": reader.gets, "metadata_bytes": reader.bytes, "metadata_receipts": reader.ledger,
                          "catalog_gets": catalog.requests, "catalog_decoded_bytes": catalog.bytes, "catalog_wire_bytes": catalog.wire_bytes,
                          "catalog_receipts": catalog.ledger, "prior_missing_urls_not_retried": sorted(reader.inherited_misses),
                          "image_voxel_bytes": 0},
            "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


def main():
    lock = pinned_json(PROTOCOL)
    out = ROOT / lock["artifacts"]["result"]
    _need(not out.exists() and not out.is_symlink(), "Public admission evidence output is immutable")
    data = execute(lock)
    with out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(f'{out.relative_to(ROOT)}\n{json.dumps(data["gates"])}')


if __name__ == "__main__":
    main()
