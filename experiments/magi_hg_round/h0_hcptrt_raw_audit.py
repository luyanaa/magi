"""Verify the fixed H0 date evidence and raw-source as-of replay; never score predictions."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import scipy
import SimpleITK as sitk

from . import h0_hcptrt_feasibility as prior
from . import h0_hcptrt_projection as nifti
from . import h0_hcptrt_raw_operator as operator
from .h0_hcptrt_projection import AuditError, _need
from .launch_contract import ROOT, pinned_json

PROTOCOL = {"path": "results/magi_hg/h0_hcptrt_raw_prefix_v1_protocol.json",
            "sha256": "1d7e7f0237c099af5510b62502c5d9b4c1904c8846dccc8840bce88d372a4429",
            "commit": "49aaccd644fff1a03119b34073d0ae0169007b07"}


class Reader(prior.PublicReader):
    """Reuse the established exact transport, with a new experiment's ledger."""
    def __init__(self, limits):
        super().__init__(limits)
        self.gets = self.bytes = 0


def original_key(reader, source, target):
    pointer = prior.AnnexKey.parse(reader.git(source, target["path"]))
    _need(pointer.algorithm == "sha256" and pointer.digest == target["sha256"] and pointer.bytes == target["bytes"],
          "Released raw object does not match the frozen pair identity")
    return pointer


def _read_axis(reader, source, pair):
    rows, times = [], []
    for target in pair:
        r = {"session": target["session"], "exact_timestamp_row": False}
        try:
            timestamp = prior._acquisition(reader, source, target["path"])
        except prior.INPUT_ERRORS as exc:
            r["issue"] = prior._report_error(exc)
            times.append(None)
        else:
            r["exact_timestamp_row"] = True
            times.append(timestamp)
        rows.append(r)
    return {"revision": source["revision"], "runs": rows, "decision": prior.chronology(times)}


def lookup_days(reader, src, pair, fallback):
    initial = _read_axis(reader, src, pair)
    result = {"primary": initial, "alternate": None, "source_of_decision": "primary", "decision": initial["decision"]}
    if all(r["exact_timestamp_row"] for r in initial["runs"]):
        # A recorded same-day or reversed pair is evidence, not an invitation to pick the other answer.
        return result
    beta = {**src, "revision": fallback["hcptrt_revision"]}
    alternative = {"revision": beta["revision"], "release_catalog": fallback["catalog"],
                   "release_catalog_revision": fallback["catalog_revision"], "objects": [],
                   "date_rows_attempted": False}
    for target in pair:
        row = {"session": target["session"], "same_raw_bold_object": False}
        try:
            original_key(reader, beta, target)
        except prior.INPUT_ERRORS as exc:
            row["issue"] = prior._report_error(exc)
        else:
            row["same_raw_bold_object"] = True
        alternative["objects"].append(row)
    result["alternate"] = alternative
    if all(row["same_raw_bold_object"] for row in alternative["objects"]):
        evidence = _read_axis(reader, beta, pair)
        alternative.update({"date_rows_attempted": True, "runs": evidence["runs"], "decision": evidence["decision"]})
        if all(r["exact_timestamp_row"] for r in evidence["runs"]):
            result.update(source_of_decision="alternate_same_axis", decision=evidence["decision"])
    return result


def fetch_templates(reader, cfg, directory):
    source = {"repo": cfg["repository"], "revision": cfg["revision"]}
    images = []
    for part in ("t2", "mask", "atlas"):
        asset = cfg[part]
        pointer = prior.AnnexKey.parse(reader.git(source, asset["file"], blob=asset["git_blob"]))
        _need(pointer.algorithm == "md5" and (pointer.bytes, pointer.digest) == (asset["bytes"], asset["md5"]),
              "TemplateFlow public object identity differs from the lock")
        path = reader.get(cfg["mirror"] + asset["file"], asset["bytes"], size=asset["bytes"], dest=directory / asset["file"],
                          expected=("md5", asset["md5"]))
        images.append(nib.load(path))
    return operator.Template.load(*images)


def _run_volume(reader, source, target, protocol, template, row):
    ptr = original_key(reader, source, target)
    spec = protocol["replay"]
    limit = protocol["transport"]
    with TemporaryDirectory(prefix="h0-pinned-raw-") as temp:
        work = Path(temp)
        gz = reader.annex(source, ptr, limit["max_raw_gzip_bytes_each"], dest=work / "bold.nii.gz")
        with gz.open("rb") as handle:
            _need(sha256(handle.read(65536)).hexdigest() == target["first_65536_sha256"],
                  "Raw header bytes differ from the archived v1 HTTP range")
        row["whole_object_and_prefix_digest_pass"] = True
        image = nifti.unpack_volume_series(gz, work / "bold.nii", limit["max_uncompressed_run_bytes"])
        clock = nifti.nifti_clock(image.header, limit)
        _need(clock["shape"] == spec["shape"] and clock["spatial_unit"] == "mm"
              and abs(clock["tr_s"] - spec["tr_s"]) <= spec["max_abs_tr_delta_s"],
              "Native geometry, volume count or TR does not match the pre-lock")
        row["volume_clock"] = clock
        proxy = image.dataobj
        return operator.audit(lambda i: np.asarray(proxy[..., int(i)], dtype=np.float32),
                              nifti._affine(image), clock["tr_s"], template, spec)


def execute(protocol, *, reader=None, checkpoint_dir=None):
    original = pinned_json(protocol["parents"]["protocol"])
    previous = pinned_json(protocol["parents"]["result"])
    pair = protocol["pair"]
    _need(len(pair) == 2 and original["nomination"]["subject"] == previous["subject"] == "sub-01"
          and original["nomination"]["task"] == previous["task"] == "motor"
          and all(t["path"] == p["bids_file"] == r["bids_file"] for t, p, r in zip(pair, original["nomination"]["pairs"], previous["runs"], strict=True)),
          "Raw experiment does not match the frozen two-run public nomination")
    source = original["sources"]["raw"]
    if reader is None:
        reader = Reader(protocol["transport"])
    day = lookup_days(reader, source, pair, protocol["chronology"]["fallback"])
    print(f'[H0 raw] public chronology: {"verified" if day["decision"]["pass"] else "not verified"}, selected pair unchanged', flush=True)
    template_info, rows = {}, []
    with TemporaryDirectory(prefix="h0-fixed-template-") as work:
        template = None
        try:
            template = fetch_templates(reader, protocol["templates"], Path(work))
            template_info = {"pinned_objects_verified": True, "space": "MNI152NLin2009cAsym",
                             "subject_anatomy_used": False}
        except prior.INPUT_ERRORS + (RuntimeError,) as exc:
            template_info = {"pinned_objects_verified": False, "issue": prior._report_error(exc)}
        for target in pair:
            row = {"session": target["session"], "path": target["path"]}
            try:
                row["raw_replay"] = _run_volume(reader, source, target, protocol, template, row)
            except prior.INPUT_ERRORS as exc:
                row["issue"] = prior._report_error(exc)
            rows.append(row)
            summary = row.get("raw_replay", {})
            if checkpoint_dir is not None:
                with (checkpoint_dir / f'{target["session"]}.json').open("x", encoding="utf-8") as checkpoint:
                    json.dump(row, checkpoint, indent=2, allow_nan=False)
            print(f'[H0 raw] {target["session"]}: native={summary.get("native_prefix_pass")}; atlas={summary.get("atlas_prefix_pass")}', flush=True)
    code = {}
    for path in (Path(__file__), Path(operator.__file__), Path(prior.__file__), Path(nifti.__file__)):
        with path.open("rb") as handle:
            code[str(path.resolve().relative_to(ROOT))] = file_digest(handle, "sha256").hexdigest()
    obs = [r.get("raw_replay", {}) for r in rows]
    return {"schema": "magi_hg.h0_hcptrt.raw_prefix.results.v1", "protocol": PROTOCOL,
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "subject": "sub-01", "task": "motor", "code_sha256": code,
            "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "nibabel": nib.__version__, "simpleitk": sitk.Version_VersionString()},
            "chronology": day, "template": template_info, "runs": rows,
            "gates": {"confirmed_cross_day": bool(day["decision"]["pass"]),
                      "native_raw_prefix_pass_both": all(r.get("native_prefix_pass", False) for r in obs),
                      "schaefer_raw_prefix_and_coarse_geometry_pass_both": all(r.get("atlas_prefix_pass", False) for r in obs),
                      "measured_live_release_clock": False, "subject_anatomical_validation": False, "forecast_scoring_run": False,
                      "forecast_admission": False},
            "transport": {"gets": reader.gets, "bytes": reader.bytes, "limits": protocol["transport"], "receipts": reader.ledger}}


def main():
    protocol = pinned_json(PROTOCOL)
    result = ROOT / protocol["artifacts"]["result"]
    _need(not result.exists() and not result.is_symlink(), "Refusing to overwrite the locked raw replay result")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    payload = execute(protocol)
    with result.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f'[H0 raw] wrote {result.relative_to(ROOT)}; {json.dumps(payload["gates"])}', flush=True)


if __name__ == "__main__":
    main()
