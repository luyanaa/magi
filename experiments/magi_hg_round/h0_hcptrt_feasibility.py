"""Run the frozen one-person hcptrt feasibility audit, without prediction scores."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import file_digest, md5, sha1, sha256
import http.client
from io import BytesIO, StringIO
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
from urllib.parse import quote, urlsplit

import nibabel as nib
import numpy as np
import scipy

from . import h0_hcptrt_projection as projection
from .launch_contract import ROOT, pinned_json
from .h0_hcptrt_projection import AuditError, _need

PROTOCOL = {"path": "results/magi_hg/h0_hcptrt_feasibility_v1_protocol.json",
            "sha256": "e716293ffc42b6c30d47a88b27fef31e22b1a66e8b47f5148a969c7d18f50b8e",
            "commit": "b2d6ade9ca5d99c034ddf8ee9013d5ab96806c6c"}
PREFLIGHT = {"gets": 4, "pointer_bytes": 760, "head_attempts": 5, "bold_bytes": 0}
HOSTS = {"raw.githubusercontent.com", "sftp.conp.ca", "templateflow.s3.amazonaws.com"}
LAYOUT = re.compile(r"(?P<dirs>[a-zA-Z0-9]{2,3}/[a-zA-Z0-9]{2,3})/(?P<key>[^/]+)/(?P=key)\s*\Z")
ANNEX = re.compile(r"(MD5E|SHA256E)-s([1-9]\d*)--([0-9a-f]+)(?:\.[a-zA-Z0-9.]+)?\Z")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?\Z")
INPUT_ERRORS = (AuditError, OSError, EOFError, UnicodeError, json.JSONDecodeError, csv.Error,
                http.client.HTTPException, nib.filebasedimages.ImageFileError, nib.spatialimages.HeaderDataError)


class HttpMiss(AuditError):
    def __init__(self, status):
        super().__init__(f"Public endpoint HTTP {status}")
        self.status = status


class PublicReader:
    def __init__(self, limits: dict):
        self.limits = limits
        self.gets, self.bytes = PREFLIGHT["gets"], PREFLIGHT["pointer_bytes"]
        self.ledger = []

    def get(self, url: str, limit: int, *, dest: Path | None = None, size: int | None = None,
            first_bytes_of: int | None = None, expected: tuple[str, str] | None = None):
        location = urlsplit(url)
        _need(location.scheme == "https" and location.netloc in HOSTS and not location.query
              and not location.fragment and not location.path.startswith("//"), "Unapproved public source URL")
        remaining = self.limits["max_total_bytes"] - self.bytes
        cap = min(remaining, limit)
        _need(self.gets < self.limits["max_gets"] and cap > 0 and (size is None or size <= cap),
              "Locked HTTP request or byte limit reached")
        headers = {"Accept-Encoding": "identity", "User-Agent": "magi-hg-h0-feasibility/1"}
        partial = first_bytes_of is not None
        if partial:
            _need(0 < size < first_bytes_of and dest is None, "Invalid native header byte range")
            headers["Range"] = f"bytes=0-{size - 1}"
        transport = {"url": url, "mode": "header_range" if partial else "whole_object", "status": None,
                     "received_bytes": 0, "sha256": None}
        conn = http.client.HTTPSConnection(location.hostname, timeout=self.limits["socket_timeout_s"])
        self.gets += 1
        try:
            conn.request("GET", location.path, headers=headers)
            with conn.getresponse() as response:
                transport["status"] = response.status
                if response.status != (206 if partial else 200):
                    raise HttpMiss(response.status)
                content_length = response.getheader("Content-Length")
                _need(response.getheader("Content-Encoding", "identity") == "identity"
                      and (content_length is None or content_length.isdigit() and 0 < int(content_length) <= cap
                           and (size is None or int(content_length) == size)), "Unexpected public response length or coding")
                if partial:
                    range_value = response.getheader("Content-Range")
                    _need(range_value == f"bytes 0-{size - 1}/{first_bytes_of}", "Wrong native Content-Range")
                    transport["content_range"] = range_value
                sig, md = sha256(), md5() if expected is not None and expected[0] == "md5" else None
                with (dest.open("xb") if dest is not None else BytesIO()) as sink:
                    promised = size if size is not None else int(content_length) if content_length is not None else None
                    left = promised if promised is not None else cap
                    while left:
                        try:
                            chunk = response.read(min(1 << 20, left))
                        except http.client.IncompleteRead as exc:
                            self.bytes += len(exc.partial)
                            transport["received_bytes"] += len(exc.partial)
                            raise
                        if not chunk:
                            break
                        self.bytes += len(chunk)
                        transport["received_bytes"] += len(chunk)
                        left -= len(chunk)
                        sig.update(chunk)
                        if md is not None:
                            md.update(chunk)
                        sink.write(chunk)
                    observed = transport["received_bytes"]
                    _need(observed > 0 and ((promised is not None and left == 0)
                                           or (promised is None and left > 0)), "Truncated or capped public response")
                    transport["sha256"] = sig.hexdigest()
                    if expected is not None:
                        _need((md.hexdigest() if md else sig.hexdigest()) == expected[1], "Public payload digest mismatch")
                        transport["object_digest_verified"] = True
                    return dest if dest is not None else sink.getvalue()
        finally:
            conn.close()
            self.ledger.append(transport)

    def git(self, source, path, *, blob=None):
        url = f'https://raw.githubusercontent.com/{source["repo"]}/{source["revision"]}/{quote(path, safe="/")}'
        data = self.get(url, self.limits["max_metadata_bytes"])
        if blob is not None:
            _need(sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == blob, "Pinned Git blob differs")
        return data

    def annex(self, source, pointer, limit, *, dest=None, header=False):
        if header:
            size = min(pointer.bytes - 1, limit)
            opts = {"size": size, "first_bytes_of": pointer.bytes}
        else:
            opts = {"size": pointer.bytes, "expected": (pointer.algorithm, pointer.digest), "dest": dest}
        for index, address in enumerate(pointer.urls(source["httpalso"])):
            try:
                return self.get(address, limit, **opts)
            except HttpMiss as exc:
                if exc.status != 404 or index == 1:
                    raise
        raise AuditError("No HTTP layout for the pinned annex object")

    def metadata_file(self, source, path):
        data = self.git(source, path)
        if b"/annex/objects/" in data[:512]:
            return self.annex(source, AnnexKey.parse(data), self.limits["max_metadata_bytes"])
        return data


@dataclass(frozen=True)
class AnnexKey:
    name: str
    dirs: str
    bytes: int
    algorithm: str
    digest: str

    @classmethod
    def parse(cls, raw: bytes):
        pointer = raw.decode("ascii")
        _, sep, tail = pointer.partition("/annex/objects/")
        layout = LAYOUT.fullmatch(tail) if sep else None
        _need(layout is not None, "Expected a pinned git-annex object link")
        name = layout["key"]
        key = ANNEX.fullmatch(name)
        _need(key is not None, "Unsupported annex key syntax")
        method, size, digest = key.groups()
        _need(len(digest) == (32 if method == "MD5E" else 64), "Invalid annex object digest")
        return cls(name, layout["dirs"], int(size), method[:-1].lower(), digest)

    def urls(self, base: str):
        lower = md5(self.name.encode("ascii")).hexdigest()[:6]
        encoded = quote(self.name, safe="")
        for d in dict.fromkeys((lower[:3] + "/" + lower[3:], self.dirs)):
            yield f"{base}{d}/{encoded}/{encoded}"


def locked_time(scans: bytes, relative_file: str) -> datetime:
    table = csv.DictReader(StringIO(scans.decode("utf-8-sig")), delimiter="\t")
    names = table.fieldnames or []
    _need(len(set(names)) == len(names) and {"filename", "acq_time"} <= set(names), "No unambiguous scans.tsv acq_time column")
    rows = [row for row in table if row["filename"] == relative_file]
    _need(len(rows) == 1 and DATE.fullmatch(rows[0].get("acq_time") or ""), "Missing or ambiguous full run acquisition time")
    try:
        return datetime.fromisoformat(rows[0]["acq_time"])
    except ValueError:
        # Invalid sensitive strings must not appear in the archived ledger.
        raise AuditError("Invalid ISO acquisition time") from None


def chronology(times: list) -> dict:
    if len(times) != 2 or any(t is None for t in times):
        return {"pass": False, "reason": "missing_exact_run_time_or_dictionary"}
    first, second = times
    if first.utcoffset() != second.utcoffset():
        return {"pass": False, "reason": "inconsistent_offset_in_released_axis"}
    days = (second.date() - first.date()).days
    return {"pass": days > 0 and first < second, "release_axis_day_difference": days,
            "absolute_dates_archived": False, "calendar_interpretation": "within-subject released axis, not unshifted dates"}


def clock_match(audit_rows, tolerance) -> dict:
    issues, directions, tr = [], [], []
    for row in audit_rows:
        session = row["session"]
        native, derivative = row.get("native_header"), row.get("derivative_header")
        raw_tr = row.get("raw_sidecar", {}).get("RepetitionTime")
        direction = row.get("raw_sidecar", {}).get("PhaseEncodingDirection")
        if not isinstance(raw_tr, (int, float)) or isinstance(raw_tr, bool) or not np.isfinite(raw_tr) or raw_tr <= 0:
            issues.append(f"{session}: missing finite BIDS TR")
            continue
        directions.append(direction)
        tr.append(raw_tr)
        if native is None or derivative is None:
            issues.append(f"{session}: native/derivative header check incomplete")
            continue
        if native["frames"] != derivative["frames"] or any(abs(x["tr_s"] - raw_tr) > tolerance for x in (native, derivative)):
            issues.append(f"{session}: NIfTI frame counts or TR do not match")
        other_tr = row.get("derivative_sidecar", {}).get("RepetitionTime")
        if other_tr is not None and (not isinstance(other_tr, (int, float)) or not np.isfinite(other_tr) or abs(other_tr - raw_tr) > tolerance):
            issues.append(f"{session}: derivative sidecar TR does not match")
    if len(tr) != 2 or abs(tr[0] - tr[1]) > tolerance:
        issues.append("The two raw BIDS TRs do not match")
    if len(directions) != 2 or directions[0] not in ("i", "i-", "j", "j-", "k", "k-") or directions[0] != directions[1]:
        issues.append("Phase-encoding direction is missing or different between selected runs")
    return {"pass": not issues, "issues": issues, "release_time_spacing_only": True}


def _sidecar(bold: str):
    return bold.removesuffix(".nii.gz") + ".json"


def _timing_fields(values):
    return {key: values[key] for key in ("RepetitionTime", "PhaseEncodingDirection", "TaskName", "SkullStripped", "SliceTimingCorrected") if key in values}


def _report_error(exc):
    if isinstance(exc, (AuditError, OSError, http.client.HTTPException)):
        return {"type": type(exc).__name__, "detail": str(exc) if isinstance(exc, AuditError) else "Transport or local image read interrupted"}
    return {"type": type(exc).__name__, "detail": "Input encoding, compression, or header invalid"}


def _capture(row, name, fn):
    try:
        row[name] = fn()
    except INPUT_ERRORS as exc:
        row.setdefault("issues", {})[name] = _report_error(exc)
    return row.get(name)


def _acquisition(client, source, bold):
    run = PurePosixPath(bold)
    ses_dir = run.parents[1]
    key = "_".join(ses_dir.parts)
    descriptor = json.loads(client.metadata_file(source, str(ses_dir / (key + "_scans.json"))))
    _need(isinstance(descriptor.get("acq_time"), dict) and bool(descriptor["acq_time"].get("Description")),
          "No accompanying scans.json definition for acq_time")
    table = client.metadata_file(source, str(ses_dir / (key + "_scans.tsv")))
    return locked_time(table, run.relative_to(ses_dir).as_posix())


def _native(client, source, bold):
    key = AnnexKey.parse(client.git(source, bold))
    prefix = client.annex(source, key, client.limits["max_raw_header_range_bytes"], header=True)
    return {**projection.native_header(prefix, client.limits), "source_verification": "range_and_header_only_no_full_digest"}


def _atlas(client, spec, work):
    source = {"repo": spec["repository"], "revision": spec["revision"]}
    pointer = AnnexKey.parse(client.git(source, spec["file"], blob=spec["git_blob"]))
    _need(pointer.algorithm == "md5" and (pointer.bytes, pointer.digest) == (spec["bytes"], spec["md5"]),
          "TemplateFlow atlas pointer disagrees with the frozen key")
    path = work / "atlas.nii.gz"
    client.get(spec["url"], spec["bytes"], dest=path, size=spec["bytes"], expected=("md5", spec["md5"]))
    image = nib.load(path)
    _need(np.allclose(nib.affines.voxel_sizes(image.affine), 2., atol=1e-5, rtol=0), "TemplateFlow nominal 2 mm atlas changed")
    return image


def _derivative(client, source, pair, row, atlas, spec):
    key = AnnexKey.parse(client.git(source, pair["derivative_file"], blob=pair["derivative_git_blob"]))
    if atlas is None:
        prefix = client.annex(source, key, client.limits["max_raw_header_range_bytes"], header=True)
        row["derivative_header"] = {**projection.native_header(prefix, client.limits),
                                    "source_verification": "range_and_header_only_no_full_digest"}
        raise AuditError("Schaefer-100 atlas unavailable")
    with TemporaryDirectory(prefix="h0-run-") as tmp:
        work = Path(tmp)
        gzip_path = client.annex(source, key, client.limits["max_derivative_gzip_bytes"], dest=work / "bold.nii.gz")
        image = projection.unpack_volume_series(gzip_path, work / "bold.nii", client.limits["max_uncompressed_run_bytes"])
        projection.bold_shape(image.header, client.limits)
        clock = _capture(row, "derivative_header", lambda: {
            **projection.nifti_clock(image.header, client.limits), "source_verification": "whole_annex_object_digest_verified"})
        return projection.audit_derivative(image, atlas, clock, spec)


def run(protocol: dict) -> dict:
    sources, nominate, checks = protocol["sources"], protocol["nomination"], protocol["checks"]
    inventory = pinned_json(nominate["inventory"])["h0"]
    eligible = {r["path"] for r in inventory["runs"] if r["subject"] == nominate["subject"]
                and r["task"] == nominate["task"] and r["run"] == nominate["run"]}
    _need(nominate["subject"] in inventory["public_subjects"]
          and all(p["bids_file"] in eligible for p in nominate["pairs"]),
          "Nomination does not match the pinned public roster")
    client = PublicReader(protocol["transport"])
    raw, prep, atlas_spec = sources["raw"], sources["fmriprep"], sources["atlas"]
    spec = checks["projection"]
    shared, rows, times = {}, [], []
    root_sidecar = _capture(shared, "task_sidecar", lambda: _timing_fields(json.loads(client.metadata_file(raw, "task-motor_bold.json")))) or {}
    def derivative_version():
        desc = json.loads(client.metadata_file(prep, "dataset_description.json"))
        return [{k: g[k] for k in ("Name", "Version") if k in g} for g in desc.get("GeneratedBy", [])]
    _capture(shared, "derivative_generated_by", derivative_version)
    with TemporaryDirectory(prefix="h0-hcptrt-") as tmp:
        atlas = None
        try:
            atlas = _atlas(client, atlas_spec, Path(tmp))
            readout = projection.build_readout(atlas, atlas, spec)
            shape = atlas.shape
            shared["static_atlas"] = {"space": atlas_spec["space"], "shape": list(shape), "labels": len(readout.sizes),
                                      "minimum_voxels": int(readout.sizes.min()),
                                      "synthetic_probe": projection.prefix_audit(lambda i: np.broadcast_to(10. + i, shape), readout, spec,
                                                                                 spec["min_prefix_probe_frames"])}
        except INPUT_ERRORS as exc:
            shared.setdefault("issues", {})["atlas"] = _report_error(exc)
            atlas = None
        for pair in nominate["pairs"]:
            row = {"session": pair["session"], "bids_file": pair["bids_file"], "derivative_file": pair["derivative_file"]}
            bold = pair["bids_file"]
            try:
                timestamp = _acquisition(client, raw, bold)
                times.append(timestamp)
                row["exact_acquisition_row"] = True
            except INPUT_ERRORS as exc:
                times.append(None)
                row["exact_acquisition_row"] = False
                row.setdefault("issues", {})["acquisition"] = _report_error(exc)
            _capture(row, "raw_sidecar", lambda: {**root_sidecar, **_timing_fields(json.loads(client.metadata_file(raw, _sidecar(bold))))})
            _capture(row, "derivative_sidecar", lambda: _timing_fields(json.loads(client.metadata_file(prep, _sidecar(pair["derivative_file"])))))
            _capture(row, "native_header", lambda: _native(client, raw, bold))
            _capture(row, "offline_projection", lambda: _derivative(client, prep, pair, row, atlas, spec))
            rows.append(row)
    days = chronology(times)
    clocks = clock_match(rows, checks["clocks"]["max_abs_tr_difference_s"])
    offline = [r.get("offline_projection", {}) for r in rows]
    geometry = all(bool(o) for o in offline)
    duration = geometry and all(o["duration_pass"] for o in offline)
    prefix = geometry and all(o["adapter_prefix"]["pass"] for o in offline)
    code = {}
    for path in (Path(__file__).resolve(), Path(projection.__file__).resolve()):
        with path.open("rb") as src:
            code[str(path.relative_to(ROOT))] = file_digest(src, "sha256").hexdigest()
    return {"schema": "magi_hg.h0_hcptrt.feasibility.results.v1", "protocol": PROTOCOL,
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "subject": nominate["subject"], "task": nominate["task"],
            "versions": {"nibabel": nib.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
            "code_sha256": code,
            "shared": shared, "runs": rows, "chronology": days, "clock_contract": clocks,
            "gates": {"chronology_pass": days["pass"], "matching_clocks_pass": clocks["pass"],
                      "real_pair_geometry_pass": geometry, "real_pair_duration_pass": duration,
                      "downstream_prefix_pass": prefix,
                      "offline_cross_day_feasible": days["pass"] and clocks["pass"] and duration and prefix,
                      "strict_raw_to_parcels_ready": False, "forecast_scoring_run": False,
                      "strict_blocker": "No raw-prefix replay of motion/reference, registration, masks or timing, and no observed live release clock; a downstream derivative cannot certify those."},
            "transport": {"limits": protocol["transport"], "declared_preflight": PREFLIGHT, "cumulative_gets": client.gets,
                          "cumulative_bytes": client.bytes, "requests": client.ledger}}


def main():
    protocol = pinned_json(PROTOCOL)
    result = ROOT / protocol["artifacts"]["result"]
    _need(not result.exists() and not result.is_symlink(), "Refusing to overwrite the frozen H0 result")
    payload = run(protocol)
    with result.open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"[H0 hcptrt] {result.relative_to(ROOT)}; {json.dumps(payload['gates'])}")


if __name__ == "__main__":
    main()
