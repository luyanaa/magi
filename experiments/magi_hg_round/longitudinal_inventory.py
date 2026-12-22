"""Public CNeuroMod / Kondo inventory only: never follow annex, NWB, or image assets."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import http.client
import json
from pathlib import Path, PurePosixPath
import re
from urllib.parse import parse_qs, urlencode, urlsplit
import zlib

from .launch_contract import ROOT, load_protocol, write_artifact

BIDS = re.compile(r"(?P<subject>sub-\d+)_(?P<session>ses-\d+)_task-(?P<task>[a-zA-Z0-9]+)(?=_)")
KONDO = re.compile(r"(?P<subject>sub-[^/]+)_ses-(?P<date>\d{4}-\d{2}-\d{2})-(?P<regime>[a-z-]+)-day(?P<day>\d+)(?=[_.])")
GITHUB = "api.github.com"
DANDI = "api.dandiarchive.org"


class Catalog:
    def __init__(self, limits: dict):
        self.limits = limits
        self.ledger: list[dict] = []
        self.bytes = self.wire_bytes = self.charged_bytes = self.requests = 0

    def get(self, host: str, endpoint: str):
        if host not in (GITHUB, DANDI) or not endpoint.startswith("/") or endpoint.startswith("//"):
            raise ValueError("Not a locked public metadata endpoint")
        if self.requests >= self.limits["max_gets"]:
            raise ValueError("Metadata request ceiling reached")
        remaining = min(self.limits["per_http_response_bytes"], self.limits["total_bytes"] - self.charged_bytes)
        if remaining <= 0:
            raise ValueError("Metadata byte ceiling reached")
        conn = http.client.HTTPSConnection(host, timeout=self.limits["socket_timeout_s"])
        self.requests += 1
        try:
            conn.request("GET", endpoint, headers={"Accept": "application/json", "Accept-Encoding": "gzip",
                                                   "User-Agent": "magi-hg-public-catalog/1"})
            with conn.getresponse() as response:
                media = response.getheader("Content-Type", "").split(";", 1)[0]
                n = response.getheader("Content-Length")
                encoding = response.getheader("Content-Encoding", "identity")
                if (response.status != 200 or not media.endswith(("/json", "+json"))
                        or encoding not in ("identity", "gzip") or (n is not None and int(n) > remaining)):
                    raise OSError(f"Public catalog HTTP {response.status} / unexpected metadata response at {host}{endpoint}")
                wire = response.read(remaining + 1)
                if not wire or len(wire) > remaining or (n is not None and len(wire) != int(n)):
                    raise ValueError("Invalid bounded catalog response size")
                if encoding == "gzip":
                    inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    raw = inflater.decompress(wire, remaining + 1)
                    if len(raw) > remaining or not inflater.eof or inflater.unused_data:
                        raise ValueError("Gzip catalog exceeds its decoded byte ceiling or is incomplete")
                else:
                    raw = wire
                self.bytes += len(raw)
                self.wire_bytes += len(wire)
                self.charged_bytes += max(len(wire), len(raw))
                self.ledger.append({"url": f"https://{host}{endpoint}", "bytes": len(raw), "wire_bytes": len(wire),
                                    "encoding": encoding, "sha256": sha256(raw).hexdigest(), "etag": response.getheader("ETag")})
        except (OSError, http.client.HTTPException) as exc:
            # An interrupted transfer has no reliable observed byte count. Reserve the entire bounded read.
            self.charged_bytes += remaining
            raise OSError(f"{host}{endpoint}: {exc}") from exc
        finally:
            conn.close()
        return json.loads(raw)


def tree(catalog: Catalog, repo: str, rev: str) -> dict:
    value = catalog.get(GITHUB, f"/repos/{repo}/git/trees/{rev}?recursive=1")
    if value["truncated"] is not False or not value["tree"]:
        raise ValueError(f"Incomplete Git catalog for {repo}")
    paths = [r["path"] for r in value["tree"]]
    if len(set(paths)) != len(paths):
        raise ValueError(f"Duplicate paths in {repo}")
    return value


def longitudinal_support(rows: list[dict], identity: str, time_group: str, category: str,
                         grid: list[int], reserved: int) -> dict:
    groups: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for r in rows:
        groups[r[category]][r[identity]].add(r[time_group])
    result = {}
    for task, people in sorted(groups.items()):
        per = {a: len(t) for a, t in sorted(people.items())}
        result[task] = {"distinct_group_count": per,
                        "subjects_with_nominal_support": {str(k): sum(n >= k + reserved for n in per.values()) for k in grid}}
    return result


def _public_path(path: str, allowed: set[str]) -> bool:
    subjects = [part for part in PurePosixPath(path).parts if re.fullmatch(r"sub-\d+", part)]
    return len(subjects) == 1 and subjects[0] in allowed


def h0_inventory(raw: dict, processed: dict, regional: dict, cfg: dict) -> dict:
    allow = set(cfg["h0"]["public_subjects"])
    raw_paths = {x["path"] for x in raw["tree"] if x["type"] == "blob" and _public_path(x["path"], allow)}
    derivative = defaultdict(set)
    suffix = "_desc-preproc_bold.nii.gz"

    def identity(path):
        name = PurePosixPath(path).name
        m = BIDS.match(name)
        if not m:
            return None
        run = re.search(r"_run-([0-9]+)(?=_)", name)
        return (*m.group("subject", "session", "task"), int(run[1]) if run else 1)

    for item in processed["tree"]:
        p = item["path"]
        if item["type"] != "blob" or not p.endswith(suffix) or not _public_path(p, allow):
            continue
        key = identity(p)
        space = re.search(r"_space-([A-Za-z0-9]+)(?=_)", PurePosixPath(p).name)
        if key and space:
            derivative[key].add(space[1])
    rows = []
    dup = 0
    for p in sorted(raw_paths):
        if "_bold__dup-" in p and p.endswith(".nii.gz"):
            dup += 1
        if not p.endswith("_bold.nii.gz"):
            continue
        key = identity(p)
        if not key:
            raise ValueError(f"Unexpected canonical public hcptrt BOLD name: {p}")
        subject, session, task, run = key
        prefix = p.removesuffix("_bold.nii.gz")
        rows.append({"subject": subject, "session": session, "task": task, "run": run, "path": p,
                     "listed_bold_sidecar": prefix + "_bold.json" in raw_paths,
                     "listed_events": prefix + "_events.tsv" in raw_paths, "derivative_spaces": sorted(derivative[key])})
    if not rows or len({(r["subject"], r["session"], r["task"], r["run"]) for r in rows}) != len(rows):
        raise ValueError("Public hcptrt canonical BOLD keys are missing or ambiguous")
    containers = []
    for row in regional["tree"]:
        p = row["path"]
        parts = PurePosixPath(p).parts
        if (row["type"] == "blob" and len(parts) >= 4 and parts[0] == "timeseries"
                and p.endswith("_timeseries.h5") and _public_path(p, allow)):
            containers.append({"representation": parts[1], "subject": next(x for x in parts if x in allow), "path": p,
                               "mode": row["mode"], "scope": "listed_subject_container_not_read"})
    containers.sort(key=lambda x: x["path"])
    mods = {a: sorted({x["subject"] for x in containers if x["representation"] == a})
            for a in sorted({x["representation"] for x in containers})}
    spaces = Counter(s for row in rows for s in row["derivative_spaces"])
    return {"status": "metadata_only", "public_subjects": sorted({x["subject"] for x in rows}), "canonical_bold_runs": len(rows),
            "subject_session_pairs": len({(x["subject"], x["session"]) for x in rows}), "excluded_duplicate_aliases": dup,
            "fmriprep_space_matched_runs": dict(sorted(spaces.items())), "regional_subjects_by_representation": mods,
            "schaefer100_container_listed": "schaefer100" in mods, "complete_metadata_scope": "public raw and derivative Git paths only",
            "physical_duration_and_qc_verified": False, "strict_scoring_ready": False,
            "blocking_gates": ["Schaefer-100 atlas projection and prefix-safe provenance not verified",
                               "No annexed raw BOLD, fMRIPrep or regional signal was requested",
                               "BIDS session entities alone do not prove distinct acquisition dates or usable durations"],
            "history_support_upper_bound": longitudinal_support(rows, "subject", "session", "task", cfg["history_k"], cfg["reserved_test_days"]),
            "runs": rows, "regional_containers": containers}


def get_h0(catalog: Catalog, cfg: dict) -> dict:
    h = cfg["h0"]
    release = catalog.get(GITHUB, f"/repos/{h['parent_repo']}/contents/hcptrt?ref={h['parent_commit']}")
    refs = {r["name"]: r["sha"] for r in release}
    inputs = [("bids", "raw"), ("fmriprep", "fmriprep"), ("timeseries", "timeseries")]
    if any(refs[n] != h[f"{k}_revision"] for n, k in inputs):
        raise ValueError("H0 source tree does not match the locked superdataset")
    data = [tree(catalog, h[f"{k}_repo"], h[f"{k}_revision"]) for _, k in inputs]
    report = h0_inventory(*data, cfg)
    report["source_tree_ids"] = {k: x["sha"] for (_, k), x in zip(inputs, data, strict=True)}
    return report


def get_assets(catalog: Catalog, cfg: dict) -> list[dict]:
    endpoint = f"/api/dandisets/{cfg['dandiset']}/versions/{cfg['release']}/assets/"
    page_no, results = 1, []
    while True:
        query = urlencode({"page": page_no, "page_size": cfg["page_size"]})
        page = catalog.get(DANDI, f"{endpoint}?{query}")
        batch = page["results"]
        # DANDI computes the release total on the first page only.
        total = page["count"]
        if ((total is None and page_no == 1) or (total is not None and total != cfg["expected_assets"])
                or not 0 < len(batch) <= cfg["page_size"]):
            raise ValueError("Kondo release count or page size outside protocol")
        results.extend(batch)
        if page["next"] is None:
            break
        nxt = urlsplit(page["next"])
        if (nxt.scheme != "https" or nxt.netloc != DANDI or nxt.path != endpoint or nxt.fragment
                or parse_qs(nxt.query) != {"page": [str(page_no + 1)], "page_size": [str(cfg["page_size"])]}
                or len(results) >= cfg["expected_assets"]):
            raise ValueError("Unexpected Kondo catalog continuation")
        page_no += 1
    n = cfg["expected_assets"]
    if len(results) != n or len({x["asset_id"] for x in results}) != n or len({x["path"] for x in results}) != n:
        raise ValueError("Kondo roster count or uniqueness mismatch")
    return results


def kondo_inventory(assets: list[dict], cfg: dict) -> dict:
    counts = Counter(PurePosixPath(a["path"]).suffix.lower() for a in assets)
    support = defaultdict(Counter)
    for a in assets:
        p = PurePosixPath(a["path"])
        match = KONDO.match(p.name)
        if match and p.parts[0] == match["subject"]:
            support[match.group("subject", "date", "regime", "day")][p.suffix.lower()] += 1
    rows = []
    keys = set()
    for a in sorted(assets, key=lambda x: x["path"]):
        p = PurePosixPath(a["path"])
        if p.suffix.lower() != ".nwb":
            continue
        m = KONDO.match(p.name)
        if not m or p.parts[0] != m["subject"]:
            raise ValueError(f"Unexpected Kondo NWB metadata name: {p}")
        key = m.group("subject", "date", "regime", "day")
        if key in keys:
            raise ValueError("Ambiguous Kondo NWB session key")
        keys.add(key)
        companion = support[key]
        rows.append({"subject": m["subject"], "date": m["date"], "regime": m["regime"], "day": int(m["day"]),
                     "asset_id": a["asset_id"], "path": str(p), "size_bytes": a["size"],
                     "same_session_imaging_assets": companion[".tiff"] + companion[".tif"],
                     "same_session_video_assets": companion[".mp4"]})
    if not rows:
        raise ValueError("No Kondo NWBs in the pinned catalog")
    return {"status": "metadata_only", "n_assets": len(assets), "asset_kinds": dict(sorted(counts.items())),
            "n_nwb": len(rows), "n_mice": len({r["subject"] for r in rows}),
            "nwb_by_regime": dict(sorted(Counter(r["regime"] for r in rows).items())),
            "distinct_mouse_dates": len({(r["subject"], r["date"]) for r in rows}),
            "history_support_upper_bound": longitudinal_support(rows, "subject", "date", "regime", cfg["history_k"], cfg["reserved_test_days"]),
            "physical_duration_and_qc_verified": False, "strict_scoring_ready": False,
            "blocking_gates": ["Published ROI normalization and hemodynamic correction use whole-session medians, filtfilt and regression",
                               "Published registration uses session-mean images; released frame-downsampled behaviors can contain later samples",
                               "No source clock, prefix-safe ROI extraction, or exact support split has been verified"], "sessions": rows}


def audit_sources(catalog: Catalog, cfg: dict) -> dict:
    jobs = {"h0": lambda: get_h0(catalog, cfg), "kondo": lambda: kondo_inventory(get_assets(catalog, cfg["kondo"]), cfg)}
    result = {}
    for name, run in jobs.items():
        try:
            result[name] = run()
        except OSError as exc:
            result[name] = {"status": "metadata_transport_blocked", "reason": str(exc), "strict_scoring_ready": False}
    return result


def main() -> None:
    protocol = load_protocol()
    dest = ROOT / protocol["artifacts"]["metadata"]
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest.name)
    cfg = protocol["metadata"]
    catalog = Catalog(cfg["ceiling"])
    results = audit_sources(catalog, cfg)
    write_artifact(protocol, "metadata", {"schema": "magi_hg.longitudinal_launch.inventory.v1",
                 "reader_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "outcome_values_read": False,
                 **results, "metadata_http": catalog.ledger, "metadata_bytes": catalog.bytes,
                 "catalog_wire_bytes": catalog.wire_bytes, "catalog_attempts": catalog.requests,
                 "metadata_bytes_charged_including_interrupted_reserve": catalog.charged_bytes})
    print({name: {"status": receipt["status"], "public_runs": receipt.get("canonical_bold_runs"),
                  "nwb_sessions": receipt.get("n_nwb"), "block": receipt.get("reason")}
           for name, receipt in results.items()})


if __name__ == "__main__":
    main()
