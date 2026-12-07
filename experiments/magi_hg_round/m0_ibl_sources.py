"""Bounded read-only IBL BWM asset discovery, retrieval, and sampling eligibility."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import re
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np


class IntakeError(ValueError):
    """An external data contract required by the locked intake was not met."""


@dataclass(frozen=True)
class Asset:
    key: str
    size: int
    etag: str


class PublicSources:
    def __init__(self, root: Path, bucket: str, budget: dict):
        self.root, self.bucket, self.budget = root, bucket, budget
        root.mkdir(parents=True, exist_ok=True)
        self.ledger: list[dict] = []
        self.request_count = self.bytes_received = 0

    def _open(self, url: str):
        if self.request_count >= self.budget["max_http_gets"]:
            raise IntakeError("Locked HTTP request budget exhausted")
        self.request_count += 1
        return urllib.request.urlopen(url, timeout=self.budget["http_timeout_s"])

    def _read(self, stream, max_size: int):
        remaining = min(max_size, self.budget["max_total_bytes"] - self.bytes_received)
        length = stream.headers.get("Content-Length")
        if remaining < 1 or (length is not None and int(length) > remaining):
            raise IntakeError("Response exceeds locked byte budget")
        while chunk := stream.read(min(1 << 20, remaining + 1)):
            self.bytes_received += len(chunk)
            remaining -= len(chunk)
            if remaining < 0:
                raise IntakeError("Response exceeded locked byte budget")
            yield chunk

    def fetch(self, url: str, limit: int, *, size=None, etag=None, sha256=None, md5=None) -> Path:
        name = hashlib.sha256(url.encode()).hexdigest() + Path(urllib.parse.urlparse(url).path).suffix
        path = self.root / name
        cached = path.is_file()
        if not cached:
            partial = path.with_suffix(path.suffix + ".part")
            try:
                with self._open(url) as response, partial.open("xb") as stream:
                    if etag is not None and response.headers.get("ETag") != etag:
                        raise IntakeError(f"Listed ETag differs from retrieved object: {url}")
                    for chunk in self._read(response, limit):
                        stream.write(chunk)
                self._inspect(partial, limit, size, sha256, md5)
                partial.rename(path)
            except (IntakeError, urllib.error.URLError, TimeoutError):
                partial.unlink(missing_ok=True)
                raise
        count, digest = self._inspect(path, limit, size, sha256, md5)
        self.ledger.append({"url": url, "bytes": count, "sha256": digest, "listed_etag": etag, "cached": cached})
        return path

    @staticmethod
    def _inspect(path: Path, limit: int, size: int | None, sha256: str | None, md5: str | None) -> tuple[int, str]:
        n = path.stat().st_size
        if not 0 < n <= limit or (size is not None and n != size):
            raise IntakeError("Object length does not match the locked or listed size")
        with path.open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
            if md5 is not None:
                file.seek(0)
                if hashlib.file_digest(file, "md5").hexdigest() != md5:
                    raise IntakeError("Official IBL cluster-table MD5 mismatch")
        if sha256 is not None and actual != sha256:
            raise IntakeError("Pinned IBL source SHA-256 mismatch")
        return n, actual

    def asset(self, asset: Asset) -> Path:
        return self.fetch(self.bucket + urllib.parse.quote(asset.key, safe="/"), asset.size,
                          size=asset.size, etag=asset.etag)

    def manifest(self, prefix: str) -> dict[str, Asset]:
        query = urllib.parse.urlencode({"list-type": 2, "prefix": prefix,
                                         "max-keys": self.budget["manifest_per_session_key_limit"]})
        url = self.bucket + "?" + query
        with self._open(url) as response:
            raw = b"".join(self._read(response, self.budget["max_small_object_bytes"]))
        root = ET.fromstring(raw)
        if root.findtext("{*}IsTruncated") != "false":
            raise IntakeError("Session object listing was truncated")
        assets = {}
        for row in root.findall("{*}Contents"):
            key, size = row.findtext("{*}Key"), int(row.findtext("{*}Size"))
            if not key.startswith(prefix) or key in assets:
                raise IntakeError("Session listing failed prefix or uniqueness contract")
            assets[key] = Asset(key, size, row.findtext("{*}ETag"))
        if len(assets) != int(root.findtext("{*}KeyCount")):
            raise IntakeError("Session listing count mismatch")
        self.ledger.append({"url": url, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                            "key_count": len(assets)})
        return assets


def csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def coarse_atlas(rows: list[dict], regions: list[str]) -> dict[int, str]:
    roots = {row["id"]: row["acronym"] for row in rows if row["acronym"] in regions}
    if set(roots.values()) != set(regions):
        raise IntakeError("Missing predeclared CCF parents")
    groups = {}
    for row in rows:
        for node in row["structure_id_path"].split("/"):
            if node in roots:
                groups[int(row["id"])] = roots[node]
                break
    return groups


@dataclass(frozen=True)
class Unit:
    cluster: int
    channel: int
    raw_channel: float
    ccf: int
    uuid: str
    amplitude: float


def shortlist(rows: list[dict], clusters: list[dict], anatomy: dict[int, str], cfg: dict, limit: int) -> tuple[list, dict]:
    regions, tiers = cfg["parent_regions"], cfg["tiers_units_per_region"]
    roster = {row["pid"]: row for row in rows}
    if len(roster) != len(rows):
        raise IntakeError("Duplicate insertion IDs in the published freeze")
    groups: dict[str, dict[str, list[Unit]]] = {}
    for row in clusters:
        release, ccf = roster.get(row["pid"]), row["atlas_id"]
        if release is None or ccf is None or row["label"] is None or row["label"] < cfg["good_unit_label_min"]:
            continue
        if release["eid"] != row["eid"]:
            raise IntakeError("PID disagrees on session between the two IBL sources")
        region = anatomy.get(abs(ccf))
        if region is None:
            continue
        units = groups.setdefault(row["pid"], {r: [] for r in regions})
        units[region].append(Unit(row["cluster_id"], row["channels"], row["rawInd"], ccf, row["uuids"], row["amp_median"]))
    counts = {pid: min(map(len, u.values())) for pid, u in groups.items()}
    coverage = {str(t): {"resolved_insertions": sum(n >= t for n in counts.values()),
                         "distinct_mice": len({roster[pid]["subject"] for pid,n in counts.items() if n >= t})}
                for t in tiers}
    order = sorted((pid for pid, n in counts.items() if n >= min(tiers)), key=lambda pid: (
        -counts[pid], *(roster[pid][field] for field in ("lab", "subject", "date")),
        int(roster[pid]["session_number"]), roster[pid]["eid"], pid,
    ))
    selected, seen = [], set()
    for pid in order:
        row = roster[pid]
        if row["subject"] not in seen:
            seen.add(row["subject"])
            selected.append((row, groups[pid]))
            if len(selected) == limit:
                break
    return selected, coverage


def ap_quality(rms: np.ndarray, units: dict[str, list[Unit]], floor: float) -> tuple[dict, dict]:
    if rms.ndim != 2 or rms.shape[0] != 2:
        raise IntakeError("Release AP RMS must have raw and destriped rows")
    selected, audit = {}, {}
    for region, candidates in units.items():
        qualified, ratios, unchecked = [], [], 0
        for unit in candidates:
            idx, amp = unit.raw_channel, unit.amplitude
            if idx is None or not np.isfinite(idx) or not 0 <= idx < rms.shape[1] or int(idx) != idx or amp is None:
                unchecked += 1
                continue
            noise = rms[1, int(idx)]
            if not np.isfinite(amp) or amp <= 0 or not np.isfinite(noise) or noise <= 0:
                unchecked += 1
                continue
            ratio = float(amp / noise)
            ratios.append(ratio)
            if ratio >= floor:
                qualified.append(unit)
        selected[region] = sorted(qualified, key=lambda u:u.cluster)
        audit[region] = {"release_units": len(candidates), "ratio_unchecked": unchecked,
                         "ratio_qualified": len(qualified), "ratio_median": float(np.median(ratios)) if ratios else None}
    return selected, audit


def choose_tier(candidates: list[dict], cfg: dict) -> tuple[int | None, bool, dict]:
    tiers = cfg["tiers_units_per_region"]
    coverage = {str(t): len({c["subject"] for c in candidates if c["qualified_min"] >= t}) for t in tiers}
    for support in (cfg["target_distinct_mice"], 1):
        for t in tiers:
            if coverage[str(t)] >= support:
                return t, support == cfg["target_distinct_mice"], coverage
    return None, False, coverage


def session_assets(release: dict, prefix: str, assets: dict[str, Asset], source: dict, budget: dict) -> dict:
    sorter = source["sort_revision"].format(probe=release["probe_name"])
    trial = source["trials_revision"]
    raw = f"raw_ephys_data/{release['probe_name']}"
    suffixes = {
        "passing": (sorter, r"passingSpikes\.table", "pqt", "max_passing_spikes_bytes"),
        "uuids": (sorter, r"clusters\.uuids", "csv", "max_small_object_bytes"),
        "cluster_channels": (sorter, r"clusters\.channels", "npy", "max_small_object_bytes"),
        "ccf": (sorter, r"channels\.brainLocationIds_ccf_2017", "npy", "max_small_object_bytes"),
        "raw_ind": (sorter, r"channels\.rawInd", "npy", "max_small_object_bytes"),
        "trial": (trial, r"_ibl_trials\.table", "pqt", "max_small_object_bytes"),
        "bpod": ("alf", r"_ibl_trials\.intervals_bpod", "npy", "max_small_object_bytes"),
        "wheel_t": ("alf", r"_ibl_wheel\.timestamps", "npy", "max_wheel_array_bytes"),
        "wheel_x": ("alf", r"_ibl_wheel\.position", "npy", "max_wheel_array_bytes"),
        "rms": (raw, r"_iblqc_ephysChannels\.apRMS", "npy", "max_small_object_bytes"),
        "sync": (raw, r"_spikeglx_[^/]+\.imec\d*\.sync", "npy", "max_small_object_bytes"),
        "ap_meta": (raw, r"_spikeglx_[^/]+\.imec\d*\.ap", "meta", "max_small_object_bytes"),
    }
    chosen, issues = {}, []
    for slot, (folder, stem, ext, limit) in suffixes.items():
        pattern = re.compile(re.escape(prefix + folder + "/") + stem + rf"\.[a-f0-9-]{{36}}\.{ext}")
        matches = [item for key, item in assets.items() if pattern.fullmatch(key)]
        if len(matches) != 1:
            issues.append(f"{slot}: {'missing' if not matches else 'ambiguous'}")
        elif not 0 < matches[0].size <= budget[limit]:
            issues.append(f"{slot}: object exceeds size cap")
        else:
            chosen[slot] = matches[0]
    if issues:
        raise IntakeError("; ".join(issues))
    return chosen
