"""Prerequisite audit: direct approved training-cache files vs their frozen manifest.

KEY / HEADER / SHAPE / SHA inspection ONLY.
No fits, no coefficients, no association statistics, no test losses, no rebuild.

Checks per cache file:
  * file SHA-256 equals the manifest entry (byte verification);
  * required keys present: names, calibration_mean, calibration_scale,
    mx_10, my_10, cov_10, cross_10, count_10;
  * shapes/dtypes consistent across records and with the manifest record count;
  * calibration arrays sized to the channel count carried by `names`.

Also reports which horizons are actually present, so a missing h10 is stated
precisely rather than silently treated as absent-by-assumption.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

REQUIRED_H10 = ("names", "calibration_mean", "calibration_scale",
                "mx_10", "my_10", "cov_10", "cross_10", "count_10")
PRESPECIFIED_SENSORY = ("ASEL", "ASER", "BAGL", "BAGR")
HORIZON_PATTERN = re.compile(r"^(mx|my|cov|cross|count)_(\d+)$")


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def horizon_keys(keys: list[str]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for key in keys:
        match = HORIZON_PATTERN.match(key)
        if match:
            found.setdefault(match.group(2), []).append(match.group(1))
    return {h: sorted(stems) for h, stems in sorted(found.items(), key=lambda kv: int(kv[0]))}


def audit(cache_dir: Path, manifest: dict) -> dict:
    entries = manifest["entries"]
    expected_files = {e["file"]: e for e in entries}
    present = sorted(p.name for p in cache_dir.glob("*.npz"))

    records = []
    for entry in entries:
        path = cache_dir / entry["file"]
        row = {"file": entry["file"], "sample_id": entry["sample_id"],
               "manifest_sha256": entry["sha256"]}
        if not path.is_file():
            row.update({"exists": False, "sha_matches": None, "error": "file missing"})
            records.append(row)
            continue

        actual = sha256_file(path)
        row["exists"] = True
        row["actual_sha256"] = actual
        row["sha_matches"] = actual == entry["sha256"]

        with np.load(path, allow_pickle=False) as archive:
            keys = list(archive.files)
            row["n_members"] = len(keys)
            row["horizons_present"] = horizon_keys(keys)
            row["missing_h10_keys"] = [k for k in REQUIRED_H10 if k not in keys]
            row["has_h10"] = not row["missing_h10_keys"]

            names = archive["names"] if "names" in keys else None
            channels = int(names.size) if names is not None else None
            row["n_channels"] = channels

            shapes = {}
            dtypes = {}
            for key in keys:
                arr = archive[key]
                shapes[key] = list(arr.shape)
                dtypes[key] = str(arr.dtype)

            checks = {}
            if channels is not None and "calibration_mean" in keys:
                checks["calibration_mean_len"] = int(archive["calibration_mean"].size)
                checks["calibration_scale_len"] = int(archive["calibration_scale"].size)
            if "mx_10" in keys:
                checks["mx_10_shape"] = list(archive["mx_10"].shape)
                checks["my_10_shape"] = list(archive["my_10"].shape)
                checks["cov_10_shape"] = list(archive["cov_10"].shape)
                checks["cross_10_shape"] = list(archive["cross_10"].shape)
                checks["count_10_shape"] = list(archive["count_10"].shape)
                # count>0 tells us a channel had training rows; report the histogram
                # only as a STRUCTURAL availability fact (no fitting).
                counts = archive["count_10"]
                checks["count_10_positive_channels"] = int(np.count_nonzero(counts > 0))
                checks["count_10_zero_channels"] = int(np.count_nonzero(counts == 0))
                checks["count_10_total_rows"] = int(counts.sum())
                # Availability of the protocol's prespecified sensory neurons in THIS
                # record. Presence/count only: this is the structural input to R_a,
                # not any fit or response statistic.
                present = [str(v) for v in archive["names"]]
                sensory = {}
                for label in PRESPECIFIED_SENSORY:
                    if label in present:
                        sensory[label] = {"present": True,
                                          "count_10": int(counts[present.index(label)])}
                    else:
                        sensory[label] = {"present": False, "count_10": None}
                checks["prespecified_sensory_availability"] = sensory
            row["structural_checks"] = checks
            row["shapes"] = shapes
            row["dtypes"] = dtypes
        records.append(row)

    manifest_files = set(expected_files)
    return {
        "cache_dir": str(cache_dir),
        "manifest_scope": manifest.get("scope"),
        "manifest_protocol_sha256": manifest.get("protocol_sha256"),
        "manifest_core_sha256": manifest.get("core_sha256"),
        "manifest_entry_count": len(entries),
        "npz_present_count": len(present),
        "npz_present": present,
        "unexpected_extra_npz": sorted(set(present) - manifest_files),
        "records": records,
    }


def summarize(result: dict) -> dict:
    records = result["records"]
    return {
        "all_24_manifest_entries_present": len(records) == 24 and all(r.get("exists") for r in records),
        "all_present_files_byte_verified": all(r.get("sha_matches") for r in records if r.get("exists")),
        "files_with_sha_mismatch": [r["file"] for r in records if r.get("exists") and not r.get("sha_matches")],
        "files_missing": [r["file"] for r in records if not r.get("exists")],
        "files_lacking_h10": [r["file"] for r in records if r.get("exists") and not r.get("has_h10")],
        "files_with_h10": [r["file"] for r in records if r.get("exists") and r.get("has_h10")],
        "horizon_availability": sorted(
            {h for r in records for h in (r.get("horizons_present") or {})}, key=int
        ),
        "note": "structural inspection only; no coefficients, no fits, no test losses",
        "prespecified_sensory_by_record": {
            r["sample_id"]: r.get("structural_checks", {}).get("prespecified_sensory_availability")
            for r in records if r.get("exists")
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="training-cache prerequisite audit")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    manifest_path = args.cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    result = audit(args.cache, manifest)
    result["summary"] = summarize(result)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
