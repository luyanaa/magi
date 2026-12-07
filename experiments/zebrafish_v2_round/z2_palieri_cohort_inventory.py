"""Read-only central-directory inventory of Zenodo Palieri Data.zip untouched fish."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

import fsspec

DOI = "10.5281/zenodo.10281421"
ARCHIVE = "https://zenodo.org/records/10281421/files/Data.zip?download=1"
ARCHIVE_SIZE = 34_216_616_279
LIGHTSHEET_PREFIX = "Data/Imaging/lightsheet/"
TOUCHED_FISH = frozenset({"5112020_f0_ok", "5112020_f1_ok"})


def scan_central_directory() -> dict:
    """Inspect Zip central directory via HTTP range requests without reading fluorescence data."""
    fs = fsspec.filesystem("http", headers={"Cache-Control": "no-cache"})
    groups = defaultdict(lambda: defaultdict(dict))
    with fs.open(ARCHIVE, "rb", size=ARCHIVE_SIZE, block_size=2 * 1024**2, cache_type="readahead") as raw:
        with ZipFile(raw) as zf:
            infos = zf.infolist()

    top_dirs = sorted({info.filename.split("/", 2)[1] for info in infos if "/" in info.filename})
    for info in infos:
        name = info.filename
        if not name.startswith(LIGHTSHEET_PREFIX) or info.is_dir():
            continue
        rel = name[len(LIGHTSHEET_PREFIX):]
        parts = rel.split("/")
        if len(parts) < 3:
            continue
        trial_group, fish_id = parts[0], parts[1]
        subpath = "/".join(parts[2:])
        entry = {"member": name, "bytes": info.file_size, "crc32": info.CRC}
        if subpath.endswith("_metadata.json"):
            groups[trial_group][fish_id].setdefault("metadata", []).append(entry)
        elif subpath.endswith("_stimulus_log.hdf5"):
            groups[trial_group][fish_id].setdefault("stimulus", []).append(entry)
        elif subpath.endswith("_behavior_log.hdf5"):
            groups[trial_group][fish_id].setdefault("behavior", []).append(entry)
        elif (("/traces/" in subpath and subpath.endswith(".h5")) or subpath.endswith("/traces.h5")):
            groups[trial_group][fish_id].setdefault("traces", []).append(entry)
        elif subpath.endswith("standard_coords_and_rel_index.h5"):
            groups[trial_group][fish_id].setdefault("coords", []).append(entry)

    touched = []
    untouched_complete = []
    untouched_incomplete = []
    by_group = {}
    for gname in sorted(groups):
        fish_map = groups[gname]
        by_group[gname] = {"n_fish": len(fish_map), "complete_with_traces": 0, "untouched_complete": 0}
        for fid in sorted(fish_map):
            rec = fish_map[fid]
            traces = rec.get("traces", [])
            has_traces = len(traces) > 0
            complete = has_traces and bool(rec.get("metadata"))
            item = {
                "trial_group": gname,
                "fish_dir": fid,
                "has_metadata": bool(rec.get("metadata")),
                "has_stimulus": bool(rec.get("stimulus")),
                "has_behavior": bool(rec.get("behavior")),
                "has_standard_coords": bool(rec.get("coords")),
                "trace_files": traces,
                "total_trace_bytes": sum(t["bytes"] for t in traces),
            }
            if complete:
                by_group[gname]["complete_with_traces"] += 1
            if fid in TOUCHED_FISH:
                touched.append(item)
            elif complete:
                by_group[gname]["untouched_complete"] += 1
                untouched_complete.append(item)
            else:
                untouched_incomplete.append(item)

    return {
        "schema": "magi_v2.z2_palieri_cohort_inventory.v1",
        "doi": DOI,
        "archive": ARCHIVE,
        "archive_bytes": ARCHIVE_SIZE,
        "scope": "central-directory metadata only; zero fluorescence downloaded",
        "archive_top_subdirs": top_dirs,
        "n_zip_entries": len(infos),
        "by_trial_group": by_group,
        "touched_development_fish": touched,
        "n_untouched_complete_fish": len(untouched_complete),
        "untouched_complete_trace_bytes": sum(x["total_trace_bytes"] for x in untouched_complete),
        "untouched_complete_fish": untouched_complete,
        "n_untouched_incomplete": len(untouched_incomplete),
        "untouched_incomplete": untouched_incomplete,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = scan_central_directory()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[Z2 inventory] groups={list(report['by_trial_group'])} "
        f"touched={len(report['touched_development_fish'])} "
        f"untouched_complete={report['n_untouched_complete_fish']} "
        f"({report['untouched_complete_trace_bytes'] / 1e9:.2f} GB traces)",
        flush=True,
    )


if __name__ == "__main__":
    main()
