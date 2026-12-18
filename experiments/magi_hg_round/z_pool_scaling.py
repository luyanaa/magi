"""Sealed Z-Pool scaling runner: equal donor-seconds, donor-count versus prefix-length."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

from . import z_pool_scaling_model

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/z_pool_scaling_v1_protocol.json"
PROTOCOL_SHA256 = "0ab5db3efd8c919e92cf227e7061b20be5c7b841c225a8ea62ad3f2707ef37cd"
PARENT_PROTOCOL_SHA256 = "89715fed52d7c427163319f96a346728d9fb35514155c71147645997ad6963b6"
PARENT_RESULTS_SHA256 = "e200f8ae256d84c156dcbd75dbfe5a75db4f2751c0056d435bcaf7896afef280"


def _pinned(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Frozen input differs: {path.name}")
    return raw


def read_protocol() -> dict:
    return json.loads(_pinned(ROOT/PROTOCOL_PATH, PROTOCOL_SHA256))


def _parent() -> tuple[dict, dict]:
    raw = _pinned(ROOT/"results/magi_hg/zmap_v1_protocol.json", PARENT_PROTOCOL_SHA256)
    parent = json.loads(raw)
    if parent["source"]["dataset_doi"] != "10.5683/SP3/IIVGOB":
        raise ValueError("Parent protocol is not the pinned Borealis Z-map bridge")
    _pinned(ROOT/"results/magi_hg/zmap_v1_results.json", PARENT_RESULTS_SHA256)
    return parent, {"path": "results/magi_hg/zmap_v1_protocol.json",
                    "sha256": PARENT_PROTOCOL_SHA256,
                    "commit": "06ddb8b9b5efff16c77a96e8af2380ebddbd0344"}


def _runtime() -> dict:
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "machine": platform.machine(),
            "packages": {name: version(name) for name in ("numpy", "scipy", "h5py")},
            "threads": {name: __import__("os").environ.get(name, "") for name in
                        ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}}


def selftest() -> dict:
    protocol = read_protocol()
    validation = z_pool_scaling_model.synthetic_validation(protocol)
    return {"schema": "magi_hg.z_pool_scaling.selftest.v1",
            "protocol_path": PROTOCOL_PATH, "protocol_sha256": PROTOCOL_SHA256,
            "synthetic": validation}


def execute(cache: Path) -> None:
    protocol = read_protocol()
    output = ROOT/protocol["artifacts"]["results"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Z-Pool scaling archive already exists: {output.name}")
    declared = protocol.get("parents", {})
    for key, digest in (("zmap_protocol", PARENT_PROTOCOL_SHA256),
                        ("zmap_results", PARENT_RESULTS_SHA256)):
        if declared.get(key, {}).get("sha256") != digest:
            raise ValueError(f"Protocol parent pin differs from the runner: {key}")
    if not cache.is_dir() or cache.is_symlink():
        raise FileNotFoundError(f"Pinned local Z-map cache is unavailable: {cache}")
    parent, parent_pin = _parent()
    if (protocol["data"]["dataset_doi"] != parent["source"]["dataset_doi"]
            or protocol["data"]["version"] != parent["source"]["version"]):
        raise ValueError("Protocol dataset identity differs from the pinned parent")
    from experiments.zebrafish_v2_round import zmap, zmap_intake

    if zmap.read_protocol()["source"] != parent["source"]:
        raise ValueError("Parent protocol source changed after the Z-Pool scaling freeze")
    started = datetime.now(timezone.utc).isoformat()
    records, panel, evidence = zmap_intake.ingest(cache.resolve(strict=True), parent)
    if not evidence["geometry_pass"] or len(records) != int(protocol["acceptance"]["required_fish"]):
        raise ValueError("Z-map admission no longer supports all 22 fish")
    if set(records) != set(protocol["fish"]):
        raise ValueError("Fresh Z-map fish roster differs from the frozen roster")
    grid_stop = int(parent["clock"]["dark_flash_test_s"][1])
    if not all(row["clock"]["clock_pass"] and int(row["clock"]["grid_frames"]) >= grid_stop
               for row in evidence["fish"].values()):
        raise ValueError("Z-map clock admission no longer supports the scored 1 Hz grid")
    admission = {
        "parent_protocol": parent_pin,
        "parent_results": {"path": "results/magi_hg/zmap_v1_results.json",
                           "sha256": PARENT_RESULTS_SHA256},
        "cache": {"name": protocol["data"]["cache_name"], "resolved_directory": True,
                  "fetch_attempted": False, "download_attempted": False},
        "pinned_inputs": evidence["pinned_inputs"],
        "geometry_pass": evidence["geometry_pass"],
        "fish": {name: {"geometry_pass": row["geometry"]["passed"],
                        "clock_pass": row["clock"]["clock_pass"],
                        "grid_frames": row["clock"]["grid_frames"],
                        "signal_unavailable": row.get("signal_unavailable")}
                 for name, row in evidence["fish"].items()},
        "regional_signal_fields": ["context_target", "probe_target"],
        "regional_signal_representation": "Frozen zmap_intake ROI-normalized regional means; the upstream per-ROI [0,180) normalization is fixed for every arm and is never re-estimated per budget.",
        "region_roi_roles": "context and probe ROIs are disjoint by the admitted parent panel",
    }
    analysis = z_pool_scaling_model.run_analysis(records, panel, protocol, admission)
    finished = datetime.now(timezone.utc).isoformat()
    files = [Path(__file__), Path(z_pool_scaling_model.__file__),
             Path(zmap_intake.__file__), Path(zmap.__file__)]
    result = {
        "schema": "magi_hg.z_pool_scaling.results.v1",
        "protocol_path": PROTOCOL_PATH, "protocol_sha256": PROTOCOL_SHA256,
        "protocol_commit": None,
        "protocol_freeze_note": "Protocol was frozen before this run; the parent owns commits.",
        "started_at_utc": started, "finished_at_utc": finished,
        "dataset_doi": parent["source"]["dataset_doi"],
        "dataset_version": parent["source"]["version"],
        "admission": admission, "runtime": _runtime(),
        "runner_sha256": {str(f.resolve().relative_to(ROOT)): sha256(f.read_bytes()).hexdigest()
                          for f in files},
        "analysis": analysis,
    }
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n"
    with output.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    admission_block = analysis["fold_admission"]
    primary_block = analysis["primary"]
    print(f"[Z-Pool scaling] fish={admission_block['scored_fish']}; "
          f"complete={admission_block['complete']}; "
          f"primary={[(row['id'], row['available']) for row in primary_block['comparisons']]}; "
          f"archived {output.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    run = sub.add_parser("run")
    run.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "selftest":
        print(json.dumps(selftest(), ensure_ascii=False, allow_nan=False, indent=2))
    else:
        execute(args.cache.resolve())


if __name__ == "__main__":
    main()
