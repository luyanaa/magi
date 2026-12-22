"""Sealed Z-Pool Adapt runner: 21-donor B_pop with strong-shrinkage target CV."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

from . import z_pool_adapt_model

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/z_pool_adapt_v1_protocol.json"
PROTOCOL_SHA256 = "fbfcd4e94f846358d28a9269057ae20de5816abdd32927cf67259929ad5c4664"
PARENT_PROTOCOL_SHA256 = "89715fed52d7c427163319f96a346728d9fb35514155c71147645997ad6963b6"
PARENT_RESULTS_SHA256 = "e200f8ae256d84c156dcbd75dbfe5a75db4f2751c0056d435bcaf7896afef280"


def _pinned(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Frozen input differs: {path.name}")
    return raw


def read_protocol() -> dict:
    return json.loads(_pinned(ROOT / PROTOCOL_PATH, PROTOCOL_SHA256))


def _runtime() -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {name: version(name) for name in ("numpy", "scipy", "h5py")},
        "threads": {
            name: __import__("os").environ.get(name, "")
            for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
        },
    }


def selftest() -> dict:
    protocol = read_protocol()
    validation = z_pool_adapt_model.synthetic_validation(protocol)
    return {
        "schema": "magi_hg.z_pool_adapt.selftest.v1",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "synthetic": validation,
    }


def execute(cache: Path) -> None:
    protocol = read_protocol()
    output = ROOT / protocol["artifacts"]["results"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Z-Pool Adapt archive already exists: {output.name}")
    if not cache.is_dir() or cache.is_symlink():
        raise FileNotFoundError(f"Pinned local Z-map cache is unavailable: {cache}")
    parent = json.loads(_pinned(ROOT / "results/magi_hg/zmap_v1_protocol.json", PARENT_PROTOCOL_SHA256))
    _pinned(ROOT / "results/magi_hg/zmap_v1_results.json", PARENT_RESULTS_SHA256)
    from experiments.zebrafish_v2_round import zmap, zmap_intake

    if zmap.read_protocol()["source"] != parent["source"]:
        raise ValueError("Parent protocol source changed")
    started = datetime.now(timezone.utc).isoformat()
    records, panel, evidence = zmap_intake.ingest(cache.resolve(strict=True), parent)
    if not evidence["geometry_pass"] or len(records) != int(protocol["acceptance"]["required_fish"]):
        raise ValueError("Z-map admission no longer supports all 22 fish")
    if set(records) != set(protocol["fish"]):
        raise ValueError("Fresh Z-map fish roster differs from the frozen roster")
    grid_stop = int(parent["clock"]["dark_flash_test_s"][1])
    if not all(
        row["clock"]["clock_pass"] and int(row["clock"]["grid_frames"]) >= grid_stop
        for row in evidence["fish"].values()
    ):
        raise ValueError("Z-map clock admission no longer supports the scored 1 Hz grid")
    admission = {
        "cache": {"name": protocol["data"]["cache_name"], "fetch_attempted": False},
        "pinned_inputs": evidence["pinned_inputs"],
        "geometry_pass": evidence["geometry_pass"],
        "regional_signal_representation": "Frozen zmap_intake ROI-normalized regional means; fixed [0,60) standardization across budgets.",
    }
    analysis = z_pool_adapt_model.run_analysis(records, panel, protocol, admission)
    finished = datetime.now(timezone.utc).isoformat()
    files = [
        Path(__file__),
        Path(z_pool_adapt_model.__file__),
        Path(zmap_intake.__file__),
        Path(zmap.__file__),
    ]
    result = {
        "schema": "magi_hg.z_pool_adapt.results.v1",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "started_at_utc": started,
        "finished_at_utc": finished,
        "dataset_doi": parent["source"]["dataset_doi"],
        "dataset_version": parent["source"]["version"],
        "admission": admission,
        "runtime": _runtime(),
        "runner_sha256": {
            str(f.resolve().relative_to(ROOT)): sha256(f.read_bytes()).hexdigest()
            for f in files
        },
        "analysis": analysis,
    }
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with output.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    adm = analysis["fold_admission"]
    print(
        f"[Z-Pool Adapt] fish={adm['scored_fish']}; complete={adm['complete']}; "
        f"archived {output.name}",
        flush=True,
    )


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
