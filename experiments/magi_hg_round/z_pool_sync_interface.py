"""Sealed Z-Pool-Sync-Interface operational post-blackout recovery runner."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

from . import z_pool_sync_interface_model

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/z_pool_sync_interface_v1_protocol.json"
PROTOCOL_SHA256 = "600a1848707e97d98ba24ff9ba6aba14843fb20fecb7d2521cf1b082e50976cd"
C3_PROTOCOL_PATH = "results/magi_hg/z_pool_gen3_c3_v1_protocol.json"
C3_PROTOCOL_SHA256 = "26bd1b48aa19a725be99eb6173f0787dbf02f7177a13f585e65dd3af8062dea4"
C3_RESULTS_PATH = "results/magi_hg/z_pool_gen3_c3_v1_results.json"
C3_RESULTS_SHA256 = "1367abf2a74c3f79e5b07fcacc9d2dcd9efda1fc2dffe9be53a3c7e5a2d109cc"
C2_PROTOCOL_PATH = "results/magi_hg/z_pool_gen3_c2_v1_protocol.json"
C2_PROTOCOL_SHA256 = "038e9c8513670b27db63ade87f6bac3cf8d8383920ce65182b1c27eef37cff94"
C2_RESULTS_PATH = "results/magi_hg/z_pool_gen3_c2_v1_results.json"
C2_RESULTS_SHA256 = "5488c8ece7495f8002fcf3f99b00d0cafeaedaa3fe7248b2f71a99e09b19270a"
C1_PROTOCOL_PATH = "results/magi_hg/z_pool_gen3_c1_v1_protocol.json"
C1_PROTOCOL_SHA256 = "1b263569e9946a4480de9b7a16369caa29d0f565e9e1fc45ca05e5eb6d3a9e76"
C1_RESULTS_PATH = "results/magi_hg/z_pool_gen3_c1_v1_results.json"
C1_RESULTS_SHA256 = "ccfc7ad53e74f5dc6165f3f43f88c76e35791c446c95b0dbb1a2cc49987c94c3"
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
    }


def selftest() -> dict:
    read_protocol()
    validation = z_pool_sync_interface_model.synthetic_validation()
    return {
        "schema": "magi_hg.z_pool_sync_interface.selftest.v1",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "synthetic": validation,
    }


def _ingest_pinned(cache: Path, protocol: dict) -> tuple[dict, dict, dict, dict]:
    if not cache.is_dir() or cache.is_symlink():
        raise FileNotFoundError(f"Pinned local Z-map cache is unavailable: {cache}")
    parent = json.loads(_pinned(ROOT / "results/magi_hg/zmap_v1_protocol.json", PARENT_PROTOCOL_SHA256))
    _pinned(ROOT / "results/magi_hg/zmap_v1_results.json", PARENT_RESULTS_SHA256)
    _pinned(ROOT / C1_PROTOCOL_PATH, C1_PROTOCOL_SHA256)
    _pinned(ROOT / C1_RESULTS_PATH, C1_RESULTS_SHA256)
    _pinned(ROOT / C2_PROTOCOL_PATH, C2_PROTOCOL_SHA256)
    _pinned(ROOT / C2_RESULTS_PATH, C2_RESULTS_SHA256)
    _pinned(ROOT / C3_PROTOCOL_PATH, C3_PROTOCOL_SHA256)
    c3_results = json.loads(_pinned(ROOT / C3_RESULTS_PATH, C3_RESULTS_SHA256).decode("utf-8"))

    from experiments.zebrafish_v2_round import zmap, zmap_intake

    if zmap.read_protocol()["source"] != parent["source"]:
        raise ValueError("Parent protocol source changed")
    records, panel, evidence = zmap_intake.ingest(cache.resolve(strict=True), parent)
    if not evidence["geometry_pass"] or len(records) != 22 or set(records) != set(protocol["fish"]):
        raise ValueError("Z-map admission mismatch")
    admission = {
        "cache": {"name": protocol["data"]["cache_name"], "fetch_attempted": False},
        "pinned_inputs": evidence["pinned_inputs"],
        "geometry_pass": evidence["geometry_pass"],
    }
    return records, panel, admission, c3_results


def execute(cache: Path, max_fish: int | None = None, dry_run: bool = False) -> None:
    protocol = read_protocol()
    output = ROOT / protocol["artifacts"]["results"]
    if not dry_run and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Archive already exists: {output.name}")
    started = datetime.now(timezone.utc).isoformat()
    records, panel, admission, c3_results = _ingest_pinned(cache, protocol)
    analysis = z_pool_sync_interface_model.run_analysis(
        records, panel, protocol, c3_results, admission=admission, max_fish=max_fish
    )
    finished = datetime.now(timezone.utc).isoformat()
    result = {
        "schema": "magi_hg.z_pool_sync_interface.results.v1",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "started_at_utc": started,
        "finished_at_utc": finished,
        "epistemic_classification": protocol["epistemic_classification"],
        "admission": admission,
        "runtime": _runtime(),
        "runner_sha256": {
            str(Path(p).resolve().relative_to(ROOT)): sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, z_pool_sync_interface_model.__file__)
        },
        "analysis": analysis,
    }
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "invariants": analysis["invariants"],
                    "accept_summary": analysis["accept_summary"],
                    "primary_sample": {
                        bkey: {
                            reg: {
                                k: analysis["summary_slices"]["primary_b180_m16"][bkey][reg][k]["mean"]
                                for k in (
                                    "gap30_j_est_gap_sum",
                                    "gap30_j_sync",
                                    "gap30_j_sync_hom",
                                    "gap30_j_sync_inj",
                                    "gap30_j_sync_hom_inj",
                                    "gap30_post_gap_rmse",
                                    "gap30_first5s_rmse",
                                    "accepted",
                                )
                            }
                            for reg in protocol["regimes"]
                        }
                        for bkey in protocol["bases"]
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return
    with output.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    print(
        f"[Z-Pool-Sync-Interface] fish={analysis['invariants']['scored_fish']}; complete={analysis['invariants']['complete']}; archived {output.name}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    run = sub.add_parser("run")
    run.add_argument("--cache", type=Path, required=True)
    run.add_argument("--max-fish", type=int, default=None)
    run.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command == "selftest":
        print(json.dumps(selftest(), ensure_ascii=False, allow_nan=False, indent=2))
    else:
        execute(args.cache.resolve(), max_fish=args.max_fish, dry_run=bool(args.dry_run))


if __name__ == "__main__":
    main()
