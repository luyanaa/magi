"""Sealed Z-Pool-Gen3-Closure runner: Gen2-Bound, Gen3-A AR(5) 4D, Gen3-B colored-S1, & R0/R3 handoff."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

from . import z_pool_gen3_closure_model

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/z_pool_gen3_closure_v1_protocol.json"
PROTOCOL_SHA256 = "cd2534ed6424d2bff296df4b262f811b1c05b1a2ca63bd225319440c38bcc457"
ADAPT_RESULTS_PATH = "results/magi_hg/z_pool_adapt_v1_results.json"
ADAPT_RESULTS_SHA256 = "e58ed22269c11d4581a79967d62cfe31ef840c5db0d24f728d67f601c45c8bc0"
HYB_RESULTS_PATH = "results/magi_hg/z_pool_realization_hybrid_v1_results.json"
HYB_RESULTS_SHA256 = "9f266a9c3fe1e2dee9c13d8f3f460fd6388fce5ba9bd3af33c197aeb77dd2960"
AUDIT_RESULTS_PATH = "results/magi_hg/s2_companion_audit_v1_results.json"
AUDIT_RESULTS_SHA256 = "b686ea72d17a9e8bd583890601305749bc60e821bafac104550fcc02b894d6e5"
GEN_RESULTS_PATH = "results/magi_hg/z_pool_gen_closure_v1_results.json"
GEN_RESULTS_SHA256 = "27eb7e5cae56f048c770a8dd65413ddfce311f6228f4b92fac569698adc939b3"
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
    protocol = read_protocol()
    validation = z_pool_gen3_closure_model.synthetic_validation(protocol)
    return {
        "schema": "magi_hg.z_pool_gen3_closure.selftest.v1",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "synthetic": validation,
    }


def execute(cache: Path) -> None:
    protocol = read_protocol()
    output = ROOT / protocol["artifacts"]["results"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Archive already exists: {output.name}")
    if not cache.is_dir() or cache.is_symlink():
        raise FileNotFoundError(f"Pinned local Z-map cache is unavailable: {cache}")
    parent = json.loads(_pinned(ROOT / "results/magi_hg/zmap_v1_protocol.json", PARENT_PROTOCOL_SHA256))
    _pinned(ROOT / "results/magi_hg/zmap_v1_results.json", PARENT_RESULTS_SHA256)
    _pinned(ROOT / ADAPT_RESULTS_PATH, ADAPT_RESULTS_SHA256)
    _pinned(ROOT / HYB_RESULTS_PATH, HYB_RESULTS_SHA256)
    _pinned(ROOT / AUDIT_RESULTS_PATH, AUDIT_RESULTS_SHA256)
    _pinned(ROOT / GEN_RESULTS_PATH, GEN_RESULTS_SHA256)
    from experiments.zebrafish_v2_round import zmap, zmap_intake

    if zmap.read_protocol()["source"] != parent["source"]:
        raise ValueError("Parent protocol source changed")
    started = datetime.now(timezone.utc).isoformat()
    records, panel, evidence = zmap_intake.ingest(cache.resolve(strict=True), parent)
    if not evidence["geometry_pass"] or len(records) != 22 or set(records) != set(protocol["fish"]):
        raise ValueError("Z-map admission mismatch")
    admission = {
        "cache": {"name": protocol["data"]["cache_name"], "fetch_attempted": False},
        "pinned_inputs": evidence["pinned_inputs"],
        "geometry_pass": evidence["geometry_pass"],
    }
    analysis = z_pool_gen3_closure_model.run_analysis(records, panel, protocol, admission)
    finished = datetime.now(timezone.utc).isoformat()
    result = {
        "schema": "magi_hg.z_pool_gen3_closure.results.v1",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "started_at_utc": started,
        "finished_at_utc": finished,
        "admission": admission,
        "runtime": _runtime(),
        "runner_sha256": {
            str(Path(p).resolve().relative_to(ROOT)): sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, z_pool_gen3_closure_model.__file__)
        },
        "analysis": analysis,
    }
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with output.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    print(
        f"[Z-Pool-Gen3-Closure] fish={analysis['fold_admission']['scored_fish']}; complete={analysis['fold_admission']['complete']}; archived {output.name}",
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
