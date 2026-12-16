"""Sealed Z-External-E2 timeshift validation runner: frozen C5 candidates on the dark-flash epoch.

Modes:
    selftest     -- print protocol SHA status and arm inventory
    compare-h0   -- 2-fish pilot; sequential in-process double evaluation must be bit-identical
    run          -- full arms x 2 slices x k grid x 22 fish on the tail epoch [540,780)s
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import importlib.util
import json
from pathlib import Path
import platform
import sys

from . import z_external_e2_timeshift_model as e2m

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/z_external_e2_timeshift_v1_protocol.json"
PROTOCOL_SHA256 = "c60fa9fc92d15ba0c57712217c8fe1d2f25ebc1757a31c40a52eb86060d66c90"
PROTOCOL_SCHEMA = "magi_hg.z_external_e2_timeshift.protocol.v1"
DEFAULT_STORE = ROOT / "results/magi_hg/z_p0_c2_param_store_v1"
FREEZE_SCRIPT = ROOT / "scripts/magi_hg_z_external_e2_freeze_protocol.py"


def _pinned(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Frozen input differs: {path.name}")
    return raw


def _build_pending_protocol() -> dict:
    """Build the protocol from the freezer script without writing frozen artifacts."""
    spec = importlib.util.spec_from_file_location("_z_external_e2_freeze_protocol", FREEZE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load freeze script: {FREEZE_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_protocol()


def read_protocol(allow_unfrozen: bool = False) -> dict:
    if PROTOCOL_SHA256 == "__PENDING_FREEZE__":
        if not allow_unfrozen:
            raise RuntimeError(
                "Z-External-E2 protocol is not frozen (PROTOCOL_SHA256 == '__PENDING_FREEZE__'); "
                "run scripts/magi_hg_z_external_e2_freeze_protocol.py --write first"
            )
        protocol = _build_pending_protocol()
    else:
        raw = _pinned(ROOT / PROTOCOL_PATH, PROTOCOL_SHA256)
        protocol = json.loads(raw.decode("utf-8"))
    if protocol.get("schema") != PROTOCOL_SCHEMA:
        raise ValueError(f"Unexpected protocol schema: {protocol.get('schema')!r}")
    return protocol


def _runtime() -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {name: version(name) for name in ("numpy", "scipy", "h5py")},
    }


def _verify_pinned_inputs(protocol: dict, store: Path) -> dict:
    """Verify frozen parent files and store manifest; return loaded C5 results."""
    parents = protocol.get("parents", {})
    c5_results = None
    for key, entry in parents.items():
        if not isinstance(entry, dict):
            continue
        rel_path = entry.get("path")
        digest = entry.get("sha256")
        if not rel_path or not digest:
            continue
        raw = _pinned(ROOT / rel_path, digest)
        if key == "z_p0_c5_stable_routing_results":
            c5_results = json.loads(raw.decode("utf-8"))
    store = Path(store)
    manifest_pin = parents.get("c2_param_store_manifest")
    if isinstance(manifest_pin, dict) and manifest_pin.get("sha256"):
        manifest_bytes = (store / "manifest.json").read_bytes()
        if sha256(manifest_bytes).hexdigest() != manifest_pin["sha256"]:
            raise ValueError("Param store manifest hash mismatch")
    if c5_results is None:
        entry = parents.get("z_p0_c5_stable_routing_results")
        if isinstance(entry, dict) and entry.get("path"):
            c5_results = json.loads((ROOT / entry["path"]).read_text(encoding="utf-8"))
    return c5_results


ZMAP_CACHE = Path.home() / "Library/Caches/magi-hg/zmap-iivgob"


def _ingest_tail_states(protocol: dict, store: Path) -> dict:
    """Run the frozen ingest chain once and extract gated tail blocks for all fish."""
    from experiments.zebrafish_v2_round import zmap, zmap_intake

    cache = ZMAP_CACHE.resolve(strict=True)
    parent = zmap.read_protocol()
    records, panel, _evidence = zmap_intake.ingest(cache, parent)
    return e2m.extract_tail_states(records, panel, protocol, store)


def _result_payload(protocol: dict, analysis: dict, started: str, finished: str) -> dict:
    frozen = PROTOCOL_SHA256 != "__PENDING_FREEZE__"
    complete = bool(analysis["invariants"].get("complete", False))
    return {
        "schema": "magi_hg.z_external_e2_timeshift.results.v1",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_frozen": bool(frozen),
        "scored": False,
        "promotion": "none",
        "complete": complete,
        "created_utc": finished,
        "started_at_utc": started,
        "finished_at_utc": finished,
        "runtime": _runtime(),
        "runner_sha256": {
            str(Path(p).resolve().relative_to(ROOT)): sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, e2m.__file__)
        },
        "analysis": analysis,
    }


def compare_h0_execute(protocol: dict, max_fish: int = 2) -> dict:
    """Pilot double-evaluation bit-exactness on the tail epoch."""
    store = DEFAULT_STORE
    _verify_pinned_inputs(protocol, store)
    tail_states = _ingest_tail_states(protocol, store)
    report = e2m.compare_h0_analysis(protocol, store, tail_states, max_fish=int(max_fish))
    payload = {
        "schema": "magi_hg.z_external_e2_timeshift.h0_check.v1",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_frozen": bool(PROTOCOL_SHA256 != "__PENDING_FREEZE__"),
        **report,
    }
    e2m.assert_all_finite(payload)
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    print(encoded, flush=True)
    if not payload["invariants"].get("passed", False):
        raise AssertionError("Z-External-E2 compare-h0 invariant failed")
    return payload


def execute(protocol: dict, args) -> None:
    mode = str(getattr(args, "mode", "run"))
    if mode == "compare-h0":
        compare_h0_execute(protocol, max_fish=int(getattr(args, "max_fish", 2)))
        return
    store = DEFAULT_STORE
    raw_out = getattr(args, "results_out", None)
    output = Path(raw_out) if raw_out is not None else (ROOT / protocol["artifacts"]["results"])
    if not output.is_absolute():
        output = (Path.cwd() / output).resolve()
    dry_run = bool(getattr(args, "dry_run", False))
    if not dry_run and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Archive already exists: {output.name}")
    c5_results = _verify_pinned_inputs(protocol, store)
    started = datetime.now(timezone.utc).isoformat()
    tail_states = _ingest_tail_states(protocol, store)
    analysis = e2m.run_analysis(
        protocol,
        store,
        tail_states,
        max_fish=getattr(args, "max_fish", None),
        workers=int(getattr(args, "workers", 2)),
        c5_results=c5_results,
    )
    finished = datetime.now(timezone.utc).isoformat()
    result = _result_payload(protocol, analysis, started, finished)
    e2m.assert_all_finite(result)
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "mode": "run",
                    "invariants": analysis["invariants"],
                    "fish": list(analysis["rows"]),
                    "metadata": analysis["metadata"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Archive already exists: {output.name}")
    with output.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    print(
        f"[Z-Ext-E2] fish={analysis['invariants']['scored_fish']}; "
        f"complete={analysis['invariants']['complete']}; archived {output.name}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("selftest")
    ap_cmp = sub.add_parser("compare-h0")
    ap_cmp.add_argument("--max-fish", type=int, default=2)
    ap_cmp.add_argument("--allow-unfrozen", action="store_true")
    ap_run = sub.add_parser("run")
    ap_run.add_argument("--workers", type=int, default=2)
    ap_run.add_argument("--max-fish", type=int, default=None)
    ap_run.add_argument("--dry-run", action="store_true")
    ap_run.add_argument("--results-out", type=Path, default=ROOT / "results/magi_hg/z_external_e2_timeshift_v1_results.json")
    ap_run.add_argument("--allow-unfrozen", action="store_true")
    args = ap.parse_args()

    if args.mode == "selftest":
        status = "FROZEN" if PROTOCOL_SHA256 != "__PENDING_FREEZE__" else "PENDING (use --write freezer)"
        print(f"[Z-Ext-E2] protocol sha256 status: {status}")
        protocol = read_protocol(allow_unfrozen=True)
        print(f"[Z-Ext-E2] schema: {protocol['schema']}")
        print(f"[Z-Ext-E2] arms: {sorted(protocol['arms'])}")
        print(f"[Z-Ext-E2] n_fish: {len(protocol['fish'])}")
        return

    protocol = read_protocol(allow_unfrozen=getattr(args, "allow_unfrozen", False))
    execute(protocol, args)


if __name__ == "__main__":
    main()
