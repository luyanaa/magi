"""Sealed Wave-4 Z-P0-C3-Diagnostic runner: T5 global-scale fixed/decoupled ablation, zero-refit.

Modes:
    selftest     -- print protocol SHA status and diagnostic arms/columns
    compare-h0   -- 2-fish pilot; CD-0 under raw/r_a3 must bit-reproduce C3-2/C3-3
    run          -- full CD-0/1/2 x {raw, r_a3} x 2 slices x k grid x 22 fish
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

from . import z_p0_c3_diag_scale_model

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/z_p0_c3_diag_scale_v1_protocol.json"
PROTOCOL_SHA256 = "72a9de0243b4e8e9f003f0670b3eb74c3668bf15627c36f4121f62509e69ba38"
PROTOCOL_SCHEMA = "magi_hg.z_p0_c3_diag_scale.protocol.v1"
DEFAULT_STORE = ROOT / "results/magi_hg/z_p0_c2_param_store_v1"
FREEZE_SCRIPT = ROOT / "scripts/magi_hg_z_c3_diag_freeze_protocol.py"


def _pinned(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Frozen input differs: {path.name}")
    return raw


def _build_pending_protocol() -> dict:
    """Build the protocol from the freezer script without writing frozen artifacts."""
    spec = importlib.util.spec_from_file_location("_z_p0_c3_diag_freeze_protocol", FREEZE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load freeze script: {FREEZE_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_protocol()


def read_protocol(allow_unfrozen: bool = False) -> dict:
    if PROTOCOL_SHA256 == "__PENDING_FREEZE__":
        if not allow_unfrozen:
            raise RuntimeError(
                "Z-P0-C3-Diagnostic protocol is not frozen (PROTOCOL_SHA256 == '__PENDING_FREEZE__'); "
                "run scripts/magi_hg_z_c3_diag_freeze_protocol.py --write first"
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


def _verify_pinned_inputs(protocol: dict, store: Path) -> bytes:
    """Verify frozen store manifest and all pinned parent inputs; return raw C3 results bytes."""
    pi = protocol["pinned_inputs"]
    store_pin = pi["param_store"]
    manifest_raw = (store / "manifest.json").read_bytes()
    if sha256(manifest_raw).hexdigest() != store_pin["manifest_sha256"]:
        raise ValueError("Param store manifest hash mismatch")

    for key in ("c3_protocol", "c3_results", "c1_results", "t5_results", "prereg_doc"):
        entry = pi.get(key)
        if entry is None:
            continue
        if entry.get("path") is None or entry.get("sha256") is None:
            continue
        _pinned(ROOT / entry["path"], entry["sha256"])

    if "per_fish_bundle_sha256" in store_pin and store_pin["per_fish_bundle_sha256"]:
        fish_names = list(protocol["fish"])
        for f_idx, name in enumerate(fish_names):
            expect = store_pin["per_fish_bundle_sha256"].get(name)
            if expect is None:
                continue
            bundle_path = store / f"bundle_f{f_idx:02d}.npz"
            if sha256(bundle_path.read_bytes()).hexdigest() != expect:
                raise ValueError(f"Param store bundle hash mismatch: {bundle_path.name}")

    return (ROOT / pi["c3_results"]["path"]).read_bytes()


def _result_payload(protocol: dict, analysis: dict, started: str, finished: str) -> dict:
    frozen = PROTOCOL_SHA256 != "__PENDING_FREEZE__"
    return {
        "schema": "magi_hg.z_p0_c3_diag_scale.results.v1",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_frozen": bool(frozen),
        "scored": False,
        "promotion": "none",
        "started_at_utc": started,
        "finished_at_utc": finished,
        "runtime": _runtime(),
        "runner_sha256": {
            str(Path(p).resolve().relative_to(ROOT)): sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, z_p0_c3_diag_scale_model.__file__)
        },
        "analysis": analysis,
    }


def execute(
    max_fish: int | None = None,
    dry_run: bool = False,
    store_dir: Path | None = None,
    results_out: Path | None = None,
    workers: int = 1,
    allow_unfrozen: bool = False,
) -> None:
    protocol = read_protocol(allow_unfrozen=allow_unfrozen)
    store = Path(store_dir) if store_dir is not None else DEFAULT_STORE
    output = Path(results_out) if results_out is not None else (ROOT / protocol["artifacts"]["results"])
    if not dry_run and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Archive already exists: {output.name}")

    c3_raw = _verify_pinned_inputs(protocol, store)
    c3_results = json.loads(c3_raw.decode("utf-8"))
    c3_rows = c3_results["analysis"]["rows"]

    started = datetime.now(timezone.utc).isoformat()
    analysis = z_p0_c3_diag_scale_model.run_analysis(
        protocol, store, c3_rows, max_fish=max_fish, workers=workers,
    )
    finished = datetime.now(timezone.utc).isoformat()
    result = _result_payload(protocol, analysis, started, finished)
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "invariants": analysis["invariants"],
                    "h0": analysis["h0_comparison"]["pairs"],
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
        f"[Z-P0-C3-Diag] fish={analysis['invariants']['scored_fish']}; "
        f"h0_bit_exact={analysis['invariants']['h0_bit_exact']}; archived {output.name}",
        flush=True,
    )


def compare_h0_execute(
    max_fish: int = 2,
    store_dir: Path | None = None,
    workers: int = 1,
    out: Path | None = None,
) -> dict:
    """Pilot CD-0 bit-exactness check against frozen C3-2/C3-3 rows."""
    protocol = read_protocol(allow_unfrozen=True)
    store = Path(store_dir) if store_dir is not None else DEFAULT_STORE
    c3_raw = _verify_pinned_inputs(protocol, store)
    c3_results = json.loads(c3_raw.decode("utf-8"))
    c3_rows = c3_results["analysis"]["rows"]
    analysis = z_p0_c3_diag_scale_model.run_analysis(
        protocol, store, c3_rows, max_fish=max_fish, workers=workers,
        scale_modes=("coupled",),
    )
    report = {
        "schema": "magi_hg.z_p0_c3_diag_scale.h0_check.v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "fish": list(analysis["rows"]),
        "h0_comparison": analysis["h0_comparison"],
        "invariants": analysis["invariants"],
    }
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if out is not None:
        Path(out).write_text(encoded, encoding="utf-8")
    print(encoded, flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")

    run = sub.add_parser("run")
    run.add_argument("--max-fish", type=int, default=None)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--store", type=Path, default=None)
    run.add_argument("--results-out", type=Path, default=None)
    run.add_argument("--allow-unfrozen", action="store_true")

    cmp_h0 = sub.add_parser("compare-h0", help="2-fish CD-0 bit-exactness pilot vs C3 archive")
    cmp_h0.add_argument("--max-fish", type=int, default=2)
    cmp_h0.add_argument("--workers", type=int, default=1)
    cmp_h0.add_argument("--store", type=Path, default=None)
    cmp_h0.add_argument("--out", type=Path, default=None)

    args = parser.parse_args()
    if args.command == "selftest":
        protocol = read_protocol(allow_unfrozen=True)
        print(
            json.dumps(
                {
                    "protocol_sha256": PROTOCOL_SHA256,
                    "frozen": PROTOCOL_SHA256 != "__PENDING_FREEZE__",
                    "arms": list(protocol["arms"]),
                    "columns": list(protocol.get("column_order", [])),
                    "fish": len(protocol["fish"]),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "compare-h0":
        compare_h0_execute(
            max_fish=args.max_fish,
            store_dir=None if args.store is None else args.store.resolve(),
            workers=args.workers,
            out=None if args.out is None else args.out.resolve(),
        )
    else:
        execute(
            max_fish=args.max_fish,
            dry_run=bool(args.dry_run),
            store_dir=None if args.store is None else args.store.resolve(),
            results_out=None if args.results_out is None else args.results_out.resolve(),
            workers=args.workers,
            allow_unfrozen=bool(args.allow_unfrozen),
        )


if __name__ == "__main__":
    main()
