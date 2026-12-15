"""Sealed Wave-4+ Z-P0-C4 runner: colored observation residual, 4 arms x 2 slices x k grid, zero-refit."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

from . import z_p0_c4_colored_residual_model

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/z_p0_c4_colored_residual_v1_protocol.json"
PROTOCOL_SHA256 = "6f6bd0c545a285f094acd913ab42662802f284108cd1691408a40c24620f1117"
PROTOCOL_SCHEMA = "magi_hg.z_p0_c4_colored_residual.protocol.v1"
DEFAULT_STORE = ROOT / "results/magi_hg/z_p0_c2_param_store_v1"


def _pinned(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Frozen input differs: {path.name}")
    return raw


def read_protocol() -> dict:
    if PROTOCOL_SHA256 == "__PENDING_FREEZE__":
        raise RuntimeError(
            "Z-P0-C4 protocol is not frozen (PROTOCOL_SHA256 == '__PENDING_FREEZE__'); "
            "run scripts/magi_hg_z_c4_freeze_protocol.py first"
        )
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


def _verify_pinned_entry(entry: dict, label: str) -> bytes:
    path = ROOT / entry["path"]
    expected = entry["sha256"]
    return _pinned(path, expected)


def _verify_pinned_inputs(protocol: dict, store: Path) -> bytes:
    """Verify frozen store manifest, C3 anchor archive and evidence inputs; return C3 raw bytes."""
    pi = protocol["pinned_inputs"]
    store_pin = pi["param_store"]
    manifest_raw = (store / "manifest.json").read_bytes()
    if sha256(manifest_raw).hexdigest() != store_pin["manifest_sha256"]:
        raise ValueError("Param store manifest hash mismatch")

    c3_entry = pi["c3_results"]
    c3_raw = _verify_pinned_entry(c3_entry, "c3_results")

    for key in ("c3_protocol", "t5_results", "innov_acf_evidence"):
        if key in pi:
            _verify_pinned_entry(pi[key], key)

    # Optional per-fish bundle hashes pinned from the frozen store manifest.
    if "per_fish_bundle_sha256" in store_pin and store_pin["per_fish_bundle_sha256"]:
        fish_names = list(protocol["fish"])
        for f_idx, name in enumerate(fish_names):
            expect = store_pin["per_fish_bundle_sha256"].get(name)
            if expect is None:
                continue
            bundle_path = store / f"bundle_f{int(f_idx):02d}.npz"
            if sha256(bundle_path.read_bytes()).hexdigest() != expect:
                raise ValueError(f"Param store bundle hash mismatch: {bundle_path.name}")
    return c3_raw


def execute(
    max_fish: int | None = None,
    dry_run: bool = False,
    store_dir: Path | None = None,
    results_out: Path | None = None,
) -> None:
    protocol = read_protocol()
    store = Path(store_dir) if store_dir is not None else DEFAULT_STORE
    output = Path(results_out) if results_out is not None else (ROOT / protocol["artifacts"]["results"])
    if not dry_run and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Archive already exists: {output.name}")

    c3_raw = _verify_pinned_inputs(protocol, store)
    c3_results = json.loads(c3_raw.decode("utf-8"))
    c3_rows = c3_results["analysis"]["rows"]

    started = datetime.now(timezone.utc).isoformat()
    analysis = z_p0_c4_colored_residual_model.run_analysis(
        protocol, store, c3_rows, max_fish=max_fish,
    )
    finished = datetime.now(timezone.utc).isoformat()
    result = {
        "schema": "magi_hg.z_p0_c4_colored_residual.results.v1",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "started_at_utc": started,
        "finished_at_utc": finished,
        "runtime": _runtime(),
        "runner_sha256": {
            str(Path(p).resolve().relative_to(ROOT)): sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, z_p0_c4_colored_residual_model.__file__)
        },
        "analysis": analysis,
    }
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if dry_run:
        print(
            json.dumps(
                {"dry_run": True, "invariants": analysis["invariants"], "h0": analysis["h0_comparison"]["pairs"]},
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
        f"[Z-P0-C4] fish={analysis['invariants']['scored_fish']}; "
        f"h0_bit_exact={analysis['invariants']['h0_bit_exact']}; archived {output.name}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    run = sub.add_parser("run")
    run.add_argument("--max-fish", type=int, default=None)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--store", type=Path, default=None)
    run.add_argument("--results-out", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "selftest":
        protocol = read_protocol()
        print(json.dumps({"protocol_sha256": PROTOCOL_SHA256, "arms": list(protocol["arms"])}, ensure_ascii=False, indent=2))
    else:
        execute(
            max_fish=args.max_fish,
            dry_run=bool(args.dry_run),
            store_dir=None if args.store is None else args.store.resolve(),
            results_out=None if args.results_out is None else args.results_out.resolve(),
        )


if __name__ == "__main__":
    main()
