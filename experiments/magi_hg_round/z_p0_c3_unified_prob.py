"""Sealed Wave-4 Z-P0-C3 runner: unified probability model (calibration x inference law), zero-refit."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

from . import z_p0_c3_unified_prob_model

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/z_p0_c3_unified_prob_v1_protocol.json"
PROTOCOL_SHA256 = "9ce730f6de5e6ab1c73ae6a1696ef2ef121f10d36938a48a61e1d58e0c9d336c"
PINNED_INPUTS = {
    "results/magi_hg/z_p0_c1_mismatch_attr_v1_results.json": "bf9890bf10e22d6a03edf9ec649de70344cc00cec95f2e726ad8e9ba4e8063c4",
    "results/magi_hg/z_robust_t5_v1_results.json": "a62dd1fcbf49e7fd93e38c43e50ebd12155f4abd2b6b418296b75aa3a1610da5",
    "results/magi_hg/z_p0_c2_param_store_v1/manifest.json": None,  # sha filled from protocol at runtime
}
DEFAULT_STORE = ROOT / "results/magi_hg/z_p0_c2_param_store_v1"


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

    # Verify pinned input files before touching the store
    store_pin = protocol["pinned_inputs"]["param_store"]
    manifest_raw = (store / "manifest.json").read_bytes()
    if sha256(manifest_raw).hexdigest() != store_pin["manifest_sha256"]:
        raise ValueError("Param store manifest hash mismatch")
    c1_raw = _pinned(ROOT / protocol["pinned_inputs"]["c1_results_path"], protocol["pinned_inputs"]["c1_results_sha256"])
    _pinned(ROOT / protocol["pinned_inputs"]["t5_results_path"], protocol["pinned_inputs"]["t5_results_sha256"])
    c1_results = json.loads(c1_raw.decode("utf-8"))
    c1_rows = c1_results["analysis"]["rows"]

    started = datetime.now(timezone.utc).isoformat()
    analysis = z_p0_c3_unified_prob_model.run_analysis(
        protocol, store, c1_rows, max_fish=max_fish,
    )
    finished = datetime.now(timezone.utc).isoformat()
    result = {
        "schema": "magi_hg.z_p0_c3_unified_prob.results.v1",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "started_at_utc": started,
        "finished_at_utc": finished,
        "runtime": _runtime(),
        "runner_sha256": {
            str(Path(p).resolve().relative_to(ROOT)): sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, z_p0_c3_unified_prob_model.__file__)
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
    with output.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    print(
        f"[Z-P0-C3] fish={analysis['invariants']['scored_fish']}; h0_bit_exact={analysis['invariants']['h0_bit_exact']}; archived {output.name}",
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
