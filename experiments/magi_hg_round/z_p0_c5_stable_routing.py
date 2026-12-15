"""Sealed Wave-4 Z-P0-C5 runner: stable active sensing (policy bank / continuous weighting / consensus selection), zero-refit.

Modes:
    selftest     -- print protocol SHA status and arm inventory
    compare-h0   -- 2-fish pilot; sequential in-process double evaluation must be bit-identical
    run          -- full A/B/C arms x 2 slices x k grid x 22 fish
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

from . import z_p0_c5_stable_routing_model

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/z_p0_c5_stable_routing_v1_protocol.json"
PROTOCOL_SHA256 = "e3042ea26fc6c578c6527cb4ea48bbab7b8a253814c48436e2f813e7734de592"
PROTOCOL_SCHEMA = "magi_hg.z_p0_c5_stable_routing.protocol.v1"
DEFAULT_STORE = ROOT / "results/magi_hg/z_p0_c2_param_store_v1"
FREEZE_SCRIPT = ROOT / "scripts/magi_hg_z_c5_freeze_protocol.py"


def _pinned(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Frozen input differs: {path.name}")
    return raw


def _build_pending_protocol() -> dict:
    """Build the protocol from the freezer script without writing frozen artifacts."""
    spec = importlib.util.spec_from_file_location("_z_p0_c5_freeze_protocol", FREEZE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load freeze script: {FREEZE_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_protocol()


def read_protocol(allow_unfrozen: bool = False) -> dict:
    if PROTOCOL_SHA256 == "__PENDING_FREEZE__":
        if not allow_unfrozen:
            raise RuntimeError(
                "Z-P0-C5 protocol is not frozen (PROTOCOL_SHA256 == '__PENDING_FREEZE__'); "
                "run scripts/magi_hg_z_c5_freeze_protocol.py --write first"
            )
        protocol = _build_pending_protocol()
    else:
        raw = _pinned(ROOT / PROTOCOL_PATH, PROTOCOL_SHA256)
        protocol = json.loads(raw.decode("utf-8"))
    if protocol.get("schema") != PROTOCOL_SCHEMA:
        raise ValueError(f"Unexpected protocol schema: {protocol.get('schema')!r}")
    return protocol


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
    ap_run.add_argument("--results-out", type=Path, default=ROOT / "results/magi_hg/z_p0_c5_stable_routing_v1_results.json")
    ap_run.add_argument("--allow-unfrozen", action="store_true")
    args = ap.parse_args()

    if args.mode == "selftest":
        status = "FROZEN" if PROTOCOL_SHA256 != "__PENDING_FREEZE__" else "PENDING (use --write freezer)"
        print(f"[Z-P0-C5] protocol sha256 status: {status}")
        protocol = read_protocol(allow_unfrozen=True)
        print(f"[Z-P0-C5] schema: {protocol['schema']}")
        print(f"[Z-P0-C5] arms: {sorted(protocol['arms'])}")
        print(f"[Z-P0-C5] n_fish: {len(protocol['fish'])}")
        return

    protocol = read_protocol(allow_unfrozen=getattr(args, "allow_unfrozen", False))
    z_p0_c5_stable_routing_model.execute(protocol, args)


if __name__ == "__main__":
    main()
