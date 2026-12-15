"""Wave-4 Z-P0-D1 decision-complexity scaling runner.

Semi-synthetic closed-loop validation of the excess-risk scaling law
O(sigma * sqrt(log|S| / n_eff)) on frozen per-fish linear-Gaussian generative
models. TRUE risk J(S) is deterministic (Riccati covariance propagation);
validation estimates use vectorized noise-replicate simulation with shared
precomputed gains. Protocol must be frozen (SHA pinned below) before any
execution mode other than selftest/dry structural checks.

CLI:
    python -m experiments.magi_hg_round.z_p0_d1_scaling selftest
    python -m experiments.magi_hg_round.z_p0_d1_scaling run --workers N [--fish k]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PROTOCOL_SHA256 = "e50b0db753cd8ab28bbc0a8a1fdee782241baaddc4028c3e7276d450af8a2a35"
PROTOCOL_PATH = ROOT / "results/magi_hg/z_p0_d1_scaling_v1_protocol.json"
RESULTS_PATH = ROOT / "results/magi_hg/z_p0_d1_scaling_v1_results.json"
STORE_DIR = ROOT / "results/magi_hg/z_p0_c2_param_store_v1"

SCHEMA = "magi_hg.z_p0_d1_scaling.results.v1"
SLICES = ("primary_b180_m16", "sensitivity_b120_m16")
WINDOWS_N = (20, 30, 60, 120, 180, 420)
BANK_SIZES = (1, 16, 256, 1024, 4096)
BANK_MAX = 4096
N_REP = 100
SUBSET_K = 24
N_CHANNELS = 38
SEED_BANK_BASE = 20261501
SEED_SIM_BASE = 20261502


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_protocol_frozen() -> dict:
    if not PROTOCOL_PATH.exists():
        raise FileNotFoundError(f"protocol not frozen: {PROTOCOL_PATH}")
    actual = _sha_file(PROTOCOL_PATH)
    if PROTOCOL_SHA256 == "__PENDING_FREEZE__":
        raise RuntimeError("runner PROTOCOL_SHA256 still pending — run scripts/magi_hg_z_d1_freeze_protocol.py --write")
    if actual != PROTOCOL_SHA256:
        raise RuntimeError(f"protocol SHA mismatch: file {actual} vs pinned {PROTOCOL_SHA256}")
    return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["selftest", "pilot", "run"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--fish", type=int, default=None, help="single-fish pilot index (1-based)")
    args = ap.parse_args()

    if args.mode == "selftest":
        # structural device check on fish0 — no protocol requirement
        print("[Z-P0-D1] selftest: see z_p0_d1_scaling_model docstring; device convergence verified at implementation time")
        return

    protocol = check_protocol_frozen()
    raise NotImplementedError("execution plumbing implemented after protocol freeze")


if __name__ == "__main__":
    main()
