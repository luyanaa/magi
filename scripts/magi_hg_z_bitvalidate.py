"""Bit-level validation harness for the MAGI-HG param store.

Pass 1: fresh-process sequential extraction+eval -> results JSON (rows capture).
Pass 2: fresh-process sequential replay from the store -> results JSON.
Compares analysis payloads for EXACT equality (bitwise, via canonical JSON with
full-precision float repr). Usage:

    .venv/bin/python scripts/magi_hg_z_bitvalidate.py --store DIR --n-fish 2 [--skip-extract]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")
CACHE = "/Users/yanlu/Library/Caches/magi-hg/zmap-iivgob"


def _run(cmd: list[str], tag: str) -> None:
    print(f"[bitvalidate] {tag}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(proc.stdout[-3000:])
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr[-4000:])
        raise SystemExit(f"{tag} failed rc={proc.returncode}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--n-fish", type=int, default=2)
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--verdict-out", type=Path, default=None)
    args = ap.parse_args()

    out_a = Path(f"/tmp/z_c2_bits_a_{args.n_fish}.json")
    out_b = Path(f"/tmp/z_c2_bits_b_{args.n_fish}.json")
    for p, running in ((out_a, not args.skip_extract), (out_b, True)):
        if running and p.exists():
            p.unlink()

    if not args.skip_extract:
        _run(
            [
                PY, "-m", "experiments.magi_hg_round.z_p0_c2_mismatch_selection", "run",
                "--cache", CACHE, "--workers", "1", "--max-fish", str(args.n_fish),
                "--params-store", str(args.store), "--results-out", str(out_a),
            ],
            "pass1-extract",
        )
    _run(
        [
            PY, "-m", "experiments.magi_hg_round.z_p0_c2_mismatch_selection", "run",
            "--cache", CACHE, "--workers", "1", "--max-fish", str(args.n_fish),
            "--params-from", str(args.store), "--results-out", str(out_b),
        ],
        "pass2-replay",
    )

    a = json.loads(out_a.read_text())["analysis"]
    b = json.loads(out_b.read_text())["analysis"]

    enc_a = json.dumps(a, sort_keys=True, ensure_ascii=False, allow_nan=False)
    enc_b = json.dumps(b, sort_keys=True, ensure_ascii=False, allow_nan=False)
    verdict: dict = {
        "schema": "magi_hg.param_store.bitvalidation.v1",
        "store": str(args.store),
        "n_fish": int(args.n_fish),
        "pass": enc_a == enc_b,
        "first_diff": None,
    }

    def walk(x, y, path):
        if type(x) is not type(y):
            verdict["first_diff"] = f"{path}: type {type(x).__name__} vs {type(y).__name__}"
            return True
        if isinstance(x, dict):
            if set(x) != set(y):
                verdict["first_diff"] = f"{path}: keys differ {sorted(set(x) ^ set(y))[:5]}"
                return True
            for k in x:
                if walk(x[k], y[k], f"{path}/{k}"):
                    return True
            return False
        if isinstance(x, list):
            if len(x) != len(y):
                verdict["first_diff"] = f"{path}: len {len(x)} vs {len(y)}"
                return True
            for i, (u, v) in enumerate(zip(x, y)):
                if walk(u, v, f"{path}[{i}]"):
                    return True
            return False
        if x != y:
            verdict["first_diff"] = f"{path}: {x!r} vs {y!r}"
            return True
        return False

    if enc_a != enc_b:
        print("[bitvalidate] FAIL: analysis differs", flush=True)
        walk(a, b, "")
        print(f"  {verdict['first_diff']}", flush=True)
    else:
        n_rows = len(a["rows"])
        n_pol = len(a["summary_policies"]["primary_b180_m16"]["B0_d1_frozen_r"])
        print(f"[bitvalidate] PASS bitwise-identical analysis: fish={n_rows}, primary policies={n_pol}", flush=True)

    if args.verdict_out is not None:
        args.verdict_out.write_text(json.dumps(verdict, ensure_ascii=False, indent=1) + "\n")
    if enc_a != enc_b:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
