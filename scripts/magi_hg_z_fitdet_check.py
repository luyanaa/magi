"""Cross-check: bitwise comparison of two param-store extractions.

Proves in-process fit determinism: re-extraction must reproduce every stored array
bitwise. Usage:

    .venv/bin/python scripts/magi_hg_z_fitdet_check.py results/magi_hg/z_p0_c2_param_store_v1 /tmp/zstore_orig_backup
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import z_param_store as zstore


def main() -> int:
    store_a, store_b = Path(sys.argv[1]), Path(sys.argv[2])
    mani = zstore.load_manifest(store_a)
    n_mismatch = 0
    for f_idx in range(mani["n_fish"]):
        a = zstore.load_fish_bundle(store_a, f_idx, verify=False)
        b = zstore.load_fish_bundle(store_b, f_idx, verify=False)
        diffs = zstore.diff_arrays(a["arrays"], b["arrays"])
        meta_same = a["meta"] == b["meta"]
        if diffs or not meta_same:
            n_mismatch += 1
            print(f"fish{f_idx}: array diffs={diffs[:6]} meta_same={meta_same}")
    if n_mismatch == 0:
        print(f"[fitdet] PASS: {mani['n_fish']} fish, all arrays bitwise-identical across extractions")
        return 0
    print(f"[fitdet] FAIL: {n_mismatch}/{mani['n_fish']} fish differ")
    return 1


if __name__ == "__main__":
    sys.exit(main())
