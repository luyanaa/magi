"""Z-P0-C3 H0 pilot comparator.

Tier A (primary per pre-registration): C3-0/C3-1/C3-2 pilot output vs frozen C1 archive A0/A3/A2
  bitwise equality per fish/slice/arm/k/metric (keys present in both).
Tier B (same-context diagnostic): identical C1 machinery re-evaluated in-process on the same
  store inputs vs the C3 pilot output — isolates implementation fidelity from base-fit drift.

Usage:
    .venv/bin/python scripts/magi_hg_z_c3_h0_check.py --pilot /tmp/z_c3_pilot.json [--n-fish 2]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PAIRS = (("C3-0", "A0"), ("C3-1", "A3"), ("C3-2", "A2"))
SLICES = ("primary_b180_m16", "sensitivity_b120_m16")


def compare_pairwise(rows_a: dict, rows_b: dict, pairs, fish_list, k_grid) -> dict:
    report = {"max_abs_err": 0.0, "n_compared": 0, "n_exact": 0, "per_pair": {}, "first_diff": None}
    for arm_c3, arm_ref in pairs:
        rep = {"max_abs_err": 0.0, "n_compared": 0, "n_exact": 0}
        for fname in fish_list:
            for skey in SLICES:
                ev_a = rows_a[fname]["slices"][skey]["arms"][arm_c3]
                ev_b = rows_b[fname]["slices"][skey]["arms"][arm_ref]
                for k in k_grid:
                    k_s = str(int(k))
                    for mk, va in ev_a[k_s].items():
                        if mk not in ev_b[k_s]:
                            continue
                        vb = float(ev_b[k_s][mk])
                        rep["n_compared"] += 1
                        report["n_compared"] += 1
                        d = abs(float(va) - vb)
                        if d == 0.0:
                            rep["n_exact"] += 1
                            report["n_exact"] += 1
                        else:
                            rep["max_abs_err"] = max(rep["max_abs_err"], d)
                            report["max_abs_err"] = max(report["max_abs_err"], d)
                            if report["first_diff"] is None:
                                report["first_diff"] = {
                                    "arm_c3": arm_c3, "arm_ref": arm_ref, "fish": fname, "slice": skey,
                                    "k": k_s, "metric": mk, "c3": float(va), "ref": vb, "abs_err": d,
                                }
        report["per_pair"][arm_c3] = rep
    report["bit_exact"] = bool(report["max_abs_err"] == 0.0)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--n-fish", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    pilot = json.loads(args.pilot.read_text())
    c1 = json.loads((ROOT / "results/magi_hg/z_p0_c1_mismatch_attr_v1_results.json").read_text())
    protocol = json.loads((ROOT / "results/magi_hg/z_p0_c3_unified_prob_v1_protocol.json").read_text())
    k_grid = [int(k) for k in protocol["model"]["k_grid"]]
    fish_list = list(pilot["analysis"]["rows"].keys())
    c1_rows = c1["analysis"]["rows"]

    tier_a = compare_pairwise(pilot["analysis"]["rows"], c1_rows, PAIRS, fish_list, k_grid)

    # Tier B: re-evaluate C1 arms A0/A3/A2 with C1's own machinery on the same store inputs, in-process.
    import numpy as np
    from experiments.magi_hg_round import z_p0_c1_mismatch_attr_model as c1m
    from experiments.magi_hg_round import z_p0_c3_unified_prob_model as c3m
    from experiments.magi_hg_round import z_param_store as zstore
    from experiments.magi_hg_round import z_pool_scaling_model as zps

    clock = protocol["clock"]
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])
    ph = int(protocol["model"]["probabilistic"]["path_horizon_s"])
    stride = int(clock["origin_stride_s"])
    guard_k = {int(k) for k in protocol["model"]["eval_guardrails_k"]}

    ref_rows: dict = {fn: {"slices": {sk: {"arms": {"A0": {}, "A3": {}, "A2": {}}} for sk in SLICES}} for fn in fish_list}
    for f_idx, fname in enumerate(fish_list):
        bundle = zstore.load_fish_bundle(ROOT / "results/magi_hg/z_p0_c2_param_store_v1", f_idx, verify=True)
        arr = bundle["arrays"]
        st_held = arr["data__fish__st_held"]
        n_anc = int(arr["scalar__fish__n_anc"])
        n_held = int(arr["scalar__fish__n_held"])
        for skey in SLICES:
            sa = c3m._slice_arrays(arr, skey)
            b = int(sa["b"])
            r_d1 = float(sa["r_d1"])
            rngs = c3m._regen_rng_streams(protocol, f_idx, b, int(sa["a_c2"].shape[0]), n_held, zps.origins(spon_iv, int(spon_iv[1]), ph, stride))
            params_t5 = protocol["pinned_inputs"]["t5_params_pinned"][fname][skey]
            r_eye = r_d1 * np.eye(n_anc, dtype=np.float64)
            for arm, r_use in (("A0", r_eye), ("A3", sa["r_a3"]), ("A2", r_eye)):
                for k_cnt in k_grid:
                    subset = np.arange(n_anc, dtype=np.int64) if k_cnt == n_anc else np.asarray(sa["task_order"][:k_cnt], dtype=np.int64)
                    ev = c1m._eval_arm_subset(
                        arm, subset, st_held, sa["mu_h"], sa["obs_anc_spon"], sa["a_c2"], sa["q_c2_opt"],
                        sa["c_all_anc"], r_use, sa["c_held_aug"], r_d1, spon_iv, gap_iv, eval_iv, ph, stride,
                        rngs["prob_normals"], rngs["z0_aug"], rngs["eq_aug"], rngs["er_19"],
                        protocol, params_t5, f_idx, b, eval_guardrails=(k_cnt in guard_k),
                    )
                    ref_rows[fname]["slices"][skey]["arms"][arm][str(k_cnt)] = ev
        print(f"[h0-check] {fname} reference re-eval done", flush=True)

    tier_b = compare_pairwise(pilot["analysis"]["rows"], ref_rows, PAIRS, fish_list, k_grid)

    verdict = {
        "schema": "magi_hg.z_p0_c3.h0_check.v1",
        "pilot": str(args.pilot),
        "fish": fish_list,
        "tier_a_vs_c1_archive": tier_a,
        "tier_b_same_context": tier_b,
        "h0_pass": bool(tier_a["bit_exact"]),
    }
    encoded = json.dumps(verdict, ensure_ascii=False, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(encoded, encoding="utf-8")
    print(encoded, flush=True)


if __name__ == "__main__":
    main()
