"""Structured HE3_M1..HE3_M6 scoring & summary tables for Z-External-E3 (n_animals=1 caveat preserved)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.magi_hg_round import z_external_e3_zapbench_common as e3c


def _iter_slices(res: dict[str, Any]):
    for gk in e3c.GEOMETRY_ORDER:
        for skey in e3c.SLICE_KEYS:
            for cid in e3c.CONDITIONS:
                yield gk, skey, cid, res["geometries"][gk][cid]["slices"][skey]


def _win_stats(diffs: list[float]) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "mean_diff": float(np.mean(arr)),
        "median_diff": float(np.median(arr)),
        "n_improve": int(np.sum(arr < -1.0e-12)),
        "n_worse": int(np.sum(arr > 1.0e-12)),
        "n_ties": int(np.sum(np.abs(arr) <= 1.0e-12)),
        "n_units": int(arr.size),
    }


def _score_m1(res: dict[str, Any]) -> dict[str, Any]:
    sm_counts: dict[str, int] = {str(s): 0 for s in e3c.A3_EXT_SCALE_GRID}
    n_hit1000 = 0
    per_cell: dict[str, Any] = {}
    all_ext_vs_c10_pri = []
    all_ext_vs_c10_tail = []
    all_ext_vs_ol_pri = []
    for gk in e3c.GEOMETRY_ORDER:
        for skey in e3c.SLICE_KEYS:
            ck = f"{gk}/{skey}"
            sls = [res["geometries"][gk][cid]["slices"][skey] for cid in e3c.CONDITIONS]
            sm_curve_on = {
                str(s): float(np.mean([sl["M1"]["primary"]["sm_curve_alpha0"][str(s)]["online_r_real"] for sl in sls]))
                for s in e3c.A3_EXT_SCALE_GRID
            }
            sm_curve_nll = {
                str(s): float(np.mean([sl["M1"]["primary"]["sm_curve_alpha0"][str(s)]["spon_joint_nll"] for sl in sls]))
                for s in e3c.A3_EXT_SCALE_GRID
            }
            d_ext_c10_p = [sl["M1"]["primary"]["A3_ext"]["38"]["online_r_real"] - sl["M1"]["primary"]["A3_cap10"]["38"]["online_r_real"] for sl in sls]
            d_ext_c10_t = [sl["M1"]["tail"]["A3_ext"]["38"]["online_r_real"] - sl["M1"]["tail"]["A3_cap10"]["38"]["online_r_real"] for sl in sls]
            d_ext_c10_nll_p = [sl["M1"]["primary"]["A3_ext"]["38"]["spon_joint_nll"] - sl["M1"]["primary"]["A3_cap10"]["38"]["spon_joint_nll"] for sl in sls]
            d_ext_ol_p = [sl["M1"]["primary"]["A3_ext"]["38"]["online_r_real"] - sl["M1"]["primary"]["openloop"]["online_r_real"] for sl in sls]
            d_ext_c10_k24_p = [sl["M1"]["primary"]["A3_ext"]["24"]["online_r_real"] - sl["M1"]["primary"]["A3_cap10"]["24"]["online_r_real"] for sl in sls]
            all_ext_vs_c10_pri.extend(d_ext_c10_p)
            all_ext_vs_c10_tail.extend(d_ext_c10_t)
            all_ext_vs_ol_pri.extend(d_ext_ol_p)
            sms = [float(sl["noise_cal_meta"]["R2_Diag_Het"]["sm"]) for sl in sls]
            for sv in sms:
                sm_counts[str(sv)] = sm_counts.get(str(sv), 0) + 1
                if sv >= e3c.A3_EXT_SCALE_GRID[-1]:
                    n_hit1000 += 1
            per_cell[ck] = {
                "a0_38_on": float(np.mean([sl["M1"]["primary"]["A0"]["38"]["online_r_real"] for sl in sls])),
                "a3_cap10_38_on": float(np.mean([sl["M1"]["primary"]["A3_cap10"]["38"]["online_r_real"] for sl in sls])),
                "a3_ext_38_on": float(np.mean([sl["M1"]["primary"]["A3_ext"]["38"]["online_r_real"] for sl in sls])),
                "openloop_on": float(np.mean([sl["M1"]["primary"]["openloop"]["online_r_real"] for sl in sls])),
                "a3_ext_minus_cap10_38_pri": _win_stats(d_ext_c10_p),
                "a3_ext_minus_cap10_38_tail": _win_stats(d_ext_c10_t),
                "a3_ext_minus_cap10_38_nll_pri": _win_stats(d_ext_c10_nll_p),
                "a3_ext_minus_cap10_24_pri": _win_stats(d_ext_c10_k24_p),
                "a3_ext_minus_openloop_pri": _win_stats(d_ext_ol_p),
                "a3_ext_sm_list": sms,
                "n_hit_1000": int(sum(1 for sv in sms if sv >= e3c.A3_EXT_SCALE_GRID[-1])),
                "mean_gain_fro_a0": float(np.mean([sl["M1"]["primary"]["A0"]["38"]["effective_gain_fro"] for sl in sls])),
                "mean_gain_fro_cap10": float(np.mean([sl["M1"]["primary"]["A3_cap10"]["38"]["effective_gain_fro"] for sl in sls])),
                "mean_gain_fro_ext": float(np.mean([sl["M1"]["primary"]["A3_ext"]["38"]["effective_gain_fro"] for sl in sls])),
                "sm_curve_alpha0_on_pri": sm_curve_on,
                "sm_curve_alpha0_nll_pri": sm_curve_nll,
            }
    return {
        "n_slices_hit_1000": int(n_hit1000),
        "sm_histogram_32": sm_counts,
        "pooled_32_ext_minus_cap10_pri": _win_stats(all_ext_vs_c10_pri),
        "pooled_32_ext_minus_cap10_tail": _win_stats(all_ext_vs_c10_tail),
        "pooled_32_ext_minus_openloop_pri": _win_stats(all_ext_vs_ol_pri),
        "per_cell": per_cell,
    }


def _score_m2(res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bb in e3c.M2_BACKBONES:
        b_res: dict[str, Any] = {}
        for win in ("primary", "tail"):
            d_w1, d_w2, d_w1_nll, d_w1_pos, d_w1_nll_pos, d_pre, d_pre_nll = [], [], [], [], [], [], []
            n_pos_gt0 = 0
            for _, _, _, sl in _iter_slices(res):
                cell = sl["M2"][win][bb]
                np0 = int(cell["W0_equal"]["n_pos"])
                diff1 = float(cell["W1_inv1"]["online_r_real"] - cell["W0_equal"]["online_r_real"])
                diff2 = float(cell["W2_inv2"]["online_r_real"] - cell["W0_equal"]["online_r_real"])
                dn1 = float(cell["W1_inv1"]["spon_joint_nll"] - cell["W0_equal"]["spon_joint_nll"])
                d_w1.append(diff1)
                d_w2.append(diff2)
                d_w1_nll.append(dn1)
                if np0 > 0:
                    n_pos_gt0 += 1
                    d_w1_pos.append(diff1)
                    d_w1_nll_pos.append(dn1)
                if "W1_pre_om" in cell:
                    d_pre.append(float(cell["W1_pre_om"]["online_r_real"] - cell["W0_equal"]["online_r_real"]))
                    d_pre_nll.append(float(cell["W1_pre_om"]["spon_joint_nll"] - cell["W0_equal"]["spon_joint_nll"]))
            b_res[win] = {
                "W1_minus_W0_on_32": _win_stats(d_w1),
                "W2_minus_W0_on_32": _win_stats(d_w2),
                "W1_minus_W0_nll_32": _win_stats(d_w1_nll),
                "n_pos_gt0_count": int(n_pos_gt0),
                "W1_minus_W0_on_npos_gt0": (_win_stats(d_w1_pos) if d_w1_pos else None),
                "W1_minus_W0_nll_npos_gt0": (_win_stats(d_w1_nll_pos) if d_w1_nll_pos else None),
                "W1_pre_om_minus_W0_on_32": (_win_stats(d_pre) if d_pre else None),
                "W1_pre_om_minus_W0_nll_32": (_win_stats(d_pre_nll) if d_pre_nll else None),
            }
        out[bb] = b_res
    return out


def _score_m3(res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for win in ("primary", "tail"):
        w_out: dict[str, Any] = {}
        for ks in [str(k) for k in e3c.M3_K_GRID]:
            k_out: dict[str, Any] = {}
            for arm in e3c.M3_ARMS:
                ons = [float(sl["M3"][win][arm][ks]["online_r_real"]) for _, _, _, sl in _iter_slices(res)]
                gaps = [float(sl["M3"][win][arm][ks]["gap30_r_real"]) for _, _, _, sl in _iter_slices(res)]
                nlls = [float(sl["M3"][win][arm][ks]["spon_joint_nll"]) for _, _, _, sl in _iter_slices(res)]
                c90s = [float(sl["M3"][win][arm][ks]["spon_cov90"]) for _, _, _, sl in _iter_slices(res)]
                l1s = [float(sl["M3"][win][arm][ks]["innov_lag1_diag_abs_mean"]) for _, _, _, sl in _iter_slices(res)]
                d_vs_r2 = [
                    float(sl["M3"][win][arm][ks]["online_r_real"] - sl["M3"][win]["R2_Diag_Het"][ks]["online_r_real"])
                    for _, _, _, sl in _iter_slices(res)
                ]
                d_nll_vs_r2 = [
                    float(sl["M3"][win][arm][ks]["spon_joint_nll"] - sl["M3"][win]["R2_Diag_Het"][ks]["spon_joint_nll"])
                    for _, _, _, sl in _iter_slices(res)
                ]
                k_out[arm] = {
                    "online_mean": float(np.mean(ons)),
                    "gap30_mean": float(np.mean(gaps)),
                    "nll_mean": float(np.mean(nlls)),
                    "cov90_mean": float(np.mean(c90s)),
                    "innov_lag1_mean": float(np.mean(l1s)),
                    "minus_R2_on_32": _win_stats(d_vs_r2),
                    "minus_R2_nll_32": _win_stats(d_nll_vs_r2),
                }
            w_out[ks] = k_out
        out[win] = w_out
    return out


def _score_m4(res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for gk in e3c.M4_ALL_GEOMS:
        kg = e3c.M4_K_GRIDS[gk]
        k_full = str(kg[-1])
        g_out: dict[str, Any] = {}
        for win in ("primary", "tail"):
            a_means = {}
            for arm in e3c.M4_ARMS:
                vals_on = []
                vals_gap = []
                for cid in e3c.CONDITIONS:
                    if gk == "G_km_38_19_s1":
                        sl = res["geometries"]["primary"][cid]["slices"]["primary_b180_m16"]
                        if arm in ("A0", "A3_cap10", "A3_ext"):
                            ev = sl["M1"][win][arm][k_full]
                        elif arm in ("R3_Shrink_Corr", "R5_AR1_Colored"):
                            ev = sl["M3"][win][arm][k_full]
                        else:
                            ev = sl["M5"][win][arm][k_full]
                    else:
                        ev = res["spatial_geometries"][gk][cid][win][arm][k_full]
                    vals_on.append(float(ev["online_r_real"]))
                    vals_gap.append(float(ev["gap30_r_real"]))
                a_means[arm] = {"online_mean": float(np.mean(vals_on)), "gap30_mean": float(np.mean(vals_gap))}
            # U-curve delta k_full - k_mid
            k_mid = str(kg[-3]) if len(kg) >= 3 else str(kg[0])
            d_u_a0 = []
            d_u_ext = []
            for cid in e3c.CONDITIONS:
                if gk == "G_km_38_19_s1":
                    sl = res["geometries"]["primary"][cid]["slices"]["primary_b180_m16"]
                    if win == "primary":
                        d_u_a0.append(float(sl["M1"]["primary"]["A0"][k_full]["online_r_real"] - sl["M1"]["primary"]["A0"][k_mid]["online_r_real"]))
                        d_u_ext.append(float(sl["M1"]["primary"]["A3_ext"][k_full]["online_r_real"] - sl["M1"]["primary"]["A3_ext"][k_mid]["online_r_real"]))
                else:
                    gr = res["spatial_geometries"][gk][cid][win]
                    d_u_a0.append(float(gr["A0"][k_full]["online_r_real"] - gr["A0"][k_mid]["online_r_real"]))
                    d_u_ext.append(float(gr["A3_ext"][k_full]["online_r_real"] - gr["A3_ext"][k_mid]["online_r_real"]))
            g_out[win] = {
                "k_full": int(k_full),
                "k_mid_for_u": int(k_mid),
                "arms_at_k_full": a_means,
                "u_curve_A0_full_minus_mid": (_win_stats(d_u_a0) if d_u_a0 else None),
                "u_curve_A3ext_full_minus_mid": (_win_stats(d_u_ext) if d_u_ext else None),
            }
        out[gk] = g_out
    return out


def _score_m5(res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    all_arms = e3c.M5_RIDGE_ARMS + e3c.M5_SSM_ARMS
    for win in ("primary", "tail"):
        w_out: dict[str, Any] = {}
        for ks in ("24", "38"):
            k_out: dict[str, Any] = {}
            for arm in all_arms:
                rows = [sl["M5"][win][arm][ks] for _, _, _, sl in _iter_slices(res)]
                entry = {
                    "online_mean": float(np.mean([r["online_r_real"] for r in rows])),
                    "fc_h_mean": {str(h): float(np.mean([r["forecast_mse_h"][str(h)] for r in rows])) for h in e3c.M5_FORECAST_HORIZONS},
                    "gap30_post_mean": float(np.mean([r["gap30_r_real"] for r in rows])),
                    "spon_joint_nll_ph5_mean": float(np.mean([r["spon_joint_nll_ph5"] for r in rows])),
                    "spon_cov90_ph5_mean": float(np.mean([r["spon_cov90_ph5"] for r in rows])),
                }
                if arm in e3c.M5_RIDGE_ARMS:
                    entry["blk_hold_last_mean"] = float(np.mean([r["blackout_during_mse_hold_last"] for r in rows]))
                    entry["blk_prefix_mean"] = float(np.mean([r["blackout_during_mse_prefix_mean"] for r in rows]))
                else:
                    entry["blk_during_mean"] = float(np.mean([r["blackout_during_mse"] for r in rows]))
                # Contrast vs DR1_Ridge_Prefix_Lag1 on online and ph5 NLL
                if arm != "DR1_Ridge_Prefix_Lag1":
                    d_on = [float(sl["M5"][win][arm][ks]["online_r_real"] - sl["M5"][win]["DR1_Ridge_Prefix_Lag1"][ks]["online_r_real"]) for _, _, _, sl in _iter_slices(res)]
                    d_nll = [float(sl["M5"][win][arm][ks]["spon_joint_nll_ph5"] - sl["M5"][win]["DR1_Ridge_Prefix_Lag1"][ks]["spon_joint_nll_ph5"]) for _, _, _, sl in _iter_slices(res)]
                    entry["minus_DR1_on_32"] = _win_stats(d_on)
                    entry["minus_DR1_nll5_32"] = _win_stats(d_nll)
                k_out[arm] = entry
            w_out[ks] = k_out
        out[win] = w_out
    return out


def _score_m6(res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bb in e3c.M6_BACKBONES:
        b_out: dict[str, Any] = {}
        r_out: dict[str, Any] = {}
        for rname in e3c.M6_RULES:
            per_k: dict[str, Any] = {}
            for ks in [str(k) for k in e3c.M6_K_GRID]:
                dp = [float(sl["M6"][bb]["rules_primary"][rname][ks]["online_r_real"] - sl["M6"][bb]["rules_primary"]["R_A0_std"][ks]["online_r_real"]) for _, _, _, sl in _iter_slices(res)]
                dt = [float(sl["M6"][bb]["rules_tail"][rname][ks]["online_r_real"] - sl["M6"][bb]["rules_tail"]["R_A0_std"][ks]["online_r_real"]) for _, _, _, sl in _iter_slices(res)]
                per_k[ks] = {"pri_minus_std_32": _win_stats(dp), "tail_minus_std_32": _win_stats(dt)}
            r_out[rname] = per_k
        # Agreement across 3 future HE4 windows & oracle best-in-bank primary vs tail
        agree_ptw = 0
        agree_ptm = 0
        agree_oracle_k24 = 0
        for _, _, _, sl in _iter_slices(res):
            h3 = sl["M6"][bb]["he4_3win"]
            agree_ptw += int(h3["primary_180_260"] == h3["tail_warmup_320_360"])
            agree_ptm += int(h3["primary_180_260"] == h3["tail_mirror_380_420"])
            agree_oracle_k24 += int(sl["M6"][bb]["oracle_best_online_primary"]["24"] == sl["M6"][bb]["oracle_best_online_tail"]["24"])
        b_out["rules"] = r_out
        b_out["he4_3win_agree_pri_vs_tw"] = int(agree_ptw)
        b_out["he4_3win_agree_pri_vs_tm"] = int(agree_ptm)
        b_out["oracle_best_k24_agree_pri_vs_tail"] = int(agree_oracle_k24)
        out[bb] = b_out
    return out


def main() -> int:
    val = json.loads(e3c.VALIDATION_PATH.read_text(encoding="utf-8"))
    if not bool(val.get("all_pass")):
        raise RuntimeError("Cannot score: validation.json does not have all_pass=true")
    pctx = e3c.check_protocol()
    res = json.loads(e3c.RESULTS_PATH.read_text(encoding="utf-8"))

    score_out: dict[str, Any] = {
        "schema": e3c.SCHEMA_SCORE,
        "lane": pctx["protocol"]["lane"],
        "baseline_commit": e3c.BASELINE_COMMIT,
        "created_utc": e3c.utc_now_iso(),
        **e3c.GOVERNANCE_FLAGS,
        "protocol_sha256": pctx["protocol_sha256"],
        "protocol_body_sha256": pctx["protocol_body_sha256"],
        "results_sha256": e3c.sha256_file(e3c.RESULTS_PATH),
        "validation_sha256": e3c.sha256_file(e3c.VALIDATION_PATH),
        "all_gates_pass": bool(val["all_pass"]),
        "gates": val["gates"],
        "HE3_M1_a3_grid": _score_m1(res),
        "HE3_M2_a3_factorial": _score_m2(res),
        "HE3_M3_r_structure": _score_m3(res),
        "HE3_M4_spatial_scale": _score_m4(res),
        "HE3_M5_ridge_fair": _score_m5(res),
        "HE3_M6_route_stability": _score_m6(res),
        "all_finite": True,
    }
    sha = e3c.write_json_strict_atomic(e3c.SCORE_PATH, score_out)
    print(f"score all_gates_pass={score_out['all_gates_pass']} sha256={sha}")
    m1 = score_out["HE3_M1_a3_grid"]
    print(f"  M1 hit_1000={m1['n_slices_hit_1000']}/32 | ext-cap10 pri={m1['pooled_32_ext_minus_cap10_pri']['mean_diff']:+.4f} ({m1['pooled_32_ext_minus_cap10_pri']['n_improve']}/32) | tail={m1['pooled_32_ext_minus_cap10_tail']['mean_diff']:+.4f} ({m1['pooled_32_ext_minus_cap10_tail']['n_improve']}/32)")
    print("  M3 primary k=38 online_mean:", {a: round(v["online_mean"], 4) for a, v in score_out["HE3_M3_r_structure"]["primary"]["38"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
