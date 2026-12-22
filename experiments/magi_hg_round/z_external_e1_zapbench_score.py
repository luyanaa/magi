"""Symmetric HZ1-HZ4 scientific scoring and summary for Z-External-E1 (ZAPBench rule-level transfer)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.magi_hg_round import z_external_e1_zapbench_common as e1c
from experiments.magi_hg_round import z_p0_c5_stable_routing_model as c5m


def _paired_summary(vals_a: list[float], vals_b: list[float], lower_better: bool = True) -> dict[str, Any]:
    """Compute paired contrast (a - b) with explicit ties and descriptive single-animal Wilcoxon p."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = a - b
    n = int(diff.size)
    if n == 0:
        return {
            "n_units": 0,
            "n_improve": 0,
            "n_worse": 0,
            "n_ties": 0,
            "n_nonzero": 0,
            "mean_a": None,
            "mean_b": None,
            "mean_diff_a_minus_b": None,
            "median_diff_a_minus_b": None,
            "wilcoxon_p_descriptive_single_animal": None,
        }
    tol = 0.0
    if lower_better:
        n_imp = int(np.sum(diff < -tol))
        n_wrs = int(np.sum(diff > tol))
    else:
        n_imp = int(np.sum(diff > tol))
        n_wrs = int(np.sum(diff < -tol))
    n_ties = int(n - n_imp - n_wrs)
    nz = diff[diff != 0.0]
    if nz.size >= 1:
        try:
            w_res = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
            w_p: float | None = float(w_res.pvalue)
        except ValueError:
            w_p = None
    else:
        w_p = None
    return {
        "n_units": n,
        "n_improve": n_imp,
        "n_worse": n_wrs,
        "n_ties": n_ties,
        "n_nonzero": int(nz.size),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff_a_minus_b": float(np.mean(diff)),
        "median_diff_a_minus_b": float(np.median(diff)),
        "wilcoxon_p_descriptive_single_animal": w_p,
    }


def _summarize_hz1(grows: dict[str, Any], skey: str) -> dict[str, Any]:
    cids = list(e1c.CONDITIONS)
    metrics_k38 = ("online_r_real", "gap30_r_real", "spon_joint_nll", "spon_cov90", "log_psd_rmse", "probe_proj_innov_energy")
    metrics_k24 = ("online_r_real", "gap30_r_real", "spon_joint_nll", "spon_cov90", "probe_proj_innov_energy")

    contrasts_vs_a0: dict[str, Any] = {}
    for arm in ("A3", "A4", "A5a", "A5b", "A6"):
        contrasts_vs_a0[arm] = {
            "k38": {
                mk: _paired_summary(
                    [grows[c]["slices"][skey]["track1"]["arms"][arm]["38"][mk] for c in cids],
                    [grows[c]["slices"][skey]["track1"]["arms"]["A0"]["38"][mk] for c in cids],
                    lower_better=(mk != "spon_cov90"),
                )
                for mk in metrics_k38
            },
            "k24": {
                mk: _paired_summary(
                    [grows[c]["slices"][skey]["track1"]["arms"][arm]["24"][mk] for c in cids],
                    [grows[c]["slices"][skey]["track1"]["arms"]["A0"]["24"][mk] for c in cids],
                    lower_better=(mk != "spon_cov90"),
                )
                for mk in metrics_k24
            },
        }

    # k=38 minus k=24 U-curve check across all arms and A7 readouts
    ucurve_k38_minus_k24: dict[str, Any] = {}
    for arm in e1c.TRACK1_ARMS:
        ucurve_k38_minus_k24[arm] = _paired_summary(
            [grows[c]["slices"][skey]["track1"]["arms"][arm]["38"]["online_r_real"] for c in cids],
            [grows[c]["slices"][skey]["track1"]["arms"][arm]["24"]["online_r_real"] for c in cids],
            lower_better=True,
        )
    for rk in e1c.TRACK1_READOUTS:
        ucurve_k38_minus_k24[rk] = _paired_summary(
            [grows[c]["slices"][skey]["track1"]["readouts"][rk]["38"]["online_r_real"] for c in cids],
            [grows[c]["slices"][skey]["track1"]["readouts"][rk]["24"]["online_r_real"] for c in cids],
            lower_better=True,
        )

    curve_means: dict[str, dict[str, float]] = {}
    for arm in e1c.TRACK1_ARMS:
        curve_means[arm] = {
            str(k): float(np.mean([grows[c]["slices"][skey]["track1"]["arms"][arm][str(k)]["online_r_real"] for c in cids]))
            for k in e1c.TRACK1_K_GRID
        }
    for rk in e1c.TRACK1_READOUTS:
        curve_means[rk] = {
            str(k): float(np.mean([grows[c]["slices"][skey]["track1"]["readouts"][rk][str(k)]["online_r_real"] for c in cids]))
            for k in e1c.TRACK1_K_GRID
        }

    innov_diag_a0_k38 = {
        dk: float(np.mean([grows[c]["slices"][skey]["track1"]["arms"]["A0"]["38"][dk] for c in cids]))
        for dk in (
            "omega_diag_excess_mean",
            "omega_diag_excess_max",
            "omega_diag_excess_frac_gt0",
            "omega_offdiag_rms",
            "innov_lag1_diag_abs_mean",
            "innov_lag1_fro_norm",
            "innov_cov_cond_mean",
            "probe_proj_innov_energy",
        )
    }

    return {
        "contrasts_vs_A0": contrasts_vs_a0,
        "ucurve_k38_minus_k24_online_r_real": ucurve_k38_minus_k24,
        "mean_online_r_real_curve": curve_means,
        "a0_k38_innovation_diagnostics_mean": innov_diag_a0_k38,
    }


def _summarize_hz2(grows: dict[str, Any], skey: str) -> dict[str, Any]:
    all_cids = list(e1c.CONDITIONS)
    pos_cids = [c for c in all_cids if int(grows[c]["slices"][skey]["n_pos"]) > 0]
    metrics = (
        "online_r_real",
        "gap30_r_real",
        "dropout_online_r_real",
        "dropout_gap30_r_real",
        "spon_joint_nll",
        "spon_cov90",
    )
    out: dict[str, Any] = {
        "n_pos_gt_0_conditions": pos_cids,
        "n_pos_gt_0_count": int(len(pos_cids)),
    }
    for cohort_name, cids in (("all_8_conditions", all_cids), ("n_pos_gt_0_conditions", pos_cids)):
        cohort_d: dict[str, Any] = {}
        for wkey in ("primary", "tail"):
            win_d: dict[str, Any] = {}
            for cand in ("C5-B1", "C5-B2"):
                win_d[f"{cand}_minus_C5-B0"] = {
                    mk: _paired_summary(
                        [grows[c]["slices"][skey]["track2"][wkey]["arms"][cand]["38"][mk] for c in cids],
                        [grows[c]["slices"][skey]["track2"][wkey]["arms"]["C5-B0"]["38"][mk] for c in cids],
                        lower_better=(mk != "spon_cov90"),
                    )
                    for mk in metrics
                }
            cohort_d[wkey] = win_d
        out[cohort_name] = cohort_d
    return out


def _summarize_hz3(grows: dict[str, Any], skey: str) -> dict[str, Any]:
    cids = list(e1c.CONDITIONS)
    out: dict[str, Any] = {}
    for wkey in ("primary", "tail"):
        win_d: dict[str, Any] = {}
        for cand in ("C5-A1", "C5-A2", "C2-mis_full", "C5-C1"):
            cand_d: dict[str, Any] = {}
            for k in e1c.TRACK2_K_GRID:
                ks = str(k)
                cand_d[ks] = {
                    mk: _paired_summary(
                        [grows[c]["slices"][skey]["track2"][wkey]["arms"][cand][ks][mk] for c in cids],
                        [grows[c]["slices"][skey]["track2"][wkey]["arms"]["C5-A0"][ks][mk] for c in cids],
                        lower_better=True,
                    )
                    for mk in ("online_r_real", "gap30_r_real")
                }
            win_d[f"{cand}_minus_C5-A0"] = cand_d
        out[wkey] = win_d

    a1_chosen = [grows[c]["slices"][skey]["track2"]["validation"]["A1"]["chosen"] for c in cids]
    a1_fallback = [bool(grows[c]["slices"][skey]["track2"]["validation"]["A1"]["fallback_triggered"]) for c in cids]
    he4_w_agree = [bool(grows[c]["slices"][skey]["track2"]["he4"]["he4_warmup_prefix"]["agree_A1"]) for c in cids]
    he4_m_agree = [bool(grows[c]["slices"][skey]["track2"]["he4"]["he4_epoch_mirror"]["agree_A1"]) for c in cids]
    stab_j = [float(grows[c]["slices"][skey]["track2"]["stability"]["stab_jaccard"]) for c in cids]
    stab_loo = [float(grows[c]["slices"][skey]["track2"]["stability"]["stab_jaccard_consensus_loo"]) for c in cids]
    stab_fd = [float(grows[c]["slices"][skey]["track2"]["stability"]["stab_firstdiff_median"]) for c in cids]

    return {
        "contrasts_vs_C5_A0": out,
        "a1_selection_summary": {
            "chosen_counts": {k: int(a1_chosen.count(k)) for k in sorted(set(a1_chosen))},
            "fallback_count": int(sum(a1_fallback)),
            "n_conditions": int(len(cids)),
        },
        "he4_agreement": {
            "he4_warmup_prefix_agree_A1_count": int(sum(he4_w_agree)),
            "he4_warmup_prefix_agree_A1_rate": float(np.mean(he4_w_agree)),
            "he4_epoch_mirror_agree_A1_count": int(sum(he4_m_agree)),
            "he4_epoch_mirror_agree_A1_rate": float(np.mean(he4_m_agree)),
        },
        "c1_stability": {
            "stab_jaccard_mean": float(np.mean(stab_j)),
            "stab_jaccard_median": float(np.median(stab_j)),
            "stab_jaccard_min": float(np.min(stab_j)),
            "stab_jaccard_max": float(np.max(stab_j)),
            "stab_consensus_loo_mean": float(np.mean(stab_loo)),
            "stab_firstdiff_median_across_conds": float(np.median(stab_fd)),
        },
    }


def _summarize_hz4(grows: dict[str, Any], skey: str) -> dict[str, Any]:
    cids = list(e1c.CONDITIONS)
    n_pos_list = [int(grows[c]["slices"][skey]["n_pos"]) for c in cids]
    om_med_lit = [float(grows[c]["slices"][skey]["track2"]["weights"]["om_med_literal_38ch"]) for c in cids]
    om_med_used = [float(grows[c]["slices"][skey]["track2"]["weights"]["om_med"]) for c in cids]
    keff_b1 = [float(grows[c]["slices"][skey]["track2"]["k_eff"]["B1"]) for c in cids]
    keff_b2 = [float(grows[c]["slices"][skey]["track2"]["k_eff"]["B2"]) for c in cids]
    frac_gt0 = [float(grows[c]["slices"][skey]["track1"]["arms"]["A0"]["38"]["omega_diag_excess_frac_gt0"]) for c in cids]
    return {
        "per_condition": {
            c: {
                "condition_name": e1c.CONDITION_NAMES[c],
                "n_pos": int(grows[c]["slices"][skey]["n_pos"]),
                "om_med_literal_38ch": float(grows[c]["slices"][skey]["track2"]["weights"]["om_med_literal_38ch"]),
                "om_med_used": float(grows[c]["slices"][skey]["track2"]["weights"]["om_med"]),
                "om_med_source": str(grows[c]["slices"][skey]["track2"]["weights"]["om_med_source"]),
                "k_eff_B1": float(grows[c]["slices"][skey]["track2"]["k_eff"]["B1"]),
                "k_eff_B2": float(grows[c]["slices"][skey]["track2"]["k_eff"]["B2"]),
                "a0_k38_omega_diag_excess_frac_gt0": float(
                    grows[c]["slices"][skey]["track1"]["arms"]["A0"]["38"]["omega_diag_excess_frac_gt0"]
                ),
            }
            for c in cids
        },
        "n_pos_min_med_max": [int(min(n_pos_list)), float(np.median(n_pos_list)), int(max(n_pos_list))],
        "frac_om_med_literal_zero": float(np.mean([x == 0.0 for x in om_med_lit])),
        "om_med_literal_median": float(np.median(om_med_lit)),
        "om_med_used_median": float(np.median(om_med_used)),
        "k_eff_B1_min_med_max": [float(min(keff_b1)), float(np.median(keff_b1)), float(max(keff_b1))],
        "k_eff_B2_min_med_max": [float(min(keff_b2)), float(np.median(keff_b2)), float(max(keff_b2))],
        "a0_k38_omega_diag_excess_frac_gt0_mean": float(np.mean(frac_gt0)),
    }


def run_score() -> dict[str, Any]:
    protocol = e1c.load_and_verify_protocol(e1c.PROTOCOL_PATH)
    e1c.check_json_no_nonfinite_tokens(e1c.RESULTS_PATH)
    e1c.check_json_no_nonfinite_tokens(e1c.VALIDATION_PATH)
    results = json.loads(e1c.RESULTS_PATH.read_text(encoding="utf-8"))
    validation = json.loads(e1c.VALIDATION_PATH.read_text(encoding="utf-8"))
    if not bool(validation.get("all_pass")):
        raise RuntimeError("Cannot score: validation.json does not have all_pass=true")

    summaries: dict[str, dict[str, Any]] = {}
    for gkey in e1c.GEOMETRY_ORDER:
        summaries[gkey] = {}
        grows = results["geometries"][gkey]
        for skey in e1c.SLICE_KEYS:
            summaries[gkey][skey] = {
                "HZ1_track1_a3_and_controls": _summarize_hz1(grows, skey),
                "HZ2_track2_b_downweighting": _summarize_hz2(grows, skey),
                "HZ3_track2_routing_and_stability": _summarize_hz3(grows, skey),
                "HZ4_mismatch_sparsity": _summarize_hz4(grows, skey),
            }

    score_out: dict[str, Any] = {
        "schema": e1c.SCHEMA_SCORE,
        "lane": protocol["lane"],
        "created_utc": e1c.utc_now_iso(),
        **e1c.GOVERNANCE_FLAGS,
        "protocol_sha256": e1c.sha256_file(e1c.PROTOCOL_PATH),
        "protocol_body_sha256": protocol["protocol_body_sha256"],
        "results_sha256": e1c.sha256_file(e1c.RESULTS_PATH),
        "validation_sha256": e1c.sha256_file(e1c.VALIDATION_PATH),
        "all_gates_pass": bool(validation["all_pass"]),
        "statistical_note": (
            "All 8 conditions originate from a single animal (zapbench-20240930, n_animals=1); "
            "Wilcoxon p-values are descriptive only due to within-animal cross-condition dependence. "
            "Failure to reproduce any Z-MAP rule bounds cross-modality/cross-regime extrapolation "
            "and never negates Z-MAP C1/C5/E2 findings."
        ),
        "headline_key": "primary.primary_b180_m16",
        "summaries": summaries,
    }
    c5m.assert_all_finite(score_out)
    ssha = e1c.write_json_strict(e1c.SCORE_PATH, score_out)
    print(f"score all_gates_pass={score_out['all_gates_pass']} sha256={ssha}")

    hl = summaries["primary"]["primary_b180_m16"]
    a3_38 = hl["HZ1_track1_a3_and_controls"]["contrasts_vs_A0"]["A3"]["k38"]["online_r_real"]
    a3_24 = hl["HZ1_track1_a3_and_controls"]["contrasts_vs_A0"]["A3"]["k24"]["online_r_real"]
    uc_a0 = hl["HZ1_track1_a3_and_controls"]["ucurve_k38_minus_k24_online_r_real"]["A0"]
    uc_a3 = hl["HZ1_track1_a3_and_controls"]["ucurve_k38_minus_k24_online_r_real"]["A3"]
    b1_p = hl["HZ2_track2_b_downweighting"]["all_8_conditions"]["primary"]["C5-B1_minus_C5-B0"]["online_r_real"]
    b1_t = hl["HZ2_track2_b_downweighting"]["all_8_conditions"]["tail"]["C5-B1_minus_C5-B0"]["online_r_real"]
    b1_p_pos = hl["HZ2_track2_b_downweighting"]["n_pos_gt_0_conditions"]["primary"]["C5-B1_minus_C5-B0"]["online_r_real"]
    b1_t_pos = hl["HZ2_track2_b_downweighting"]["n_pos_gt_0_conditions"]["tail"]["C5-B1_minus_C5-B0"]["online_r_real"]
    hz3 = hl["HZ3_track2_routing_and_stability"]
    hz4 = hl["HZ4_mismatch_sparsity"]
    print(f"  [primary/b180] HZ1 A3-A0 k38={a3_38['mean_diff_a_minus_b']:.6f} ({a3_38['n_improve']}/8 imp) k24={a3_24['mean_diff_a_minus_b']:.6f} ({a3_24['n_improve']}/8 imp)")
    print(f"  [primary/b180] HZ1 U-curve A0(38-24)={uc_a0['mean_diff_a_minus_b']:.6f} A3(38-24)={uc_a3['mean_diff_a_minus_b']:.6f}")
    print(f"  [primary/b180] HZ2 B1-B0 all8 pri={b1_p['mean_diff_a_minus_b']:.6f} ({b1_p['n_improve']}/{b1_p['n_units']}, ties={b1_p['n_ties']}) tail={b1_t['mean_diff_a_minus_b']:.6f} ({b1_t['n_improve']}/{b1_t['n_units']}, ties={b1_t['n_ties']})")
    print(f"  [primary/b180] HZ2 B1-B0 pos  pri={b1_p_pos['mean_diff_a_minus_b']} ({b1_p_pos['n_improve']}/{b1_p_pos['n_units']}, ties={b1_p_pos['n_ties']}) tail={b1_t_pos['mean_diff_a_minus_b']} ({b1_t_pos['n_improve']}/{b1_t_pos['n_units']}, ties={b1_t_pos['n_ties']})")
    print(f"  [primary/b180] HZ3 HE4 warmup_agree={hz3['he4_agreement']['he4_warmup_prefix_agree_A1_count']}/8 mirror_agree={hz3['he4_agreement']['he4_epoch_mirror_agree_A1_count']}/8 stab_jaccard_mean={hz3['c1_stability']['stab_jaccard_mean']:.4f}")
    print(f"  [primary/b180] HZ4 n_pos={hz4['n_pos_min_med_max']} om_med_lit_zero_frac={hz4['frac_om_med_literal_zero']:.3f} k_eff_B1={hz4['k_eff_B1_min_med_max']}")
    return score_out


def main() -> int:
    run_score()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
