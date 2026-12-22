"""Strict cohort-separated HM1-HM4 scoring & tables for ETGI v2 MCEG2 Stage 1A."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import etgi_v2_mceg2_common as CM2


def _mean_or_none(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return float(np.mean(clean)) if len(clean) == len(vals) and clean else None


def _med_or_none(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return float(np.median(clean)) if len(clean) == len(vals) and clean else None


def _extract_c1_point(aval: dict[str, Any], d: int, arm: str) -> dict[str, Any]:
    if d == 0:
        d0 = aval["d0_nb"]
        st = d0["stationary"]
        pp = d0["predictive_and_pit"]
        return {
            "nll1": float(d0["eval_nll"]),
            "nll8_seq": float(d0["h8_nll_mean_2048"]),
            "stat_cov0": st.get("cov_frob_rel_eval"),
            "stat_off": st.get("offdiag_cov_frob_rel_eval"),
            "lag1": st.get("lag_cov_frob_rel_eval", {}).get("1"),
            "lag2": st.get("lag_cov_frob_rel_eval", {}).get("2"),
            "lag4": st.get("lag_cov_frob_rel_eval", {}).get("4"),
            "lag8": st.get("lag_cov_frob_rel_eval", {}).get("8"),
            "acf1": st.get("lag_acf_mae_eval", {}).get("1"),
            "acf4": st.get("lag_acf_mae_eval", {}).get("4"),
            "pit_l1": float(pp["pit_hist10_l1"]),
            "pit_ks": float(pp["pit_ks_stat"]),
            "cond_z0": float(pp["cond_zero_rate_mae"]),
            "cond_t5": float(pp["cond_tail_mae"]["5"]),
            "cond_t10": float(pp["cond_tail_mae"]["10"]),
            "cond_t20": float(pp["cond_tail_mae"]["20"]),
            "stat_z0": float(st["stat_zero_rate_mae"]),
            "stat_t5": float(st["stat_tail_mae"]["5"]),
            "stat_t10": float(st["stat_tail_mae"]["10"]),
            "stat_t20": float(st["stat_tail_mae"]["20"]),
            "roll_cov": None,
            "roll_lag1": None,
            "roll_lag4": None,
            "max_K_jj": 0.0,
            "max_rse_50k": 0.0,
            "max_log10_n_req": -300.0,
            "eff_rank_pr": 0.0,
            "overflow": bool(st.get("overflow", False)),
        }
    w = aval["by_d"][str(d)][arm]["winner"]
    ev = w["eval"]
    st = ev["stationary"]
    pp = ev["predictive_and_pit"]
    rl = ev["rollout"]
    return {
        "nll1": float(ev["eval_nll"]),
        "nll8_seq": float(ev["h8_nll_mean_2048"]),
        "stat_cov0": st.get("cov_frob_rel_eval"),
        "stat_off": st.get("offdiag_cov_frob_rel_eval"),
        "lag1": st.get("lag_cov_frob_rel_eval", {}).get("1"),
        "lag2": st.get("lag_cov_frob_rel_eval", {}).get("2"),
        "lag4": st.get("lag_cov_frob_rel_eval", {}).get("4"),
        "lag8": st.get("lag_cov_frob_rel_eval", {}).get("8"),
        "acf1": st.get("lag_acf_mae_eval", {}).get("1"),
        "acf4": st.get("lag_acf_mae_eval", {}).get("4"),
        "pit_l1": float(pp["pit_hist10_l1"]),
        "pit_ks": float(pp["pit_ks_stat"]),
        "cond_z0": float(pp["cond_zero_rate_mae"]),
        "cond_t5": float(pp["cond_tail_mae"]["5"]),
        "cond_t10": float(pp["cond_tail_mae"]["10"]),
        "cond_t20": float(pp["cond_tail_mae"]["20"]),
        "stat_z0": float(st["stat_zero_rate_mae"]),
        "stat_t5": float(st["stat_tail_mae"]["5"]),
        "stat_t10": float(st["stat_tail_mae"]["10"]),
        "stat_t20": float(st["stat_tail_mae"]["20"]),
        "roll_cov": float(rl["cov_frob_rel_med"]),
        "roll_lag1": float(rl["lag_cov_frob_rel_med"]["1"]),
        "roll_lag4": float(rl["lag_cov_frob_rel_med"]["4"]),
        "max_K_jj": float(w["max_K_jj"]),
        "max_rse_50k": w["max_rse_50k"],
        "max_log10_n_req": float(st["max_log10_n_req_eps010"]),
        "eff_rank_pr": float(w["eff_rank_pr"]),
        "overflow": bool(st.get("overflow", False)),
    }


def _argmin_d(pts: dict[int, dict[str, Any]], key: str, dims: tuple[int, ...]) -> int:
    def _val(d: int) -> float:
        v = pts[d][key]
        return float("inf") if v is None else float(v)
    return int(min(dims, key=lambda d: (_val(d), d)))


def _summarize_hm1_hm2(cmap: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    animals = sorted(cmap.keys())
    n_an = len(animals)
    curves: dict[str, dict[str, Any]] = {}
    sep: dict[str, dict[str, Any]] = {}
    dstar_by_animal: dict[str, dict[str, dict[str, int]]] = {}

    for arm in CM2.ARMS:
        curves[arm] = {}
        dstar_by_animal[arm] = {}
        for d in CM2.ALL_DIMS_WITH_ZERO:
            ps = [_extract_c1_point(cmap[a], d, arm) for a in animals]
            rse_clean = [p["max_rse_50k"] for p in ps]
            curves[arm][str(d)] = {
                "nll1_mean": _mean_or_none([p["nll1"] for p in ps]),
                "nll8_seq_mean": _mean_or_none([p["nll8_seq"] for p in ps]),
                "stat_cov0_med": _med_or_none([p["stat_cov0"] for p in ps]),
                "stat_off_med": _med_or_none([p["stat_off"] for p in ps]),
                "lag1_med": _med_or_none([p["lag1"] for p in ps]),
                "lag2_med": _med_or_none([p["lag2"] for p in ps]),
                "lag4_med": _med_or_none([p["lag4"] for p in ps]),
                "lag8_med": _med_or_none([p["lag8"] for p in ps]),
                "acf1_med": _med_or_none([p["acf1"] for p in ps]),
                "acf4_med": _med_or_none([p["acf4"] for p in ps]),
                "pit_l1_mean": _mean_or_none([p["pit_l1"] for p in ps]),
                "pit_ks_mean": _mean_or_none([p["pit_ks"] for p in ps]),
                "cond_z0_mean": _mean_or_none([p["cond_z0"] for p in ps]),
                "cond_t5_mean": _mean_or_none([p["cond_t5"] for p in ps]),
                "cond_t10_mean": _mean_or_none([p["cond_t10"] for p in ps]),
                "cond_t20_mean": _mean_or_none([p["cond_t20"] for p in ps]),
                "stat_t5_mean": _mean_or_none([p["stat_t5"] for p in ps]),
                "stat_t10_mean": _mean_or_none([p["stat_t10"] for p in ps]),
                "roll_cov_med": (_med_or_none([p["roll_cov"] for p in ps]) if d > 0 else None),
                "roll_lag1_med": (_med_or_none([p["roll_lag1"] for p in ps]) if d > 0 else None),
                "roll_lag4_med": (_med_or_none([p["roll_lag4"] for p in ps]) if d > 0 else None),
                "max_K_jj": float(max(p["max_K_jj"] for p in ps)),
                "max_rse_50k": (float(max(rse_clean)) if all(v is not None for v in rse_clean) else None),
                "max_log10_n_req_eps010": float(max(p["max_log10_n_req"] for p in ps)),
                "pr_med": float(np.median([p["eff_rank_pr"] for p in ps])),
                "n_overflow": int(sum(1 for p in ps if p["overflow"])),
            }

        pairs = {
            "nll1_vs_stat0": 0,
            "nll1_vs_lag1": 0,
            "nll1_vs_lag4": 0,
            "nll1_vs_pit_l1": 0,
            "nll1_vs_cond_t10": 0,
            "nll1_vs_roll_cov": 0,
            "nll8_vs_stat0": 0,
            "nll8_vs_roll_cov": 0,
        }
        gap_nll1_stat0 = []
        gap_nll1_lag4 = []
        for a in animals:
            pts = {d: _extract_c1_point(cmap[a], d, arm) for d in CM2.ALL_DIMS_WITH_ZERO}
            dn1 = _argmin_d(pts, "nll1", CM2.ALL_DIMS_WITH_ZERO)
            dn8 = _argmin_d(pts, "nll8_seq", CM2.ALL_DIMS_WITH_ZERO)
            ds0 = _argmin_d(pts, "stat_cov0", CM2.ALL_DIMS_WITH_ZERO)
            dl1 = _argmin_d(pts, "lag1", CM2.ALL_DIMS_WITH_ZERO)
            dl4 = _argmin_d(pts, "lag4", CM2.ALL_DIMS_WITH_ZERO)
            dpl = _argmin_d(pts, "pit_l1", CM2.ALL_DIMS_WITH_ZERO)
            dt10 = _argmin_d(pts, "cond_t10", CM2.ALL_DIMS_WITH_ZERO)
            drc = _argmin_d(pts, "roll_cov", CM2.DIMS)
            dn1_pos = _argmin_d(pts, "nll1", CM2.DIMS)
            dn8_pos = _argmin_d(pts, "nll8_seq", CM2.DIMS)
            dstar_by_animal[arm][a] = {
                "nll1": dn1, "nll8": dn8, "stat0": ds0, "lag1": dl1,
                "lag4": dl4, "pit_l1": dpl, "cond_t10": dt10, "roll_cov_dpos": drc,
            }
            pairs["nll1_vs_stat0"] += int(dn1 != ds0)
            pairs["nll1_vs_lag1"] += int(dn1 != dl1)
            pairs["nll1_vs_lag4"] += int(dn1 != dl4)
            pairs["nll1_vs_pit_l1"] += int(dn1 != dpl)
            pairs["nll1_vs_cond_t10"] += int(dn1 != dt10)
            pairs["nll1_vs_roll_cov"] += int(dn1_pos != drc)
            pairs["nll8_vs_stat0"] += int(dn8 != ds0)
            pairs["nll8_vs_roll_cov"] += int(dn8_pos != drc)
            gap_nll1_stat0.append(abs(dn1 - ds0))
            gap_nll1_lag4.append(abs(dn1 - dl4))
        sep[arm] = {
            "n_animals": n_an,
            "counts": pairs,
            "mean_abs_d_gap_nll1_stat0": float(np.mean(gap_nll1_stat0)),
            "mean_abs_d_gap_nll1_lag4": float(np.mean(gap_nll1_lag4)),
        }

    # Aggregate-curve d* and spurious-complexity reduction vs M0_G5
    agg_dstar: dict[str, dict[str, int]] = {}
    for arm in CM2.ARMS:
        def _am(metric: str, ds: tuple[int, ...] = CM2.ALL_DIMS_WITH_ZERO) -> int:
            return int(min(ds, key=lambda d: (float("inf") if curves[arm][str(d)][metric] is None else float(curves[arm][str(d)][metric]), d)))
        agg_dstar[arm] = {
            "nll1": _am("nll1_mean"),
            "nll8_seq": _am("nll8_seq_mean"),
            "stat_cov0": _am("stat_cov0_med"),
            "lag1": _am("lag1_med"),
            "lag4": _am("lag4_med"),
            "pit_l1": _am("pit_l1_mean"),
            "cond_t10": _am("cond_t10_mean"),
            "roll_cov_dpos": _am("roll_cov_med", CM2.DIMS),
        }

    delta_pseudo = {
        arm: {
            "nll1_vs_stat0_count_diff": int(sep["M0_G5"]["counts"]["nll1_vs_stat0"] - sep[arm]["counts"]["nll1_vs_stat0"]),
            "nll1_vs_stat0_gap_diff": float(sep["M0_G5"]["mean_abs_d_gap_nll1_stat0"] - sep[arm]["mean_abs_d_gap_nll1_stat0"]),
            "nll1_vs_lag4_gap_diff": float(sep["M0_G5"]["mean_abs_d_gap_nll1_lag4"] - sep[arm]["mean_abs_d_gap_nll1_lag4"]),
        }
        for arm in CM2.ARMS if arm != "M0_G5"
    }

    # HM2 paired CRN contrasts vs M0_G5
    hm2: dict[str, Any] = {}
    check_keys = ("nll1", "nll8_seq", "stat_cov0", "lag1", "lag2", "lag4", "lag8", "pit_l1", "pit_ks", "cond_z0", "cond_t5", "cond_t10", "cond_t20", "stat_t5", "stat_t10", "roll_cov")
    for arm in CM2.ARMS:
        if arm == "M0_G5":
            continue
        hm2[f"{arm}_minus_M0_G5"] = {}
        for d in CM2.DIMS:
            d_out: dict[str, Any] = {}
            for mk in check_keys:
                diffs = []
                for a in animals:
                    pa = _extract_c1_point(cmap[a], d, arm)[mk]
                    pb = _extract_c1_point(cmap[a], d, "M0_G5")[mk]
                    if pa is not None and pb is not None:
                        diffs.append(float(pa) - float(pb))
                if len(diffs) == n_an:
                    da = np.asarray(diffs, dtype=np.float64)
                    d_out[mk] = {
                        "mean_diff": float(np.mean(da)),
                        "median_diff": float(np.median(da)),
                        "n_improve": int(np.sum(da < 0.0)),
                        "n_worse": int(np.sum(da > 0.0)),
                        "n_units": n_an,
                    }
                else:
                    d_out[mk] = None
            hm2[f"{arm}_minus_M0_G5"][str(d)] = d_out

    hm1 = {
        "n_animals": n_an,
        "curves": curves,
        "aggregate_dstar": agg_dstar,
        "per_animal_separation": sep,
        "delta_pseudo_vs_M0": delta_pseudo,
        "per_animal_dstar": dstar_by_animal,
    }
    return hm1, hm2


def _summarize_hm3(c1_map: dict[str, Any], c3_map: dict[str, Any]) -> dict[str, Any]:
    animals = sorted(c1_map.keys())
    out: dict[str, Any] = {}
    for arm in CM2.C3_ARMS:
        out[arm] = {}
        for d in CM2.DIMS:
            ds = str(d)
            m8_n1, o8_n1, o16_n1 = [], [], []
            m8_h8, o8_h8, o16_h8 = [], [], []
            m8_pl1, o8_pl1, o16_pl1 = [], [], []
            for a in animals:
                e8 = c1_map[a]["by_d"][ds][arm]["winner"]["eval"]
                e16 = c3_map[a]["by_d"][ds][arm]["winner"]["eval"]
                eo8 = e16["m16_obs8_to_t8"]
                eo16 = e16["m16_obs16_to_t8"]
                m8_n1.append(float(e8["eval_nll"]))
                o8_n1.append(float(eo8["eval_nll"]))
                o16_n1.append(float(eo16["t8_nll1_mean_2048"]))
                m8_h8.append(float(e8["h8_nll_mean_2048"]))
                o8_h8.append(float(eo8["h8_nll_mean_2048"]))
                o16_h8.append(float(eo16["t8_h8_seq_mean_2048"]))
                m8_pl1.append(float(e8["predictive_and_pit"]["pit_hist10_l1"]))
                o8_pl1.append(float(eo8["predictive_and_pit"]["pit_hist10_l1"]))
                o16_pl1.append(float(eo16["t8_pit_hist10_l1"]))

            def _pair(x: list[float], y: list[float]) -> dict[str, Any]:
                df = np.asarray(x) - np.asarray(y)
                return {
                    "mean_diff": float(np.mean(df)),
                    "median_diff": float(np.median(df)),
                    "n_improve": int(np.sum(df < 0.0)),
                    "n_worse": int(np.sum(df > 0.0)),
                    "n_units": len(df),
                }

            out[arm][ds] = {
                "means": {
                    "M8_nll1": float(np.mean(m8_n1)),
                    "M16_obs8_nll1": float(np.mean(o8_n1)),
                    "M16_obs16_nll1": float(np.mean(o16_n1)),
                    "M8_h8_seq": float(np.mean(m8_h8)),
                    "M16_obs8_h8_seq": float(np.mean(o8_h8)),
                    "M16_obs16_h8_seq": float(np.mean(o16_h8)),
                    "M8_pit_l1": float(np.mean(m8_pl1)),
                    "M16_obs8_pit_l1": float(np.mean(o8_pl1)),
                    "M16_obs16_pit_l1": float(np.mean(o16_pl1)),
                },
                "rep_gain_M16obs8_minus_M8": {"nll1": _pair(o8_n1, m8_n1), "h8_seq": _pair(o8_h8, m8_h8), "pit_l1": _pair(o8_pl1, m8_pl1)},
                "online_gain_M16obs16_minus_M16obs8": {"nll1": _pair(o16_n1, o8_n1), "h8_seq": _pair(o16_h8, o8_h8), "pit_l1": _pair(o16_pl1, o8_pl1)},
                "total_gain_M16obs16_minus_M8": {"nll1": _pair(o16_n1, m8_n1), "h8_seq": _pair(o16_h8, m8_h8), "pit_l1": _pair(o16_pl1, m8_pl1)},
            }
    return out


def _summarize_hm4(c4_map: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in sorted(c4_map.keys()):
        c = c4_map[key]
        out[key] = {
            "regime": c["regime"],
            "d": int(c["d"]),
            "T": int(c["T"]),
            "max_K_jj_true": float(c["max_K_jj_true"]),
            "arms": {arm: c["by_arm"][arm]["recovery"] for arm in CM2.ARMS},
        }
    return out


def main() -> int:
    pctx = CM2.check_protocol()
    val = CM2.load_json(CM2.VALIDATION_PATH)
    if not bool(val.get("all_pass")):
        raise RuntimeError("Cannot score: validation.json does not have all_pass=true")
    res = CM2.load_json(CM2.RESULT_PATH)

    hm1_ext, hm2_ext = _summarize_hm1_hm2(res["c1_ext6"])
    hm1_dev, hm2_dev = _summarize_hm1_hm2(res["c1_dev7"])
    hm3_ext = _summarize_hm3(res["c1_ext6"], res["c3_m16_ext6"])
    hm3_dev = _summarize_hm3(res["c1_dev7"], res["c3_m16_dev7"])
    hm4 = _summarize_hm4(res["c4_synth"])

    hdr = CM2.artifact_header(CM2.SCHEMA_SCORE, proto_ctx=pctx)
    score_out = {
        **hdr,
        "results_sha256": CM2.sha_file(CM2.RESULT_PATH),
        "validation_sha256": CM2.sha_file(CM2.VALIDATION_PATH),
        "all_gates_pass": bool(val["all_pass"]),
        "gates": val["gates"],
        "tables_strictly_separated": True,
        "HM1_clean_complexity_scaling": {"ext6": hm1_ext, "dev7": hm1_dev},
        "HM2_full_spectrum_noninferiority": {"ext6": hm2_ext, "dev7": hm2_dev},
        "HM3_m8_m16_common_t8": {"ext6": hm3_ext, "dev7": hm3_dev},
        "HM4_synthetic_recovery_4starts": hm4,
        "all_finite": True,
    }
    CM2.write_json_strict_atomic(CM2.SCORE_PATH, score_out)
    print(f"score all_gates_pass={score_out['all_gates_pass']} sha256={CM2.sha_file(CM2.SCORE_PATH)}")
    for coh, h1 in (("ext6", hm1_ext), ("dev7", hm1_dev)):
        print(f"  [{coh}] aggregate d*:")
        for arm in CM2.ARMS:
            ad = h1["aggregate_dstar"][arm]
            sp = h1["per_animal_separation"][arm]["counts"]
            print(
                f"    {arm:16s}: nll1={ad['nll1']} nll8={ad['nll8_seq']} stat0={ad['stat_cov0']} "
                f"lag1={ad['lag1']} lag4={ad['lag4']} pit={ad['pit_l1']} roll={ad['roll_cov_dpos']} "
                f"| sep(n1!=s0)={sp['nll1_vs_stat0']}/{h1['n_animals']} sep(n1!=l4)={sp['nll1_vs_lag4']}/{h1['n_animals']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
