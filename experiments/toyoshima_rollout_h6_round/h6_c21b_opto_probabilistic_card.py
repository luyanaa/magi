"""C21b: Causal 9D probabilistic calibration closure for C21 target-aware optogenetic driver on RawRandi (clean14 & top26)."""
from __future__ import annotations

import argparse
import csv
import gc
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import wilcoxon

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_c2_late_target_baseline_card as h6_c2
import h6_c11b_surprise_prior_blind_card as h6_c11b
import h6_c15_long_cohort_batch1_card as h6_c15
import h6_c17_linear_slow_fast_card as h6_c17
import h6_c18_anchor_observer_card as h6_c18
import h6_c20_probabilistic_and_event_locked_card as h6_c20
import h6_c21_target_aware_opto_card as h6_c21


OUTPUT_DIR = ROUND_DIR / "c21_fold2_results"
INDEX_PATH = OUTPUT_DIR / "c21b_opto_probabilistic_results.json"
WINDOWS_9D: dict[str, tuple[int, int]] = {
    "W_46": (9, 18),   # steps 4, 5, 6 (20-30s, exact C20 primary window)
    "W_24": (3, 12),   # steps 2, 3, 4 (10-20s, optogenetic evoked peak window)
}
ARMS = (
    "NoDriver_StaticCov",
    "NoDriver_OnlineScale",
    "ScalarPulse_OnlineScale",
    "IsoKernel_StaticCov",
    "IsoKernel_OnlineScale",
    "Shuffled_OnlineScale",
)


def frozen_protocol_descriptor() -> dict[str, Any]:
    spec = {
        "schema": "omp.toyoshima.rollout_h6_c21b_opto_probabilistic.v1",
        "purpose": "Close out C21 target-aware optogenetic kernel under exact C20 strictly causal 9D Gaussian probabilistic calibration (NLL, paired Energy Score, marginal cov50/80/90, width90) on both full test set and pulse_onset_1H_kept_target stratum.",
        "cohorts": ["randi_clean14", "randi_top26"],
        "fold": 2,
        "windows_9d": {k: list(v) for k, v in WINDOWS_9D.items()},
        "arms": list(ARMS),
        "prob_engine": "exact reuse of h6_c20 fit_base_cov_and_temp + compute_causal_online_scale_stream (v+6H<=u)",
        "source_c21_schema": "omp.toyoshima.rollout_h6_c21_target_aware_opto.v2",
    }
    return {"spec": spec, "protocol_sha256": h6_core.canonical_sha256(spec)}


def score_probabilistic_subset(
    *,
    pred_9d: np.ndarray,
    tgt_9d: np.ndarray,
    chol_sigma0: np.ndarray,
    scale_u: np.ndarray,
    cids: np.ndarray,
    cycle_range: Sequence[int],
    onset_mask: np.ndarray,
    seed_key: str,
    draws_per_block: int = h6_c20.ES_DRAWS_PER_BLOCK,
) -> dict[str, Any]:
    """Compute exact C20 cycle-equal 9D probabilistic metrics plus pulse-onset stratum metrics."""
    full_res = h6_c20.score_probabilistic_w46(
        pred_9d=pred_9d,
        tgt_9d=tgt_9d,
        chol_sigma0=chol_sigma0,
        scale_u=scale_u,
        cids=cids,
        cycle_range=cycle_range,
        seed_key=seed_key,
        jump_mask=onset_mask,
        draws_per_block=draws_per_block,
    )
    # Extract onset width90 explicitly (jump_vs_calm in C20 already has jump_nll, jump_es, jump_cov90, jump_mse)
    m = np.asarray(onset_mask, dtype=bool)
    diag_0 = np.sum(chol_sigma0 * chol_sigma0, axis=1)
    sd_uj = np.sqrt(np.asarray(scale_u, dtype=np.float64)[:, None] * diag_0[None, :])
    width90_pts = np.mean(2.0 * h6_c20.Z_90 * sd_uj, axis=1)
    onset_block = {}
    if np.any(m) and "jump_vs_calm" in full_res:
        jc = full_res["jump_vs_calm"]
        onset_block = {
            "n_origins": int(np.count_nonzero(m)),
            "nll_9d": float(jc["jump_nll"]),
            "es_9d": float(jc["jump_es"]),
            "cov90": float(jc["jump_cov90"]),
            "abs_cov90_err": abs(float(jc["jump_cov90"]) - 0.90),
            "width90": float(np.mean(width90_pts[m])),
            "mse": float(jc["jump_mse"]),
        }
    return {
        "cycle_equal": full_res["cycle_equal"],
        "onset_kept_target": onset_block,
        "ood_alignment": full_res["ood_alignment"],
    }


def _build_arm_streams(
    *,
    rec: Mapping[str, Any],
    t17: Mapping[str, Any],
    fin_fit: list[int],
    fin_cal: list[int],
    fin_tst: list[int],
    Hs: int,
    cf: int,
) -> dict[str, Any]:
    """Replay C17 frozen blend & causal PlainEWMA on fit_o6, cal_o6, stream_6h, tst_o."""
    edges = np.asarray(rec["edges"], dtype=np.int64)
    st = h6_c17._fit_chart_and_huber(rec, fin_fit, cf)
    x = np.asarray(st["x"], dtype=np.float64)
    coeff = t17["linear_coefficients"]
    sel = t17["selection"]
    alpha_fin = float(sel["alpha_final"])
    d_scale_fin = float(sel["d_scale_alpha_final"])
    kappa_fin = float(sel["kappa_prior_plain_ewma"])

    fit_u0 = max(int(edges[int(fin_fit[0])]), 2 * Hs)
    fit_u1 = int(edges[int(fin_fit[1])]) - 6 * Hs
    fit_o6 = np.arange(fit_u0, fit_u1, dtype=np.int64)
    cal_o6, cal_cids, _ = h6_c2.enumerate_guarded_origins(edges, fin_cal, future_offset=6 * Hs, min_origin=cf + Hs)
    tst_o, tst_cids, _ = h6_c11b.enumerate_common_8h_origins_step(edges, fin_tst, Hs)

    adapt_start = max(int(edges[int(fin_fit[1])]), 2 * Hs)
    stop_6h = min(int(np.max(tst_o)) - 6 * Hs + 1, x.shape[0] - 6 * Hs)
    stream_6h = np.arange(adapt_start, stop_6h, dtype=np.int64) if stop_6h > adapt_start else np.empty(0, dtype=np.int64)
    all_eval = np.unique(np.concatenate((fit_o6, cal_o6, stream_6h, tst_o)))

    raw_all = h6_c18._roll_macro(branch=coeff["raw"], state=x, rec=rec, origins=all_eval, H_step=Hs, steps=6)
    s_all = h6_c18._roll_macro(branch=coeff["huber_s"], state=np.asarray(st["s"]), rec=rec, origins=all_eval, H_step=Hs, steps=6)
    o_all = h6_c18._huber_anchor_path(
        s0=np.asarray(st["s"])[all_eval], o0=np.asarray(st["o"])[all_eval],
        s_trajectory=s_all, threshold=np.asarray(st["huber"]["thr"]), alpha=float(st["huber"]["alpha"]), H_step=Hs,
    )
    hub_all = s_all + o_all
    froz_all = (1.0 - alpha_fin) * raw_all + alpha_fin * hub_all

    post_u = np.unique(np.concatenate((cal_o6, stream_6h, tst_o)))
    idx_s6 = np.searchsorted(all_eval, stream_6h)
    s0_46, s1_46 = h6_c11b.WINDOWS["W_46"]
    tgt_s6_46 = np.concatenate([x[stream_6h + j * Hs] for j in (4, 5, 6)], axis=1)
    e_raw_s6 = tgt_s6_46 - raw_all[idx_s6, s0_46:s1_46]
    e_hub_s6 = tgt_s6_46 - hub_all[idx_s6, s0_46:s1_46]
    idx_post = np.searchsorted(all_eval, post_u)
    res_post = {
        "pred_raw": raw_all[idx_post],
        "pred_hub": hub_all[idx_post],
        "stream_context": {
            "stream_origins": stream_6h,
            "e_raw_stream": e_raw_s6,
            "e_hub_stream": e_hub_s6,
            "err_raw_sq": np.sum(e_raw_s6 * e_raw_s6, axis=1),
            "err_hub_sq": np.sum(e_hub_s6 * e_hub_s6, axis=1),
            "err_cross": np.sum(e_raw_s6 * e_hub_s6, axis=1),
        },
    }
    pewma_post = np.asarray(
        h6_c18._dual_gate(
            residual=res_post, eval_origins=post_u, alpha_pre=alpha_fin,
            d_scale_alpha=d_scale_fin, kappa_prior=kappa_fin, cycle_frames=cf, H_step=Hs,
        )["pred_blend"],
        dtype=np.float64,
    )
    return {
        "st": st,
        "x": x,
        "fit_o6": fit_o6,
        "cal_o6": cal_o6,
        "cal_cids": cal_cids,
        "stream_6h": stream_6h,
        "tst_o": tst_o,
        "tst_cids": tst_cids,
        "froz_fit": froz_all[np.searchsorted(all_eval, fit_o6)],
        "pewma_cal": pewma_post[np.searchsorted(post_u, cal_o6)],
        "pewma_s6": pewma_post[np.searchsorted(post_u, stream_6h)],
        "pewma_tst": pewma_post[np.searchsorted(post_u, tst_o)],
    }


def _fit_c17_no_task(rec_no: Mapping[str, Any], fs: Mapping[str, Any], Hs: int, cf: int) -> dict[str, Any]:
    """Exact C17 symmetric linear fit for top26 records not in archived clean14_none."""
    edges = np.asarray(rec_no["edges"], dtype=np.int64)
    in_fit, in_cal, in_val = list(fs["inner"]["fit_cycles"]), list(fs["inner"]["calibration_cycles"]), list(fs["inner"]["validation_cycles"])
    fin_fit, fin_cal = list(fs["final"]["fit_cycles"]), list(fs["final"]["calibration_cycles"])
    min_o = cf + Hs
    in_s = h6_c17._fit_chart_and_huber(rec_no, in_fit, cf)
    in_r, er_s = h6_c17._select_branch_eta(branch_name="raw", state_arr=in_s["x"], state_key="x", state=in_s, rec=rec_no, fit_rng=in_fit, val_rng=in_val, H_step=Hs, cycle_frames=cf, min_origin=min_o)
    in_h, eh_s = h6_c17._select_branch_eta(branch_name="Huber", state_arr=in_s["s"], state_key="s", state=in_s, rec=rec_no, fit_rng=in_fit, val_rng=in_val, H_step=Hs, cycle_frames=cf, min_origin=min_o)
    in_p = h6_c17._select_inner_policies(rec=rec_no, in_state=in_s, in_raw=in_r, in_hub=in_h, in_fit=in_fit, in_cal=in_cal, in_val=in_val, H_step=Hs, cycle_frames=cf, min_origin=min_o)
    fin_s = h6_c17._fit_chart_and_huber(rec_no, fin_fit, cf)
    fo, _, fw = h6_c2.enumerate_guarded_origins(edges, fin_fit, future_offset=2 * Hs, min_origin=min_o)
    fd = h6_c11b.driver_features_step(np.asarray(rec_no["u_nom"]), fo, Hs, float(rec_no["first_frame"]), float(rec_no["half_period"]))
    fr = h6_c17._fit_linear_branch(fin_s["x"], fd, fo, fw, Hs, float(er_s["selected_eta"]))
    fh = h6_c17._fit_linear_branch(fin_s["s"], fd, fo, fw, Hs, float(eh_s["selected_eta"]))
    co, cc, _ = h6_c2.enumerate_guarded_origins(edges, fin_cal, future_offset=6 * Hs, min_origin=min_o)
    rc, hc = h6_c17._roll_pair(fr, fh, fin_s, rec_no, co, Hs, 6)
    af, _ = h6_c17._select_alpha(rc, hc, fin_s["x"], co, cc, fin_cal, Hs)
    dsf = h6_c17._fit_branch_disagreement_scale(fr, fh, fin_s, rec_no, fin_fit, Hs, min_o, af)
    return {
        "selection": {
            "eta_raw": er_s, "eta_huber_reconstructed_x": eh_s,
            "alpha_inner_cal": float(in_p["alpha_in_cal"]), "alpha_final": float(af),
            "d_scale_alpha_final": float(dsf), "kappa_prior_plain_ewma": float(in_p["gate_cfg"]["kappa_prior"]),
        },
        "linear_coefficients": {
            "raw": {"A_current": fr["A"], "B_lag": fr["B"], "G_driver": fr["G"], "intercept": fr["b"]},
            "huber_s": {"A_current": fh["A"], "B_lag": fh["B"], "G_driver": fh["G"], "intercept": fh["b"]},
        },
    }


def _summarize_cohort(tasks: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_records": len(tasks), "windows": {}}
    pairs = (
        ("IsoKernel_OnlineScale", "NoDriver_OnlineScale"),
        ("IsoKernel_OnlineScale", "ScalarPulse_OnlineScale"),
        ("IsoKernel_OnlineScale", "Shuffled_OnlineScale"),
        ("IsoKernel_OnlineScale", "IsoKernel_StaticCov"),
        ("NoDriver_OnlineScale", "NoDriver_StaticCov"),
        ("ScalarPulse_OnlineScale", "NoDriver_OnlineScale"),
        ("Shuffled_OnlineScale", "NoDriver_OnlineScale"),
    )
    for wname in WINDOWS_9D:
        w_sum: dict[str, Any] = {"arm_means": {}, "contrasts": {}}
        for scope in ("cycle_equal", "onset_kept_target"):
            w_sum["arm_means"][scope] = {}
            for arm in ARMS:
                vals = [t["windows"][wname][arm][scope] for t in tasks.values() if t["windows"][wname][arm][scope]]
                w_sum["arm_means"][scope][arm] = {
                    m: float(np.mean([v[m] for v in vals]))
                    for m in ("nll_9d", "es_9d", "cov90", "abs_cov90_err", "width90", "mse")
                }
            w_sum["contrasts"][scope] = {}
            for lhs, rhs in pairs:
                row_c: dict[str, Any] = {}
                for m in ("nll_9d", "es_9d", "width90", "mse", "abs_cov90_err"):
                    dl = np.asarray([t["windows"][wname][lhs][scope][m] - t["windows"][wname][rhs][scope][m] for t in tasks.values()])
                    bs = np.asarray([t["windows"][wname][rhs][scope][m] for t in tasks.values()])
                    nz = dl[np.abs(dl) > 1e-10]
                    pval = float(wilcoxon(nz).pvalue) if nz.size > 0 else 1.0
                    row_c[m] = {
                        "mean_delta": float(np.mean(dl)),
                        "med_delta": float(np.median(dl)),
                        "mean_rel_pct": float(100.0 * np.mean(dl / np.maximum(np.abs(bs), 1e-12))),
                        "wins": int(np.count_nonzero(dl < -1e-10)),
                        "ties": int(np.count_nonzero(np.abs(dl) <= 1e-10)),
                        "losses": int(np.count_nonzero(dl > 1e-10)),
                        "wilcoxon_p": pval,
                    }
                w_sum["contrasts"][scope][f"{lhs}__minus__{rhs}"] = row_c
        out["windows"][wname] = w_sum
    return out


def _run_cohort(cohort_name: str) -> dict[str, Any]:
    c21_payload = h6_core.strict_json_load(OUTPUT_DIR / f"c21_{cohort_name}.json")
    _, c17_vp, _, _, _ = h6_c18._load_c17_sources("randi_top26_valid_pulse")
    c17_no = h6_c18._load_c17_sources("randi_clean14_none")[1] if cohort_name == "randi_clean14" else None
    record_ids = h6_c17._sort_ids([str(t["record_id"]) for t in c21_payload["tasks"].values()])

    with (h6_c15.RANDI_LADDER_ROOT / "manifest.csv").open("r", encoding="utf-8", newline="") as f:
        m_rows = {str(r["source_recording_id"]): r for r in csv.DictReader(f)}

    tasks: dict[str, Any] = {}
    for rid in record_ids:
        key = f"{rid}_fold_2"
        c21_t = c21_payload["tasks"][key]
        row = m_rows[rid]
        gp = Path(row["source_path"])
        if not gp.is_file():
            gp = h6_c15.EXPORTED_RANDI_DIR / f"{rid}_gcamp.txt"
        raw = np.loadtxt(gp, dtype=np.float64)
        st_p, ss_p = gp.with_name(f"{rid}_stim_neurons.txt"), gp.with_name(f"{rid}_stim_volume_i.txt")
        targets = np.atleast_1d(np.loadtxt(st_p, dtype=np.int64)) if st_p.is_file() else np.empty(0, dtype=np.int64)
        starts = np.atleast_1d(np.loadtxt(ss_p, dtype=np.int64)) if ss_p.is_file() else np.empty(0, dtype=np.int64)
        rate_hz = float(row["rate_hz"])

        rec_vp = h6_c15.build_causal_raw_randi_record(raw_gcamp=raw, stim_targets=targets, stim_starts=starts, sample_id=rid, rate_hz=rate_hz, opto_mode="valid_pulse")
        rec_no = h6_c15.build_causal_raw_randi_record(raw_gcamp=raw, stim_targets=targets, stim_starts=starts, sample_id=rid, rate_hz=rate_hz, opto_mode="none")
        Hs, cf, edges = int(rec_vp["H_step"]), int(rec_vp["cycle_frames"]), np.asarray(rec_vp["edges"], dtype=np.int64)

        prefix = raw[: int(edges[6])]
        pvalid = np.isfinite(prefix) & (prefix >= h6_c15.RANDI_VALID_MIN) & (prefix <= h6_c15.RANDI_VALID_MAX)
        kept_mask = pvalid.all(axis=0) & (np.std(np.where(pvalid, prefix, 0.0), axis=0) > 1e-6)
        raw_to_kept = {int(orig_c): idx for idx, orig_c in enumerate(np.flatnonzero(kept_mask).tolist())}

        fs = h6_c15.build_fold_spec(2, int(rec_vp["n_cycles"]))
        fin_fit, fin_cal, fin_tst = list(fs["final"]["fit_cycles"]), list(fs["final"]["calibration_cycles"]), list(fs["final"]["test_cycles"])

        t17_no = c17_no["tasks"][key] if (c17_no is not None and key in c17_no["tasks"]) else _fit_c17_no_task(rec_no, fs, Hs, cf)
        s_no = _build_arm_streams(rec=rec_no, t17=t17_no, fin_fit=fin_fit, fin_cal=fin_cal, fin_tst=fin_tst, Hs=Hs, cf=cf)
        s_vp = _build_arm_streams(rec=rec_vp, t17=c17_vp["tasks"][key], fin_fit=fin_fit, fin_cal=fin_cal, fin_tst=fin_tst, Hs=Hs, cf=cf)

        # Replay frozen C21 IsoKernel and ShuffledControl 18D adjustments on fit_o6, cal_o6, stream_6h, tst_o
        _, phi_real = h6_c21.build_target_pca3_streams(
            n_frames=s_no["x"].shape[0], stim_targets=targets, stim_starts=starts,
            raw_to_kept=raw_to_kept, chart=s_no["st"]["chart"], H_step=Hs, shuffle_seed=None,
        )
        shuf_seed = h6_core.derive_seed("C21-SHUF", rid, 2, 0, "iso", "perm") % (2**31 - 1)
        _, phi_shuf = h6_c21.build_target_pca3_streams(
            n_frames=s_no["x"].shape[0], stim_targets=targets, stim_starts=starts,
            raw_to_kept=raw_to_kept, chart=s_no["st"]["chart"], H_step=Hs, shuffle_seed=int(shuf_seed),
        )
        th_iso = np.asarray(c21_t["iso_meta"]["theta"], dtype=np.float64)
        th_shuf = np.asarray(c21_t["shuf_meta"]["theta"], dtype=np.float64)

        def _adj_dict(phi_arr: np.ndarray, theta: np.ndarray, active: bool) -> dict[str, np.ndarray]:
            if not active:
                return {
                    "fit": np.zeros_like(s_no["froz_fit"]),
                    "cal": np.zeros_like(s_no["pewma_cal"]),
                    "s6": np.zeros_like(s_no["pewma_s6"]),
                    "tst": np.zeros_like(s_no["pewma_tst"]),
                }
            return {
                "fit": h6_c21.predict_isotropic_pulse_kernel(phi_iso=phi_arr, origins=s_no["fit_o6"], theta=theta, H_step=Hs),
                "cal": h6_c21.predict_isotropic_pulse_kernel(phi_iso=phi_arr, origins=s_no["cal_o6"], theta=theta, H_step=Hs),
                "s6": h6_c21.predict_isotropic_pulse_kernel(phi_iso=phi_arr, origins=s_no["stream_6h"], theta=theta, H_step=Hs),
                "tst": h6_c21.predict_isotropic_pulse_kernel(phi_iso=phi_arr, origins=s_no["tst_o"], theta=theta, H_step=Hs),
            }

        adj_iso = _adj_dict(phi_real, th_iso, bool(c21_t["iso_meta"]["active"]))
        adj_shuf = _adj_dict(phi_shuf, th_shuf, bool(c21_t["shuf_meta"]["active"]))

        # Verify exact W_46 deterministic MSE parity with archived C21 JSON!
        x = s_no["x"]
        tgt_fit_18 = np.concatenate([x[s_no["fit_o6"] + (j + 1) * Hs] for j in range(6)], axis=1)
        tgt_cal_18 = np.concatenate([x[s_no["cal_o6"] + (j + 1) * Hs] for j in range(6)], axis=1)
        tgt_s6_18 = np.concatenate([x[s_no["stream_6h"] + (j + 1) * Hs] for j in range(6)], axis=1)
        tgt_tst_18 = np.concatenate([x[s_no["tst_o"] + (j + 1) * Hs] for j in range(6)], axis=1)

        kept_starts = np.asarray([int(st_i) for tg, st_i in zip(targets.tolist(), starts.tolist()) if int(tg) in raw_to_kept and 0 <= int(st_i) < raw.shape[0]], dtype=np.int64)
        onset_mask = np.array([bool(np.any((kept_starts >= o) & (kept_starts < o + Hs))) for o in s_no["tst_o"]], dtype=bool)
        ones_t = np.ones(s_no["tst_o"].size, dtype=np.float64)

        win_out: dict[str, Any] = {}
        temps_out: dict[str, Any] = {}
        for wname, (a0, a1) in WINDOWS_9D.items():
            # Build 4 distinct mean predictors on (fit, cal, stream_6h, tst)
            mean_specs = {
                "NoDriver": (s_no["froz_fit"][:, a0:a1], s_no["pewma_cal"][:, a0:a1], s_no["pewma_s6"][:, a0:a1], s_no["pewma_tst"][:, a0:a1]),
                "ScalarPulse": (s_vp["froz_fit"][:, a0:a1], s_vp["pewma_cal"][:, a0:a1], s_vp["pewma_s6"][:, a0:a1], s_vp["pewma_tst"][:, a0:a1]),
                "IsoKernel": (
                    s_no["froz_fit"][:, a0:a1] + adj_iso["fit"][:, a0:a1],
                    s_no["pewma_cal"][:, a0:a1] + adj_iso["cal"][:, a0:a1],
                    s_no["pewma_s6"][:, a0:a1] + adj_iso["s6"][:, a0:a1],
                    s_no["pewma_tst"][:, a0:a1] + adj_iso["tst"][:, a0:a1],
                ),
                "Shuffled": (
                    s_no["froz_fit"][:, a0:a1] + adj_shuf["fit"][:, a0:a1],
                    s_no["pewma_cal"][:, a0:a1] + adj_shuf["cal"][:, a0:a1],
                    s_no["pewma_s6"][:, a0:a1] + adj_shuf["s6"][:, a0:a1],
                    s_no["pewma_tst"][:, a0:a1] + adj_shuf["tst"][:, a0:a1],
                ),
            }
            cov_cache: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}
            temps_out[wname] = {}
            for mname, (pf, pc, ps6, _) in mean_specs.items():
                _, temp, L0 = h6_c20.fit_base_cov_and_temp(
                    e_fit=tgt_fit_18[:, a0:a1] - pf,
                    e_cal=tgt_cal_18[:, a0:a1] - pc,
                    cal_cids=s_no["cal_cids"],
                    cal_cycles=fin_cal,
                )
                s_online = h6_c20.compute_causal_online_scale_stream(
                    stream_origins=s_no["stream_6h"],
                    e_stream_9d=tgt_s6_18[:, a0:a1] - ps6,
                    chol_sigma0=L0,
                    eval_origins=s_no["tst_o"],
                    cycle_frames=cf,
                    H_step=Hs,
                )
                cov_cache[mname] = (temp, L0, s_online)
                temps_out[wname][mname] = float(temp)

            arm_cfgs = (
                ("NoDriver_StaticCov", "NoDriver", False),
                ("NoDriver_OnlineScale", "NoDriver", True),
                ("ScalarPulse_OnlineScale", "ScalarPulse", True),
                ("IsoKernel_StaticCov", "IsoKernel", False),
                ("IsoKernel_OnlineScale", "IsoKernel", True),
                ("Shuffled_OnlineScale", "Shuffled", True),
            )
            win_out[wname] = {}
            for arm_name, mname, use_online in arm_cfgs:
                _, L0, s_online = cov_cache[mname]
                win_out[wname][arm_name] = score_probabilistic_subset(
                    pred_9d=mean_specs[mname][3],
                    tgt_9d=tgt_tst_18[:, a0:a1],
                    chol_sigma0=L0,
                    scale_u=s_online if use_online else ones_t,
                    cids=s_no["tst_cids"],
                    cycle_range=fin_tst,
                    onset_mask=onset_mask,
                    seed_key=f"C21B:{cohort_name}:{rid}:{wname}",
                )
        # Exact parity guard against C21 W_46 deterministic trace_S_E
        c21_mse = float(c21_t["cycle_equal_W46"]["TargetPCA3_IsoKernel"]["trace_S_E"])
        c21b_mse = float(win_out["W_46"]["IsoKernel_OnlineScale"]["cycle_equal"]["mse"])
        assert abs(c21_mse - c21b_mse) < 1e-6, f"Parity mismatch on {rid}: C21={c21_mse} vs C21b={c21b_mse}"

        tasks[key] = {
            "record_id": rid,
            "iso_active": bool(c21_t["iso_meta"]["active"]),
            "shuf_active": bool(c21_t["shuf_meta"]["active"]),
            "temperatures": temps_out,
            "windows": win_out,
        }
        gc.collect()

    return {
        "schema": "omp.toyoshima.rollout_h6_c21b_opto_probabilistic_group.v1",
        "status": "complete",
        "cohort": cohort_name,
        "protocol_lock": frozen_protocol_descriptor(),
        "summary": _summarize_cohort(tasks),
        "tasks": tasks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", nargs="+", choices=("all", "randi_clean14", "randi_top26"), default=("all",))
    args = parser.parse_args()
    cohorts = ("randi_clean14", "randi_top26") if "all" in args.cohort else tuple(args.cohort)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    idx_groups: dict[str, Any] = {}
    for cid in cohorts:
        t0 = time.time()
        print(f"[C21b] running cohort={cid} ...", flush=True)
        payload = _run_cohort(cid)
        out_p = OUTPUT_DIR / f"c21b_prob_{cid}.json"
        h6_c18._write_json_atomic(out_p, payload)
        idx_groups[cid] = {
            "status": payload["status"],
            "output_path": str(out_p.relative_to(ROUND_DIR)),
            "sha256": h6_core.sha256_file(out_p),
            "summary": payload["summary"],
        }
        h6_c18._write_json_atomic(INDEX_PATH, {
            "schema": "omp.toyoshima.rollout_h6_c21b_opto_probabilistic_index.v1",
            "status": "complete" if set(idx_groups) == {"randi_clean14", "randi_top26"} else "partial",
            "protocol_lock": frozen_protocol_descriptor(),
            "cohorts": idx_groups,
        })
        print(f"[C21b] done cohort={cid} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
