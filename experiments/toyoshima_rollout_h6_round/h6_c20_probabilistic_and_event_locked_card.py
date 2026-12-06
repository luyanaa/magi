"""C20: Strictly causal W46 probabilistic calibration (9D NLL, Energy Score, cov50/80/90) + event-locked analysis."""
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
from scipy.stats import spearmanr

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
import h6_c18b_matured_bias_tracker_card as h6_c18b


OUTPUT_DIR = ROUND_DIR / "c20_fold2_results"
PROB_INDEX_PATH = OUTPUT_DIR / "c20_probabilistic_calibration_results.json"
EVENT_PATH = OUTPUT_DIR / "c20_event_locked_randi_results.json"
GROUPS = h6_c18.GROUPS
TEMP_GRID = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)
TAU_VAR_CYCLES = 2.0
KAPPA_VAR_CYCLES = 1.0
Q_CLIP_LOW = 0.05
Q_CLIP_HIGH = 25.0
ES_DRAWS_PER_BLOCK = 128
Z_50 = 0.6744897501960817
Z_80 = 1.2815515655446004
Z_90 = 1.6448536269514722
PROB_ARMS = (
    "Raw_StaticCov",
    "FrozenBlend_StaticCov",
    "PlainEWMA_StaticCov",
    "PlainEWMA_OnlineScale",
    "Bias6H_OnlineScale",
)


def frozen_protocol_descriptor() -> dict[str, Any]:
    spec = {
        "schema": "omp.toyoshima.rollout_h6_c20_probabilistic_and_event_locked.v1",
        "part_a_probabilistic": {
            "target": "9D W46 trajectory (steps 4, 5, 6 in fit-only whitened PCA3 coordinates)",
            "arms": list(PROB_ARMS),
            "base_cov": "fit-only 9x9 cycle-weighted residual covariance + 1e-4*I SPD floor",
            "temperature_cal": "final.cal cycle-equal 9D Gaussian NLL minimization over TEMP_GRID",
            "temp_grid": list(TEMP_GRID),
            "online_scale": {
                "signal": "matured 6H Mahalanobis q_v = clip((1/9) e_v^T Sigma_0^-1 e_v, 0.05, 25.0) for v+6H<=u",
                "ewma_tau_cycles": TAU_VAR_CYCLES,
                "shrinkage_kappa_cycles": KAPPA_VAR_CYCLES,
                "prior_scale": 1.0,
            },
            "proper_scores": ["NLL_9D", "ES_9D (H6 paired A/B M=128 independent draws)", "cov50/80/90", "width90"],
            "ood_diagnostics": ["spearman(s_u, ||e_u||^2)", "top20_over_bot20_err_ratio", "top15pct_jump_event_NLL_cov90"],
        },
        "part_b_event_locked": {
            "cohort": "RawRandi clean14 (n=14) replaying archived C17 Fold-2 valid_pulse vs none models on shared support",
            "horizons": "stepwise j=1..6 (5s..30s) and W_46",
            "strata": ["all", "pulse_onset_1H", "pulse_onset_1H_kept_target", "pulse_active_W46", "quiet_1H"],
        },
        "fold": 2,
    }
    return {"spec": spec, "protocol_sha256": h6_core.canonical_sha256(spec)}


def fit_base_cov_and_temp(
    *,
    e_fit: np.ndarray,
    e_cal: np.ndarray,
    cal_cids: np.ndarray,
    cal_cycles: Sequence[int],
    temp_grid: Sequence[float] = TEMP_GRID,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Estimate fit-only 9x9 SPD residual covariance and final.cal NLL-optimal scalar temperature."""
    ef = np.asarray(e_fit, dtype=np.float64)
    ec = np.asarray(e_cal, dtype=np.float64)
    d = int(ef.shape[1])
    # Second-moment matrix around zero (captures both mean bias and covariance of residuals on fit)
    raw_cov = (ef.T @ ef) / max(int(ef.shape[0]), 1)
    raw_cov = 0.5 * (raw_cov + raw_cov.T) + 1e-4 * np.eye(d, dtype=np.float64)
    chol_base = np.linalg.cholesky(raw_cov)
    logdet_base = 2.0 * float(np.sum(np.log(np.diag(chol_base))))
    # Solve L z = ec.T -> quad_base = ||z||^2
    z_cal = solve_triangular(chol_base, ec.T, lower=True, check_finite=False)
    quad_cal = np.sum(z_cal * z_cal, axis=0)
    cids = np.asarray(cal_cids, dtype=np.int64)
    c0, c1 = int(cal_cycles[0]), int(cal_cycles[1])
    best = (math.inf, 1.0)
    const = d * math.log(2.0 * math.pi)
    for temp in temp_grid:
        t_val = float(temp)
        nll_pts = 0.5 * (const + logdet_base + d * math.log(t_val) + quad_cal / t_val)
        cyc_vals = [float(np.mean(nll_pts[cids == c])) for c in range(c0, c1) if np.any(cids == c)]
        mean_nll = float(np.mean(cyc_vals)) if cyc_vals else float(np.mean(nll_pts))
        if mean_nll < best[0] - 1e-12:
            best = (mean_nll, t_val)
    t_sel = float(best[1])
    sigma_0 = t_sel * raw_cov
    return sigma_0, t_sel, math.sqrt(t_sel) * chol_base


def compute_causal_online_scale_stream(
    *,
    stream_origins: np.ndarray,
    e_stream_9d: np.ndarray,
    chol_sigma0: np.ndarray,
    eval_origins: np.ndarray,
    cycle_frames: int,
    H_step: int,
    tau_var_cycles: float = TAU_VAR_CYCLES,
    kappa_var_cycles: float = KAPPA_VAR_CYCLES,
) -> np.ndarray:
    """Strictly causal variance scale s_u > 0 using ONLY matured 6H residuals (v + 6H <= u)."""
    st_o = np.asarray(stream_origins, dtype=np.int64)
    eval_u = np.asarray(eval_origins, dtype=np.int64)
    n_eval = int(eval_u.size)
    s_out = np.ones(n_eval, dtype=np.float64)
    if n_eval == 0 or st_o.size == 0:
        return s_out
    e_st = np.asarray(e_stream_9d, dtype=np.float64)
    d = int(e_st.shape[1])
    z_st = solve_triangular(chol_sigma0, e_st.T, lower=True, check_finite=False)
    q_st = np.clip(np.sum(z_st * z_st, axis=0) / float(d), Q_CLIP_LOW, Q_CLIP_HIGH)

    Hs = int(H_step)
    comp = st_o + 6 * Hs
    c_min, c_max = int(comp[0]), int(comp[-1])
    u_max = int(np.max(eval_u))
    comp_map = {int(comp[i]): i for i in range(comp.size)}
    eval_lookup: dict[int, list[int]] = {}
    for pos, u_val in enumerate(eval_u.tolist()):
        if int(u_val) >= c_min:
            eval_lookup.setdefault(int(u_val), []).append(pos)
    if not eval_lookup:
        return s_out

    rho = 0.5 ** (1.0 / (float(tau_var_cycles) * float(cycle_frames)))
    m_acc = 0.0
    q_acc = 0.0
    for tau in range(c_min, u_max + 1):
        if tau <= c_max and tau in comp_map:
            idx = comp_map[tau]
            m_acc = rho * m_acc + 1.0
            q_acc = rho * q_acc + float(q_st[idx])
        if tau in eval_lookup:
            if m_acc > 0.0:
                n_cyc = m_acc / float(cycle_frames)
                q_bar = q_acc / m_acc
                s_val = (n_cyc * q_bar + float(kappa_var_cycles) * 1.0) / (n_cyc + float(kappa_var_cycles))
            else:
                s_val = 1.0
            for pos in eval_lookup[tau]:
                s_out[pos] = s_val
    return s_out


def score_probabilistic_w46(
    *,
    pred_9d: np.ndarray,
    tgt_9d: np.ndarray,
    chol_sigma0: np.ndarray,
    scale_u: np.ndarray,
    cids: np.ndarray,
    cycle_range: Sequence[int],
    seed_key: str,
    jump_mask: np.ndarray | None = None,
    draws_per_block: int = ES_DRAWS_PER_BLOCK,
) -> dict[str, Any]:
    """Compute exact 9D Gaussian NLL, H6 paired Energy Score, marginal cov50/80/90, width90, and OOD alignment."""
    mu = np.asarray(pred_9d, dtype=np.float64)
    y = np.asarray(tgt_9d, dtype=np.float64)
    s_u = np.asarray(scale_u, dtype=np.float64).reshape(-1)
    n, d = mu.shape
    err = y - mu
    err_sq = np.sum(err * err, axis=1)

    logdet_0 = 2.0 * float(np.sum(np.log(np.diag(chol_sigma0))))
    z_err = solve_triangular(chol_sigma0, err.T, lower=True, check_finite=False)
    quad_0 = np.sum(z_err * z_err, axis=0)
    nll_pts = 0.5 * (d * math.log(2.0 * math.pi) + logdet_0 + d * np.log(s_u) + quad_0 / s_u)

    # Marginal Gaussian intervals: sd_{u,j} = sqrt(s_u * diag(Sigma_0)_j)
    diag_0 = np.sum(chol_sigma0 * chol_sigma0, axis=1)  # exact diag(L0 @ L0.T)
    sd_uj = np.sqrt(s_u[:, None] * diag_0[None, :])
    abs_z = np.abs(err) / np.maximum(sd_uj, 1e-12)
    cov50_pts = np.mean(abs_z <= Z_50, axis=1)
    cov80_pts = np.mean(abs_z <= Z_80, axis=1)
    cov90_pts = np.mean(abs_z <= Z_90, axis=1)
    width90_pts = np.mean(2.0 * Z_90 * sd_uj, axis=1)

    # Independent A/B draws for H6 exact paired Energy Score estimator (chunked for low memory)
    seed_a = h6_core.derive_seed("C20-PROB", seed_key, 2, 0, "es", "A")
    seed_b = h6_core.derive_seed("C20-PROB", seed_key, 2, 0, "es", "B")
    rng_a = np.random.default_rng(seed_a)
    rng_b = np.random.default_rng(seed_b)
    es_pts = np.empty(n, dtype=np.float64)
    mcse_pts = np.empty(n, dtype=np.float64)
    sqrt_s = np.sqrt(s_u)
    m_draws = int(draws_per_block)
    chunk = 256
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        bsz = end - start
        za = rng_a.standard_normal((bsz, m_draws, d))
        zb = rng_b.standard_normal((bsz, m_draws, d))
        da = (za @ chol_sigma0.T) * sqrt_s[start:end, None, None]
        db = (zb @ chol_sigma0.T) * sqrt_s[start:end, None, None]
        # ||mu + da - y|| = ||da - err||
        t1 = np.linalg.norm(da - err[start:end, None, :], axis=2)
        t2 = 0.5 * np.linalg.norm(da - db, axis=2)
        g = t1 - t2
        es_pts[start:end] = np.mean(g, axis=1)
        mcse_pts[start:end] = np.std(g, axis=1, ddof=1) / math.sqrt(m_draws)

    c0, c1 = int(cycle_range[0]), int(cycle_range[1])
    cids_a = np.asarray(cids, dtype=np.int64)
    cyc_rows = []
    for c in range(c0, c1):
        mask = cids_a == c
        if not np.any(mask):
            continue
        nc = int(np.count_nonzero(mask))
        cyc_rows.append({
            "mse": float(np.mean(err_sq[mask])),
            "nll": float(np.mean(nll_pts[mask])),
            "es": float(np.mean(es_pts[mask])),
            "es_mcse": float(math.sqrt(float(np.sum(mcse_pts[mask] ** 2))) / nc),
            "cov50": float(np.mean(cov50_pts[mask])),
            "cov80": float(np.mean(cov80_pts[mask])),
            "cov90": float(np.mean(cov90_pts[mask])),
            "width90": float(np.mean(width90_pts[mask])),
            "scale_mean": float(np.mean(s_u[mask])),
        })

    out: dict[str, Any] = {
        "cycle_equal": {
            "mse": float(np.mean([r["mse"] for r in cyc_rows])),
            "nll_9d": float(np.mean([r["nll"] for r in cyc_rows])),
            "es_9d": float(np.mean([r["es"] for r in cyc_rows])),
            "es_mcse": float(math.sqrt(sum(r["es_mcse"] ** 2 for r in cyc_rows)) / max(len(cyc_rows), 1)),
            "cov50": float(np.mean([r["cov50"] for r in cyc_rows])),
            "cov80": float(np.mean([r["cov80"] for r in cyc_rows])),
            "cov90": float(np.mean([r["cov90"] for r in cyc_rows])),
            "abs_cov90_err": abs(float(np.mean([r["cov90"] for r in cyc_rows])) - 0.90),
            "width90": float(np.mean([r["width90"] for r in cyc_rows])),
            "scale_mean": float(np.mean([r["scale_mean"] for r in cyc_rows])),
        }
    }
    # OOD uncertainty-error alignment (only meaningful when s_u varies!)
    if float(np.std(s_u)) > 1e-8:
        rho_sp = float(spearmanr(s_u, err_sq).statistic)
        q80, q20 = float(np.quantile(s_u, 0.80)), float(np.quantile(s_u, 0.20))
        top_err = float(np.mean(err_sq[s_u >= q80])) if np.any(s_u >= q80) else float(np.mean(err_sq))
        bot_err = float(np.mean(err_sq[s_u <= q20])) if np.any(s_u <= q20) else float(np.mean(err_sq))
        out["ood_alignment"] = {
            "spearman_s_vs_err2": rho_sp if math.isfinite(rho_sp) else 0.0,
            "top20_over_bot20_err_ratio": float(top_err / max(bot_err, 1e-12)),
            "scale_min": float(np.min(s_u)),
            "scale_max": float(np.max(s_u)),
        }
    else:
        out["ood_alignment"] = {"spearman_s_vs_err2": 0.0, "top20_over_bot20_err_ratio": 1.0, "scale_min": 1.0, "scale_max": 1.0}

    if jump_mask is not None and np.any(jump_mask) and np.any(~jump_mask):
        jm = np.asarray(jump_mask, dtype=bool)
        out["jump_vs_calm"] = {
            "jump_nll": float(np.mean(nll_pts[jm])),
            "jump_es": float(np.mean(es_pts[jm])),
            "jump_cov90": float(np.mean(cov90_pts[jm])),
            "jump_mse": float(np.mean(err_sq[jm])),
            "calm_nll": float(np.mean(nll_pts[~jm])),
            "calm_es": float(np.mean(es_pts[~jm])),
            "calm_cov90": float(np.mean(cov90_pts[~jm])),
            "calm_mse": float(np.mean(err_sq[~jm])),
        }
    return out


def _evaluate_prob_group(group_id: str) -> dict[str, Any]:
    _, c17_payload, _, _, _ = h6_c18._load_c17_sources(group_id)
    c18b_path = h6_c18b.OUTPUT_DIR / f"c18b_matured_bias_tracker_{group_id}.json"
    c18b_payload = h6_core.strict_json_load(c18b_path)
    record_ids = h6_c17._sort_ids([str(t["record_id"]) for t in c17_payload["tasks"].values() if int(t.get("fold", -1)) == 2])
    manifest_rows = h6_c17.h6_late.load_manifest_records() if group_id == h6_c17.TOY_GROUP_KEY else None
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json") if group_id == h6_c17.TOY_GROUP_KEY else None

    s0, s1 = h6_c11b.WINDOWS["W_46"]
    tasks: dict[str, Any] = {}
    for rid in record_ids:
        key = f"{rid}_fold_2"
        t17 = c17_payload["tasks"][key]
        t18b = c18b_payload["tasks"][key]
        if group_id == h6_c17.TOY_GROUP_KEY:
            rec, meta = h6_c17._load_toy_record(rid, manifest_rows, b1_proto)
            fs = h6_c17._toy_fold_spec(b1_proto, 2, int(rec["n_cycles"]))
            extra = {**meta, "unit_id": str(meta["animal_id"])}
        else:
            cfg = h6_c17.STAGEIII_GROUPS[group_id]
            rec = h6_c17._load_stage_record(group_id, rid, cfg)
            fs = h6_c15.build_fold_spec(2, int(rec["n_cycles"]))
            extra = {"unit_id": str(rid)}

        Hs = int(rec.get("H_step", h6_c11b.physical_step_frames(float(rec["rate_hz"]))))
        cf = int(rec.get("cycle_frames", h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))))
        edges = np.asarray(rec["edges"], dtype=np.int64)
        fin_fit = list(fs["final"]["fit_cycles"])
        fin_cal = list(fs["final"]["calibration_cycles"])
        fin_tst = list(fs["final"]["test_cycles"])

        st = h6_c17._fit_chart_and_huber(rec, fin_fit, cf)
        x = np.asarray(st["x"], dtype=np.float64)
        coeff = t17["linear_coefficients"]
        sel = t17["selection"]
        alpha_fin = float(sel["alpha_final"])
        d_scale_fin = float(sel["d_scale_alpha_final"])
        kappa_fin = float(sel["kappa_prior_plain_ewma"])

        # Build fit_o6, cal_o6, and test_origins
        fit_u0 = max(int(edges[int(fin_fit[0])]), 2 * Hs)
        fit_u1 = int(edges[int(fin_fit[1])]) - 6 * Hs
        fit_o6 = np.arange(fit_u0, fit_u1, dtype=np.int64)
        cal_o6, cal_cids, _ = h6_c2.enumerate_guarded_origins(edges, fin_cal, future_offset=6 * Hs, min_origin=cf + Hs)
        tst_o, tst_cids, _ = h6_c11b.enumerate_common_8h_origins_step(edges, fin_tst, Hs)

        # Roll raw and hub on fit_o6 + cal_o6 + stream_6h + tst_o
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

        # PlainEWMA on cal_o6 U stream_6h U tst_o (exact causal replay!)
        post_u = np.unique(np.concatenate((cal_o6, stream_6h, tst_o)))
        idx_p_s6 = np.searchsorted(all_eval, stream_6h)
        tgt_s6_9 = np.concatenate([x[stream_6h + j * Hs] for j in (4, 5, 6)], axis=1)
        e_raw_s6 = tgt_s6_9 - raw_all[idx_p_s6, s0:s1]
        e_hub_s6 = tgt_s6_9 - hub_all[idx_p_s6, s0:s1]
        idx_p_post = np.searchsorted(all_eval, post_u)
        res_post = {
            "pred_raw": raw_all[idx_p_post],
            "pred_hub": hub_all[idx_p_post],
            "stream_context": {
                "stream_origins": stream_6h,
                "e_raw_stream": e_raw_s6,
                "e_hub_stream": e_hub_s6,
                "err_raw_sq": np.sum(e_raw_s6 * e_raw_s6, axis=1),
                "err_hub_sq": np.sum(e_hub_s6 * e_hub_s6, axis=1),
                "err_cross": np.sum(e_raw_s6 * e_hub_s6, axis=1),
            },
        }
        dual_post = h6_c18._dual_gate(
            residual=res_post, eval_origins=post_u, alpha_pre=alpha_fin,
            d_scale_alpha=d_scale_fin, kappa_prior=kappa_fin, cycle_frames=cf, H_step=Hs,
        )
        pewma_post = np.asarray(dual_post["pred_blend"], dtype=np.float64)

        # Replay C18b Bias6H_Direct on cal_o6 U stream_6h U tst_o using saved C18b inner-selected hyperparams!
        b6_cfg = t18b["online_activity"]["Bias6H_Direct"]
        ctx_c18b = h6_c18b._build_base_and_tapes(
            rec=rec, state=st, raw_branch=coeff["raw"], hub_branch=coeff["huber_s"],
            fit_cycles=fin_fit, eval_origins=post_u, alpha_prior=alpha_fin,
            d_scale_alpha=d_scale_fin, kappa_prior=kappa_fin, cycle_frames=cf, H_step=Hs, steps=6,
        )
        out_b6 = h6_c18b._apply_gated_bias_tracker(
            ctx=ctx_c18b, mode="Bias6H_Direct",
            tau_bias_cycles=float(b6_cfg["tau_bias_cycles"]),
            gain=float(b6_cfg["gain"]),
            kappa_beta=float(b6_cfg["kappa_beta"]),
            cycle_frames=cf, H_step=Hs,
        )
        b6_post = np.asarray(out_b6["pred_blend"], dtype=np.float64)

        # Indices into all_eval and post_u
        i_fit = np.searchsorted(all_eval, fit_o6)
        i_cal_all = np.searchsorted(all_eval, cal_o6)
        i_tst_all = np.searchsorted(all_eval, tst_o)
        i_cal_post = np.searchsorted(post_u, cal_o6)
        i_s6_post = np.searchsorted(post_u, stream_6h)
        i_tst_post = np.searchsorted(post_u, tst_o)

        tgt_fit_9 = np.concatenate([x[fit_o6 + j * Hs] for j in (4, 5, 6)], axis=1)
        tgt_cal_9 = np.concatenate([x[cal_o6 + j * Hs] for j in (4, 5, 6)], axis=1)
        tgt_tst_9 = np.concatenate([x[tst_o + j * Hs] for j in (4, 5, 6)], axis=1)

        # Observation-defined top-15% jump events (||x[u+6H] - x[u]||_2) on test_origins
        disp_6h = np.linalg.norm(x[tst_o + 6 * Hs] - x[tst_o], axis=1)
        jump_mask = disp_6h >= float(np.quantile(disp_6h, 0.85))

        # Fit base covariances & temperatures strictly on fit_o6 / cal_o6
        _, t_raw, L_raw = fit_base_cov_and_temp(
            e_fit=tgt_fit_9 - raw_all[i_fit, s0:s1], e_cal=tgt_cal_9 - raw_all[i_cal_all, s0:s1],
            cal_cids=cal_cids, cal_cycles=fin_cal,
        )
        _, t_froz, L_froz = fit_base_cov_and_temp(
            e_fit=tgt_fit_9 - froz_all[i_fit, s0:s1], e_cal=tgt_cal_9 - froz_all[i_cal_all, s0:s1],
            cal_cids=cal_cids, cal_cycles=fin_cal,
        )
        # PlainEWMA & Bias6H share frozen blend fit-slice residuals (since online adaptation starts after fit!)
        _, t_pewma, L_pewma = fit_base_cov_and_temp(
            e_fit=tgt_fit_9 - froz_all[i_fit, s0:s1], e_cal=tgt_cal_9 - pewma_post[i_cal_post, s0:s1],
            cal_cids=cal_cids, cal_cycles=fin_cal,
        )
        _, t_b6, L_b6 = fit_base_cov_and_temp(
            e_fit=tgt_fit_9 - froz_all[i_fit, s0:s1], e_cal=tgt_cal_9 - b6_post[i_cal_post, s0:s1],
            cal_cids=cal_cids, cal_cycles=fin_cal,
        )

        ones_t = np.ones(tst_o.size, dtype=np.float64)
        s_pewma = compute_causal_online_scale_stream(
            stream_origins=stream_6h, e_stream_9d=tgt_s6_9 - pewma_post[i_s6_post, s0:s1],
            chol_sigma0=L_pewma, eval_origins=tst_o, cycle_frames=cf, H_step=Hs,
        )
        s_b6 = compute_causal_online_scale_stream(
            stream_origins=stream_6h, e_stream_9d=tgt_s6_9 - b6_post[i_s6_post, s0:s1],
            chol_sigma0=L_b6, eval_origins=tst_o, cycle_frames=cf, H_step=Hs,
        )

        arm_scores = {
            "Raw_StaticCov": score_probabilistic_w46(
                pred_9d=raw_all[i_tst_all, s0:s1], tgt_9d=tgt_tst_9, chol_sigma0=L_raw,
                scale_u=ones_t, cids=tst_cids, cycle_range=fin_tst, seed_key=f"{group_id}:{rid}:raw", jump_mask=jump_mask,
            ),
            "FrozenBlend_StaticCov": score_probabilistic_w46(
                pred_9d=froz_all[i_tst_all, s0:s1], tgt_9d=tgt_tst_9, chol_sigma0=L_froz,
                scale_u=ones_t, cids=tst_cids, cycle_range=fin_tst, seed_key=f"{group_id}:{rid}:froz", jump_mask=jump_mask,
            ),
            "PlainEWMA_StaticCov": score_probabilistic_w46(
                pred_9d=pewma_post[i_tst_post, s0:s1], tgt_9d=tgt_tst_9, chol_sigma0=L_pewma,
                scale_u=ones_t, cids=tst_cids, cycle_range=fin_tst, seed_key=f"{group_id}:{rid}:pewma_s", jump_mask=jump_mask,
            ),
            "PlainEWMA_OnlineScale": score_probabilistic_w46(
                pred_9d=pewma_post[i_tst_post, s0:s1], tgt_9d=tgt_tst_9, chol_sigma0=L_pewma,
                scale_u=s_pewma, cids=tst_cids, cycle_range=fin_tst, seed_key=f"{group_id}:{rid}:pewma_o", jump_mask=jump_mask,
            ),
            "Bias6H_OnlineScale": score_probabilistic_w46(
                pred_9d=b6_post[i_tst_post, s0:s1], tgt_9d=tgt_tst_9, chol_sigma0=L_b6,
                scale_u=s_b6, cids=tst_cids, cycle_range=fin_tst, seed_key=f"{group_id}:{rid}:b6_o", jump_mask=jump_mask,
            ),
        }
        tasks[key] = {
            "status": "ok",
            "record_id": rid,
            "group": group_id,
            "temperatures": {"raw": t_raw, "froz": t_froz, "pewma": t_pewma, "bias6h": t_b6},
            "arms": arm_scores,
            **extra,
        }
        del rec, st, raw_all, s_all, o_all, hub_all, froz_all, pewma_post, b6_post
        gc.collect()

    unit_key = "animal_id" if group_id == h6_c17.TOY_GROUP_KEY else "record_id"
    summary = _summarize_prob_subset(tasks, unit_key)
    if group_id == h6_c17.TOY_GROUP_KEY:
        summary["by_anesthesia"] = {
            lbl: _summarize_prob_subset({k: v for k, v in tasks.items() if int(v["anesthesia"]) == an}, "animal_id")
            for lbl, an in (("awake_anesthesia_0", 0), ("anesthesia_1", 1))
        }
    return {
        "schema": "omp.toyoshima.rollout_h6_c20_prob_group.v1",
        "status": "complete",
        "group": group_id,
        "protocol_lock": frozen_protocol_descriptor(),
        "summary": summary,
        "tasks": tasks,
    }


def _summarize_prob_subset(tasks: Mapping[str, Mapping[str, Any]], unit_key: str) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for t in tasks.values():
        grouped.setdefault(str(t[unit_key]), []).append(t)
    arm_agg: dict[str, Any] = {}
    for arm in PROB_ARMS:
        def _uvals(fn) -> np.ndarray:
            return np.asarray([float(np.mean([fn(t["arms"][arm]) for t in ulist])) for _, ulist in sorted(grouped.items())], dtype=np.float64)
        nll = _uvals(lambda a: a["cycle_equal"]["nll_9d"])
        es = _uvals(lambda a: a["cycle_equal"]["es_9d"])
        cov90 = _uvals(lambda a: a["cycle_equal"]["cov90"])
        abs90 = _uvals(lambda a: a["cycle_equal"]["abs_cov90_err"])
        w90 = _uvals(lambda a: a["cycle_equal"]["width90"])
        sp = _uvals(lambda a: a["ood_alignment"]["spearman_s_vs_err2"])
        tr = _uvals(lambda a: a["ood_alignment"]["top20_over_bot20_err_ratio"])
        jnll = _uvals(lambda a: a["jump_vs_calm"]["jump_nll"])
        jcov = _uvals(lambda a: a["jump_vs_calm"]["jump_cov90"])
        arm_agg[arm] = {
            "nll_mean": float(np.mean(nll)), "nll_med": float(np.median(nll)),
            "es_mean": float(np.mean(es)), "es_med": float(np.median(es)),
            "cov90_mean": float(np.mean(cov90)), "cov90_min": float(np.min(cov90)),
            "abs_cov90_err_mean": float(np.mean(abs90)),
            "width90_mean": float(np.mean(w90)),
            "spearman_med": float(np.median(sp)), "spearman_pos": int(np.count_nonzero(sp > 0.0)),
            "top20_bot20_med": float(np.median(tr)),
            "jump_nll_mean": float(np.mean(jnll)), "jump_cov90_mean": float(np.mean(jcov)),
        }
    paired: dict[str, Any] = {}
    for lhs, rhs in (
        ("PlainEWMA_StaticCov", "Raw_StaticCov"),
        ("PlainEWMA_StaticCov", "FrozenBlend_StaticCov"),
        ("PlainEWMA_OnlineScale", "PlainEWMA_StaticCov"),
        ("Bias6H_OnlineScale", "PlainEWMA_OnlineScale"),
        ("Bias6H_OnlineScale", "PlainEWMA_StaticCov"),
    ):
        dnll, des, dabs90, djnll = [], [], [], []
        for _, ulist in sorted(grouped.items()):
            dnll.append(float(np.mean([t["arms"][lhs]["cycle_equal"]["nll_9d"] - t["arms"][rhs]["cycle_equal"]["nll_9d"] for t in ulist])))
            des.append(float(np.mean([t["arms"][lhs]["cycle_equal"]["es_9d"] - t["arms"][rhs]["cycle_equal"]["es_9d"] for t in ulist])))
            dabs90.append(float(np.mean([t["arms"][lhs]["cycle_equal"]["abs_cov90_err"] - t["arms"][rhs]["cycle_equal"]["abs_cov90_err"] for t in ulist])))
            djnll.append(float(np.mean([t["arms"][lhs]["jump_vs_calm"]["jump_nll"] - t["arms"][rhs]["jump_vs_calm"]["jump_nll"] for t in ulist])))
        a_nll, a_es = np.asarray(dnll), np.asarray(des)
        paired[f"{lhs}__minus__{rhs}"] = {
            "n_units": int(a_nll.size),
            "nll_mean_delta": float(np.mean(a_nll)), "nll_med_delta": float(np.median(a_nll)),
            "nll_wins": int(np.count_nonzero(a_nll < -1e-8)),
            "es_mean_delta": float(np.mean(a_es)), "es_med_delta": float(np.median(a_es)),
            "es_wins": int(np.count_nonzero(a_es < -1e-8)),
            "abs_cov90_err_mean_delta": float(np.mean(dabs90)),
            "jump_nll_mean_delta": float(np.mean(djnll)),
        }
    return {"n_units": len(grouped), "arms": arm_agg, "paired": paired}


def run_event_locked_randi_clean14() -> dict[str, Any]:
    """Part B: Peri-stimulus event-locked comparison of archived C17 valid_pulse vs none on RawRandi clean14 (n=14)."""
    _, c17_vp, _, _, _ = h6_c18._load_c17_sources("randi_top26_valid_pulse")
    _, c17_no, _, _, _ = h6_c18._load_c17_sources("randi_clean14_none")
    record_ids = h6_c17._sort_ids([str(t["record_id"]) for t in c17_no["tasks"].values() if int(t.get("fold", -1)) == 2])

    manifest = h6_c15.RANDI_LADDER_ROOT / "manifest.csv"
    with manifest.open("r", encoding="utf-8", newline="") as f:
        m_rows = {str(r["source_recording_id"]): r for r in csv.DictReader(f)}

    tasks: dict[str, Any] = {}
    for rid in record_ids:
        key = f"{rid}_fold_2"
        row = m_rows[rid]
        gp = Path(row["source_path"])
        if not gp.is_file():
            gp = h6_c15.EXPORTED_RANDI_DIR / f"{rid}_gcamp.txt"
        raw = np.loadtxt(gp, dtype=np.float64)
        st_path = gp.with_name(f"{rid}_stim_neurons.txt")
        ss_path = gp.with_name(f"{rid}_stim_volume_i.txt")
        targets = np.atleast_1d(np.loadtxt(st_path, dtype=np.int64)) if st_path.is_file() else np.empty(0, dtype=np.int64)
        starts = np.atleast_1d(np.loadtxt(ss_path, dtype=np.int64)) if ss_path.is_file() else np.empty(0, dtype=np.int64)
        rate_hz = float(row["rate_hz"])

        rec_vp = h6_c15.build_causal_raw_randi_record(raw_gcamp=raw, stim_targets=targets, stim_starts=starts, sample_id=rid, rate_hz=rate_hz, opto_mode="valid_pulse")
        rec_no = h6_c15.build_causal_raw_randi_record(raw_gcamp=raw, stim_targets=targets, stim_starts=starts, sample_id=rid, rate_hz=rate_hz, opto_mode="none")

        # Identify which stim starts target a neuron INSIDE kept_mask (using exact prefix screen!)
        Hs, cf, edges = int(rec_vp["H_step"]), int(rec_vp["cycle_frames"]), np.asarray(rec_vp["edges"], dtype=np.int64)
        screen_end = int(edges[6])
        prefix = raw[:screen_end]
        pvalid = np.isfinite(prefix) & (prefix >= h6_c15.RANDI_VALID_MIN) & (prefix <= h6_c15.RANDI_VALID_MAX)
        kept_mask = pvalid.all(axis=0) & (np.std(np.where(pvalid, prefix, 0.0), axis=0) > 1e-6)
        kept_set = {int(c) for c in np.flatnonzero(kept_mask).tolist()}
        valid_starts = np.asarray([int(st) for tg, st in zip(targets.tolist(), starts.tolist()) if 0 <= int(tg) < raw.shape[1] and 0 <= int(st) < raw.shape[0]], dtype=np.int64)
        kept_starts = np.asarray([int(st) for tg, st in zip(targets.tolist(), starts.tolist()) if int(tg) in kept_set and 0 <= int(st) < raw.shape[0]], dtype=np.int64)

        fs = h6_c15.build_fold_spec(2, int(rec_vp["n_cycles"]))
        fin_fit, fin_tst = list(fs["final"]["fit_cycles"]), list(fs["final"]["test_cycles"])
        tst_o, _, _ = h6_c11b.enumerate_common_8h_origins_step(edges, fin_tst, Hs)

        def _replay_6step(rec_m: Mapping[str, Any], t17_m: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
            st_m = h6_c17._fit_chart_and_huber(rec_m, fin_fit, cf)
            sel_m = t17_m["selection"]
            cache = h6_c18._prediction_cache(
                state=st_m, rec=rec_m, raw_branch=t17_m["linear_coefficients"]["raw"],
                hub_branch=t17_m["linear_coefficients"]["huber_s"], fit_cycles=fin_fit,
                eval_origins=tst_o, H_step=Hs, steps=6,
            )
            res = h6_c18._residual_cache(cache, cache["hub_all"], np.asarray(st_m["x"]), Hs)
            dual = h6_c18._dual_gate(
                residual=res, eval_origins=tst_o, alpha_pre=float(sel_m["alpha_final"]),
                d_scale_alpha=float(sel_m["d_scale_alpha_final"]),
                kappa_prior=float(sel_m["kappa_prior_plain_ewma"]), cycle_frames=cf, H_step=Hs,
            )
            tgt = np.concatenate([np.asarray(st_m["x"])[tst_o + (j + 1) * Hs] for j in range(6)], axis=1)
            return np.asarray(dual["pred_blend"], dtype=np.float64), tgt

        pred_vp, tgt_vp = _replay_6step(rec_vp, c17_vp["tasks"][key])
        pred_no, tgt_no = _replay_6step(rec_no, c17_no["tasks"][key])
        np.testing.assert_allclose(tgt_vp, tgt_no, rtol=1e-10, atol=1e-10)

        # Event-locked masks on tst_o
        u_nom = np.asarray(rec_vp["u_nom"], dtype=np.float64)
        onset_1h = np.array([bool(np.any((valid_starts >= o) & (valid_starts < o + Hs))) for o in tst_o], dtype=bool)
        onset_1h_kept = np.array([bool(np.any((kept_starts >= o) & (kept_starts < o + Hs))) for o in tst_o], dtype=bool)
        active_w46 = np.array([bool(np.any(u_nom[o + 3 * Hs : o + 6 * Hs] > 0.0)) for o in tst_o], dtype=bool)
        quiet_1h = np.array([bool(np.all(u_nom[max(0, o - Hs) : o + Hs] == 0.0)) for o in tst_o], dtype=bool)

        strata = {
            "all": np.ones(tst_o.size, dtype=bool),
            "pulse_onset_1H": onset_1h,
            "pulse_onset_1H_kept_target": onset_1h_kept,
            "pulse_active_W46": active_w46,
            "quiet_1H": quiet_1h,
        }
        res_strata: dict[str, Any] = {}
        for sname, mask in strata.items():
            cnt = int(np.count_nonzero(mask))
            if cnt == 0:
                res_strata[sname] = {"n_origins": 0}
                continue
            step_stats = {}
            for j in range(6):
                sl = slice(3 * j, 3 * (j + 1))
                e_vp = np.sum((tgt_vp[mask, sl] - pred_vp[mask, sl]) ** 2, axis=1)
                e_no = np.sum((tgt_vp[mask, sl] - pred_no[mask, sl]) ** 2, axis=1)
                diff_pred = np.linalg.norm(pred_vp[mask, sl] - pred_no[mask, sl], axis=1)
                step_stats[f"step_{j+1}"] = {
                    "vp_mse": float(np.mean(e_vp)),
                    "no_mse": float(np.mean(e_no)),
                    "delta_vp_minus_no": float(np.mean(e_vp - e_no)),
                    "mean_pred_shift_l2": float(np.mean(diff_pred)),
                }
            e_vp_w46 = np.sum((tgt_vp[mask, 9:18] - pred_vp[mask, 9:18]) ** 2, axis=1)
            e_no_w46 = np.sum((tgt_vp[mask, 9:18] - pred_no[mask, 9:18]) ** 2, axis=1)
            res_strata[sname] = {
                "n_origins": cnt,
                "W_46_vp_mse": float(np.mean(e_vp_w46)),
                "W_46_no_mse": float(np.mean(e_no_w46)),
                "W_46_delta_vp_minus_no": float(np.mean(e_vp_w46 - e_no_w46)),
                "steps": step_stats,
            }
        tasks[key] = {"record_id": rid, "n_valid_pulses_total": int(valid_starts.size), "n_kept_target_pulses": int(kept_starts.size), "strata": res_strata}
        gc.collect()

    # Aggregate across clean14 records per stratum and horizon
    summary: dict[str, Any] = {}
    for sname in ("all", "pulse_onset_1H", "pulse_onset_1H_kept_target", "pulse_active_W46", "quiet_1H"):
        valid_t = [t["strata"][sname] for t in tasks.values() if t["strata"][sname]["n_origins"] > 0]
        if not valid_t:
            continue
        steps_agg = {}
        for j in range(1, 7):
            sk = f"step_{j}"
            deltas = np.asarray([v["steps"][sk]["delta_vp_minus_no"] for v in valid_t], dtype=np.float64)
            bases = np.asarray([v["steps"][sk]["no_mse"] for v in valid_t], dtype=np.float64)
            shifts = np.asarray([v["steps"][sk]["mean_pred_shift_l2"] for v in valid_t], dtype=np.float64)
            steps_agg[sk] = {
                "n_records": int(deltas.size),
                "mean_delta": float(np.mean(deltas)),
                "med_delta": float(np.median(deltas)),
                "mean_rel_pct": float(100.0 * np.mean(deltas / np.maximum(bases, 1e-12))),
                "wins_vp": int(np.count_nonzero(deltas < -1e-8)),
                "mean_pred_shift_l2": float(np.mean(shifts)),
            }
        w_d = np.asarray([v["W_46_delta_vp_minus_no"] for v in valid_t], dtype=np.float64)
        w_b = np.asarray([v["W_46_no_mse"] for v in valid_t], dtype=np.float64)
        summary[sname] = {
            "n_records": int(w_d.size),
            "med_origins": float(np.median([v["n_origins"] for v in valid_t])),
            "W_46_mean_delta": float(np.mean(w_d)),
            "W_46_med_delta": float(np.median(w_d)),
            "W_46_mean_rel_pct": float(100.0 * np.mean(w_d / np.maximum(w_b, 1e-12))),
            "W_46_wins_vp": int(np.count_nonzero(w_d < -1e-8)),
            "steps": steps_agg,
        }
    return {
        "schema": "omp.toyoshima.rollout_h6_c20_event_locked_randi.v1",
        "status": "complete",
        "protocol_lock": frozen_protocol_descriptor(),
        "summary": summary,
        "tasks": tasks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("all", "prob", "event"), default="all")
    parser.add_argument("--group", nargs="+", choices=("all", *GROUPS), default=("all",))
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.part in ("all", "prob"):
        groups = GROUPS if "all" in args.group else tuple(g for g in GROUPS if g in set(args.group))
        index_groups: dict[str, Any] = {}
        if PROB_INDEX_PATH.is_file():
            prior = h6_core.strict_json_load(PROB_INDEX_PATH)
            if prior.get("protocol_lock", {}).get("protocol_sha256") == frozen_protocol_descriptor()["protocol_sha256"]:
                index_groups.update(prior.get("groups", {}))
        for gid in groups:
            t0 = time.time()
            print(f"[C20-Prob] running group={gid} ...", flush=True)
            payload = _evaluate_prob_group(gid)
            out_p = OUTPUT_DIR / f"c20_prob_{gid}.json"
            h6_c18._write_json_atomic(out_p, payload)
            index_groups[gid] = {
                "status": payload["status"],
                "output_path": str(out_p.relative_to(ROUND_DIR)),
                "sha256": h6_core.sha256_file(out_p),
                "summary": payload["summary"],
            }
            h6_c18._write_json_atomic(PROB_INDEX_PATH, {
                "schema": "omp.toyoshima.rollout_h6_c20_prob_index.v1",
                "status": "complete" if set(index_groups) == set(GROUPS) else "partial",
                "protocol_lock": frozen_protocol_descriptor(),
                "groups": index_groups,
            })
            print(f"[C20-Prob] done group={gid} in {time.time() - t0:.1f}s", flush=True)

    if args.part in ("all", "event"):
        t0 = time.time()
        print("[C20-Event] running RawRandi clean14 peri-stimulus analysis ...", flush=True)
        ev = run_event_locked_randi_clean14()
        h6_c18._write_json_atomic(EVENT_PATH, ev)
        print(f"[C20-Event] done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
