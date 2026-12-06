"""Direction 2 (H6-DAMPED-DEBIAS): Short-memory damped causal debiasing, drift-cov inflation, and combined shift."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_error_decomposition as h6_dec
import h6_slow_subspace_card as h6_slow
import h6_tonic_slow_baseline_card as h6_ton

DEFAULT_RUN_DIR = ROUND_DIR / "runs" / "rollout_h6_20261116T053253200676Z_f569117fe0"
DEFAULT_SUBSPACE_PATH = ROUND_DIR / "slow_subspace_results.json"
DEFAULT_OUTPUT_PATH = ROUND_DIR / "damped_debias_results.json"

ALPHA_GRID = tuple(round(0.1 * i, 1) for i in range(11))
GAMMA_GRID = (0.3, 0.5, 0.7, 0.85, 1.0)
MEMORY_MODES = ("flat_29", "flat_58", "ewma_29", "ewma_58", "flat_174")
BETA_GRID = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)


def _compute_past_one_step_innovations(
    x_all: np.ndarray,
    u_nom: np.ndarray,
    aff: h6_core.StateK1Affine,
    first_frame: float,
    half_period: float,
) -> np.ndarray:
    """Compute completed 1-step innovations e_r for all r >= 58 (depending only on frames <= r)."""
    n_frames = x_all.shape[0]
    r_valid = np.arange(2 * h6_core.H, n_frames, dtype=np.int64)
    step_origins = r_valid - h6_core.H
    drivers = h6_core.b1_pipeline.driver_features(u_nom, step_origins, h6_core.H, first_frame, half_period)
    pred = aff.b[None, :] + x_all[step_origins] @ aff.A.T + x_all[step_origins - h6_core.H] @ aff.B.T + drivers @ aff.G.T
    e_past = np.zeros((n_frames, 3), dtype=np.float64)
    e_past[r_valid] = x_all[r_valid] - pred
    return e_past


def causal_past_innovation_bias_general(
    x_all: np.ndarray,
    u_nom: np.ndarray,
    aff: h6_core.StateK1Affine,
    first_frame: float,
    half_period: float,
    origins: np.ndarray,
    mode: str,
    e_past: np.ndarray | None = None,
) -> np.ndarray:
    """Compute strictly causal weighted mean of pre-origin innovations e_r, r in [max(58, u-W+1), u]."""
    if mode not in MEMORY_MODES:
        raise ValueError(f"unsupported memory mode: {mode}")
    if e_past is None:
        e_past = _compute_past_one_step_innovations(x_all, u_nom, aff, first_frame, half_period)

    min_r = 2 * h6_core.H  # 58
    b_hat = np.empty((origins.size, 3), dtype=np.float64)

    if mode.startswith("flat_"):
        window = int(mode.split("_")[1])
        csum = np.cumsum(e_past, axis=0, dtype=np.float64)
        for idx, u_val in enumerate(origins):
            u = int(u_val)
            r_low = max(min_r, u - window + 1)
            if r_low > u:
                raise h6_core.H6Failure(f"empty causal window at u={u}", "support_failure")
            b_hat[idx] = (csum[u] - csum[r_low - 1]) / float(u - r_low + 1)
    else:
        tau = float(mode.split("_")[1])
        max_w = h6_core.FUTURE_FRAMES  # 174
        for idx, u_val in enumerate(origins):
            u = int(u_val)
            r_low = max(min_r, u - max_w + 1)
            if r_low > u:
                raise h6_core.H6Failure(f"empty causal window at u={u}", "support_failure")
            lags = np.arange(u - r_low, -1, -1, dtype=np.float64)  # u - r for r in [r_low, u]
            wts = np.power(2.0, -lags / tau)
            wts /= float(np.sum(wts))
            b_hat[idx] = wts @ e_past[r_low : u + 1]
    return b_hat


def damped_shift_operator(linv: np.ndarray, gamma: float) -> np.ndarray:
    """Return (18, 3) matrix mapping b_hat -> L^{-1} (g_gamma kron b_hat)."""
    g_vec = np.asarray([float(gamma) ** j for j in range(h6_core.MACRO_STEPS)], dtype=np.float64)
    g_kron = np.kron(g_vec[:, None], np.eye(3, dtype=np.float64))  # (18, 3)
    return linv @ g_kron


def damped_step_innovations(base_innovs: np.ndarray, b_hat: np.ndarray, alpha: float, gamma: float) -> np.ndarray:
    """Return modified realized step innovations e_{u,j} - alpha * gamma^{j-1} * b_hat(u)."""
    g_vec = np.asarray([float(gamma) ** j for j in range(h6_core.MACRO_STEPS)], dtype=np.float64)
    return base_innovs - float(alpha) * g_vec[None, :, None] * b_hat[:, None, :]


def _nll_18(target_18: np.ndarray, mean_18: np.ndarray, chol_18: np.ndarray) -> np.ndarray:
    return -h6_core.b1_core._logpdf_cholesky(target_18, mean_18, chol_18)


def _evaluate_d4_cov_inflated_arm(
    *,
    origins: np.ndarray,
    cycle_ids: np.ndarray,
    c_start: int,
    c_stop: int,
    target_paths: np.ndarray,
    pred_means: np.ndarray,
    eff_innovs: np.ndarray,
    cov_inflated: np.ndarray,
    state_cov: np.ndarray,
    linv: np.ndarray,
    Q: np.ndarray,
    record_id: str,
    fold: int,
    clock_es_18d: np.ndarray,
    clock_mcse_18d: np.ndarray,
    clock_ep_es: np.ndarray,
    clock_ep_mcse: np.ndarray,
    base_res: Mapping[str, Any],
    draws_per_block: int = h6_core.DRAWS_PER_BLOCK,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate D4 under inflated 18D covariance while recording exact decomposition against state_cov + inflation."""
    n = int(origins.size)
    chol_d4 = np.linalg.cholesky(h6_core.b1_core._require_spd(cov_inflated, "D4 inflated cov18"))
    target_18 = target_paths.reshape(n, 18)
    mean_18 = pred_means.reshape(n, 18)
    nll_18 = _nll_18(target_18, mean_18, chol_d4)

    es_18 = np.empty(n, dtype=np.float64)
    mcse_18 = np.empty(n, dtype=np.float64)
    ep_es = np.empty((n, 3), dtype=np.float64)
    ep_mcse = np.empty((n, 3), dtype=np.float64)
    covg = np.empty((3, n, h6_core.MACRO_STEPS, 3), dtype=np.float64)
    width = np.empty((3, n, h6_core.MACRO_STEPS, 3), dtype=np.float64)
    q_probs = [0.25, 0.75, 0.10, 0.90, 0.05, 0.95]

    for idx, u_val in enumerate(origins):
        u = int(u_val)
        ra = np.random.Generator(np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-DAMPED", record_id, fold, u, "D4_damped_cov_inflated", "A")))
        rb = np.random.Generator(np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-DAMPED", record_id, fold, u, "D4_damped_cov_inflated", "B")))
        da = (mean_18[idx][None, :] + ra.standard_normal((draws_per_block, 18)) @ chol_d4.T).reshape(draws_per_block, 6, 3)
        db = (mean_18[idx][None, :] + rb.standard_normal((draws_per_block, 18)) @ chol_d4.T).reshape(draws_per_block, 6, 3)
        es_18[idx], mcse_18[idx] = h6_core._energy_score_pairs(da.reshape(draws_per_block, 18), db.reshape(draws_per_block, 18), target_18[idx])
        for ep_i, (_, step_idx) in enumerate(h6_core.ENDPOINT_HORIZONS):
            ep_es[idx, ep_i], ep_mcse[idx, ep_i] = h6_core._energy_score_pairs(da[:, step_idx, :], db[:, step_idx, :], target_paths[idx, step_idx, :])
        pooled = np.concatenate((da, db), axis=0)
        qs = np.quantile(pooled, q_probs, axis=0)
        for lvl_i in range(3):
            low, high = qs[2 * lvl_i], qs[2 * lvl_i + 1]
            width[lvl_i, idx] = high - low
            covg[lvl_i, idx] = ((target_paths[idx] >= low) & (target_paths[idx] <= high)).astype(np.float64)

    rollout_errors = target_paths - pred_means
    tr_cov_infl = float(np.trace(cov_inflated - state_cov))
    tr_sigma_d4 = float(np.trace(cov_inflated))
    per_cycle: dict[str, Any] = {}
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    for cycle in range(c_start, c_stop):
        mask = cycle_ids == cycle
        c_str = str(cycle)
        dec = h6_dec.decompose_cycle_second_moment(rollout_errors[mask], eff_innovs[mask], linv, Q, state_cov, tolerance=1e-11)
        dec.pop("_matrices")
        dec_total = dict(dec["total_18d"])
        dec_total["trace_Sigma_inflated"] = tr_sigma_d4
        dec_total["trace_cov_inflation"] = tr_cov_infl
        dec_total["trace_excess_vs_inflated"] = dec_total["trace_S_E"] - tr_sigma_d4

        es_row = h6_core._summarize_cycle_es(es_18, mcse_18, mask)
        clk_row = h6_core._summarize_cycle_es(clock_es_18d, clock_mcse_18d, mask)
        ep_rows = {}
        for ep_i, (ep_name, _) in enumerate(h6_core.ENDPOINT_HORIZONS):
            row_ep = h6_core._summarize_cycle_es(ep_es[:, ep_i], ep_mcse[:, ep_i], mask)
            c_ep = h6_core._summarize_cycle_es(clock_ep_es[:, ep_i], clock_ep_mcse[:, ep_i], mask)
            row_ep["delta_vs_clock_mean"] = row_ep["mean"] - c_ep["mean"]
            row_ep["delta_vs_clock_mcse"] = math.sqrt(row_ep["mcse"] ** 2 + c_ep["mcse"] ** 2)
            ep_rows[ep_name] = row_ep
        step_cov = [
            {
                "step": s + 1,
                "coverage_50": float(np.mean(covg[0, mask, s, :])),
                "coverage_80": float(np.mean(covg[1, mask, s, :])),
                "coverage_90": float(np.mean(covg[2, mask, s, :])),
                "width_90": float(np.mean(width[2, mask, s, :])),
            }
            for s in range(h6_core.MACRO_STEPS)
        ]
        per_cycle[c_str] = {
            "origin_count": int(np.count_nonzero(mask)),
            "nll_18d_mean": float(np.mean(nll_18[mask])),
            "es_18d": es_row,
            "delta_es_18d_vs_clock": {"mean": es_row["mean"] - clk_row["mean"], "mcse": math.sqrt(es_row["mcse"] ** 2 + clk_row["mcse"] ** 2)},
            "endpoint_es_3d": ep_rows,
            "decomposition_18d": dec_total,
            "decomposition_per_step": dec["per_step"],
            "step_coverage_means": step_cov,
        }

    n_cyc = float(len(cycle_keys))
    eq = {
        "nll_18d_mean": float(np.mean([per_cycle[c]["nll_18d_mean"] for c in cycle_keys])),
        "es_18d_mean": float(np.mean([per_cycle[c]["es_18d"]["mean"] for c in cycle_keys])),
        "es_18d_mcse": math.sqrt(sum(per_cycle[c]["es_18d"]["mcse"] ** 2 for c in cycle_keys)) / n_cyc,
        "delta_es_18d_vs_clock_mean": float(np.mean([per_cycle[c]["delta_es_18d_vs_clock"]["mean"] for c in cycle_keys])),
        "delta_es_18d_vs_clock_mcse": math.sqrt(sum(per_cycle[c]["delta_es_18d_vs_clock"]["mcse"] ** 2 for c in cycle_keys)) / n_cyc,
        "negative_vs_clock_cycles": int(sum(per_cycle[c]["delta_es_18d_vs_clock"]["mean"] < 0.0 for c in cycle_keys)),
        "decomposition_18d": {
            k: float(np.mean([per_cycle[c]["decomposition_18d"][k] for c in cycle_keys]))
            for k in per_cycle[cycle_keys[0]]["decomposition_18d"]
        },
        "step_coverage_means": [
            {
                "step": s + 1,
                "coverage_50": float(np.mean([per_cycle[c]["step_coverage_means"][s]["coverage_50"] for c in cycle_keys])),
                "coverage_80": float(np.mean([per_cycle[c]["step_coverage_means"][s]["coverage_80"] for c in cycle_keys])),
                "coverage_90": float(np.mean([per_cycle[c]["step_coverage_means"][s]["coverage_90"] for c in cycle_keys])),
                "width_90": float(np.mean([per_cycle[c]["step_coverage_means"][s]["width_90"] for c in cycle_keys])),
            }
            for s in range(h6_core.MACRO_STEPS)
        ],
    }
    for ep_name, _ in h6_core.ENDPOINT_HORIZONS:
        dvals = [per_cycle[c]["endpoint_es_3d"][ep_name]["delta_vs_clock_mean"] for c in cycle_keys]
        dmcs = [per_cycle[c]["endpoint_es_3d"][ep_name]["delta_vs_clock_mcse"] for c in cycle_keys]
        eq[f"endpoint_{ep_name}"] = {
            "mean": float(np.mean([per_cycle[c]["endpoint_es_3d"][ep_name]["mean"] for c in cycle_keys])),
            "mcse": math.sqrt(sum(per_cycle[c]["endpoint_es_3d"][ep_name]["mcse"] ** 2 for c in cycle_keys)) / n_cyc,
            "delta_vs_clock_mean": float(np.mean(dvals)),
            "delta_vs_clock_mcse": math.sqrt(sum(m * m for m in dmcs)) / n_cyc,
            "negative_vs_clock_cycles": int(sum(v < 0.0 for v in dvals)),
        }
    vs_base = h6_ton._paired_vs_base({"per_cycle": per_cycle}, base_res, {}, {}, cycle_ids, c_start, c_stop)
    return {"cycle_equal_summary": eq, "per_cycle": per_cycle}, vs_base


def evaluate_damped_debias_fold(
    *,
    y: np.ndarray,
    u_nom: np.ndarray,
    parameters: Mapping[str, Any],
    h6_artifacts: Mapping[str, np.ndarray],
    subspace_fold: Mapping[str, Any],
    b1_protocol: Mapping[str, Any],
    h6_protocol: Mapping[str, Any],
    record_id: str,
    fold: int,
) -> dict[str, Any]:
    edges = np.asarray(parameters["cycle_edges_frame"], dtype=np.int64)
    fold_spec = [f for f in b1_protocol["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
    rec_meta = h6_protocol["source_identity"]["records"][str(record_id)]
    first_frame = float(rec_meta["analysis_phase_round"]["first_frame"])
    half_period = float(rec_meta["analysis_phase_round"]["half_period_frames"])

    chart = h6_core.b1_core.PCAChart.from_json_dict(parameters["pca_chart"])
    x_all = chart.transform(y)
    y_perp = h6_slow.compute_orthogonal_complement(y, chart)

    state_entry = parameters["fit_heads"]["state_h"]
    state_model = h6_core.b1_core.ConditionalGMM.from_json_dict(state_entry["model"])
    t_state = float(state_entry["temperature"])
    aff = h6_core.extract_state_k1_affine(state_model, t_state)
    linv = h6_dec.build_impulse_response_matrix(aff.A, aff.B, h6_core.MACRO_STEPS)

    L_18 = np.eye(18, dtype=np.float64)
    for j in range(1, h6_core.MACRO_STEPS):
        L_18[3 * j : 3 * (j + 1), 3 * (j - 1) : 3 * j] = -aff.A
        if j >= 2:
            L_18[3 * j : 3 * (j + 1), 3 * (j - 2) : 3 * (j - 1)] = -aff.B

    state_cov = np.asarray(h6_artifacts["state_exact_cov"], dtype=np.float64)
    chol_state_cov = np.linalg.cholesky(state_cov)
    test_origins = np.asarray(h6_artifacts["origins"], dtype=np.int64)
    test_cycle_ids = np.asarray(h6_artifacts["origin_cycle_ids"], dtype=np.int64)
    test_target_paths = np.asarray(h6_artifacts["observed_path"], dtype=np.float64)
    test_state_mean_base = np.asarray(h6_artifacts["state_exact_mean"], dtype=np.float64)
    clock_es_18d = np.asarray(h6_artifacts["es_18d_clock_product6"], dtype=np.float64)
    clock_mcse_18d = np.asarray(h6_artifacts["es_18d_mcse_clock_product6"], dtype=np.float64)
    clock_ep_es = np.asarray(h6_artifacts["endpoint_es_clock_product6"], dtype=np.float64)
    clock_ep_mcse = np.asarray(h6_artifacts["endpoint_es_mcse_clock_product6"], dtype=np.float64)

    fin_fit_rng = fold_spec["final"]["fit_cycles"]
    fin_cal_rng = fold_spec["final"]["calibration_cycles"]
    fin_tst_rng = fold_spec["final"]["test_cycles"]
    c_start, c_stop = int(fin_tst_rng[0]), int(fin_tst_rng[1])

    fit_orig, fit_cids, _ = h6_core.enumerate_h6_origins(edges, fin_fit_rng)
    cal_orig, cal_cids, _ = h6_core.enumerate_h6_origins(edges, fin_cal_rng)

    def _base_means(orig_arr: np.ndarray) -> np.ndarray:
        out = np.empty((orig_arr.size, 18), dtype=np.float64)
        for i, u_val in enumerate(orig_arr):
            u = int(u_val)
            step_orig = np.asarray([u + j * h6_core.H for j in range(h6_core.MACRO_STEPS)], dtype=np.int64)
            drv = h6_core.b1_pipeline.driver_features(u_nom, step_orig, h6_core.H, first_frame, half_period)
            off = aff.b[None, :] + drv @ aff.G.T
            mu_18, _ = h6_core.propagate_var2_six_step_recursive(aff.A, aff.B, aff.Q, x_all[u], x_all[u - h6_core.H], off)
            out[i] = mu_18
        return out

    cal_mu_18 = _base_means(cal_orig)
    cal_tgt_18 = np.concatenate([x_all[cal_orig + (j + 1) * h6_core.H] for j in range(h6_core.MACRO_STEPS)], axis=1)
    fit_mu_18 = _base_means(fit_orig)
    err18_fit = np.concatenate([x_all[fit_orig + (j + 1) * h6_core.H] for j in range(h6_core.MACRO_STEPS)], axis=1) - fit_mu_18

    n_test = int(test_origins.size)
    base_innovs = np.empty((n_test, h6_core.MACRO_STEPS, 3), dtype=np.float64)
    for idx, u_val in enumerate(test_origins):
        u = int(u_val)
        step_orig = np.asarray([u + j * h6_core.H for j in range(h6_core.MACRO_STEPS)], dtype=np.int64)
        drv = h6_core.b1_pipeline.driver_features(u_nom, step_orig, h6_core.H, first_frame, half_period)
        pred_1 = aff.b[None, :] + x_all[step_orig] @ aff.A.T + x_all[step_orig - h6_core.H] @ aff.B.T + drv @ aff.G.T
        base_innovs[idx] = x_all[step_orig + h6_core.H] - pred_1

    e_past = _compute_past_one_step_innovations(x_all, u_nom, aff, first_frame, half_period)
    cal_b_by_mode = {m: causal_past_innovation_bias_general(x_all, u_nom, aff, first_frame, half_period, cal_orig, m, e_past) for m in MEMORY_MODES}
    tst_b_by_mode = {m: causal_past_innovation_bias_general(x_all, u_nom, aff, first_frame, half_period, test_origins, m, e_past) for m in MEMORY_MODES}
    op_by_gamma = {g: damped_shift_operator(linv, g) for g in GAMMA_GRID}

    def _eval_damped_arm(tag: str, mode: str, alpha: float, gamma: float) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        op = op_by_gamma[float(gamma)]
        shift_18 = float(alpha) * (tst_b_by_mode[mode] @ op.T)
        pred_means = (test_state_mean_base.reshape(n_test, 18) + shift_18).reshape(n_test, h6_core.MACRO_STEPS, 3)
        mod_innovs = damped_step_innovations(base_innovs, tst_b_by_mode[mode], float(alpha), float(gamma))
        res, _ = h6_ton._evaluate_gaussian_rollout_metrics(
            origins=test_origins,
            cycle_ids=test_cycle_ids,
            c_start=c_start,
            c_stop=c_stop,
            target_paths=test_target_paths,
            pred_means=pred_means,
            path_cov=state_cov,
            innovations=mod_innovs,
            linv=linv,
            Q=aff.Q,
            record_id=record_id,
            fold=fold,
            model_tag=tag,
            seed_prefix="TOYOSHIMA-H6-DAMPED",
            clock_es_18d=clock_es_18d,
            clock_mcse_18d=clock_mcse_18d,
            clock_ep_es=clock_ep_es,
            clock_ep_mcse=clock_ep_mcse,
        )
        return res, pred_means, mod_innovs

    # D0: Unmodified baseline
    res_d0, _, _ = _eval_damped_arm("D0_base", "flat_174", 0.0, 1.0)

    # Calibration search helpers
    def _select_alpha_gamma_for_mode(modes_to_try: Sequence[str], gammas_to_try: Sequence[float]) -> tuple[str, float, float, float]:
        best: tuple[float, float, str, float, float] | None = None
        for mode in modes_to_try:
            cal_b = cal_b_by_mode[mode]
            for gamma in gammas_to_try:
                cal_shift_unit = cal_b @ op_by_gamma[float(gamma)].T
                for alpha in ALPHA_GRID:
                    nll_c = _nll_18(cal_tgt_18, cal_mu_18 + float(alpha) * cal_shift_unit, chol_state_cov)
                    score = h6_core.b1_pipeline._cycle_equal_mean(nll_c, cal_cids, fin_cal_rng)
                    cand = (score, float(alpha), mode, -float(gamma), float(alpha))
                    if best is None or cand < best:
                        best = cand
        assert best is not None
        return best[2], best[4], -best[3], best[0]

    # D1: flat_174, gamma=1.0 (reproducing C2)
    m_d1, a_d1, g_d1, cal_nll_d1 = _select_alpha_gamma_for_mode(("flat_174",), (1.0,))
    res_d1, _, _ = _eval_damped_arm("D1_c2_const_174", m_d1, a_d1, g_d1)

    # D2: flat_174, joint (alpha*, gamma*) + fixed reference (alpha=0.5, gamma=0.5)
    m_d2, a_d2, g_d2, cal_nll_d2 = _select_alpha_gamma_for_mode(("flat_174",), GAMMA_GRID)
    res_d2, _, _ = _eval_damped_arm("D2_step_damped_174", m_d2, a_d2, g_d2)
    res_d2_ref, _, _ = _eval_damped_arm("D2_ref_a0.5_g0.5", "flat_174", 0.5, 0.5)

    # D3: short-memory joint selection over MEMORY_MODES x ALPHA x GAMMA + fixed flat_29 reference
    m_d3, a_d3, g_d3, cal_nll_d3 = _select_alpha_gamma_for_mode(MEMORY_MODES, GAMMA_GRID)
    res_d3, d3_pred_means, d3_innovs = _eval_damped_arm("D3_short_memory_damped", m_d3, a_d3, g_d3)

    m_f29, a_f29, g_f29, cal_nll_f29 = _select_alpha_gamma_for_mode(("flat_29",), GAMMA_GRID)
    res_d3_f29, _, _ = _eval_damped_arm("D3_ref_flat29", m_f29, a_f29, g_f29)

    # Also build calibration selection curve across modes for diagnostics
    cal_best_by_mode = {}
    for m in MEMORY_MODES:
        _, am, gm, nm = _select_alpha_gamma_for_mode((m,), GAMMA_GRID)
        cal_best_by_mode[m] = {"alpha": am, "gamma": gm, "cal_18d_nll": nm}

    # D4: Drift-uncertainty covariance inflation using D3's selected (m_d3, a_d3, g_d3)
    cal_b_d3 = cal_b_by_mode[m_d3]
    cal_b_centered = cal_b_d3 - np.mean(cal_b_d3, axis=0, keepdims=True)
    sigma_b_cal = (cal_b_centered.T @ cal_b_centered) / float(cal_b_centered.shape[0])
    sigma_b_cal = (sigma_b_cal + sigma_b_cal.T) * 0.5
    op_d3 = op_by_gamma[float(g_d3)]
    cov_inflation_unit = op_d3 @ sigma_b_cal @ op_d3.T
    cov_inflation_unit = (cov_inflation_unit + cov_inflation_unit.T) * 0.5

    d4_cal_mean = cal_mu_18 + float(a_d3) * (cal_b_d3 @ op_d3.T)
    best_beta: tuple[float, float] | None = None
    beta_curve = []
    for beta in BETA_GRID:
        cand_cov = h6_core.b1_core._require_spd(state_cov + float(beta) * cov_inflation_unit, f"D4 beta={beta}")
        cand_chol = np.linalg.cholesky(cand_cov)
        nll_b = _nll_18(cal_tgt_18, d4_cal_mean, cand_chol)
        score = h6_core.b1_pipeline._cycle_equal_mean(nll_b, cal_cids, fin_cal_rng)
        beta_curve.append({"beta": float(beta), "cal_18d_nll": score})
        cand = (score, float(beta))
        if best_beta is None or cand < best_beta:
            best_beta = cand
    assert best_beta is not None
    beta_star = float(best_beta[1])
    cov_d4 = h6_core.b1_core._require_spd(state_cov + beta_star * cov_inflation_unit, "D4 final cov")
    res_d4, vs_d4 = _evaluate_d4_cov_inflated_arm(
        origins=test_origins,
        cycle_ids=test_cycle_ids,
        c_start=c_start,
        c_stop=c_stop,
        target_paths=test_target_paths,
        pred_means=d3_pred_means,
        eff_innovs=d3_innovs,
        cov_inflated=cov_d4,
        state_cov=state_cov,
        linv=linv,
        Q=aff.Q,
        record_id=record_id,
        fold=fold,
        clock_es_18d=clock_es_18d,
        clock_mcse_18d=clock_mcse_18d,
        clock_ep_es=clock_ep_es,
        clock_ep_mcse=clock_ep_mcse,
        base_res=res_d0,
    )

    # D5: Combine Direction 1's best rrr_err_origin_shift with Direction 2 damped debiasing (m_d3)
    m2b_cfg = subspace_fold["mode_m2_origin_shift"]["rrr_err_origin_shift"]["config"]
    ds_sub = int(m2b_cfg["ds"])
    lam_sub = float(m2b_cfg["lambda_sub"])
    w_fit_h6 = h6_core.b1_pipeline.cycle_balanced_weights(fit_cids, fin_fit_rng)
    w_fit_norm = h6_core.b1_core._weights(w_fit_h6, fit_orig.size)
    scaler_sub = h6_core.b1_core.WeightedScaler.fit(y_perp[fit_orig], w_fit_norm, "variance")
    u_fit_sub = scaler_sub.transform(y_perp[fit_orig])
    _, b_hat_err, vt_err = h6_slow._weighted_rrr_projection(u_fit_sub, err18_fit, w_fit_norm, lam_sub, ds_sub)
    v_r = vt_err[:ds_sub, :].T
    proj_18 = b_hat_err @ (v_r @ v_r.T)
    sub_cal_shift = scaler_sub.transform(y_perp[cal_orig]) @ proj_18
    sub_tst_shift = scaler_sub.transform(y_perp[test_origins]) @ proj_18

    cal_b_m3 = cal_b_by_mode[m_d3]
    best_d5: tuple[float, float, float, float] | None = None
    for gamma in GAMMA_GRID:
        deb_unit = cal_b_m3 @ op_by_gamma[float(gamma)].T
        for a_deb in ALPHA_GRID:
            mu_deb = cal_mu_18 + float(a_deb) * deb_unit
            for a_sub in ALPHA_GRID:
                nll_c = _nll_18(cal_tgt_18, mu_deb + float(a_sub) * sub_cal_shift, chol_state_cov)
                score = h6_core.b1_pipeline._cycle_equal_mean(nll_c, cal_cids, fin_cal_rng)
                cand = (score, float(a_sub) + float(a_deb), float(a_sub), -float(gamma), float(a_deb))
                if best_d5 is None or cand[:2] < best_d5[:2]:
                    best_d5 = (score, float(a_sub) + float(a_deb), float(a_sub), float(a_deb), float(gamma))
    assert best_d5 is not None
    d5_cal_nll, _, d5_asub, d5_adeb, d5_gamma = best_d5

    tst_deb_shift = float(d5_adeb) * (tst_b_by_mode[m_d3] @ op_by_gamma[float(d5_gamma)].T)
    tst_comb_shift = tst_deb_shift + float(d5_asub) * sub_tst_shift
    d5_pred_means = (test_state_mean_base.reshape(n_test, 18) + tst_comb_shift).reshape(n_test, h6_core.MACRO_STEPS, 3)
    d5_roll_err = test_target_paths - d5_pred_means
    d5_eff_innovs = np.einsum("ab,nb->na", L_18, d5_roll_err.reshape(-1, 18)).reshape(-1, h6_core.MACRO_STEPS, 3)
    res_d5, _ = h6_ton._evaluate_gaussian_rollout_metrics(
        origins=test_origins,
        cycle_ids=test_cycle_ids,
        c_start=c_start,
        c_stop=c_stop,
        target_paths=test_target_paths,
        pred_means=d5_pred_means,
        path_cov=state_cov,
        innovations=d5_eff_innovs,
        linv=linv,
        Q=aff.Q,
        record_id=record_id,
        fold=fold,
        model_tag="D5_combined_subspace_plus_damped",
        seed_prefix="TOYOSHIMA-H6-DAMPED",
        clock_es_18d=clock_es_18d,
        clock_mcse_18d=clock_mcse_18d,
        clock_ep_es=clock_ep_es,
        clock_ep_mcse=clock_ep_mcse,
    )

    def _vs_d0(arm_res: Mapping[str, Any]) -> dict[str, Any]:
        return h6_ton._paired_vs_base(arm_res, res_d0, {}, {}, test_cycle_ids, c_start, c_stop)

    arms = {
        "D0_base": {"config": {"mode": "base", "alpha": 0.0, "gamma": 1.0}, "rollout": res_d0, "paired_vs_base": None},
        "D1_c2_const_174": {"config": {"mode": m_d1, "alpha": a_d1, "gamma": g_d1, "cal_18d_nll": cal_nll_d1}, "rollout": res_d1, "paired_vs_base": _vs_d0(res_d1)},
        "D2_step_damped_174": {"config": {"mode": m_d2, "alpha": a_d2, "gamma": g_d2, "cal_18d_nll": cal_nll_d2}, "rollout": res_d2, "paired_vs_base": _vs_d0(res_d2)},
        "D2_ref_a0.5_g0.5": {"config": {"mode": "flat_174", "alpha": 0.5, "gamma": 0.5}, "rollout": res_d2_ref, "paired_vs_base": _vs_d0(res_d2_ref)},
        "D3_short_memory_damped": {"config": {"mode": m_d3, "alpha": a_d3, "gamma": g_d3, "cal_18d_nll": cal_nll_d3}, "rollout": res_d3, "paired_vs_base": _vs_d0(res_d3)},
        "D3_ref_flat29": {"config": {"mode": m_f29, "alpha": a_f29, "gamma": g_f29, "cal_18d_nll": cal_nll_f29}, "rollout": res_d3_f29, "paired_vs_base": _vs_d0(res_d3_f29)},
        "D4_damped_cov_inflated": {"config": {"mode": m_d3, "alpha": a_d3, "gamma": g_d3, "beta": beta_star, "cal_18d_nll": float(best_beta[0]), "trace_cov_inflation": float(np.trace(cov_d4 - state_cov))}, "rollout": res_d4, "paired_vs_base": vs_d4},
        "D5_combined_subspace_plus_damped": {"config": {"mode": m_d3, "ds_sub": ds_sub, "lambda_sub": lam_sub, "alpha_sub": d5_asub, "alpha_debias": d5_adeb, "gamma": d5_gamma, "cal_18d_nll": d5_cal_nll}, "rollout": res_d5, "paired_vs_base": _vs_d0(res_d5)},
    }

    return {
        "record_id": str(record_id),
        "outer_fold": int(fold),
        "h6_origin_count": n_test,
        "cal_best_by_memory_mode": cal_best_by_mode,
        "d4_beta_cal_curve": beta_curve,
        "arms": arms,
    }


def run_damped_debias(
    run_dir: Path = DEFAULT_RUN_DIR,
    subspace_path: Path = DEFAULT_SUBSPACE_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    h6_protocol, h6_sha = h6_core.load_protocol()
    b1_protocol = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest = h6_core.strict_json_load(run_dir / "run_manifest.json")
    subspace_res = h6_core.strict_json_load(subspace_path)

    record_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for record_id in ("4", "6"):
        files_meta = manifest["records_source_files"][record_id]
        sig_path = Path(files_meta["signal"]["path"])
        stm_path = Path(files_meta["stimulus"]["path"])
        if h6_core.sha256_file(sig_path) != files_meta["signal"]["sha256"]:
            raise h6_core.H6Failure(f"signal SHA changed for record {record_id}", "source_identity_mismatch")
        if h6_core.sha256_file(stm_path) != files_meta["stimulus"]["sha256"]:
            raise h6_core.H6Failure(f"stimulus SHA changed for record {record_id}", "source_identity_mismatch")
        raw_sig = np.load(sig_path, allow_pickle=False)
        y = np.asarray(raw_sig.T, dtype=np.float64)
        del raw_sig
        raw_stm = np.load(stm_path, allow_pickle=False)
        u_nom = np.asarray(raw_stm[0], dtype=np.float64)
        del raw_stm
        record_cache[record_id] = (y, u_nom)

    tasks: dict[str, Any] = {}
    for record_id, fold in h6_core.RECORD_FOLD_TASKS:
        key = f"{record_id}_fold_{fold}"
        parameters = h6_core.strict_json_load(Path(manifest["frozen_model_parameters"][key]["path"]))
        with np.load(Path(manifest["artifact_index"][key]["artifacts_path"]), allow_pickle=False) as z:
            h6_arrays = {name: np.asarray(z[name]) for name in z.files}
        y, u_nom = record_cache[record_id]
        tasks[key] = evaluate_damped_debias_fold(
            y=y,
            u_nom=u_nom,
            parameters=parameters,
            h6_artifacts=h6_arrays,
            subspace_fold=subspace_res["tasks"][key],
            b1_protocol=b1_protocol,
            h6_protocol=h6_protocol,
            record_id=record_id,
            fold=fold,
        )

    payload = {
        "schema": "omp.toyoshima.rollout_h6_damped_debias.v1",
        "status": "ok",
        "h6_protocol_sha256": h6_sha,
        "source_run_dir": run_dir.as_posix(),
        "subspace_results_path": subspace_path.as_posix(),
        "tasks": tasks,
    }
    output_path.write_text(
        json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    res = run_damped_debias()
    compact = {}
    for k, tv in res["tasks"].items():
        compact[k] = {}
        for aname, arm in tv["arms"].items():
            if aname == "D0_base":
                eq = arm["rollout"]["cycle_equal_summary"]
                compact[k][aname] = {"ES18": eq["es_18d_mean"], "NLL18": eq["nll_18d_mean"]}
            else:
                vb = arm["paired_vs_base"]
                compact[k][aname] = {
                    "cfg": arm["config"],
                    "dES18": vb["cycle_equal_delta_es_18d_mean"],
                    "dNLL18": vb["cycle_equal_delta_nll_18d_mean"],
                    "dH6": vb["cycle_equal_endpoint_delta_es"]["H6"],
                    "neg_es": vb["negative_es_18d_cycles"],
                    "neg_nll": vb["negative_nll_18d_cycles"],
                }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
