"""Plan C (H6-TONIC): Causal slow-baseline debiasing (C2) and tonic-mean augmentation (C1)."""
from __future__ import annotations

from dataclasses import dataclass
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

DEFAULT_RUN_DIR = ROUND_DIR / "runs" / "rollout_h6_20261116T053253200676Z_f569117fe0"
DEFAULT_OUTPUT_PATH = ROUND_DIR / "tonic_slow_baseline_results.json"

ALPHA_GRID = tuple(round(0.1 * i, 1) for i in range(11))
TEMPERATURE_GRID = tuple(10.0 ** (-1.0 + 0.025 * j) for j in range(81))
ETA_GRID = h6_core.b1_core.ETA_GRID


def causal_running_mean_174(x_all: np.ndarray, window: int = h6_core.FUTURE_FRAMES) -> np.ndarray:
    """Strictly causal running mean over frames [max(0, r - window + 1), r]."""
    n_frames = x_all.shape[0]
    csum = np.cumsum(x_all, axis=0, dtype=np.float64)
    out = np.empty_like(x_all, dtype=np.float64)
    for r in range(n_frames):
        if r < window:
            out[r] = csum[r] / float(r + 1)
        else:
            out[r] = (csum[r] - csum[r - window]) / float(window)
    return out


def causal_past_innovation_bias(
    x_all: np.ndarray,
    u_nom: np.ndarray,
    aff: h6_core.StateK1Affine,
    first_frame: float,
    half_period: float,
    origins: np.ndarray,
    window: int = h6_core.FUTURE_FRAMES,
) -> np.ndarray:
    """Compute strictly causal pre-origin 1-step innovation mean over completed r in [max(58, u-173), u]."""
    n_frames = x_all.shape[0]
    r_valid = np.arange(2 * h6_core.H, n_frames, dtype=np.int64)
    step_origins = r_valid - h6_core.H  # transition starts at r - 29 >= 29
    drivers = h6_core.b1_pipeline.driver_features(u_nom, step_origins, h6_core.H, first_frame, half_period)
    pred = aff.b[None, :] + x_all[step_origins] @ aff.A.T + x_all[step_origins - h6_core.H] @ aff.B.T + drivers @ aff.G.T
    e_past = np.zeros((n_frames, 3), dtype=np.float64)
    e_past[r_valid] = x_all[r_valid] - pred  # only depends on frames <= r

    csum = np.cumsum(e_past, axis=0, dtype=np.float64)
    b_hat = np.empty((origins.size, 3), dtype=np.float64)
    min_r = 2 * h6_core.H  # 58
    for idx, u_val in enumerate(origins):
        u = int(u_val)
        r_low = max(min_r, u - window + 1)
        if r_low > u:
            raise h6_core.H6Failure(f"empty causal pre-origin innovation window at u={u}", "support_failure")
        total = csum[u] - csum[r_low - 1]
        b_hat[idx] = total / float(u - r_low + 1)
    return b_hat


def _extract_k1_tonic_affine(model: h6_core.b1_core.ConditionalGMM, temperature: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (A, B, C_tonic, G, b, Q) from 46D-input K=1 state_tonic_aug_h."""
    if model.components != 1 or model.input_dimension != 46 or model.output_dimension != 3:
        raise h6_core.H6Failure("tonic model must be K=1 with 46D input and 3D output", "model_contract_error")
    d_x = 46
    joint_mean = np.asarray(model.joint_means[0], dtype=np.float64)
    joint_cov = np.asarray(model.joint_covariances[0], dtype=np.float64)
    mu_x, mu_z = joint_mean[:d_x], joint_mean[d_x:]
    sigma_xx = h6_core.b1_core._require_spd(joint_cov[:d_x, :d_x], "tonic sigma_xx")
    lower_x = np.linalg.cholesky(sigma_xx)
    h_mat = h6_core.b1_core._chol_solve(lower_x, joint_cov[:d_x, d_x:]).T
    input_scale = np.asarray(model.input_scaler.scale, dtype=np.float64)
    input_mean = np.asarray(model.input_scaler.mean, dtype=np.float64)
    beta_raw = h_mat / input_scale[None, :]
    intercept = mu_z - h_mat @ (mu_x + input_mean / input_scale)
    A = beta_raw[:, :3].copy()
    B = beta_raw[:, 3:6].copy()
    C_tonic = beta_raw[:, 6:9].copy()
    G = beta_raw[:, 9:].copy()
    cond_cov = h6_core.b1_core._require_spd(
        joint_cov[d_x:, d_x:] - joint_cov[d_x:, :d_x] @ h6_core.b1_core._chol_solve(lower_x, joint_cov[:d_x, d_x:]),
        "tonic cond_cov",
    )
    Q = h6_core.b1_core._require_spd(float(temperature) * cond_cov, "tonic Q")
    return A, B, C_tonic, G, intercept, Q


def _select_temp_3d(
    model: h6_core.b1_core.ConditionalGMM,
    x_cal: np.ndarray,
    z_cal: np.ndarray,
    cycle_ids: np.ndarray,
    cal_range: Sequence[int],
) -> tuple[float, float]:
    best: tuple[float, float, float] | None = None
    for temp in TEMPERATURE_GRID:
        losses = -model.logpdf(x_cal, z_cal, float(temp))
        score = h6_core.b1_pipeline._cycle_equal_mean(losses, cycle_ids, cal_range)
        cand = (score, abs(math.log(float(temp))), float(temp))
        if best is None or cand < best:
            best = cand
    assert best is not None
    return best[2], best[0]


def _fit_1step_head(
    *,
    x_fit: np.ndarray,
    z_fit: np.ndarray,
    w_fit: np.ndarray,
    x_cal: np.ndarray,
    z_cal: np.ndarray,
    cal_cids: np.ndarray,
    cal_rng: Sequence[int],
    x_val_first: np.ndarray,
    z_val_first: np.ndarray,
    val_cids: np.ndarray,
    val_rng: Sequence[int],
    x_val_later: np.ndarray | None = None,
    z_val_later: np.ndarray | None = None,
) -> tuple[dict[str, Any], h6_core.b1_core.ConditionalGMM]:
    """Fit and select a 1-step 3D ConditionalGMM by either composed 2h NLL or direct 1h NLL."""
    best: tuple[tuple[float, int, float], dict[str, Any], h6_core.b1_core.ConditionalGMM] | None = None
    for k in (1, 2):
        for eta in ETA_GRID:
            try:
                model = h6_core.b1_core.fit_conditional_gmm(x_fit, z_fit, w_fit, components=k, eta=float(eta))
                temp, cal_nll = _select_temp_3d(model, x_cal, z_cal, cal_cids, cal_rng)
                val_losses = -model.logpdf(x_val_first, z_val_first, temp)
                if x_val_later is not None and z_val_later is not None:
                    val_losses = val_losses + (-model.logpdf(x_val_later, z_val_later, temp))
                val_nll = h6_core.b1_pipeline._cycle_equal_mean(val_losses, val_cids, val_rng)
                key = (val_nll, k, -float(eta))
                if best is None or key < best[0]:
                    best = (key, {"components": k, "eta": float(eta), "temperature": temp, "cal_nll": cal_nll, "val_nll": val_nll}, model)
            except h6_core.b1_core.NumericalFailure:
                continue
    if best is None:
        raise h6_core.H6Failure("no valid candidate in 1-step GMM grid", "no_valid_candidate")
    return best[1], best[2]


def _evaluate_gaussian_rollout_metrics(
    *,
    origins: np.ndarray,
    cycle_ids: np.ndarray,
    c_start: int,
    c_stop: int,
    target_paths: np.ndarray,  # (N, 6, 3)
    pred_means: np.ndarray,    # (N, 6, 3)
    path_cov: np.ndarray,      # (18, 18)
    innovations: np.ndarray,   # (N, 6, 3)
    linv: np.ndarray,          # (18, 18)
    Q: np.ndarray,             # (3, 3)
    record_id: str,
    fold: int,
    model_tag: str,
    seed_prefix: str,
    clock_es_18d: np.ndarray | None = None,
    clock_mcse_18d: np.ndarray | None = None,
    clock_ep_es: np.ndarray | None = None,
    clock_ep_mcse: np.ndarray | None = None,
    draws_per_block: int = h6_core.DRAWS_PER_BLOCK,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute 18D NLL, 18D ES, endpoint ES, 3-term error decomposition, and 50/80/90% coverage."""
    n = int(origins.size)
    chol_18 = np.linalg.cholesky(h6_core.b1_core._require_spd(path_cov, f"{model_tag} path_cov"))
    target_18 = target_paths.reshape(n, 18)
    mean_18 = pred_means.reshape(n, 18)
    nll_18 = -h6_core.b1_core._logpdf_cholesky(target_18, mean_18, chol_18)

    es_18 = np.empty(n, dtype=np.float64)
    mcse_18 = np.empty(n, dtype=np.float64)
    ep_es = np.empty((n, 3), dtype=np.float64)
    ep_mcse = np.empty((n, 3), dtype=np.float64)
    covg = np.empty((3, n, h6_core.MACRO_STEPS, 3), dtype=np.float64)
    width = np.empty((3, n, h6_core.MACRO_STEPS, 3), dtype=np.float64)
    q_probs = [0.25, 0.75, 0.10, 0.90, 0.05, 0.95]

    for idx, u_val in enumerate(origins):
        u = int(u_val)
        ra = np.random.Generator(np.random.PCG64(h6_core.derive_seed(seed_prefix, record_id, fold, u, model_tag, "A")))
        rb = np.random.Generator(np.random.PCG64(h6_core.derive_seed(seed_prefix, record_id, fold, u, model_tag, "B")))
        da = (mean_18[idx][None, :] + ra.standard_normal((draws_per_block, 18)) @ chol_18.T).reshape(draws_per_block, 6, 3)
        db = (mean_18[idx][None, :] + rb.standard_normal((draws_per_block, 18)) @ chol_18.T).reshape(draws_per_block, 6, 3)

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
    per_cycle: dict[str, Any] = {}
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    for cycle in range(c_start, c_stop):
        mask = cycle_ids == cycle
        c_str = str(cycle)
        dec = h6_dec.decompose_cycle_second_moment(rollout_errors[mask], innovations[mask], linv, Q, path_cov, tolerance=1e-12)
        dec.pop("_matrices")
        es_row = h6_core._summarize_cycle_es(es_18, mcse_18, mask)
        ep_rows: dict[str, Any] = {}
        for ep_i, (ep_name, _) in enumerate(h6_core.ENDPOINT_HORIZONS):
            row_ep = h6_core._summarize_cycle_es(ep_es[:, ep_i], ep_mcse[:, ep_i], mask)
            if clock_ep_es is not None and clock_ep_mcse is not None:
                c_ep = h6_core._summarize_cycle_es(clock_ep_es[:, ep_i], clock_ep_mcse[:, ep_i], mask)
                row_ep["delta_vs_clock_mean"] = row_ep["mean"] - c_ep["mean"]
                row_ep["delta_vs_clock_mcse"] = math.sqrt(row_ep["mcse"] ** 2 + c_ep["mcse"] ** 2)
            ep_rows[ep_name] = row_ep

        step_cov_list = []
        for s in range(h6_core.MACRO_STEPS):
            step_cov_list.append({
                "step": s + 1,
                "coverage_50": float(np.mean(covg[0, mask, s, :])),
                "coverage_80": float(np.mean(covg[1, mask, s, :])),
                "coverage_90": float(np.mean(covg[2, mask, s, :])),
                "width_90": float(np.mean(width[2, mask, s, :])),
            })

        c_dict: dict[str, Any] = {
            "origin_count": int(np.count_nonzero(mask)),
            "nll_18d_mean": float(np.mean(nll_18[mask])),
            "es_18d": es_row,
            "endpoint_es_3d": ep_rows,
            "decomposition_18d": dec["total_18d"],
            "decomposition_per_step": dec["per_step"],
            "step_coverage_means": step_cov_list,
        }
        if clock_es_18d is not None and clock_mcse_18d is not None:
            clk_row = h6_core._summarize_cycle_es(clock_es_18d, clock_mcse_18d, mask)
            c_dict["delta_es_18d_vs_clock"] = {
                "mean": es_row["mean"] - clk_row["mean"],
                "mcse": math.sqrt(es_row["mcse"] ** 2 + clk_row["mcse"] ** 2),
            }
        per_cycle[c_str] = c_dict

    n_cyc = float(len(cycle_keys))
    cyc_es_vals = [per_cycle[c]["es_18d"]["mean"] for c in cycle_keys]
    cyc_es_mcse = math.sqrt(sum(per_cycle[c]["es_18d"]["mcse"] ** 2 for c in cycle_keys)) / n_cyc
    cyc_nll_vals = [per_cycle[c]["nll_18d_mean"] for c in cycle_keys]

    summary_eq: dict[str, Any] = {
        "nll_18d_mean": float(np.mean(cyc_nll_vals)),
        "es_18d_mean": float(np.mean(cyc_es_vals)),
        "es_18d_mcse": cyc_es_mcse,
        "decomposition_18d": {
            key: float(np.mean([per_cycle[c]["decomposition_18d"][key] for c in cycle_keys]))
            for key in ("trace_S_E", "trace_Sigma_W", "trace_excess", "trace_D_mean", "trace_D_var", "trace_D_corr")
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
        vals = [per_cycle[c]["endpoint_es_3d"][ep_name]["mean"] for c in cycle_keys]
        mcses = [per_cycle[c]["endpoint_es_3d"][ep_name]["mcse"] for c in cycle_keys]
        ep_eq = {
            "mean": float(np.mean(vals)),
            "mcse": math.sqrt(sum(m * m for m in mcses)) / n_cyc,
        }
        if clock_ep_es is not None:
            dvals = [per_cycle[c]["endpoint_es_3d"][ep_name]["delta_vs_clock_mean"] for c in cycle_keys]
            dmcs = [per_cycle[c]["endpoint_es_3d"][ep_name]["delta_vs_clock_mcse"] for c in cycle_keys]
            ep_eq["delta_vs_clock_mean"] = float(np.mean(dvals))
            ep_eq["delta_vs_clock_mcse"] = math.sqrt(sum(m * m for m in dmcs)) / n_cyc
            ep_eq["negative_vs_clock_cycles"] = int(sum(v < 0.0 for v in dvals))
        summary_eq[f"endpoint_{ep_name}"] = ep_eq

    if clock_es_18d is not None:
        d18 = [per_cycle[c]["delta_es_18d_vs_clock"]["mean"] for c in cycle_keys]
        dm18 = [per_cycle[c]["delta_es_18d_vs_clock"]["mcse"] for c in cycle_keys]
        summary_eq["delta_es_18d_vs_clock_mean"] = float(np.mean(d18))
        summary_eq["delta_es_18d_vs_clock_mcse"] = math.sqrt(sum(m * m for m in dm18)) / n_cyc
        summary_eq["negative_vs_clock_cycles"] = int(sum(v < 0.0 for v in d18))

    return {
        "cycle_equal_summary": summary_eq,
        "per_cycle": per_cycle,
    }, {"es_18": es_18, "mcse_18": mcse_18, "ep_es": ep_es, "ep_mcse": ep_mcse, "nll_18": nll_18}


def _paired_vs_base(res_cand: Mapping[str, Any], res_base: Mapping[str, Any], arr_cand: Mapping[str, np.ndarray], arr_base: Mapping[str, np.ndarray], cycle_ids: np.ndarray, c_start: int, c_stop: int) -> dict[str, Any]:
    per_cyc = {}
    d_es_list, d_mcse_list, d_nll_list = [], [], []
    ep_d_lists: dict[str, list[float]] = {ep: [] for ep, _ in h6_core.ENDPOINT_HORIZONS}
    for c in range(c_start, c_stop):
        c_str = str(c)
        rc = res_cand["per_cycle"][c_str]
        rb = res_base["per_cycle"][c_str]
        de = rc["es_18d"]["mean"] - rb["es_18d"]["mean"]
        dmc = math.sqrt(rc["es_18d"]["mcse"] ** 2 + rb["es_18d"]["mcse"] ** 2)
        dn = rc["nll_18d_mean"] - rb["nll_18d_mean"]
        ep_d = {}
        for ep, _ in h6_core.ENDPOINT_HORIZONS:
            dep = rc["endpoint_es_3d"][ep]["mean"] - rb["endpoint_es_3d"][ep]["mean"]
            depm = math.sqrt(rc["endpoint_es_3d"][ep]["mcse"] ** 2 + rb["endpoint_es_3d"][ep]["mcse"] ** 2)
            ep_d[ep] = {"delta_es": dep, "mcse": depm}
            ep_d_lists[ep].append(dep)
        per_cyc[c_str] = {"delta_es_18d": de, "mcse_18d": dmc, "delta_nll_18d": dn, "endpoints": ep_d}
        d_es_list.append(de)
        d_mcse_list.append(dmc)
        d_nll_list.append(dn)
    n_cyc = len(d_es_list)
    return {
        "cycle_equal_delta_es_18d_mean": float(np.mean(d_es_list)),
        "cycle_equal_delta_es_18d_mcse": math.sqrt(sum(m * m for m in d_mcse_list)) / n_cyc,
        "negative_es_18d_cycles": int(sum(v < 0.0 for v in d_es_list)),
        "cycle_equal_delta_nll_18d_mean": float(np.mean(d_nll_list)),
        "negative_nll_18d_cycles": int(sum(v < 0.0 for v in d_nll_list)),
        "cycle_equal_endpoint_delta_es": {ep: float(np.mean(vs)) for ep, vs in ep_d_lists.items()},
        "per_cycle": per_cyc,
    }


def evaluate_tonic_fold(
    *,
    y: np.ndarray,
    u_nom: np.ndarray,
    parameters: Mapping[str, Any],
    h6_artifacts: Mapping[str, np.ndarray],
    b1_protocol: Mapping[str, Any],
    h6_protocol: Mapping[str, Any],
    record_id: str,
    fold: int,
    draws_per_block: int = h6_core.DRAWS_PER_BLOCK,
) -> dict[str, Any]:
    edges = np.asarray(parameters["cycle_edges_frame"], dtype=np.int64)
    fold_spec = [f for f in b1_protocol["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
    rec_meta = h6_protocol["source_identity"]["records"][str(record_id)]
    first_frame = float(rec_meta["analysis_phase_round"]["first_frame"])
    half_period = float(rec_meta["analysis_phase_round"]["half_period_frames"])

    chart = h6_core.b1_core.PCAChart.from_json_dict(parameters["pca_chart"])
    x_all = chart.transform(y)
    state_entry = parameters["fit_heads"]["state_h"]
    clock_entry = parameters["fit_heads"]["clock_h"]
    state_model = h6_core.b1_core.ConditionalGMM.from_json_dict(state_entry["model"])
    clock_model = h6_core.b1_core.ConditionalGMM.from_json_dict(clock_entry["model"])
    t_state = float(state_entry["temperature"])
    t_clock = float(clock_entry["temperature"])
    aff = h6_core.extract_state_k1_affine(state_model, t_state)
    linv = h6_dec.build_impulse_response_matrix(aff.A, aff.B, h6_core.MACRO_STEPS)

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

    # =========================================================================
    # Mechanism C2: Causal Pre-Origin Innovation-Bias Tracking on Frozen state_h
    # =========================================================================
    final_cal_cycles = fold_spec["final"]["calibration_cycles"]
    final_test_cycles = fold_spec["final"]["test_cycles"]
    cal_origins, cal_cids, _ = h6_core.enumerate_h6_origins(edges, final_cal_cycles)
    if cal_origins.size == 0:
        raise h6_core.H6Failure(f"no calibration H6 origins for {record_id}_{fold}", "support_failure")

    cal_b_hat = causal_past_innovation_bias(x_all, u_nom, aff, first_frame, half_period, cal_origins)
    test_b_hat = causal_past_innovation_bias(x_all, u_nom, aff, first_frame, half_period, test_origins)

    # Precompute unmodified rollout means and target 18D vectors on calibration H6 origins.
    n_cal = int(cal_origins.size)
    cal_mu_base = np.empty((n_cal, h6_core.MACRO_STEPS, 3), dtype=np.float64)
    cal_target = np.empty((n_cal, h6_core.MACRO_STEPS, 3), dtype=np.float64)
    for idx, u_val in enumerate(cal_origins):
        u = int(u_val)
        step_orig = np.asarray([u + j * h6_core.H for j in range(h6_core.MACRO_STEPS)], dtype=np.int64)
        drv = h6_core.b1_pipeline.driver_features(u_nom, step_orig, h6_core.H, first_frame, half_period)
        offs = aff.b[None, :] + drv @ aff.G.T
        mu_18, _ = h6_core.propagate_var2_six_step_recursive(aff.A, aff.B, aff.Q, x_all[u], x_all[u - h6_core.H], offs)
        cal_mu_base[idx] = mu_18.reshape(h6_core.MACRO_STEPS, 3)
        cal_target[idx] = np.stack([x_all[u + (j + 1) * h6_core.H] for j in range(h6_core.MACRO_STEPS)], axis=0)

    # Step shift vector per origin: L^{-1} (1_6 x b_hat)
    ones_stack = np.kron(np.ones((h6_core.MACRO_STEPS, 1), dtype=np.float64), np.eye(3, dtype=np.float64))  # (18, 3)
    linv_ones = linv @ ones_stack  # (18, 3)
    cal_shift_18 = cal_b_hat @ linv_ones.T  # (n_cal, 18)
    test_shift_18 = test_b_hat @ linv_ones.T  # (n_test, 18)

    cal_curve: list[dict[str, Any]] = []
    best_alpha_pair: tuple[float, float] | None = None
    cal_target_18 = cal_target.reshape(n_cal, 18)
    cal_mu_18 = cal_mu_base.reshape(n_cal, 18)
    for alpha in ALPHA_GRID:
        pred_18 = cal_mu_18 + alpha * cal_shift_18
        nll_cal = -h6_core.b1_core._logpdf_cholesky(cal_target_18, pred_18, chol_state_cov)
        mse_cal = np.sum((cal_target_18 - pred_18) ** 2, axis=1)
        mean_nll = h6_core.b1_pipeline._cycle_equal_mean(nll_cal, cal_cids, final_cal_cycles)
        mean_mse = h6_core.b1_pipeline._cycle_equal_mean(mse_cal, cal_cids, final_cal_cycles)
        cal_curve.append({"alpha": alpha, "cal_18d_nll": mean_nll, "cal_18d_mse_trace": mean_mse})
        cand = (mean_nll, alpha)
        if best_alpha_pair is None or cand < best_alpha_pair:
            best_alpha_pair = cand
    assert best_alpha_pair is not None
    alpha_star = float(best_alpha_pair[1])

    # Precompute base 1-step realized innovations on final_test
    n_test = int(test_origins.size)
    base_innovs = np.empty((n_test, h6_core.MACRO_STEPS, 3), dtype=np.float64)
    for idx, u_val in enumerate(test_origins):
        u = int(u_val)
        step_orig = np.asarray([u + j * h6_core.H for j in range(h6_core.MACRO_STEPS)], dtype=np.int64)
        drv = h6_core.b1_pipeline.driver_features(u_nom, step_orig, h6_core.H, first_frame, half_period)
        pred_1 = aff.b[None, :] + x_all[step_orig] @ aff.A.T + x_all[step_orig - h6_core.H] @ aff.B.T + drv @ aff.G.T
        base_innovs[idx] = x_all[step_orig + h6_core.H] - pred_1

    unique_alphas = sorted(set((0.0, 0.5, 1.0, alpha_star)))
    c2_arms: dict[str, Any] = {}
    c2_arrays: dict[str, dict[str, np.ndarray]] = {}
    c_start, c_stop = int(final_test_cycles[0]), int(final_test_cycles[1])

    for alpha in unique_alphas:
        a_key = f"alpha_{alpha:.1f}"
        pred_means = (test_state_mean_base.reshape(n_test, 18) + alpha * test_shift_18).reshape(n_test, h6_core.MACRO_STEPS, 3)
        mod_innovs = base_innovs - alpha * test_b_hat[:, None, :]
        arm_res, arm_arr = _evaluate_gaussian_rollout_metrics(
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
            model_tag=a_key,
            seed_prefix="TOYOSHIMA-H6-TONIC-C2",
            clock_es_18d=clock_es_18d,
            clock_mcse_18d=clock_mcse_18d,
            clock_ep_es=clock_ep_es,
            clock_ep_mcse=clock_ep_mcse,
            draws_per_block=draws_per_block,
        )
        c2_arms[a_key] = arm_res
        c2_arrays[a_key] = arm_arr

    base_key = "alpha_0.0"
    c2_vs_base = {
        a_key: _paired_vs_base(c2_arms[a_key], c2_arms[base_key], c2_arrays[a_key], c2_arrays[base_key], test_cycle_ids, c_start, c_stop)
        for a_key in c2_arms if a_key != base_key
    }

    # =========================================================================
    # Mechanism C1: Refitted 1-Step Kernel with Causal 174-Frame Slow Mean
    # =========================================================================
    def build_b1_support_stage(ranges: Sequence[Sequence[int]]) -> dict[str, Any]:
        pieces = [h6_core.b1_pipeline.origins_for_cycle_range(edges, cr) for cr in ranges]
        counts = tuple(int(p.size) for p in pieces)
        fit_stop = int(ranges[0][1])
        st_chart = h6_core.b1_core.PCAChart.fit(y[int(edges[0]) : int(edges[fit_stop])])
        st_x = st_chart.transform(y)
        st_tonic = causal_running_mean_174(st_x, h6_core.FUTURE_FRAMES)
        orig = np.concatenate(pieces)
        cids = h6_core.b1_pipeline._origin_cycle_ids(orig, edges)
        d1 = h6_core.b1_pipeline.driver_features(u_nom, orig, h6_core.H, first_frame, half_period)
        d2 = h6_core.b1_pipeline.driver_features(u_nom, orig + h6_core.H, h6_core.H, first_frame, half_period)
        x0 = st_x[orig]
        xminus = st_x[orig - h6_core.H]
        x1 = st_x[orig + h6_core.H]
        x2 = st_x[orig + 2 * h6_core.H]
        ton = st_tonic[orig]
        y_cur = y[orig]
        offsets = np.cumsum((0,) + counts)
        sls = tuple(slice(int(offsets[i]), int(offsets[i + 1])) for i in range(len(counts)))
        return {
            "chart": st_chart,
            "x_all": st_x,
            "tonic_all": st_tonic,
            "origins": orig,
            "cycle_ids": cids,
            "x1": x1,
            "x2": x2,
            "inputs": {
                "state_tonic_aug_h": np.column_stack((x0, xminus, ton, d1)),
                "fullY_state_one_h": np.column_stack((y_cur, xminus, d1)),
                "fullY_tonic_aug_h": np.column_stack((y_cur, xminus, ton, d1)),
            },
            # Hold causal origin tonic_u fixed across step 2 in validation, matching rollout.
            "later_tonic_state": np.column_stack((x1, x0, ton, d2)),
            "slices": sls,
            "cycle_ranges": tuple((int(a), int(b)) for a, b in ranges),
        }

    inner_b1 = build_b1_support_stage((
        fold_spec["inner"]["fit_cycles"],
        fold_spec["inner"]["calibration_cycles"],
        fold_spec["inner"]["validation_cycles"],
    ))
    final_b1 = build_b1_support_stage((
        fold_spec["final"]["fit_cycles"],
        fold_spec["final"]["calibration_cycles"],
        fold_spec["final"]["test_cycles"],
    ))

    fit_sl, cal_sl, tst_sl = final_b1["slices"]
    in_fit, in_cal, in_val = inner_b1["slices"]
    in_fit_w = h6_core.b1_pipeline.cycle_balanced_weights(inner_b1["cycle_ids"][in_fit], inner_b1["cycle_ranges"][0])
    fin_fit_w = h6_core.b1_pipeline.cycle_balanced_weights(final_b1["cycle_ids"][fit_sl], final_b1["cycle_ranges"][0])

    # Fit state_tonic_aug_h (selected by composed 2h validation NLL)
    sel_tonic, _ = _fit_1step_head(
        x_fit=inner_b1["inputs"]["state_tonic_aug_h"][in_fit],
        z_fit=inner_b1["x1"][in_fit],
        w_fit=in_fit_w,
        x_cal=inner_b1["inputs"]["state_tonic_aug_h"][in_cal],
        z_cal=inner_b1["x1"][in_cal],
        cal_cids=inner_b1["cycle_ids"][in_cal],
        cal_rng=inner_b1["cycle_ranges"][1],
        x_val_first=inner_b1["inputs"]["state_tonic_aug_h"][in_val],
        z_val_first=inner_b1["x1"][in_val],
        val_cids=inner_b1["cycle_ids"][in_val],
        val_rng=inner_b1["cycle_ranges"][2],
        x_val_later=inner_b1["later_tonic_state"][in_val],
        z_val_later=inner_b1["x2"][in_val],
    )
    final_tonic_model = h6_core.b1_core.fit_conditional_gmm(
        final_b1["inputs"]["state_tonic_aug_h"][fit_sl],
        final_b1["x1"][fit_sl],
        fin_fit_w,
        components=int(sel_tonic["components"]),
        eta=float(sel_tonic["eta"]),
    )
    t_tonic_final, cal_nll_tonic = _select_temp_3d(
        final_tonic_model,
        final_b1["inputs"]["state_tonic_aug_h"][cal_sl],
        final_b1["x1"][cal_sl],
        final_b1["cycle_ids"][cal_sl],
        final_b1["cycle_ranges"][1],
    )

    # Fit fullY_state_one_h vs fullY_tonic_aug_h (1-step native 3D NLL on full Y + x_{t-29} + D_h)
    c1_one_step_models: dict[str, Any] = {}
    c1_one_step_nll_b1: dict[str, np.ndarray] = {}
    for m_id in ("fullY_state_one_h", "fullY_tonic_aug_h"):
        sel_m, _ = _fit_1step_head(
            x_fit=inner_b1["inputs"][m_id][in_fit],
            z_fit=inner_b1["x1"][in_fit],
            w_fit=in_fit_w,
            x_cal=inner_b1["inputs"][m_id][in_cal],
            z_cal=inner_b1["x1"][in_cal],
            cal_cids=inner_b1["cycle_ids"][in_cal],
            cal_rng=inner_b1["cycle_ranges"][1],
            x_val_first=inner_b1["inputs"][m_id][in_val],
            z_val_first=inner_b1["x1"][in_val],
            val_cids=inner_b1["cycle_ids"][in_val],
            val_rng=inner_b1["cycle_ranges"][2],
        )
        f_mod = h6_core.b1_core.fit_conditional_gmm(
            final_b1["inputs"][m_id][fit_sl],
            final_b1["x1"][fit_sl],
            fin_fit_w,
            components=int(sel_m["components"]),
            eta=float(sel_m["eta"]),
        )
        t_f, cal_f = _select_temp_3d(f_mod, final_b1["inputs"][m_id][cal_sl], final_b1["x1"][cal_sl], final_b1["cycle_ids"][cal_sl], final_b1["cycle_ranges"][1])
        c1_one_step_models[m_id] = {"K": int(sel_m["components"]), "eta": float(sel_m["eta"]), "T_inner": float(sel_m["temperature"]), "T_final": t_f, "final_cal_nll": cal_f}
        c1_one_step_nll_b1[m_id] = -f_mod.logpdf(final_b1["inputs"][m_id][tst_sl], final_b1["x1"][tst_sl], t_f)

    # Also compute frozen B1 state_h and state_tonic_aug_h 1-step NLL on B1 test origins & H6 origin subset
    b1_test_orig = final_b1["origins"][tst_sl]
    b1_test_cids = final_b1["cycle_ids"][tst_sl]
    orig_to_b1_idx = {int(o): i for i, o in enumerate(b1_test_orig)}
    h6_in_b1_idx = np.asarray([orig_to_b1_idx[int(o)] for o in test_origins], dtype=np.int64)

    nll_tonic_1step = -final_tonic_model.logpdf(final_b1["inputs"]["state_tonic_aug_h"][tst_sl], final_b1["x1"][tst_sl], t_tonic_final)
    b1_d1 = h6_core.b1_pipeline.driver_features(u_nom, b1_test_orig, h6_core.H, first_frame, half_period)
    b1_state_in = np.column_stack((final_b1["x_all"][b1_test_orig], final_b1["x_all"][b1_test_orig - h6_core.H], b1_d1))
    nll_state_1step = -state_model.logpdf(b1_state_in, final_b1["x1"][tst_sl], t_state)

    one_step_fullY_diff_b1 = h6_core.b1_pipeline._cycle_equal_mean(
        c1_one_step_nll_b1["fullY_tonic_aug_h"] - c1_one_step_nll_b1["fullY_state_one_h"], b1_test_cids, final_test_cycles
    )
    one_step_fullY_diff_h6 = h6_core.b1_pipeline._cycle_equal_mean(
        (c1_one_step_nll_b1["fullY_tonic_aug_h"] - c1_one_step_nll_b1["fullY_state_one_h"])[h6_in_b1_idx], test_cycle_ids, final_test_cycles
    )
    one_step_state_diff_b1 = h6_core.b1_pipeline._cycle_equal_mean(nll_tonic_1step - nll_state_1step, b1_test_cids, final_test_cycles)
    one_step_state_diff_h6 = h6_core.b1_pipeline._cycle_equal_mean(
        (nll_tonic_1step - nll_state_1step)[h6_in_b1_idx], test_cycle_ids, final_test_cycles
    )

    # 6-step H6 Rollout of state_tonic_aug_h (holding causal x_bar_{u, 174} fixed over j=1..6)
    tonic_all = causal_running_mean_174(x_all, h6_core.FUTURE_FRAMES)
    if final_tonic_model.components == 1:
        A_t, B_t, C_ton, G_t, b_t, Q_t = _extract_k1_tonic_affine(final_tonic_model, t_tonic_final)
        F_t = np.block([[A_t, B_t], [np.eye(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)]])
        rho_tonic = float(np.max(np.abs(np.linalg.eigvals(F_t))))
        linv_t = h6_dec.build_impulse_response_matrix(A_t, B_t, h6_core.MACRO_STEPS)
        _, tonic_cov_18 = h6_core.propagate_var2_six_step_recursive(A_t, B_t, Q_t, np.zeros(3), np.zeros(3), np.zeros((6, 3)))

        tonic_means = np.empty((n_test, h6_core.MACRO_STEPS, 3), dtype=np.float64)
        tonic_innovs = np.empty((n_test, h6_core.MACRO_STEPS, 3), dtype=np.float64)
        for idx, u_val in enumerate(test_origins):
            u = int(u_val)
            ton_u = tonic_all[u]
            step_orig = np.asarray([u + j * h6_core.H for j in range(h6_core.MACRO_STEPS)], dtype=np.int64)
            drv = h6_core.b1_pipeline.driver_features(u_nom, step_orig, h6_core.H, first_frame, half_period)
            step_off = b_t[None, :] + (C_ton @ ton_u)[None, :] + drv @ G_t.T
            mu_18, _ = h6_core.propagate_var2_six_step_recursive(A_t, B_t, Q_t, x_all[u], x_all[u - h6_core.H], step_off)
            tonic_means[idx] = mu_18.reshape(h6_core.MACRO_STEPS, 3)
            pred_1 = step_off + x_all[step_orig] @ A_t.T + x_all[step_orig - h6_core.H] @ B_t.T
            tonic_innovs[idx] = x_all[step_orig + h6_core.H] - pred_1

        c1_rollout, c1_arr = _evaluate_gaussian_rollout_metrics(
            origins=test_origins,
            cycle_ids=test_cycle_ids,
            c_start=c_start,
            c_stop=c_stop,
            target_paths=test_target_paths,
            pred_means=tonic_means,
            path_cov=tonic_cov_18,
            innovations=tonic_innovs,
            linv=linv_t,
            Q=Q_t,
            record_id=record_id,
            fold=fold,
            model_tag="state_tonic_aug_h",
            seed_prefix="TOYOSHIMA-H6-TONIC-C1",
            clock_es_18d=clock_es_18d,
            clock_mcse_18d=clock_mcse_18d,
            clock_ep_es=clock_ep_es,
            clock_ep_mcse=clock_ep_mcse,
            draws_per_block=draws_per_block,
        )
        c1_vs_base = _paired_vs_base(c1_rollout, c2_arms[base_key], c1_arr, c2_arrays[base_key], test_cycle_ids, c_start, c_stop)
    else:
        # Handle K=2 mixture rollout autoregressively step-by-step.
        rho_tonic = None
        es_18_k2 = np.empty(n_test, dtype=np.float64)
        mcse_18_k2 = np.empty(n_test, dtype=np.float64)
        ep_es_k2 = np.empty((n_test, 3), dtype=np.float64)
        ep_mcse_k2 = np.empty((n_test, 3), dtype=np.float64)
        rollout_err_k2 = np.empty((n_test, h6_core.MACRO_STEPS, 3), dtype=np.float64)
        covg_k2 = np.empty((3, n_test, h6_core.MACRO_STEPS, 3), dtype=np.float64)
        width_k2 = np.empty((3, n_test, h6_core.MACRO_STEPS, 3), dtype=np.float64)
        q_probs = [0.25, 0.75, 0.10, 0.90, 0.05, 0.95]

        for idx, u_val in enumerate(test_origins):
            u = int(u_val)
            ton_u = tonic_all[u]
            step_orig = np.asarray([u + j * h6_core.H for j in range(h6_core.MACRO_STEPS)], dtype=np.int64)
            drv = h6_core.b1_pipeline.driver_features(u_nom, step_orig, h6_core.H, first_frame, half_period)
            draws_pair = []
            for stream in ("A", "B"):
                rng = np.random.Generator(np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-TONIC-C1", record_id, fold, u, "state_tonic_aug_h", stream)))
                block = np.empty((draws_per_block, h6_core.MACRO_STEPS, 3), dtype=np.float64)
                for i in range(draws_per_block):
                    curr = x_all[u].copy()
                    prev = x_all[u - h6_core.H].copy()
                    for j in range(h6_core.MACRO_STEPS):
                        inp = np.concatenate((curr, prev, ton_u, drv[j]))[None, :]
                        nxt = final_tonic_model.sample_one(inp, rng, t_tonic_final)
                        block[i, j] = nxt
                        prev = curr
                        curr = nxt
                draws_pair.append(block)
            da, db = draws_pair
            es_18_k2[idx], mcse_18_k2[idx] = h6_core._energy_score_pairs(da.reshape(draws_per_block, 18), db.reshape(draws_per_block, 18), test_target_paths[idx].reshape(18))
            for ep_i, (_, step_idx) in enumerate(h6_core.ENDPOINT_HORIZONS):
                ep_es_k2[idx, ep_i], ep_mcse_k2[idx, ep_i] = h6_core._energy_score_pairs(da[:, step_idx, :], db[:, step_idx, :], test_target_paths[idx, step_idx, :])
            pooled = np.concatenate((da, db), axis=0)
            rollout_err_k2[idx] = test_target_paths[idx] - np.mean(pooled, axis=0)
            qs = np.quantile(pooled, q_probs, axis=0)
            for lvl_i in range(3):
                low, high = qs[2 * lvl_i], qs[2 * lvl_i + 1]
                width_k2[lvl_i, idx] = high - low
                covg_k2[lvl_i, idx] = ((test_target_paths[idx] >= low) & (test_target_paths[idx] <= high)).astype(np.float64)

        per_cyc_k2 = {}
        cyc_keys = [str(c) for c in range(c_start, c_stop)]
        for c in range(c_start, c_stop):
            mask = test_cycle_ids == c
            c_str = str(c)
            es_row = h6_core._summarize_cycle_es(es_18_k2, mcse_18_k2, mask)
            clk_row = h6_core._summarize_cycle_es(clock_es_18d, clock_mcse_18d, mask)
            ep_rows = {}
            for ep_i, (ep_name, _) in enumerate(h6_core.ENDPOINT_HORIZONS):
                r_ep = h6_core._summarize_cycle_es(ep_es_k2[:, ep_i], ep_mcse_k2[:, ep_i], mask)
                c_ep = h6_core._summarize_cycle_es(clock_ep_es[:, ep_i], clock_ep_mcse[:, ep_i], mask)
                r_ep["delta_vs_clock_mean"] = r_ep["mean"] - c_ep["mean"]
                r_ep["delta_vs_clock_mcse"] = math.sqrt(r_ep["mcse"] ** 2 + c_ep["mcse"] ** 2)
                ep_rows[ep_name] = r_ep
            mse_18_c = float(np.mean(np.sum(rollout_err_k2[mask].reshape(-1, 18) ** 2, axis=1)))
            per_cyc_k2[c_str] = {
                "origin_count": int(np.count_nonzero(mask)),
                "nll_18d_mean": None,
                "es_18d": es_row,
                "delta_es_18d_vs_clock": {"mean": es_row["mean"] - clk_row["mean"], "mcse": math.sqrt(es_row["mcse"] ** 2 + clk_row["mcse"] ** 2)},
                "endpoint_es_3d": ep_rows,
                "decomposition_18d": {"trace_S_E": mse_18_c, "trace_Sigma_W": None, "trace_excess": None, "trace_D_mean": None, "trace_D_var": None, "trace_D_corr": None},
                "step_coverage_means": [{"step": s + 1, "coverage_50": float(np.mean(covg_k2[0, mask, s, :])), "coverage_80": float(np.mean(covg_k2[1, mask, s, :])), "coverage_90": float(np.mean(covg_k2[2, mask, s, :])), "width_90": float(np.mean(width_k2[2, mask, s, :]))} for s in range(h6_core.MACRO_STEPS)],
            }
        n_cyc = float(len(cyc_keys))
        eq_k2 = {
            "nll_18d_mean": None,
            "es_18d_mean": float(np.mean([per_cyc_k2[c]["es_18d"]["mean"] for c in cyc_keys])),
            "es_18d_mcse": math.sqrt(sum(per_cyc_k2[c]["es_18d"]["mcse"] ** 2 for c in cyc_keys)) / n_cyc,
            "delta_es_18d_vs_clock_mean": float(np.mean([per_cyc_k2[c]["delta_es_18d_vs_clock"]["mean"] for c in cyc_keys])),
            "delta_es_18d_vs_clock_mcse": math.sqrt(sum(per_cyc_k2[c]["delta_es_18d_vs_clock"]["mcse"] ** 2 for c in cyc_keys)) / n_cyc,
            "negative_vs_clock_cycles": int(sum(per_cyc_k2[c]["delta_es_18d_vs_clock"]["mean"] < 0.0 for c in cyc_keys)),
            "decomposition_18d": {"trace_S_E": float(np.mean([per_cyc_k2[c]["decomposition_18d"]["trace_S_E"] for c in cyc_keys]))},
            "step_coverage_means": [{"step": s + 1, "coverage_50": float(np.mean([per_cyc_k2[c]["step_coverage_means"][s]["coverage_50"] for c in cyc_keys])), "coverage_80": float(np.mean([per_cyc_k2[c]["step_coverage_means"][s]["coverage_80"] for c in cyc_keys])), "coverage_90": float(np.mean([per_cyc_k2[c]["step_coverage_means"][s]["coverage_90"] for c in cyc_keys])), "width_90": float(np.mean([per_cyc_k2[c]["step_coverage_means"][s]["width_90"] for c in cyc_keys]))} for s in range(h6_core.MACRO_STEPS)],
        }
        for ep_name, _ in h6_core.ENDPOINT_HORIZONS:
            dvals = [per_cyc_k2[c]["endpoint_es_3d"][ep_name]["delta_vs_clock_mean"] for c in cyc_keys]
            dmcs = [per_cyc_k2[c]["endpoint_es_3d"][ep_name]["delta_vs_clock_mcse"] for c in cyc_keys]
            eq_k2[f"endpoint_{ep_name}"] = {
                "mean": float(np.mean([per_cyc_k2[c]["endpoint_es_3d"][ep_name]["mean"] for c in cyc_keys])),
                "mcse": math.sqrt(sum(per_cyc_k2[c]["endpoint_es_3d"][ep_name]["mcse"] ** 2 for c in cyc_keys)) / n_cyc,
                "delta_vs_clock_mean": float(np.mean(dvals)),
                "delta_vs_clock_mcse": math.sqrt(sum(m * m for m in dmcs)) / n_cyc,
                "negative_vs_clock_cycles": int(sum(v < 0.0 for v in dvals)),
            }
        c1_rollout = {"cycle_equal_summary": eq_k2, "per_cycle": per_cyc_k2}
        # Paired ES comparison vs base (alpha=0.0)
        c1_arr = {"es_18": es_18_k2, "mcse_18": mcse_18_k2, "ep_es": ep_es_k2, "ep_mcse": ep_mcse_k2}
        d_es_l, d_mc_l = [], []
        ep_l = {ep: [] for ep, _ in h6_core.ENDPOINT_HORIZONS}
        cyc_vs = {}
        for c_str in cyc_keys:
            rc = c1_rollout["per_cycle"][c_str]
            rb = c2_arms[base_key]["per_cycle"][c_str]
            de = rc["es_18d"]["mean"] - rb["es_18d"]["mean"]
            dmc = math.sqrt(rc["es_18d"]["mcse"] ** 2 + rb["es_18d"]["mcse"] ** 2)
            ep_d = {ep: {"delta_es": rc["endpoint_es_3d"][ep]["mean"] - rb["endpoint_es_3d"][ep]["mean"], "mcse": math.sqrt(rc["endpoint_es_3d"][ep]["mcse"] ** 2 + rb["endpoint_es_3d"][ep]["mcse"] ** 2)} for ep, _ in h6_core.ENDPOINT_HORIZONS}
            for ep in ep_l:
                ep_l[ep].append(ep_d[ep]["delta_es"])
            cyc_vs[c_str] = {"delta_es_18d": de, "mcse_18d": dmc, "delta_nll_18d": None, "endpoints": ep_d}
            d_es_l.append(de); d_mc_l.append(dmc)
        c1_vs_base = {
            "cycle_equal_delta_es_18d_mean": float(np.mean(d_es_l)),
            "cycle_equal_delta_es_18d_mcse": math.sqrt(sum(m * m for m in d_mc_l)) / n_cyc,
            "negative_es_18d_cycles": int(sum(v < 0.0 for v in d_es_l)),
            "cycle_equal_delta_nll_18d_mean": None,
            "cycle_equal_endpoint_delta_es": {ep: float(np.mean(vs)) for ep, vs in ep_l.items()},
            "per_cycle": cyc_vs,
        }

    return {
        "record_id": str(record_id),
        "outer_fold": int(fold),
        "h6_origin_count": n_test,
        "c2_causal_debias": {
            "alpha_star_cal_selected": alpha_star,
            "cal_curve": cal_curve,
            "arms": c2_arms,
            "paired_vs_unmodified_state_h": c2_vs_base,
        },
        "c1_tonic_augmented": {
            "state_tonic_aug_config": {
                "K": int(sel_tonic["components"]),
                "eta": float(sel_tonic["eta"]),
                "T_inner": float(sel_tonic["temperature"]),
                "T_final": t_tonic_final,
                "final_cal_nll": cal_nll_tonic,
                "spectral_radius": rho_tonic,
            },
            "one_step_models_config": c1_one_step_models,
            "one_step_delta_nll_fullY_tonic_minus_fullY_state": {
                "b1_test_origins_count": int(b1_test_orig.size),
                "b1_test_cycle_equal_mean": one_step_fullY_diff_b1,
                "h6_test_origins_count": n_test,
                "h6_test_cycle_equal_mean": one_step_fullY_diff_h6,
            },
            "one_step_delta_nll_state_tonic_minus_frozen_state_h": {
                "b1_test_cycle_equal_mean": one_step_state_diff_b1,
                "h6_test_cycle_equal_mean": one_step_state_diff_h6,
            },
            "rollout": c1_rollout,
            "paired_vs_unmodified_state_h": c1_vs_base,
        },
    }


def run_tonic_slow_baseline(run_dir: Path = DEFAULT_RUN_DIR, output_path: Path = DEFAULT_OUTPUT_PATH) -> dict[str, Any]:
    h6_protocol, h6_sha = h6_core.load_protocol()
    b1_protocol = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest = h6_core.strict_json_load(run_dir / "run_manifest.json")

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
        param_meta = manifest["frozen_model_parameters"][key]
        parameters = h6_core.strict_json_load(Path(param_meta["path"]))
        art_meta = manifest["artifact_index"][key]
        with np.load(Path(art_meta["artifacts_path"]), allow_pickle=False) as z:
            h6_arrays = {name: np.asarray(z[name]) for name in z.files}
        y, u_nom = record_cache[record_id]
        tasks[key] = evaluate_tonic_fold(
            y=y,
            u_nom=u_nom,
            parameters=parameters,
            h6_artifacts=h6_arrays,
            b1_protocol=b1_protocol,
            h6_protocol=h6_protocol,
            record_id=record_id,
            fold=fold,
        )

    payload = {
        "schema": "omp.toyoshima.rollout_h6_tonic_slow_baseline.v1",
        "status": "ok",
        "h6_protocol_sha256": h6_sha,
        "source_run_dir": run_dir.as_posix(),
        "tasks": tasks,
    }
    output_path.write_text(
        json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    res = run_tonic_slow_baseline()
    compact = {}
    for k, tv in res["tasks"].items():
        c2 = tv["c2_causal_debias"]
        astar = c2["alpha_star_cal_selected"]
        a_key = f"alpha_{astar:.1f}"
        c1 = tv["c1_tonic_augmented"]
        compact[k] = {
            "C2_alpha_star": astar,
            "C2_vs_base_alpha_star": c2["paired_vs_unmodified_state_h"].get(a_key, {"note": "alpha_star == 0.0"}),
            "C2_vs_base_alpha_1.0": c2["paired_vs_unmodified_state_h"]["alpha_1.0"],
            "C1_config": c1["state_tonic_aug_config"],
            "C1_1step_fullY_diff_h6": c1["one_step_delta_nll_fullY_tonic_minus_fullY_state"]["h6_test_cycle_equal_mean"],
            "C1_1step_state_diff_h6": c1["one_step_delta_nll_state_tonic_minus_frozen_state_h"]["h6_test_cycle_equal_mean"],
            "C1_vs_base": c1["paired_vs_unmodified_state_h"],
        }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
