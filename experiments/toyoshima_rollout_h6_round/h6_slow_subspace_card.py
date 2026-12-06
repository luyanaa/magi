"""Direction 1 (H6-SLOW-SUBSPACE): Fit-only low-rank orthogonal-complement readouts & rollout."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import solve_triangular

ROUND_DIR = Path(__file__).resolve().parent
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_direct_6h_card as h6_dir
import h6_error_decomposition as h6_dec
import h6_tonic_slow_baseline_card as h6_ton

DEFAULT_RUN_DIR = ROUND_DIR / "runs" / "rollout_h6_20261116T053253200676Z_f569117fe0"
DEFAULT_OUTPUT_PATH = ROUND_DIR / "slow_subspace_results.json"

ETA_GRID = h6_core.b1_core.ETA_GRID
TEMPERATURE_GRID = tuple(10.0 ** (-1.0 + 0.025 * j) for j in range(81))
DS_GRID = (1, 2)
RRR_LAMBDA_GRID = (100.0, 1000.0)
ALPHA_GRID = tuple(round(0.1 * i, 1) for i in range(11))


def compute_orthogonal_complement(y: np.ndarray, chart: h6_core.b1_core.PCAChart) -> np.ndarray:
    """Compute standardized neural residuals orthogonal to the fit-only 3D PCA subspace."""
    standardized = (np.asarray(y, dtype=np.float64) - chart.mean[None, :]) / chart.scale[None, :]
    proj = standardized @ chart.components  # (T, 3)
    y_perp = standardized - proj @ chart.components.T
    max_dot = float(np.max(np.abs(y_perp @ chart.components)))
    if max_dot > 1e-11:
        raise h6_core.H6Failure(f"orthogonal complement leakage onto PCA components: {max_dot}", "orthogonality_error")
    return y_perp


def _pivot_sign(matrix: np.ndarray) -> np.ndarray:
    out = matrix.copy()
    for col in range(out.shape[1]):
        pivot = int(np.argmax(np.abs(out[:, col])))
        if out[pivot, col] < 0.0:
            out[:, col] *= -1.0
    return out


def _standardize_by_fit_slice(raw_z: np.ndarray, fit_frame_slice: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fit_block = raw_z[fit_frame_slice]
    mean = np.mean(fit_block, axis=0)
    sd = np.maximum(np.std(fit_block, axis=0, ddof=0), 1e-8)
    return (raw_z - mean[None, :]) / sd[None, :], mean, sd


def fit_slow_pca_perp_readout(
    y_perp: np.ndarray,
    fit_frame_slice: slice,
    ds: int,
    window: int = h6_core.FUTURE_FRAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """Family A: Unsupervised slow-mean orthogonal modes computed strictly from fit_frame_slice."""
    slow_fit = h6_ton.causal_running_mean_174(y_perp[fit_frame_slice], window)
    mu_fit = np.mean(y_perp[fit_frame_slice], axis=0)
    centered_slow = slow_fit - np.mean(slow_fit, axis=0, keepdims=True)
    cov_slow = (centered_slow.T @ centered_slow) / float(centered_slow.shape[0])
    cov_slow = (cov_slow + cov_slow.T) * 0.5
    eigvals, eigvecs = np.linalg.eigh(cov_slow)
    order = np.argsort(-eigvals, kind="stable")[:ds]
    w_slow = _pivot_sign(eigvecs[:, order])
    raw_z = (y_perp - mu_fit[None, :]) @ w_slow
    z_all, _, _ = _standardize_by_fit_slice(raw_z, fit_frame_slice)
    return z_all, w_slow


def _weighted_rrr_projection(
    u_fit: np.ndarray,
    target_fit: np.ndarray,
    weights_norm: np.ndarray,
    lam: float,
    ds: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve weighted ridge U_fit -> target_fit and extract rank-ds reduced-rank right factor."""
    d_y = u_fit.shape[1]
    gram = u_fit.T @ (weights_norm[:, None] * u_fit) + float(lam) * np.eye(d_y, dtype=np.float64)
    rhs = u_fit.T @ (weights_norm[:, None] * target_fit)
    lower = np.linalg.cholesky((gram + gram.T) * 0.5)
    b_hat = h6_core.b1_core._chol_solve(lower, rhs)  # (d_y, d_out)
    weighted_fitted = np.sqrt(weights_norm)[:, None] * (u_fit @ b_hat)
    _, _, vt = np.linalg.svd(weighted_fitted, full_matrices=False)
    v_top = vt[:ds, :].T  # (d_out, ds)
    w_rrr = _pivot_sign(b_hat @ v_top)  # (d_y, ds)
    return w_rrr, b_hat, vt


def fit_rrr_perp_readout(
    *,
    y_perp: np.ndarray,
    x_all: np.ndarray,
    u_nom: np.ndarray,
    edges: np.ndarray,
    fit_cycles: Sequence[int],
    fit_frame_slice: slice,
    first_frame: float,
    half_period: float,
    lam: float,
    ds: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Family B: Supervised reduced-rank ridge predictive modes fitted strictly on fit_cycles H6 origins."""
    orig_fit, cids_fit, _ = h6_core.enumerate_h6_origins(edges, fit_cycles)
    if orig_fit.size < 2:
        raise h6_core.H6Failure("insufficient fit H6 origins for RRR_perp", "support_failure")
    w_fit = h6_core.b1_pipeline.cycle_balanced_weights(cids_fit, fit_cycles)
    w_norm = h6_core.b1_core._weights(w_fit, orig_fit.size)

    scaler_perp = h6_core.b1_core.WeightedScaler.fit(y_perp[orig_fit], w_norm, "variance")
    u_fit = scaler_perp.transform(y_perp[orig_fit])

    d6h_fit = h6_dir.build_driver_6h(u_nom, orig_fit, first_frame, half_period)
    c_fit = np.column_stack((x_all[orig_fit], x_all[orig_fit - h6_core.H], d6h_fit))
    target_18_fit = np.concatenate(
        [x_all[orig_fit + (j + 1) * h6_core.H] for j in range(h6_core.MACRO_STEPS)],
        axis=1,
    )
    base_ridge = h6_core.b1_core.fit_gaussian_ridge(c_fit, target_18_fit, w_norm, 10.0)
    r_fit = target_18_fit - base_ridge.predict(c_fit)

    w_rrr, _, _ = _weighted_rrr_projection(u_fit, r_fit, w_norm, lam, ds)
    raw_z = scaler_perp.transform(y_perp) @ w_rrr
    z_all, _, _ = _standardize_by_fit_slice(raw_z, fit_frame_slice)
    return z_all, w_rrr


def extract_k1_generic_affine(
    model: h6_core.b1_core.ConditionalGMM,
    d: int,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Extract (A_d, B_d, G_d, b_d, Q_d, spectral_radius) from K=1 ConditionalGMM over d-D state."""
    expected_in = 2 * d + 37
    if model.components != 1 or model.input_dimension != expected_in or model.output_dimension != d:
        raise h6_core.H6Failure(
            f"generic K=1 model shape mismatch: expected ({expected_in}->{d}), got ({model.input_dimension}->{model.output_dimension})",
            "model_contract_error",
        )
    joint_mean = np.asarray(model.joint_means[0], dtype=np.float64)
    joint_cov = np.asarray(model.joint_covariances[0], dtype=np.float64)
    mu_x, mu_z = joint_mean[:expected_in], joint_mean[expected_in:]
    sigma_xx = h6_core.b1_core._require_spd(joint_cov[:expected_in, :expected_in], "generic sigma_xx")
    lower_x = np.linalg.cholesky(sigma_xx)
    sigma_xz = joint_cov[:expected_in, expected_in:]
    sigma_zz = joint_cov[expected_in:, expected_in:]
    h_mat = h6_core.b1_core._chol_solve(lower_x, sigma_xz).T

    input_scale = np.asarray(model.input_scaler.scale, dtype=np.float64)
    input_mean = np.asarray(model.input_scaler.mean, dtype=np.float64)
    beta_raw = h_mat / input_scale[None, :]
    b_d = mu_z - h_mat @ (mu_x + input_mean / input_scale)
    A_d = beta_raw[:, :d].copy()
    B_d = beta_raw[:, d : 2 * d].copy()
    G_d = beta_raw[:, 2 * d :].copy()

    cond_cov = h6_core.b1_core._require_spd(
        sigma_zz - sigma_xz.T @ h6_core.b1_core._chol_solve(lower_x, sigma_xz),
        "generic cond_cov",
    )
    Q_d = h6_core.b1_core._require_spd(float(temperature) * cond_cov, "generic scaled Q_d")
    F_d = np.block([[A_d, B_d], [np.eye(d, dtype=np.float64), np.zeros((d, d), dtype=np.float64)]])
    rho_d = float(np.max(np.abs(np.linalg.eigvals(F_d))))
    return A_d, B_d, G_d, b_d, Q_d, rho_d


def propagate_var2_six_step_generic(
    A_d: np.ndarray,
    B_d: np.ndarray,
    Q_d: np.ndarray,
    x0_d: np.ndarray,
    xminus_d: np.ndarray,
    step_offsets_d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate exact 6-step mean (6d,) and (6d, 6d) covariance for d-dimensional VAR(2)."""
    d = A_d.shape[0]
    F_d = np.block([[A_d, B_d], [np.eye(d, dtype=np.float64), np.zeros((d, d), dtype=np.float64)]])
    Q_aug = np.zeros((2 * d, 2 * d), dtype=np.float64)
    Q_aug[:d, :d] = Q_d
    mu_z = np.concatenate((np.asarray(x0_d, dtype=np.float64), np.asarray(xminus_d, dtype=np.float64)))
    sig_z: list[np.ndarray] = [np.zeros((2 * d, 2 * d), dtype=np.float64)]
    mu_steps: list[np.ndarray] = []

    for j in range(h6_core.MACRO_STEPS):
        c_j = np.zeros(2 * d, dtype=np.float64)
        c_j[:d] = step_offsets_d[j]
        mu_z = F_d @ mu_z + c_j
        mu_steps.append(mu_z[:d].copy())
        sig_curr = F_d @ sig_z[-1] @ F_d.T + Q_aug
        sig_curr = (sig_curr + sig_curr.T) * 0.5
        sig_z.append(sig_curr)

    cov_full = np.zeros((6 * d, 6 * d), dtype=np.float64)
    for k in range(1, h6_core.MACRO_STEPS + 1):
        sl_k = slice(d * (k - 1), d * k)
        cov_zk_zk = sig_z[k]
        cov_full[sl_k, sl_k] = cov_zk_zk[:d, :d]
        cross_z = cov_zk_zk.copy()
        for j in range(k + 1, h6_core.MACRO_STEPS + 1):
            cross_z = F_d @ cross_z
            sl_j = slice(d * (j - 1), d * j)
            block_jk = cross_z[:d, :d]
            cov_full[sl_j, sl_k] = block_jk
            cov_full[sl_k, sl_j] = block_jk.T
    cov_full = (cov_full + cov_full.T) * 0.5
    return np.concatenate(mu_steps), cov_full


def _x_marginal_indices(d: int) -> np.ndarray:
    return np.asarray([j * d + k for j in range(h6_core.MACRO_STEPS) for k in range(3)], dtype=np.int64)


def _select_temp_cov(
    targets: np.ndarray,
    means: np.ndarray,
    raw_cov: np.ndarray,
    cycle_ids: np.ndarray,
    cycle_range: Sequence[int],
    label: str,
) -> tuple[float, float]:
    base_chol = np.linalg.cholesky(h6_core.b1_core._require_spd(raw_cov, label))
    residual = np.asarray(targets, dtype=np.float64) - np.asarray(means, dtype=np.float64)
    whitened = solve_triangular(base_chol, residual.T, lower=True, check_finite=False).T
    quad = np.einsum("ij,ij->i", whitened, whitened)
    base_logdet = 2.0 * float(np.sum(np.log(np.diag(base_chol))))
    dim = float(targets.shape[1])
    log2pi = dim * math.log(2.0 * math.pi)

    best: tuple[float, float, float] | None = None
    for temp in TEMPERATURE_GRID:
        nll = 0.5 * (log2pi + base_logdet + dim * math.log(float(temp)) + quad / float(temp))
        score = h6_core.b1_pipeline._cycle_equal_mean(nll, cycle_ids, cycle_range)
        cand = (score, abs(math.log(float(temp))), float(temp))
        if best is None or cand < best:
            best = cand
    assert best is not None
    return best[2], best[0]


def _rollout_m1_means_and_cov(
    *,
    A_d: np.ndarray,
    B_d: np.ndarray,
    G_d: np.ndarray,
    b_d: np.ndarray,
    Q_d: np.ndarray,
    state_all: np.ndarray,
    u_nom: np.ndarray,
    origins: np.ndarray,
    first_frame: float,
    half_period: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 18D x-marginal rollout means (N, 6, 3) and raw (18, 18) unit-temp covariance."""
    d = A_d.shape[0]
    idx_18 = _x_marginal_indices(d)
    n = int(origins.size)
    means_18 = np.empty((n, h6_core.MACRO_STEPS, 3), dtype=np.float64)
    _, raw_cov_6d = propagate_var2_six_step_generic(A_d, B_d, Q_d, np.zeros(d), np.zeros(d), np.zeros((6, d)))
    cov_18_raw = raw_cov_6d[np.ix_(idx_18, idx_18)].copy()
    cov_18_raw = h6_core.b1_core._require_spd(cov_18_raw, "M1 18D x-marginal cov")

    for i, u_val in enumerate(origins):
        u = int(u_val)
        step_orig = np.asarray([u + j * h6_core.H for j in range(h6_core.MACRO_STEPS)], dtype=np.int64)
        drv = h6_core.b1_pipeline.driver_features(u_nom, step_orig, h6_core.H, first_frame, half_period)
        off = b_d[None, :] + drv @ G_d.T
        mu_6d, _ = propagate_var2_six_step_generic(A_d, B_d, Q_d, state_all[u], state_all[u - h6_core.H], off)
        means_18[i] = mu_6d[idx_18].reshape(h6_core.MACRO_STEPS, 3)
    return means_18, cov_18_raw


def _fit_joint_var2_candidate(
    *,
    x_all_in: np.ndarray,
    z_all_in: np.ndarray,
    u_nom: np.ndarray,
    edges: np.ndarray,
    fold_spec: Mapping[str, Any],
    first_frame: float,
    half_period: float,
    eta: float,
    d: int,
) -> tuple[float, float, dict[str, Any]]:
    """Evaluate one (z_all_in, eta) candidate on inner stage and return (val_2step_nll, temp_inner, summary)."""
    in_fit_rng = fold_spec["inner"]["fit_cycles"]
    in_cal_rng = fold_spec["inner"]["calibration_cycles"]
    in_val_rng = fold_spec["inner"]["validation_cycles"]

    state_in = np.column_stack((x_all_in, z_all_in))
    orig_fit = h6_core.b1_pipeline.origins_for_cycle_range(edges, in_fit_rng)
    cids_fit = h6_core.b1_pipeline._origin_cycle_ids(orig_fit, edges)
    w_fit = h6_core.b1_pipeline.cycle_balanced_weights(cids_fit, in_fit_rng)
    drv_fit = h6_core.b1_pipeline.driver_features(u_nom, orig_fit, h6_core.H, first_frame, half_period)
    inp_fit = np.column_stack((state_in[orig_fit], state_in[orig_fit - h6_core.H], drv_fit))
    tgt_fit = state_in[orig_fit + h6_core.H]

    model = h6_core.b1_core.fit_conditional_gmm(inp_fit, tgt_fit, w_fit, components=1, eta=float(eta))
    A_d, B_d, G_d, b_d, Q_d, rho_d = extract_k1_generic_affine(model, d, 1.0)

    # 1-step temperature selection on inner calibration cycles using 3D x-marginal NLL
    orig_cal = h6_core.b1_pipeline.origins_for_cycle_range(edges, in_cal_rng)
    cids_cal = h6_core.b1_pipeline._origin_cycle_ids(orig_cal, edges)
    drv_cal = h6_core.b1_pipeline.driver_features(u_nom, orig_cal, h6_core.H, first_frame, half_period)
    mu1_cal = (b_d[None, :] + state_in[orig_cal] @ A_d.T + state_in[orig_cal - h6_core.H] @ B_d.T + drv_cal @ G_d.T)[:, :3]
    q_x1 = Q_d[:3, :3]
    temp_in, cal_1step_nll = _select_temp_cov(x_all_in[orig_cal + h6_core.H], mu1_cal, q_x1, cids_cal, in_cal_rng, "inner_1step_Qx")

    # 2-step validation 3D x-marginal NLL on inner validation cycles (matching B1)
    orig_val = h6_core.b1_pipeline.origins_for_cycle_range(edges, in_val_rng)
    cids_val = h6_core.b1_pipeline._origin_cycle_ids(orig_val, edges)
    d1_val = h6_core.b1_pipeline.driver_features(u_nom, orig_val, h6_core.H, first_frame, half_period)
    d2_val = h6_core.b1_pipeline.driver_features(u_nom, orig_val + h6_core.H, h6_core.H, first_frame, half_period)
    mu1_full = b_d[None, :] + state_in[orig_val] @ A_d.T + state_in[orig_val - h6_core.H] @ B_d.T + d1_val @ G_d.T
    mu2_full = b_d[None, :] + mu1_full @ A_d.T + state_in[orig_val] @ B_d.T + d2_val @ G_d.T

    _, cov_6d = propagate_var2_six_step_generic(A_d, B_d, Q_d, np.zeros(d), np.zeros(d), np.zeros((6, d)))
    sigma2_x = temp_in * cov_6d[d : d + 3, d : d + 3]
    sigma1_x = temp_in * q_x1
    chol1 = np.linalg.cholesky(h6_core.b1_core._require_spd(sigma1_x, "val_sigma1_x"))
    chol2 = np.linalg.cholesky(h6_core.b1_core._require_spd(sigma2_x, "val_sigma2_x"))

    nll1 = -h6_core.b1_core._logpdf_cholesky(x_all_in[orig_val + h6_core.H], mu1_full[:, :3], chol1)
    nll2 = -h6_core.b1_core._logpdf_cholesky(x_all_in[orig_val + 2 * h6_core.H], mu2_full[:, :3], chol2)
    val_2step_nll = h6_core.b1_pipeline._cycle_equal_mean(nll1 + nll2, cids_val, in_val_rng)
    return val_2step_nll, temp_in, {"cal_1step_nll": cal_1step_nll, "val_2step_nll": val_2step_nll, "rho_inner": rho_d}


def _evaluate_18d_rollout_summary(
    *,
    origins: np.ndarray,
    cycle_ids: np.ndarray,
    c_start: int,
    c_stop: int,
    target_paths: np.ndarray,
    pred_means: np.ndarray,
    path_cov: np.ndarray,
    record_id: str,
    fold: int,
    model_tag: str,
    clock_es_18d: np.ndarray,
    clock_mcse_18d: np.ndarray,
    clock_ep_es: np.ndarray,
    clock_ep_mcse: np.ndarray,
    base_res: Mapping[str, Any],
    draws_per_block: int = h6_core.DRAWS_PER_BLOCK,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate M1 generic (18,18) rollout: NLL18, ES18, endpoint ES, 50/80/90% cov, second moments, and vs base."""
    n = int(origins.size)
    chol_18 = np.linalg.cholesky(h6_core.b1_core._require_spd(path_cov, f"{model_tag} cov18"))
    target_18 = target_paths.reshape(n, 18)
    mean_18 = pred_means.reshape(n, 18)
    nll_18 = -h6_core.b1_core._logpdf_cholesky(target_18, mean_18, chol_18)
    rollout_errors = target_paths - pred_means  # (N, 6, 3)

    es_18 = np.empty(n, dtype=np.float64)
    mcse_18 = np.empty(n, dtype=np.float64)
    ep_es = np.empty((n, 3), dtype=np.float64)
    ep_mcse = np.empty((n, 3), dtype=np.float64)
    covg = np.empty((3, n, h6_core.MACRO_STEPS, 3), dtype=np.float64)
    width = np.empty((3, n, h6_core.MACRO_STEPS, 3), dtype=np.float64)
    q_probs = [0.25, 0.75, 0.10, 0.90, 0.05, 0.95]

    for idx, u_val in enumerate(origins):
        u = int(u_val)
        ra = np.random.Generator(np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-SLOWSUB", record_id, fold, u, model_tag, "A")))
        rb = np.random.Generator(np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-SLOWSUB", record_id, fold, u, model_tag, "B")))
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

    trace_sig = float(np.trace(path_cov))
    per_cycle: dict[str, Any] = {}
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    for cycle in range(c_start, c_stop):
        mask = cycle_ids == cycle
        c_str = str(cycle)
        err_18 = rollout_errors[mask].reshape(-1, 18)
        trace_s_e = float(np.mean(np.sum(err_18 * err_18, axis=1)))
        mean_err_18 = np.mean(err_18, axis=0)
        trace_mean_sq = float(np.sum(mean_err_18 * mean_err_18))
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
            "second_moment_18d": {
                "trace_S_E": trace_s_e,
                "trace_Sigma_model": trace_sig,
                "trace_excess": trace_s_e - trace_sig,
                "trace_mean_bias_sq": trace_mean_sq,
            },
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
        "second_moment_18d": {
            k: float(np.mean([per_cycle[c]["second_moment_18d"][k] for c in cycle_keys]))
            for k in ("trace_S_E", "trace_Sigma_model", "trace_excess", "trace_mean_bias_sq")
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


def _evaluate_frozen_base(
    *,
    aff: h6_core.StateK1Affine,
    linv: np.ndarray,
    state_cov: np.ndarray,
    x_all: np.ndarray,
    u_nom: np.ndarray,
    first_frame: float,
    half_period: float,
    test_origins: np.ndarray,
    test_cycle_ids: np.ndarray,
    c_start: int,
    c_stop: int,
    test_target_paths: np.ndarray,
    test_state_mean_base: np.ndarray,
    clock_es_18d: np.ndarray,
    clock_mcse_18d: np.ndarray,
    clock_ep_es: np.ndarray,
    clock_ep_mcse: np.ndarray,
    record_id: str,
    fold: int,
) -> dict[str, Any]:
    n_test = int(test_origins.size)
    base_innovs = np.empty((n_test, h6_core.MACRO_STEPS, 3), dtype=np.float64)
    for idx, u_val in enumerate(test_origins):
        u = int(u_val)
        step_orig = np.asarray([u + j * h6_core.H for j in range(h6_core.MACRO_STEPS)], dtype=np.int64)
        drv = h6_core.b1_pipeline.driver_features(u_nom, step_orig, h6_core.H, first_frame, half_period)
        pred_1 = aff.b[None, :] + x_all[step_orig] @ aff.A.T + x_all[step_orig - h6_core.H] @ aff.B.T + drv @ aff.G.T
        base_innovs[idx] = x_all[step_orig + h6_core.H] - pred_1

    res_base, _ = h6_ton._evaluate_gaussian_rollout_metrics(
        origins=test_origins,
        cycle_ids=test_cycle_ids,
        c_start=c_start,
        c_stop=c_stop,
        target_paths=test_target_paths,
        pred_means=test_state_mean_base,
        path_cov=state_cov,
        innovations=base_innovs,
        linv=linv,
        Q=aff.Q,
        record_id=record_id,
        fold=fold,
        model_tag="D0_base",
        seed_prefix="TOYOSHIMA-H6-SLOWSUB",
        clock_es_18d=clock_es_18d,
        clock_mcse_18d=clock_mcse_18d,
        clock_ep_es=clock_ep_es,
        clock_ep_mcse=clock_ep_mcse,
    )
    return res_base


def evaluate_slow_subspace_fold(
    *,
    y: np.ndarray,
    u_nom: np.ndarray,
    parameters: Mapping[str, Any],
    h6_artifacts: Mapping[str, np.ndarray],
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

    saved_chart = h6_core.b1_core.PCAChart.from_json_dict(parameters["pca_chart"])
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

    in_fit_slice = slice(int(edges[0]), int(edges[int(fold_spec["inner"]["fit_cycles"][1])]))
    fin_fit_slice = slice(int(edges[0]), int(edges[int(fin_fit_rng[1])]))

    chart_in = h6_core.b1_core.PCAChart.fit(y[in_fit_slice])
    x_in = chart_in.transform(y)
    y_perp_in = compute_orthogonal_complement(y, chart_in)

    chart_fin = h6_core.b1_core.PCAChart.fit(y[fin_fit_slice])
    for fld in ("mean", "scale", "components", "eigenvalues"):
        if float(np.max(np.abs(getattr(chart_fin, fld) - getattr(saved_chart, fld)))) > 1e-12:
            raise h6_core.H6Failure(f"PCA chart mismatch on final stage for {record_id}_{fold}/{fld}", "chart_mismatch")
    x_fin = saved_chart.transform(y)
    y_perp_fin = compute_orthogonal_complement(y, saved_chart)

    res_base = _evaluate_frozen_base(
        aff=aff,
        linv=linv,
        state_cov=state_cov,
        x_all=x_fin,
        u_nom=u_nom,
        first_frame=first_frame,
        half_period=half_period,
        test_origins=test_origins,
        test_cycle_ids=test_cycle_ids,
        c_start=c_start,
        c_stop=c_stop,
        test_target_paths=test_target_paths,
        test_state_mean_base=test_state_mean_base,
        clock_es_18d=clock_es_18d,
        clock_mcse_18d=clock_mcse_18d,
        clock_ep_es=clock_ep_es,
        clock_ep_mcse=clock_ep_mcse,
        record_id=record_id,
        fold=fold,
    )

    # Precompute frozen 1-step NLL on B1 test and H6 test
    b1_tst_orig = h6_core.b1_pipeline.origins_for_cycle_range(edges, fin_tst_rng)
    b1_tst_cids = h6_core.b1_pipeline._origin_cycle_ids(b1_tst_orig, edges)
    b1_d1_tst = h6_core.b1_pipeline.driver_features(u_nom, b1_tst_orig, h6_core.H, first_frame, half_period)
    frozen_nll_b1 = -state_model.logpdf(
        np.column_stack((x_fin[b1_tst_orig], x_fin[b1_tst_orig - h6_core.H], b1_d1_tst)),
        x_fin[b1_tst_orig + h6_core.H],
        t_state,
    )
    orig_to_b1 = {int(o): i for i, o in enumerate(b1_tst_orig)}
    h6_idx_in_b1 = np.asarray([orig_to_b1[int(o)] for o in test_origins], dtype=np.int64)

    # -------------------------------------------------------------------------
    # Mode M1: Coupled (3 + d_s)-D VAR(2) State-Space Rollout (SlowPCA_perp & RRR_perp)
    # -------------------------------------------------------------------------
    m1_results: dict[str, Any] = {}
    selected_rrr_cfg: dict[str, Any] | None = None
    selected_rrr_z_fin: np.ndarray | None = None

    for family in ("SlowPCA_perp", "RRR_perp"):
        best_key: tuple[float, int, float, float] | None = None
        best_cfg: dict[str, Any] = {}
        lam_grid = (0.0,) if family == "SlowPCA_perp" else RRR_LAMBDA_GRID
        for ds in DS_GRID:
            for lam in lam_grid:
                if family == "SlowPCA_perp":
                    z_in, _ = fit_slow_pca_perp_readout(y_perp_in, in_fit_slice, ds)
                else:
                    z_in, _ = fit_rrr_perp_readout(
                        y_perp=y_perp_in,
                        x_all=x_in,
                        u_nom=u_nom,
                        edges=edges,
                        fit_cycles=fold_spec["inner"]["fit_cycles"],
                        fit_frame_slice=in_fit_slice,
                        first_frame=first_frame,
                        half_period=half_period,
                        lam=lam,
                        ds=ds,
                    )
                for eta in ETA_GRID:
                    try:
                        val_nll, temp_in, diag = _fit_joint_var2_candidate(
                            x_all_in=x_in,
                            z_all_in=z_in,
                            u_nom=u_nom,
                            edges=edges,
                            fold_spec=fold_spec,
                            first_frame=first_frame,
                            half_period=half_period,
                            eta=float(eta),
                            d=3 + ds,
                        )
                        cand = (val_nll, ds, -float(eta), float(lam))
                        if best_key is None or cand < best_key:
                            best_key = cand
                            best_cfg = {"ds": ds, "lambda_sub": None if family == "SlowPCA_perp" else float(lam), "eta": float(eta), "T_inner": temp_in, **diag}
                    except h6_core.b1_core.NumericalFailure:
                        continue
        if best_key is None:
            raise h6_core.H6Failure(f"no valid M1 candidate for {family} in {record_id}_{fold}", "no_valid_candidate")

        ds_sel = int(best_cfg["ds"])
        d_sel = 3 + ds_sel
        if family == "SlowPCA_perp":
            z_fin, w_fin_proj = fit_slow_pca_perp_readout(y_perp_fin, fin_fit_slice, ds_sel)
        else:
            z_fin, w_fin_proj = fit_rrr_perp_readout(
                y_perp=y_perp_fin,
                x_all=x_fin,
                u_nom=u_nom,
                edges=edges,
                fit_cycles=fin_fit_rng,
                fit_frame_slice=fin_fit_slice,
                first_frame=first_frame,
                half_period=half_period,
                lam=float(best_cfg["lambda_sub"]),
                ds=ds_sel,
            )
            selected_rrr_cfg = best_cfg
            selected_rrr_z_fin = z_fin

        state_fin = np.column_stack((x_fin, z_fin))
        orig_fit_b1 = h6_core.b1_pipeline.origins_for_cycle_range(edges, fin_fit_rng)
        cids_fit_b1 = h6_core.b1_pipeline._origin_cycle_ids(orig_fit_b1, edges)
        w_fit_b1 = h6_core.b1_pipeline.cycle_balanced_weights(cids_fit_b1, fin_fit_rng)
        drv_fit_b1 = h6_core.b1_pipeline.driver_features(u_nom, orig_fit_b1, h6_core.H, first_frame, half_period)
        final_model = h6_core.b1_core.fit_conditional_gmm(
            np.column_stack((state_fin[orig_fit_b1], state_fin[orig_fit_b1 - h6_core.H], drv_fit_b1)),
            state_fin[orig_fit_b1 + h6_core.H],
            w_fit_b1,
            components=1,
            eta=float(best_cfg["eta"]),
        )
        A_d, B_d, G_d, b_d, Q_d, rho_d = extract_k1_generic_affine(final_model, d_sel, 1.0)

        # 1-step final calibration temperature on x-marginal
        orig_cal_b1 = h6_core.b1_pipeline.origins_for_cycle_range(edges, fin_cal_rng)
        cids_cal_b1 = h6_core.b1_pipeline._origin_cycle_ids(orig_cal_b1, edges)
        drv_cal_b1 = h6_core.b1_pipeline.driver_features(u_nom, orig_cal_b1, h6_core.H, first_frame, half_period)
        mu1_cal_b1 = (b_d[None, :] + state_fin[orig_cal_b1] @ A_d.T + state_fin[orig_cal_b1 - h6_core.H] @ B_d.T + drv_cal_b1 @ G_d.T)[:, :3]
        t_final_1step, cal_1step_nll = _select_temp_cov(x_fin[orig_cal_b1 + h6_core.H], mu1_cal_b1, Q_d[:3, :3], cids_cal_b1, fin_cal_rng, f"{family} T1")

        # Record 1-step NLL vs frozen state_h on B1 & H6 test sets
        mu1_tst_b1 = (b_d[None, :] + state_fin[b1_tst_orig] @ A_d.T + state_fin[b1_tst_orig - h6_core.H] @ B_d.T + b1_d1_tst @ G_d.T)[:, :3]
        chol_x1_fin = np.linalg.cholesky(h6_core.b1_core._require_spd(t_final_1step * Q_d[:3, :3], f"{family} Qx1_fin"))
        nll1_tst_b1 = -h6_core.b1_core._logpdf_cholesky(x_fin[b1_tst_orig + h6_core.H], mu1_tst_b1, chol_x1_fin)

        # Compute 6-step rollout means & unit-temp 18D covariance on H6 cal & test origins
        cal_h6_orig, cal_h6_cids, _ = h6_core.enumerate_h6_origins(edges, fin_cal_rng)
        cal_h6_tgt = np.stack([x_fin[cal_h6_orig + (j + 1) * h6_core.H] for j in range(h6_core.MACRO_STEPS)], axis=1).reshape(cal_h6_orig.size, 18)
        cal_h6_means, cov18_raw = _rollout_m1_means_and_cov(
            A_d=A_d, B_d=B_d, G_d=G_d, b_d=b_d, Q_d=Q_d, state_all=state_fin, u_nom=u_nom, origins=cal_h6_orig, first_frame=first_frame, half_period=half_period
        )
        t_final_18d, cal_18d_nll = _select_temp_cov(cal_h6_tgt, cal_h6_means.reshape(-1, 18), cov18_raw, cal_h6_cids, fin_cal_rng, f"{family} T18")

        tst_means, _ = _rollout_m1_means_and_cov(
            A_d=A_d, B_d=B_d, G_d=G_d, b_d=b_d, Q_d=Q_d, state_all=state_fin, u_nom=u_nom, origins=test_origins, first_frame=first_frame, half_period=half_period
        )
        tag = "slow_pca_joint_var2" if family == "SlowPCA_perp" else "rrr_joint_var2"
        res_t1, vs_base_t1 = _evaluate_18d_rollout_summary(
            origins=test_origins,
            cycle_ids=test_cycle_ids,
            c_start=c_start,
            c_stop=c_stop,
            target_paths=test_target_paths,
            pred_means=tst_means,
            path_cov=t_final_1step * cov18_raw,
            record_id=record_id,
            fold=fold,
            model_tag=tag,
            clock_es_18d=clock_es_18d,
            clock_mcse_18d=clock_mcse_18d,
            clock_ep_es=clock_ep_es,
            clock_ep_mcse=clock_ep_mcse,
            base_res=res_base,
        )
        res_t18, vs_base_t18 = _evaluate_18d_rollout_summary(
            origins=test_origins,
            cycle_ids=test_cycle_ids,
            c_start=c_start,
            c_stop=c_stop,
            target_paths=test_target_paths,
            pred_means=tst_means,
            path_cov=t_final_18d * cov18_raw,
            record_id=record_id,
            fold=fold,
            model_tag=f"{tag}_t18",
            clock_es_18d=clock_es_18d,
            clock_mcse_18d=clock_mcse_18d,
            clock_ep_es=clock_ep_es,
            clock_ep_mcse=clock_ep_mcse,
            base_res=res_base,
        )

        # Projection Frobenius energy check
        m1_results[tag] = {
            "config": {
                **best_cfg,
                "state_dim": d_sel,
                "T_final_1step": t_final_1step,
                "cal_1step_nll": cal_1step_nll,
                "T_final_18d_cal": t_final_18d,
                "cal_18d_nll_at_T18": cal_18d_nll,
                "spectral_radius_final": rho_d,
                "projection_shape": list(w_fin_proj.shape),
            },
            "one_step_delta_nll_vs_frozen_state_h": {
                "b1_test_cycle_equal_mean": h6_core.b1_pipeline._cycle_equal_mean(nll1_tst_b1 - frozen_nll_b1, b1_tst_cids, fin_tst_rng),
                "h6_test_cycle_equal_mean": h6_core.b1_pipeline._cycle_equal_mean((nll1_tst_b1 - frozen_nll_b1)[h6_idx_in_b1], test_cycle_ids, fin_tst_rng),
            },
            "rollout_t1step": res_t1,
            "paired_vs_base_t1step": vs_base_t1,
            "rollout_t18_cal": res_t18,
            "paired_vs_base_t18_cal": vs_base_t18,
        }

    # -------------------------------------------------------------------------
    # Mode M2: Frozen state_h Dynamics + Origin Y_perp Low-Rank 18D Residual Shift
    # -------------------------------------------------------------------------
    fit_h6_orig, fit_h6_cids, _ = h6_core.enumerate_h6_origins(edges, fin_fit_rng)
    cal_h6_orig, cal_h6_cids, _ = h6_core.enumerate_h6_origins(edges, fin_cal_rng)

    def _frozen_state_means_18(origins_arr: np.ndarray) -> np.ndarray:
        out = np.empty((origins_arr.size, 18), dtype=np.float64)
        for i, u_val in enumerate(origins_arr):
            u = int(u_val)
            step_orig = np.asarray([u + j * h6_core.H for j in range(h6_core.MACRO_STEPS)], dtype=np.int64)
            drv = h6_core.b1_pipeline.driver_features(u_nom, step_orig, h6_core.H, first_frame, half_period)
            step_off = aff.b[None, :] + drv @ aff.G.T
            mu_18, _ = h6_core.propagate_var2_six_step_recursive(aff.A, aff.B, aff.Q, x_fin[u], x_fin[u - h6_core.H], step_off)
            out[i] = mu_18
        return out

    mu18_fit_state = _frozen_state_means_18(fit_h6_orig)
    mu18_cal_state = _frozen_state_means_18(cal_h6_orig)
    err18_fit = np.concatenate([x_fin[fit_h6_orig + (j + 1) * h6_core.H] for j in range(h6_core.MACRO_STEPS)], axis=1) - mu18_fit_state
    tgt18_cal = np.concatenate([x_fin[cal_h6_orig + (j + 1) * h6_core.H] for j in range(h6_core.MACRO_STEPS)], axis=1)
    chol_state_cov = np.linalg.cholesky(state_cov)

    w_fit_h6 = h6_core.b1_pipeline.cycle_balanced_weights(fit_h6_cids, fin_fit_rng)
    w_fit_h6_norm = h6_core.b1_core._weights(w_fit_h6, fit_h6_orig.size)

    # M2a: Map selected M1 RRR_perp readout z_u^{rrr} -> 18D error on fit H6 origins
    assert selected_rrr_z_fin is not None and selected_rrr_cfg is not None
    shift_ridge_m2a = h6_core.b1_core.fit_gaussian_ridge(selected_rrr_z_fin[fit_h6_orig], err18_fit, w_fit_h6_norm, 1.0)
    shift_cal_m2a = shift_ridge_m2a.predict(selected_rrr_z_fin[cal_h6_orig])
    shift_tst_m2a = shift_ridge_m2a.predict(selected_rrr_z_fin[test_origins])

    best_alpha_m2a: tuple[float, float] | None = None
    for alpha in ALPHA_GRID:
        nll_c = -h6_core.b1_core._logpdf_cholesky(tgt18_cal, mu18_cal_state + float(alpha) * shift_cal_m2a, chol_state_cov)
        score = h6_core.b1_pipeline._cycle_equal_mean(nll_c, cal_h6_cids, fin_cal_rng)
        cand = (score, float(alpha))
        if best_alpha_m2a is None or cand < best_alpha_m2a:
            best_alpha_m2a = cand
    assert best_alpha_m2a is not None
    alpha_m2a = float(best_alpha_m2a[1])

    # M2b: Direct Reduced-Rank Ridge Y_perp -> err18_fit (d_s in {1,2}, lam in {100,1000}, alpha in 0..1)
    scaler_m2b = h6_core.b1_core.WeightedScaler.fit(y_perp_fin[fit_h6_orig], w_fit_h6_norm, "variance")
    u_fit_m2b = scaler_m2b.transform(y_perp_fin[fit_h6_orig])
    u_cal_m2b = scaler_m2b.transform(y_perp_fin[cal_h6_orig])
    u_tst_m2b = scaler_m2b.transform(y_perp_fin[test_origins])

    best_m2b: tuple[tuple[float, int, float, float], dict[str, Any], np.ndarray, np.ndarray] | None = None
    for lam in RRR_LAMBDA_GRID:
        _, b_hat_err, vt_err = _weighted_rrr_projection(u_fit_m2b, err18_fit, w_fit_h6_norm, lam, 2)
        for ds in DS_GRID:
            v_r = vt_err[:ds, :].T  # (18, ds)
            proj_18 = b_hat_err @ (v_r @ v_r.T)  # (D_Y, 18) rank <= ds
            s_cal = u_cal_m2b @ proj_18
            s_tst = u_tst_m2b @ proj_18
            for alpha in ALPHA_GRID:
                nll_c = -h6_core.b1_core._logpdf_cholesky(tgt18_cal, mu18_cal_state + float(alpha) * s_cal, chol_state_cov)
                score = h6_core.b1_pipeline._cycle_equal_mean(nll_c, cal_h6_cids, fin_cal_rng)
                key = (score, ds, float(alpha), -float(lam))
                if best_m2b is None or key < best_m2b[0]:
                    best_m2b = (key, {"ds": ds, "lambda_sub": float(lam), "alpha_sub": float(alpha), "cal_18d_nll": score}, s_cal, s_tst)
    assert best_m2b is not None
    cfg_m2b, shift_cal_m2b, shift_tst_m2b = best_m2b[1], best_m2b[2], best_m2b[3]

    # Full-rank Ridge Y_perp -> err18_fit sanity comparison (selected on final cal 18D NLL)
    best_m2full: tuple[tuple[float, float], dict[str, Any], np.ndarray, np.ndarray] | None = None
    for lam in (100.0, 1000.0, 10000.0):
        _, b_hat_full, _ = _weighted_rrr_projection(u_fit_m2b, err18_fit, w_fit_h6_norm, lam, 2)
        s_cal_f = u_cal_m2b @ b_hat_full
        s_tst_f = u_tst_m2b @ b_hat_full
        for alpha in ALPHA_GRID:
            nll_c = -h6_core.b1_core._logpdf_cholesky(tgt18_cal, mu18_cal_state + float(alpha) * s_cal_f, chol_state_cov)
            score = h6_core.b1_pipeline._cycle_equal_mean(nll_c, cal_h6_cids, fin_cal_rng)
            key = (score, float(alpha))
            if best_m2full is None or key < best_m2full[0]:
                best_m2full = (key, {"lambda_sub": float(lam), "alpha_sub": float(alpha), "cal_18d_nll": score}, s_cal_f, s_tst_f)
    assert best_m2full is not None
    cfg_m2full, _, shift_tst_m2full = best_m2full[1], best_m2full[2], best_m2full[3]

    def _eval_shift_arm(tag: str, shift_tst: np.ndarray, alpha_val: float) -> tuple[dict[str, Any], dict[str, Any]]:
        pred_18 = test_state_mean_base.reshape(test_origins.size, 18) + float(alpha_val) * shift_tst
        pred_paths = pred_18.reshape(test_origins.size, h6_core.MACRO_STEPS, 3)
        roll_err = test_target_paths - pred_paths
        # Exact equivalent innovations under frozen state_h 18x18 structural operator L: eps_eff = L E
        eff_innovs = np.einsum("ab,nb->na", L_18, roll_err.reshape(-1, 18)).reshape(-1, h6_core.MACRO_STEPS, 3)
        arm_res, _ = h6_ton._evaluate_gaussian_rollout_metrics(
            origins=test_origins,
            cycle_ids=test_cycle_ids,
            c_start=c_start,
            c_stop=c_stop,
            target_paths=test_target_paths,
            pred_means=pred_paths,
            path_cov=state_cov,
            innovations=eff_innovs,
            linv=linv,
            Q=aff.Q,
            record_id=record_id,
            fold=fold,
            model_tag=tag,
            seed_prefix="TOYOSHIMA-H6-SLOWSUB",
            clock_es_18d=clock_es_18d,
            clock_mcse_18d=clock_mcse_18d,
            clock_ep_es=clock_ep_es,
            clock_ep_mcse=clock_ep_mcse,
        )
        vs_b = h6_ton._paired_vs_base(arm_res, res_base, {}, {}, test_cycle_ids, c_start, c_stop)
        return arm_res, vs_b

    res_m2a, vs_m2a = _eval_shift_arm("rrr_origin_shift_from_m1", shift_tst_m2a, alpha_m2a)
    res_m2b, vs_m2b = _eval_shift_arm("rrr_err_origin_shift", shift_tst_m2b, float(cfg_m2b["alpha_sub"]))
    res_m2f, vs_m2f = _eval_shift_arm("full_err_ridge_origin_shift", shift_tst_m2full, float(cfg_m2full["alpha_sub"]))

    return {
        "record_id": str(record_id),
        "outer_fold": int(fold),
        "h6_origin_count": int(test_origins.size),
        "frozen_state_rho": aff.spectral_radius,
        "base_state_h": res_base,
        "mode_m1_joint_var2": m1_results,
        "mode_m2_origin_shift": {
            "rrr_origin_shift_from_m1": {
                "config": {"ds": selected_rrr_cfg["ds"], "lambda_sub": selected_rrr_cfg["lambda_sub"], "alpha_sub": alpha_m2a, "cal_18d_nll": float(best_alpha_m2a[0])},
                "rollout": res_m2a,
                "paired_vs_base": vs_m2a,
            },
            "rrr_err_origin_shift": {
                "config": cfg_m2b,
                "rollout": res_m2b,
                "paired_vs_base": vs_m2b,
            },
            "full_err_ridge_origin_shift": {
                "config": cfg_m2full,
                "rollout": res_m2f,
                "paired_vs_base": vs_m2f,
            },
        },
    }


def run_slow_subspace(run_dir: Path = DEFAULT_RUN_DIR, output_path: Path = DEFAULT_OUTPUT_PATH) -> dict[str, Any]:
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
        parameters = h6_core.strict_json_load(Path(manifest["frozen_model_parameters"][key]["path"]))
        with np.load(Path(manifest["artifact_index"][key]["artifacts_path"]), allow_pickle=False) as z:
            h6_arrays = {name: np.asarray(z[name]) for name in z.files}
        y, u_nom = record_cache[record_id]
        tasks[key] = evaluate_slow_subspace_fold(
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
        "schema": "omp.toyoshima.rollout_h6_slow_subspace.v1",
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
    res = run_slow_subspace()
    compact = {}
    for k, tv in res["tasks"].items():
        m1 = tv["mode_m1_joint_var2"]
        m2 = tv["mode_m2_origin_shift"]
        compact[k] = {
            "m1_slow_pca_t1_vs_base": {
                "cfg": m1["slow_pca_joint_var2"]["config"],
                "1step_h6": m1["slow_pca_joint_var2"]["one_step_delta_nll_vs_frozen_state_h"]["h6_test_cycle_equal_mean"],
                "dES18": m1["slow_pca_joint_var2"]["paired_vs_base_t1step"]["cycle_equal_delta_es_18d_mean"],
                "dNLL18": m1["slow_pca_joint_var2"]["paired_vs_base_t1step"]["cycle_equal_delta_nll_18d_mean"],
                "dH6": m1["slow_pca_joint_var2"]["paired_vs_base_t1step"]["cycle_equal_endpoint_delta_es"]["H6"],
            },
            "m1_rrr_t1_vs_base": {
                "cfg": m1["rrr_joint_var2"]["config"],
                "1step_h6": m1["rrr_joint_var2"]["one_step_delta_nll_vs_frozen_state_h"]["h6_test_cycle_equal_mean"],
                "dES18": m1["rrr_joint_var2"]["paired_vs_base_t1step"]["cycle_equal_delta_es_18d_mean"],
                "dNLL18": m1["rrr_joint_var2"]["paired_vs_base_t1step"]["cycle_equal_delta_nll_18d_mean"],
                "dH6": m1["rrr_joint_var2"]["paired_vs_base_t1step"]["cycle_equal_endpoint_delta_es"]["H6"],
            },
            "m2_rrr_err_vs_base": {
                "cfg": m2["rrr_err_origin_shift"]["config"],
                "dES18": m2["rrr_err_origin_shift"]["paired_vs_base"]["cycle_equal_delta_es_18d_mean"],
                "dNLL18": m2["rrr_err_origin_shift"]["paired_vs_base"]["cycle_equal_delta_nll_18d_mean"],
                "dH6": m2["rrr_err_origin_shift"]["paired_vs_base"]["cycle_equal_endpoint_delta_es"]["H6"],
            },
            "m2_full_err_vs_base": {
                "cfg": m2["full_err_ridge_origin_shift"]["config"],
                "dES18": m2["full_err_ridge_origin_shift"]["paired_vs_base"]["cycle_equal_delta_es_18d_mean"],
                "dNLL18": m2["full_err_ridge_origin_shift"]["paired_vs_base"]["cycle_equal_delta_nll_18d_mean"],
                "dH6": m2["full_err_ridge_origin_shift"]["paired_vs_base"]["cycle_equal_endpoint_delta_es"]["H6"],
            },
        }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
