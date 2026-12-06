"""Path 1 Control Card (H6-C4): Open-Loop Zero-DC Exogenous q_hp & Semiparametric 3D Ito SDE on Frozen PCA Target."""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.distance import cdist
import torch

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

from physics.stochastic_process import ControlledSDE, ControlledSDEContract
import h6_core
import h6_c1_multistep_calibration_card as h6_c1
import h6_c2_late_target_baseline_card as h6_c2
import h6_c3_slow_baseline_ablation_card as h6_c3
import h6_late_path_replication_card as h6_late
import h6_slow_subspace_card as h6_slow
import h6_tonic_slow_baseline_card as h6_ton

DEFAULT_C4_RESULTS = ROUND_DIR / "c4_zero_dc_exogenous_results.json"
C4_MODELS_DIR = ROUND_DIR / "c4_models"
WINDOWS = h6_late.WINDOWS
ARM_ORDER = ("C4_hp_exog_linear", "C4_semiparam_ito_3d", "C4_semiparam_plus_hp_exog")
EXOG_LAMBDA_GRID = (0.5, 2.0, 10.0, 30.0, 100.0, math.inf)
NL_LAMBDA_GRID = (0.005, 0.02, 0.1, 0.5, 2.5, math.inf)
DIFF_LAMBDA_GRID = (0.02, 0.2, 2.0, math.inf)
RBF_CENTERS = 24
C4_DRAWS_PER_BLOCK = h6_core.DRAWS_PER_BLOCK  # 256 A + 256 B = 512 draws/origin


def _finite_or_none(val: float) -> float | None:
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _tanh_bounded(values: np.ndarray, scale: np.ndarray) -> np.ndarray:
    safe = np.maximum(np.asarray(scale, dtype=np.float64), 1e-8)
    return safe * np.tanh(np.asarray(values, dtype=np.float64) / safe)


def fit_weighted_ridge(
    x_feat: np.ndarray,
    y_tgt: np.ndarray,
    w_norm: np.ndarray,
    lam: float,
    *,
    intercept: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit weighted ridge regression W and intercept b; returns zeros if lam is inf."""
    x_arr = np.asarray(x_feat, dtype=np.float64)
    y_arr = np.asarray(y_tgt, dtype=np.float64)
    w = np.asarray(w_norm, dtype=np.float64)
    w = w / float(np.sum(w))
    d_in, d_out = x_arr.shape[1], y_arr.shape[1]
    if np.isinf(float(lam)):
        b0 = (w @ y_arr) if intercept else np.zeros(d_out, dtype=np.float64)
        return np.zeros((d_in, d_out), dtype=np.float64), b0
    if intercept:
        xm = w @ x_arr
        ym = w @ y_arr
        xc = x_arr - xm[None, :]
        yc = y_arr - ym[None, :]
    else:
        xm = np.zeros(d_in, dtype=np.float64)
        ym = np.zeros(d_out, dtype=np.float64)
        xc = x_arr
        yc = y_arr
    gram = xc.T @ (w[:, None] * xc) + float(lam) * np.eye(d_in, dtype=np.float64)
    rhs = xc.T @ (w[:, None] * yc)
    lower = np.linalg.cholesky((gram + gram.T) * 0.5)
    weights = h6_core.b1_core._chol_solve(lower, rhs)
    bias = ym - xm @ weights
    return weights, bias


def fit_zero_mean_bounded_rbf(
    z_fit: np.ndarray,
    w_fit: np.ndarray,
    residual_fit: np.ndarray,
    lam_nl: float,
    *,
    n_centers: int = RBF_CENTERS,
    clip_mult: float = 3.0,
) -> dict[str, Any]:
    """Fit zero-mean RBF residual model with smooth tanh magnitude bound on standardized inputs."""
    w = np.asarray(w_fit, dtype=np.float64)
    w = w / float(np.sum(w))
    z_arr = np.asarray(z_fit, dtype=np.float64)
    r_arr = np.asarray(residual_fit, dtype=np.float64)
    scaler = h6_core.b1_core.WeightedScaler.fit(z_arr, w, "variance")
    zs = scaler.transform(z_arr)

    k_cnt = min(int(n_centers), zs.shape[0])
    idx = np.linspace(0, zs.shape[0] - 1, k_cnt, dtype=int)
    centers = zs[idx].copy()
    pw = cdist(centers, centers, metric="euclidean")
    tri = pw[np.triu_indices_from(pw, k=1)]
    med = float(np.median(tri)) if tri.size else math.sqrt(float(zs.shape[1]))
    ell = max(med, math.sqrt(float(zs.shape[1])), 0.5)

    d2 = cdist(zs, centers, metric="sqeuclidean")
    phi = np.exp(-0.5 * d2 / (ell * ell))
    phi_mean = w @ phi
    psi = phi - phi_mean[None, :]

    w_nl, _ = fit_weighted_ridge(psi, r_arr, w, float(lam_nl), intercept=False)
    rms_r = np.sqrt(w @ (r_arr * r_arr) + 1e-8)
    clip_scale = float(clip_mult) * rms_r
    return {
        "z_mean": np.asarray(scaler.mean, dtype=np.float64),
        "z_scale": np.asarray(scaler.scale, dtype=np.float64),
        "centers": np.asarray(centers, dtype=np.float64),
        "ell": float(ell),
        "phi_mean": np.asarray(phi_mean, dtype=np.float64),
        "w_nl": np.asarray(w_nl, dtype=np.float64),
        "clip_scale": np.asarray(clip_scale, dtype=np.float64),
        "lam_nl": float(lam_nl),
    }


def eval_bounded_rbf_np(model: Mapping[str, Any], z: np.ndarray) -> np.ndarray:
    """Evaluate zero-mean tanh-bounded RBF drift residual in numpy."""
    if float(model["lam_nl"]) == math.inf or np.all(model["w_nl"] == 0.0):
        return np.zeros((z.shape[0], model["w_nl"].shape[1]), dtype=np.float64)
    zs = (np.asarray(z, dtype=np.float64) - model["z_mean"][None, :]) / model["z_scale"][None, :]
    d2 = cdist(zs, model["centers"], metric="sqeuclidean")
    psi = np.exp(-0.5 * d2 / (float(model["ell"]) ** 2)) - model["phi_mean"][None, :]
    return _tanh_bounded(psi @ model["w_nl"], model["clip_scale"])


def _diff_feature_basis_np(z_scaled: np.ndarray, state_dim: int) -> np.ndarray:
    z_s = z_scaled[:, :state_dim]
    energy = np.mean(z_s * z_s, axis=1, keepdims=True)
    return np.column_stack((z_s, energy))


def fit_bounded_heteroskedastic_diff(
    z_fit: np.ndarray,
    w_fit: np.ndarray,
    e_fit: np.ndarray,
    q_base: np.ndarray,
    lam_diff: float,
    rbf_model: Mapping[str, Any],
    *,
    state_dim: int,
    log_bound: float = math.log(2.0),
) -> dict[str, Any]:
    """Fit regularized log-variance multiplier m(z) in [exp(-b), exp(+b)] around q_base."""
    w = np.asarray(w_fit, dtype=np.float64)
    w = w / float(np.sum(w))
    zs = (np.asarray(z_fit, dtype=np.float64) - rbf_model["z_mean"][None, :]) / rbf_model["z_scale"][None, :]
    phi_raw = _diff_feature_basis_np(zs, state_dim)
    phi_scaler = h6_core.b1_core.WeightedScaler.fit(phi_raw, w, "variance")
    phi_s = phi_scaler.transform(phi_raw)

    chol_b = np.linalg.cholesky(h6_core.b1_core._require_spd(q_base, "hetero_diff base cov"))
    white = np.linalg.solve(chol_b, np.asarray(e_fit, dtype=np.float64).T).T
    sq_mean = np.mean(white * white, axis=1)
    y_log = np.log(np.maximum(sq_mean, 1e-4))
    y_log_c = y_log - float(w @ y_log)

    w_diff, _ = fit_weighted_ridge(phi_s, y_log_c[:, None], w, float(lam_diff), intercept=False)
    raw_log = (phi_s @ w_diff).reshape(-1)
    bounded_log = np.clip(raw_log, -float(log_bound), float(log_bound))
    raw_mult = np.exp(bounded_log)
    log_norm_shift = -math.log(max(float(w @ raw_mult), 1e-8))
    return {
        "phi_mean": np.asarray(phi_scaler.mean, dtype=np.float64),
        "phi_scale": np.asarray(phi_scaler.scale, dtype=np.float64),
        "w_diff": np.asarray(w_diff.reshape(-1), dtype=np.float64),
        "log_bound": float(log_bound),
        "log_norm_shift": float(log_norm_shift),
        "lam_diff": float(lam_diff),
        "state_dim": int(state_dim),
    }


def eval_diff_mult_np(diff_model: Mapping[str, Any], z: np.ndarray, rbf_model: Mapping[str, Any]) -> np.ndarray:
    """Evaluate strictly positive heteroskedastic variance multiplier in numpy."""
    if float(diff_model["lam_diff"]) == math.inf or np.all(diff_model["w_diff"] == 0.0):
        return np.ones(z.shape[0], dtype=np.float64)
    zs = (np.asarray(z, dtype=np.float64) - rbf_model["z_mean"][None, :]) / rbf_model["z_scale"][None, :]
    phi_raw = _diff_feature_basis_np(zs, int(diff_model["state_dim"]))
    phi_s = (phi_raw - diff_model["phi_mean"][None, :]) / diff_model["phi_scale"][None, :]
    raw_log = phi_s @ diff_model["w_diff"]
    bounded = np.clip(raw_log, -float(diff_model["log_bound"]), float(diff_model["log_bound"]))
    return np.exp(bounded + float(diff_model["log_norm_shift"]))


def build_macro_controlled_sde(
    *,
    A_lin: np.ndarray,
    B_lin: np.ndarray,
    G_lin: np.ndarray,
    b_lin: np.ndarray,
    rbf_model: Mapping[str, Any],
    diff_model: Mapping[str, Any],
    Q_1step: np.ndarray,
    dt: float = 1.0,
    kappa: float = 1.0,
    include_drift_x_minus_state: bool = True,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[ControlledSDE, dict[str, torch.Tensor]]:
    """Construct physics.stochastic_process.ControlledSDE for 3D or d-D macro/rate transitions.

    When dt=1.0 and include_drift_x_minus_state=True, step(state, control) moves:
        next = state + 1.0 * ((mu_lin + g_nl) - state) + sqrt(1.0 * kappa * m * Q) * eps
             = (mu_lin + g_nl) + sqrt(kappa * m * Q) * eps.
    """
    dev = device or torch.device("cpu")
    d_state = int(A_lin.shape[0])
    d_drv = int(G_lin.shape[1])
    control_dim = d_state + d_drv

    t_A = torch.as_tensor(A_lin, dtype=dtype, device=dev)
    t_B = torch.as_tensor(B_lin, dtype=dtype, device=dev)
    t_G = torch.as_tensor(G_lin, dtype=dtype, device=dev)
    t_b = torch.as_tensor(b_lin, dtype=dtype, device=dev)

    t_zm = torch.as_tensor(rbf_model["z_mean"], dtype=dtype, device=dev)
    t_zs = torch.as_tensor(rbf_model["z_scale"], dtype=dtype, device=dev)
    t_ctrs = torch.as_tensor(rbf_model["centers"], dtype=dtype, device=dev)
    t_ctrs_T = t_ctrs.T.contiguous()
    t_ctrs_sq = (t_ctrs * t_ctrs).sum(dim=-1).unsqueeze(0)
    t_ell2 = float(rbf_model["ell"]) ** 2
    t_pmean = torch.as_tensor(rbf_model["phi_mean"], dtype=dtype, device=dev)
    t_wnl = torch.as_tensor(rbf_model["w_nl"], dtype=dtype, device=dev)
    t_clip = torch.as_tensor(rbf_model["clip_scale"], dtype=dtype, device=dev)
    has_nl = bool(float(rbf_model["lam_nl"]) != math.inf and np.any(rbf_model["w_nl"] != 0.0))

    q_rate = (float(kappa) / float(dt)) * np.asarray(Q_1step, dtype=np.float64)
    q_rate = h6_core.b1_core._require_spd(q_rate, "ControlledSDE q_rate")
    t_Qrate = torch.as_tensor(q_rate, dtype=dtype, device=dev)

    has_diff = bool(float(diff_model["lam_diff"]) != math.inf and np.any(diff_model["w_diff"] != 0.0))
    t_dm = torch.as_tensor(diff_model["phi_mean"], dtype=dtype, device=dev)
    t_ds = torch.as_tensor(diff_model["phi_scale"], dtype=dtype, device=dev)
    t_wd = torch.as_tensor(diff_model["w_diff"], dtype=dtype, device=dev)
    log_b = float(diff_model["log_bound"])
    log_s = float(diff_model["log_norm_shift"])

    def drift_fn(state: torch.Tensor, control: torch.Tensor | None) -> torch.Tensor:
        assert control is not None
        prev_state = control[:, :d_state]
        drv = control[:, d_state:]
        mu = state @ t_A.T + prev_state @ t_B.T + drv @ t_G.T + t_b
        if has_nl:
            z = torch.cat((state, prev_state, drv), dim=-1)
            zs = (z - t_zm) / t_zs
            d2 = torch.clamp((zs * zs).sum(dim=-1, keepdim=True) + t_ctrs_sq - 2.0 * (zs @ t_ctrs_T), min=0.0)
            psi = torch.exp(-0.5 * d2 / t_ell2) - t_pmean
            nl_raw = psi @ t_wnl
            mu = mu + t_clip * torch.tanh(nl_raw / t_clip)
        if include_drift_x_minus_state:
            return (mu - state) / float(dt)
        return mu

    def diffusion_fn(state: torch.Tensor, control: torch.Tensor | None) -> torch.Tensor:
        assert control is not None
        bsz = state.shape[0]
        base = t_Qrate.unsqueeze(0).expand(bsz, d_state, d_state)
        if not has_diff:
            return base
        z = torch.cat((state, control), dim=-1)
        zs = (z - t_zm) / t_zs
        z_cur = zs[:, :d_state]
        energy = (z_cur * z_cur).mean(dim=-1, keepdim=True)
        phi_raw = torch.cat((z_cur, energy), dim=-1)
        phi_s = (phi_raw - t_dm) / t_ds
        raw_log = phi_s @ t_wd
        mult = torch.exp(torch.clamp(raw_log, min=-log_b, max=log_b) + log_s)
        return base * mult.view(bsz, 1, 1)

    contract = ControlledSDEContract(
        state_dim=d_state,
        control_dim=control_dim,
        dt=float(dt),
        diffusion_kind="covariance_rate",
    )
    return ControlledSDE(drift_fn=drift_fn, diffusion_fn=diffusion_fn, contract=contract), {"Q_rate": t_Qrate}


def _draw_paired_block_noise(
    *,
    steps: int,
    orig_c: np.ndarray,
    draws_per_block: int,
    d_state: int,
    record_id: str,
    fold: int,
    model_tag: str,
    seed_stream: str,
    antithetic: bool = False,
) -> np.ndarray:
    """Draw paired (A, B) Gaussian noise cubes, optionally antithetic [eps, -eps] within each independent block."""
    c_n = int(orig_c.size)
    k_tot = 2 * int(draws_per_block)
    noises_c = np.empty((steps, c_n, k_tot, d_state), dtype=np.float32)
    if antithetic and int(draws_per_block) % 2 != 0:
        raise h6_core.H6Failure("antithetic rollout requires even draws_per_block", "invalid_configuration")
    half_k = int(draws_per_block) // 2 if antithetic else int(draws_per_block)
    for local_i, u_val in enumerate(orig_c):
        u = int(u_val)
        ra = np.random.Generator(
            np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-C45", record_id, fold, u, model_tag, f"{seed_stream}_A"))
        )
        rb = np.random.Generator(
            np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-C45", record_id, fold, u, model_tag, f"{seed_stream}_B"))
        )
        ea = ra.standard_normal((steps, half_k, d_state)).astype(np.float32)
        eb = rb.standard_normal((steps, half_k, d_state)).astype(np.float32)
        if antithetic:
            noises_c[:, local_i, :half_k, :] = ea
            noises_c[:, local_i, half_k:draws_per_block, :] = -ea
            noises_c[:, local_i, draws_per_block : draws_per_block + half_k, :] = eb
            noises_c[:, local_i, draws_per_block + half_k :, :] = -eb
        else:
            noises_c[:, local_i, :draws_per_block, :] = ea
            noises_c[:, local_i, draws_per_block:, :] = eb
    return noises_c


def rollout_macro_controlled_sde_particles(
    *,
    sde: ControlledSDE,
    state_all: np.ndarray,
    u_nom: np.ndarray,
    origins: np.ndarray,
    first_frame: float,
    half_period: float,
    steps: int,
    draws_per_block: int,
    record_id: str,
    fold: int,
    model_tag: str,
    seed_stream: str,
    eval_dim: int | None = None,
    additive_mean_shift: np.ndarray | None = None,
    origin_chunk_size: int = 64,
    antithetic: bool = False,
    dtype: torch.dtype = torch.float32,
) -> dict[str, np.ndarray]:
    """Roll out paired particle blocks A/B and zero-noise ODE mean via ControlledSDE.step in bounded-RAM origin chunks."""
    n_orig = int(origins.size)
    d_state = int(state_all.shape[1])
    d_eval = d_state if eval_dim is None else int(eval_dim)
    drv_steps = np.stack(
        [
            h6_core.b1_pipeline.driver_features(u_nom, origins + j * h6_core.H, h6_core.H, first_frame, half_period)
            for j in range(steps)
        ],
        axis=0,
    )  # (steps, N, d_drv)

    k_tot = 2 * int(draws_per_block)
    pooled_out = np.empty((n_orig, k_tot, steps * d_eval), dtype=np.float32)
    ode_mean = np.empty((n_orig, steps * d_eval), dtype=np.float64)

    with torch.no_grad():
        for start in range(0, n_orig, max(1, int(origin_chunk_size))):
            end = min(n_orig, start + max(1, int(origin_chunk_size)))
            c_n = end - start
            orig_c = origins[start:end]

            noises_c = _draw_paired_block_noise(
                steps=steps, orig_c=orig_c, draws_per_block=draws_per_block, d_state=d_state,
                record_id=record_id, fold=fold, model_tag=model_tag, seed_stream=seed_stream, antithetic=antithetic,
            )

            s_curr = torch.as_tensor(state_all[orig_c], dtype=dtype).unsqueeze(1).expand(c_n, k_tot, d_state).reshape(c_n * k_tot, d_state).clone()
            s_prev = torch.as_tensor(state_all[orig_c - h6_core.H], dtype=dtype).unsqueeze(1).expand(c_n, k_tot, d_state).reshape(c_n * k_tot, d_state).clone()
            s_ode = torch.as_tensor(state_all[orig_c], dtype=dtype)
            s_ode_prev = torch.as_tensor(state_all[orig_c - h6_core.H], dtype=dtype)

            paths_c = torch.empty((c_n, k_tot, steps, d_eval), dtype=dtype)
            ode_c = torch.empty((c_n, steps, d_eval), dtype=dtype)

            for step_j in range(steps):
                drv_j = torch.as_tensor(drv_steps[step_j, start:end], dtype=dtype)
                ctrl_ode = torch.cat((s_ode_prev, drv_j), dim=-1)
                next_ode = s_ode + sde.contract.dt * sde.drift_fn(s_ode, ctrl_ode)
                s_ode_prev = s_ode
                s_ode = next_ode
                ode_c[:, step_j, :] = s_ode[:, :d_eval]

                drv_flat = drv_j.unsqueeze(1).expand(c_n, k_tot, drv_j.shape[1]).reshape(c_n * k_tot, drv_j.shape[1])
                ctrl_flat = torch.cat((s_prev, drv_flat), dim=-1)
                eps_flat = torch.as_tensor(noises_c[step_j].reshape(c_n * k_tot, d_state), dtype=dtype)
                next_flat = sde.step(s_curr, control=ctrl_flat, noise=eps_flat)
                s_prev = s_curr
                s_curr = next_flat
                paths_c[:, :, step_j, :] = s_curr[:, :d_eval].reshape(c_n, k_tot, d_eval)

            pooled_out[start:end] = paths_c.reshape(c_n, k_tot, steps * d_eval).cpu().numpy()
            ode_mean[start:end] = ode_c.reshape(c_n, steps * d_eval).cpu().numpy().astype(np.float64)

    if additive_mean_shift is not None:
        shift = np.asarray(additive_mean_shift, dtype=np.float32)
        pooled_out += shift[:, None, :]
        ode_mean += np.asarray(additive_mean_shift, dtype=np.float64)

    return {
        "draws_a": pooled_out[:, :draws_per_block, :],
        "draws_b": pooled_out[:, draws_per_block:, :],
        "pooled": pooled_out,
        "ode_mean": ode_mean,
    }


def select_c1_kappa_from_particles(
    *,
    cal_targets_w46: np.ndarray,
    cal_pooled_w46: np.ndarray,
    cids_cal6: np.ndarray,
    fin_cal_rng: Sequence[int],
    label: str,
) -> tuple[float, float, float]:
    """Select C1-matched scalar kappa on orig_cal6 W_46 using pooled particle mean & sample cov."""
    n = cal_pooled_w46.shape[0]
    dim = cal_pooled_w46.shape[2]
    k_tot = float(cal_pooled_w46.shape[1])
    mu_cal = np.empty((n, dim), dtype=np.float64)
    cov_sum = np.zeros((dim, dim), dtype=np.float64)
    for start in range(0, n, 128):
        end = min(n, start + 128)
        blk = np.asarray(cal_pooled_w46[start:end], dtype=np.float64)
        mu_blk = np.mean(blk, axis=1)
        mu_cal[start:end] = mu_blk
        cen = blk - mu_blk[:, None, :]
        cov_sum += np.sum(np.einsum("nki,nkj->nij", cen, cen) / max(k_tot - 1.0, 1.0), axis=0)
    cov_mean = h6_core.b1_core._require_spd(cov_sum / max(float(n), 1.0) + 1e-6 * np.eye(dim), label)
    nll_k1 = h6_c1._eval_cal_nll(cal_targets_w46, mu_cal, cov_mean, cids_cal6, fin_cal_rng)
    kappa, nll_c1 = h6_slow._select_temp_cov(cal_targets_w46, mu_cal, cov_mean, cids_cal6, fin_cal_rng, label)
    return float(kappa), float(nll_k1), float(nll_c1)


def _sample_moments_1d(vals: np.ndarray) -> tuple[float, float]:
    """Return mean marginal (skewness, excess kurtosis) over sample axis 0."""
    v = np.asarray(vals, dtype=np.float64)
    mu = np.mean(v, axis=0, keepdims=True)
    c = v - mu
    var = np.mean(c * c, axis=0)
    sd = np.sqrt(np.maximum(var, 1e-12))
    z = c / sd[None, :]
    skew = float(np.mean(np.mean(z ** 3, axis=0)))
    ekurt = float(np.mean(np.mean(z ** 4, axis=0) - 3.0))
    return skew, ekurt


def _ledoit_wolf_shrink_cov_batch(cen_c: np.ndarray, cov_mle: np.ndarray) -> np.ndarray:
    """Analytical Ledoit-Wolf shrinkage of batch empirical covariances (B, D, D) toward scaled identity."""
    m = float(cen_c.shape[1])
    dim = int(cen_c.shape[2])
    eye = np.eye(dim, dtype=np.float64)[None, :, :]
    mu_id = (np.trace(cov_mle, axis1=1, axis2=2) / float(dim))[:, None, None] * eye
    gamma2 = np.sum((cov_mle - mu_id) ** 2, axis=(1, 2))
    c_sq_norms = np.sum(cen_c * cen_c, axis=2)  # (B, M)
    c_s_c = np.einsum("nki,nij,nkj->nk", cen_c, cov_mle, cen_c)
    s_frob2 = np.sum(cov_mle * cov_mle, axis=(1, 2))
    pi_hat = (np.sum(c_sq_norms ** 2, axis=1) - 2.0 * np.sum(c_s_c, axis=1) + m * s_frob2) / (m * m)
    delta = np.clip(pi_hat / np.maximum(gamma2, 1e-12), 0.0, 1.0)[:, None, None]
    return (1.0 - delta) * cov_mle + delta * mu_id


def evaluate_particle_windows(
    *,
    draws_a: np.ndarray,
    draws_b: np.ndarray,
    ode_mean: np.ndarray | None,
    targets_by_win: Mapping[str, np.ndarray],
    origins: np.ndarray,
    cycle_ids: np.ndarray,
    cycle_range: Sequence[int],
    step_eval_dim: int = 3,
    nll_jitter: float = 1e-5,
    cov_estimator: str = "sample",
) -> dict[str, Any]:
    """Score particle ensembles across W_46, W_16, W_13, W_68 using exact cycle-equal Energy Score, Gaussianized NLL, coverage & moments."""
    n = int(origins.size)
    k_a = int(draws_a.shape[1])
    k_b = int(draws_b.shape[1])
    k_tot = float(k_a + k_b)
    c_start, c_stop = int(cycle_range[0]), int(cycle_range[1])
    q_probs = [0.25, 0.75, 0.10, 0.90, 0.05, 0.95]

    windows_out: dict[str, Any] = {}
    for w, (s0_raw, s1_raw) in WINDOWS.items():
        step0, step1 = s0_raw // 3, s1_raw // 3
        s0, s1 = step0 * step_eval_dim, step1 * step_eval_dim
        tgt = targets_by_win[w]
        dim = int(tgt.shape[1])

        res = np.empty((n, dim), dtype=np.float64)
        nll = np.empty(n, dtype=np.float64)
        trace_sigma_per_origin = np.empty(n, dtype=np.float64)
        diag_var = np.empty((n, dim), dtype=np.float64)
        es = np.empty(n, dtype=np.float64)
        mcse = np.empty(n, dtype=np.float64)
        covg = np.empty((3, n, dim), dtype=np.float64)
        width_90 = np.empty((n, dim), dtype=np.float64)

        eye_dim = float(nll_jitter) * np.eye(dim, dtype=np.float64)[None, :, :]
        for start in range(0, n, 128):
            end = min(n, start + 128)
            da_c = np.asarray(draws_a[start:end, :, s0:s1], dtype=np.float64)
            db_c = np.asarray(draws_b[start:end, :, s0:s1], dtype=np.float64)
            pool_c = np.concatenate((da_c, db_c), axis=1)
            mu_c = np.mean(pool_c, axis=1)
            cen_c = pool_c - mu_c[:, None, :]

            cov_c = np.einsum("nki,nkj->nij", cen_c, cen_c) / max(k_tot - 1.0, 1.0)
            if cov_estimator == "ledoit_wolf":
                cov_mle = np.einsum("nki,nkj->nij", cen_c, cen_c) / max(k_tot, 1.0)
                cov_c = _ledoit_wolf_shrink_cov_batch(cen_c, cov_mle)
            cov_c = 0.5 * (cov_c + np.swapaxes(cov_c, 1, 2)) + eye_dim
            trace_sigma_per_origin[start:end] = np.trace(cov_c, axis1=1, axis2=2)
            diag_var[start:end] = np.diagonal(cov_c, axis1=1, axis2=2)

            chols = np.linalg.cholesky(cov_c)
            res_c = tgt[start:end] - mu_c
            res[start:end] = res_c
            white = np.linalg.solve(chols, res_c[:, :, None])[..., 0]
            quad = np.sum(white * white, axis=1)
            logdet = 2.0 * np.sum(np.log(np.diagonal(chols, axis1=1, axis2=2)), axis=1)
            nll[start:end] = 0.5 * (dim * math.log(2.0 * math.pi) + logdet + quad)

            g_vals = np.linalg.norm(da_c - tgt[start:end, None, :], axis=2) - 0.5 * np.linalg.norm(da_c - db_c, axis=2)
            es_blk = np.mean(g_vals, axis=1)
            mcse_blk = np.std(g_vals, axis=1, ddof=1) / math.sqrt(float(k_a))
            if not np.isfinite(es_blk).all() or not np.isfinite(mcse_blk).all():
                raise h6_core.H6Failure("energy score or MCSE is nonfinite", "nonfinite_score")
            es[start:end] = es_blk
            mcse[start:end] = mcse_blk

            qs_blk = np.quantile(pool_c, q_probs, axis=1)  # (6, c_n, dim)
            t_blk = tgt[start:end]
            for lvl_i in range(3):
                low, high = qs_blk[2 * lvl_i], qs_blk[2 * lvl_i + 1]
                covg[lvl_i, start:end] = ((t_blk >= low) & (t_blk <= high)).astype(np.float64)
                if lvl_i == 2:
                    width_90[start:end] = high - low

        cyc_tr = [float(np.mean(trace_sigma_per_origin[cycle_ids == c])) for c in range(c_start, c_stop)]
        eq_trace_sigma = float(np.mean(cyc_tr))
        summary, _ = h6_late._summarize_window_arrays(
            res, nll, es, mcse, covg, width_90, eq_trace_sigma, cycle_ids, c_start, c_stop
        )

        z_res = res / np.sqrt(np.maximum(diag_var, 1e-12))
        skew_res, ekurt_res = _sample_moments_1d(z_res)
        sample_idxs = list(range(0, n, max(1, n // 40)))
        pred_skews, pred_ekurts = [], []
        for si in sample_idxs:
            pw_i = np.concatenate((draws_a[si, :, s0:s1], draws_b[si, :, s0:s1]), axis=0)
            sk_i, ek_i = _sample_moments_1d(pw_i)
            pred_skews.append(sk_i)
            pred_ekurts.append(ek_i)
        extra_diag: dict[str, Any] = {
            "residual_z_skewness": skew_res,
            "residual_z_excess_kurtosis": ekurt_res,
            "predictive_draw_skewness": float(np.mean(pred_skews)),
            "predictive_draw_excess_kurtosis": float(np.mean(pred_ekurts)),
            "draws_per_block": k_a,
            "total_draws_per_origin": int(k_a + k_b),
        }
        if ode_mean is not None:
            err_ode = tgt - ode_mean[:, s0:s1]
            cyc_ode = [float(np.mean(np.sum(err_ode[cycle_ids == c] ** 2, axis=1))) for c in range(c_start, c_stop)]
            extra_diag["ode_mean_trace_S_E"] = float(np.mean(cyc_ode))
        summary["non_gaussian_diagnostics"] = extra_diag
        windows_out[w] = summary
    return windows_out


def _build_zero_dc_exog_features(
    *,
    y_perp: np.ndarray,
    fit_origins: np.ndarray,
    fit_weights: np.ndarray,
    fit_target: np.ndarray,
    ds_sel: int,
    lam_sub: float,
) -> dict[str, Any]:
    """Fit causal high-pass u_hp = u_all - b_u centered strictly within fit, and extract bounded [q_hp[u], q_hp[u-H]]."""
    # Standardize u strictly on fit_origins
    scaler_u = h6_core.b1_core.WeightedScaler.fit(y_perp[fit_origins], fit_weights, "variance")
    u_all = scaler_u.transform(y_perp)
    return scaler_u, u_all  # type: ignore[return-value]


def fit_zero_dc_qhp_model(
    *,
    y_perp: np.ndarray,
    cycle_frames: int,
    fit_origins6: np.ndarray,
    fit_weights6: np.ndarray,
    r18_fit: np.ndarray,
    fit_origins8: np.ndarray,
    fit_weights8: np.ndarray,
    r_steps78_fit: np.ndarray,
    ds_sel: int,
    lam_sub: float,
    lam_exog: float,
) -> dict[str, Any]:
    """Fit Zero-DC high-pass RRR projection W_hp and bounded Ridge exogenous correction M_exog (steps 1..6 + steps 7..8)."""
    scaler_u = h6_core.b1_core.WeightedScaler.fit(y_perp[fit_origins6], fit_weights6, "variance")
    u_all = scaler_u.transform(y_perp)
    b_u = h6_c2.compute_strictly_past_cycle_baseline(u_all, cycle_frames)
    u_hp_raw = u_all - b_u
    # Enforce strict zero-DC on fit_origins6
    u_hp_mean = fit_weights6 @ u_hp_raw[fit_origins6]
    u_hp = u_hp_raw - u_hp_mean[None, :]

    w_raw, _, _ = h6_slow._weighted_rrr_projection(u_hp[fit_origins6], r18_fit, fit_weights6, float(lam_sub), int(ds_sel))
    sd_proj = np.maximum(np.std(u_hp[fit_origins6] @ w_raw, axis=0, ddof=0), 1e-8)
    w_hp = w_raw / sd_proj[None, :]
    q_hp = u_hp @ w_hp

    # Lags (u, u-H) scaled & smooth-bounded on fit_origins6 to block OOD burst spikes
    raw_feat6 = np.column_stack((q_hp[fit_origins6], q_hp[fit_origins6 - h6_core.H]))
    f_scaler = h6_core.b1_core.WeightedScaler.fit(raw_feat6, fit_weights6, "variance")
    phi6 = _tanh_bounded(f_scaler.transform(raw_feat6), np.full(raw_feat6.shape[1], 3.0))

    m_steps16, _ = fit_weighted_ridge(phi6, r18_fit, fit_weights6, float(lam_exog), intercept=False)
    r_clip16 = 3.0 * np.sqrt(fit_weights6 @ (r18_fit * r18_fit) + 1e-8)

    raw_feat8 = np.column_stack((q_hp[fit_origins8], q_hp[fit_origins8 - h6_core.H]))
    phi8 = _tanh_bounded(f_scaler.transform(raw_feat8), np.full(raw_feat8.shape[1], 3.0))
    m_steps78, _ = fit_weighted_ridge(phi8, r_steps78_fit, fit_weights8, float(lam_exog), intercept=False)
    r_clip78 = 3.0 * np.sqrt(fit_weights8 @ (r_steps78_fit * r_steps78_fit) + 1e-8)

    return {
        "scaler_u_mean": np.asarray(scaler_u.mean, dtype=np.float64),
        "scaler_u_scale": np.asarray(scaler_u.scale, dtype=np.float64),
        "u_hp_mean": np.asarray(u_hp_mean, dtype=np.float64),
        "W_hp": np.asarray(w_hp, dtype=np.float64),
        "q_hp": q_hp,
        "feat_mean": np.asarray(f_scaler.mean, dtype=np.float64),
        "feat_scale": np.asarray(f_scaler.scale, dtype=np.float64),
        "m_steps16": np.asarray(m_steps16, dtype=np.float64),
        "r_clip16": np.asarray(r_clip16, dtype=np.float64),
        "m_steps78": np.asarray(m_steps78, dtype=np.float64),
        "r_clip78": np.asarray(r_clip78, dtype=np.float64),
        "lam_exog": float(lam_exog),
    }


def predict_zero_dc_qhp_shift(model: Mapping[str, Any], origins: np.ndarray, *, steps: int = 8) -> np.ndarray:
    """Predict bounded Zero-DC exogenous residual shift (N, 3*steps) for given origins."""
    q_hp = model["q_hp"]
    raw_feat = np.column_stack((q_hp[origins], q_hp[origins - h6_core.H]))
    z = (raw_feat - model["feat_mean"][None, :]) / model["feat_scale"][None, :]
    phi = _tanh_bounded(z, np.full(z.shape[1], 3.0))
    shift16 = _tanh_bounded(phi @ model["m_steps16"], model["r_clip16"])
    if steps <= 6:
        return shift16[:, : 3 * steps]
    shift78 = _tanh_bounded(phi @ model["m_steps78"], model["r_clip78"])
    return np.concatenate((shift16, shift78), axis=1)[:, : 3 * steps]


def _fit_inner_arm1_backbone(
    *,
    x_in: np.ndarray,
    u_nom: np.ndarray,
    edges: Sequence[int],
    in_fit_rng: Sequence[int],
    in_cal_rng: Sequence[int],
    first_frame: float,
    half_period: float,
    eta_sel: float,
    min_origin: int,
) -> dict[str, Any]:
    """Fit inner K=1 VAR(2) backbone strictly on inner splits (guarded origins)."""
    in_orig1, in_cids1, in_w1 = h6_c2.enumerate_guarded_origins(edges, in_fit_rng, future_offset=2 * h6_core.H, min_origin=min_origin)
    drv1 = h6_core.b1_pipeline.driver_features(u_nom, in_orig1, h6_core.H, first_frame, half_period)
    inp1 = np.column_stack((x_in[in_orig1], x_in[in_orig1 - h6_core.H], drv1))
    tgt1 = x_in[in_orig1 + h6_core.H]
    model = h6_core.b1_core.fit_conditional_gmm(inp1, tgt1, in_w1, components=1, eta=float(eta_sel))
    A_d, B_d, G_d, b_d, Q_unit, _ = h6_slow.extract_k1_generic_affine(model, 3, 1.0)

    cal1, cal_cids1, _ = h6_c2.enumerate_guarded_origins(edges, in_cal_rng, future_offset=2 * h6_core.H, min_origin=min_origin)
    drv_c = h6_core.b1_pipeline.driver_features(u_nom, cal1, h6_core.H, first_frame, half_period)
    mu_c = b_d[None, :] + x_in[cal1] @ A_d.T + x_in[cal1 - h6_core.H] @ B_d.T + drv_c @ G_d.T
    t_in, _ = h6_slow._select_temp_cov(x_in[cal1 + h6_core.H], mu_c, Q_unit, cal_cids1, in_cal_rng, "inner_arm1_T")
    Q_scaled = h6_core.b1_core._require_spd(float(t_in) * Q_unit, "inner_arm1_Q")
    return {"A": A_d, "B": B_d, "G": G_d, "b": b_d, "Q_scaled": Q_scaled, "T": float(t_in)}


def _cycle_equal_mse(targets: np.ndarray, preds: np.ndarray, cids: np.ndarray, cyc_rng: Sequence[int]) -> float:
    err = np.sum((np.asarray(targets, dtype=np.float64) - np.asarray(preds, dtype=np.float64)) ** 2, axis=1)
    return float(h6_core.b1_pipeline._cycle_equal_mean(err, cids, cyc_rng))


def evaluate_c4_task(
    *,
    rec: Mapping[str, Any],
    b1_proto: Mapping[str, Any],
    prev_task: Mapping[str, Any],
    c1_task: Mapping[str, Any],
    c3_task: Mapping[str, Any],
    fold: int,
    models_dir: Path = C4_MODELS_DIR,
) -> dict[str, Any]:
    """Execute C4 Path 1 controls on one (record, fold) and save c4_models/*.npz archive."""
    record_id = rec["record_id"]
    y, u_nom, edges = rec["y"], rec["u_nom"], rec["edges"]
    first_frame, half_period = rec["first_frame"], rec["half_period"]
    cycle_frames = h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))
    min_origin = cycle_frames + h6_core.H

    archive_meta = prev_task["operator_archive"]
    npz_path = h6_core.ROOT / archive_meta["path"]
    if h6_core.sha256_file(npz_path) != archive_meta["sha256"]:
        raise h6_core.H6Failure(f"frozen archive sha mismatch in {record_id}_fold_{fold}", "archive_sha_mismatch")
    with np.load(npz_path, allow_pickle=False) as z_file:
        z_arc = {k: z_file[k] for k in z_file.files}

    fold_spec = [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
    in_fit_rng = list(fold_spec["inner"]["fit_cycles"])
    in_cal_rng = list(fold_spec["inner"]["calibration_cycles"])
    in_val_rng = list(fold_spec["inner"]["validation_cycles"])
    fin_fit_rng = list(fold_spec["final"]["fit_cycles"])
    fin_cal_rng = list(fold_spec["final"]["calibration_cycles"])
    fin_tst_rng = list(prev_task["test_cycles"])

    # Inner PCA chart & inner Arm1 backbone (zero outer leakage for all hyperparameter selections)
    in_fit_slice = slice(int(edges[0]), int(edges[in_fit_rng[1]]))
    chart_in = h6_core.b1_core.PCAChart.fit(y[in_fit_slice])
    x_in = chart_in.transform(y)
    y_perp_in = h6_slow.compute_orthogonal_complement(y, chart_in)
    arm1_eta_cfg = float(prev_task["arms"]["Arm1_state_h"]["config"].get("eta", 1e-4))
    arm3_cfg = prev_task["arms"]["Arm3_rrr_var2"]["config"]
    ds_sel = int(arm3_cfg["ds"])
    lam_sub = float(arm3_cfg["lambda_sub"])

    arm1_in = _fit_inner_arm1_backbone(
        x_in=x_in,
        u_nom=u_nom,
        edges=edges,
        in_fit_rng=in_fit_rng,
        in_cal_rng=in_cal_rng,
        first_frame=first_frame,
        half_period=half_period,
        eta_sel=arm1_eta_cfg,
        min_origin=min_origin,
    )

    in_orig6, _, in_w6 = h6_c2.enumerate_guarded_origins(edges, in_fit_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    in_orig8, _, in_w8 = h6_c2.enumerate_guarded_origins(edges, in_fit_rng, future_offset=h6_late.STRESS_FUTURE_FRAMES, min_origin=min_origin)
    in_orig1, _, in_w1 = h6_c2.enumerate_guarded_origins(edges, in_fit_rng, future_offset=2 * h6_core.H, min_origin=min_origin)
    in_val6, in_vcids6, _ = h6_c2.enumerate_guarded_origins(edges, in_val_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    in_val1, in_vcids1, _ = h6_c2.enumerate_guarded_origins(edges, in_val_rng, future_offset=2 * h6_core.H, min_origin=min_origin)

    mu1_in_fit18 = h6_c1._propagate_k_step_x_means(
        A_d=arm1_in["A"], B_d=arm1_in["B"], G_d=arm1_in["G"], b_d=arm1_in["b"],
        state_all=x_in, u_nom=u_nom, origins=in_orig6, first_frame=first_frame, half_period=half_period, steps=h6_core.MACRO_STEPS,
    )
    tgt18_in_fit = np.concatenate([x_in[in_orig6 + (j + 1) * h6_core.H] for j in range(h6_core.MACRO_STEPS)], axis=1)
    e18_in_fit = tgt18_in_fit - mu1_in_fit18
    mu1_in_fit24 = h6_c1._propagate_k_step_x_means(
        A_d=arm1_in["A"], B_d=arm1_in["B"], G_d=arm1_in["G"], b_d=arm1_in["b"],
        state_all=x_in, u_nom=u_nom, origins=in_orig8, first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS,
    )
    tgt78_in_fit = np.concatenate([x_in[in_orig8 + j * h6_core.H] for j in (7, 8)], axis=1)
    e78_in_fit = tgt78_in_fit - mu1_in_fit24[:, 18:24]

    mu1_in_val18 = h6_c1._propagate_k_step_x_means(
        A_d=arm1_in["A"], B_d=arm1_in["B"], G_d=arm1_in["G"], b_d=arm1_in["b"],
        state_all=x_in, u_nom=u_nom, origins=in_val6, first_frame=first_frame, half_period=half_period, steps=h6_core.MACRO_STEPS,
    )
    tgt_in_val_w46 = np.concatenate([x_in[in_val6 + j * h6_core.H] for j in (4, 5, 6)], axis=1)

    # Inner selection 1: lam_exog for C4_hp_exog_linear on inner.val W_46 MSE
    qhp_inner_base = fit_zero_dc_qhp_model(
        y_perp=y_perp_in, cycle_frames=cycle_frames,
        fit_origins6=in_orig6, fit_weights6=in_w6, r18_fit=e18_in_fit,
        fit_origins8=in_orig8, fit_weights8=in_w8, r_steps78_fit=e78_in_fit,
        ds_sel=ds_sel, lam_sub=lam_sub, lam_exog=100.0,
    )
    # Build phi_in_val once, sweep EXOG_LAMBDA_GRID
    qhp_arr_in = qhp_inner_base["q_hp"]
    phi_in_fit6 = _tanh_bounded(
        (np.column_stack((qhp_arr_in[in_orig6], qhp_arr_in[in_orig6 - h6_core.H])) - qhp_inner_base["feat_mean"][None, :])
        / qhp_inner_base["feat_scale"][None, :],
        np.full(2 * ds_sel, 3.0),
    )
    phi_in_val6 = _tanh_bounded(
        (np.column_stack((qhp_arr_in[in_val6], qhp_arr_in[in_val6 - h6_core.H])) - qhp_inner_base["feat_mean"][None, :])
        / qhp_inner_base["feat_scale"][None, :],
        np.full(2 * ds_sel, 3.0),
    )
    best_exog_cand: tuple[float, int, float] | None = None
    for lam_e in EXOG_LAMBDA_GRID:
        m_w46, _ = fit_weighted_ridge(phi_in_fit6, e18_in_fit[:, 9:18], in_w6, float(lam_e), intercept=False)
        sh_w46 = _tanh_bounded(phi_in_val6 @ m_w46, qhp_inner_base["r_clip16"][9:18])
        mse_val = _cycle_equal_mse(tgt_in_val_w46, mu1_in_val18[:, 9:18] + sh_w46, in_vcids6, in_val_rng)
        cand = (mse_val, 1 if np.isinf(float(lam_e)) else 0, -float(lam_e) if np.isfinite(float(lam_e)) else 0.0)
        if best_exog_cand is None or cand < best_exog_cand:
            best_exog_cand = cand
            sel_lam_exog = float(lam_e)
            inner_val_mse_exog = float(mse_val)

    # Inner selection 2: lam_nl & lam_diff for C4_semiparam_ito_3d on inner.val
    drv_in1 = h6_core.b1_pipeline.driver_features(u_nom, in_orig1, h6_core.H, first_frame, half_period)
    z_in1 = np.column_stack((x_in[in_orig1], x_in[in_orig1 - h6_core.H], drv_in1))
    mu1_in1 = (
        arm1_in["b"][None, :] + x_in[in_orig1] @ arm1_in["A"].T
        + x_in[in_orig1 - h6_core.H] @ arm1_in["B"].T + drv_in1 @ arm1_in["G"].T
    )
    r1_in1 = x_in[in_orig1 + h6_core.H] - mu1_in1

    drv_in_val_steps = np.stack(
        [h6_core.b1_pipeline.driver_features(u_nom, in_val6 + j * h6_core.H, h6_core.H, first_frame, half_period) for j in range(h6_core.MACRO_STEPS)],
        axis=0,
    )
    best_nl_cand: tuple[float, int, float] | None = None
    best_rbf_in: dict[str, Any] = {}
    for lam_nl in NL_LAMBDA_GRID:
        rbf_cand = fit_zero_mean_bounded_rbf(z_in1, in_w1, r1_in1, float(lam_nl))
        # Deterministic closed-loop rollout on inner.val
        cur = x_in[in_val6].copy()
        prv = x_in[in_val6 - h6_core.H].copy()
        preds_6 = np.empty((in_val6.size, 18), dtype=np.float64)
        for j in range(h6_core.MACRO_STEPS):
            dj = drv_in_val_steps[j]
            mu_l = arm1_in["b"][None, :] + cur @ arm1_in["A"].T + prv @ arm1_in["B"].T + dj @ arm1_in["G"].T
            g_nl = eval_bounded_rbf_np(rbf_cand, np.column_stack((cur, prv, dj)))
            nxt = mu_l + g_nl
            preds_6[:, 3 * j : 3 * (j + 1)] = nxt
            prv = cur
            cur = nxt
        mse_val = _cycle_equal_mse(tgt_in_val_w46, preds_6[:, 9:18], in_vcids6, in_val_rng)
        cand = (mse_val, 1 if np.isinf(float(lam_nl)) else 0, -float(lam_nl) if np.isfinite(float(lam_nl)) else 0.0)
        if best_nl_cand is None or cand < best_nl_cand:
            best_nl_cand = cand
            sel_lam_nl = float(lam_nl)
            inner_val_mse_nl = float(mse_val)
            best_rbf_in = rbf_cand

    # Heteroskedastic diffusion gate via ControlledSDE.transition_log_prob on inner.val 1-step
    e_semi_in1 = x_in[in_orig1 + h6_core.H] - (mu1_in1 + eval_bounded_rbf_np(best_rbf_in, z_in1))
    q_semi_in_raw = h6_core.b1_core._require_spd(
        (e_semi_in1.T @ (in_w1[:, None] * e_semi_in1)) + 1e-6 * np.eye(3), "inner_q_semi"
    )
    drv_val1 = h6_core.b1_pipeline.driver_features(u_nom, in_val1, h6_core.H, first_frame, half_period)
    ctrl_val1 = torch.as_tensor(np.column_stack((x_in[in_val1 - h6_core.H], drv_val1)), dtype=torch.float64)
    st_val1 = torch.as_tensor(x_in[in_val1], dtype=torch.float64)
    nxt_val1 = torch.as_tensor(x_in[in_val1 + h6_core.H], dtype=torch.float64)

    best_diff_cand: tuple[float, int] | None = None
    sel_lam_diff = math.inf
    for lam_df in DIFF_LAMBDA_GRID:
        diff_cand = fit_bounded_heteroskedastic_diff(
            z_in1, in_w1, e_semi_in1, q_semi_in_raw, float(lam_df), best_rbf_in, state_dim=3
        )
        sde_chk, _ = build_macro_controlled_sde(
            A_lin=arm1_in["A"], B_lin=arm1_in["B"], G_lin=arm1_in["G"], b_lin=arm1_in["b"],
            rbf_model=best_rbf_in, diff_model=diff_cand, Q_1step=q_semi_in_raw, dt=1.0, kappa=1.0, dtype=torch.float64,
        )
        with torch.no_grad():
            nll_v = -sde_chk.transition_log_prob(nxt_val1, st_val1, ctrl_val1).cpu().numpy()
        val_score = float(h6_core.b1_pipeline._cycle_equal_mean(nll_v, in_vcids1, in_val_rng))
        cand_df = (val_score, 0 if np.isinf(float(lam_df)) else 1)
        if best_diff_cand is None or cand_df < best_diff_cand:
            best_diff_cand = cand_df
            sel_lam_diff = float(lam_df)

    # -------------------------------------------------------------------------
    # FINAL FIT ON FROZEN PCA CHART & FROZEN ARM1 BACKBONE (exact B1/H6 splits)
    # -------------------------------------------------------------------------
    chart_fin = h6_core.b1_core.PCAChart(
        z_arc["pca_mean"], z_arc["pca_scale"], z_arc["pca_components"], z_arc["pca_eigenvalues"], int(rec["channels"])
    )
    x_fin = chart_fin.transform(y)
    y_perp_fin = h6_slow.compute_orthogonal_complement(y, chart_fin)

    orig_fit6, _, w_norm6 = h6_c2.enumerate_guarded_origins(edges, fin_fit_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    orig_fit8, _, w_norm8 = h6_c2.enumerate_guarded_origins(edges, fin_fit_rng, future_offset=h6_late.STRESS_FUTURE_FRAMES, min_origin=min_origin)
    orig_fit1, _, w_norm1 = h6_c2.enumerate_guarded_origins(edges, fin_fit_rng, future_offset=2 * h6_core.H, min_origin=min_origin)
    orig_cal1, cids_cal1, _ = h6_c2.enumerate_guarded_origins(edges, fin_cal_rng, future_offset=2 * h6_core.H, min_origin=min_origin)
    orig_cal6, cids_cal6, _ = h6_c2.enumerate_guarded_origins(edges, fin_cal_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    test_origins, test_cids, _ = h6_c2.enumerate_guarded_origins(
        edges, fin_tst_rng, future_offset=h6_late.STRESS_FUTURE_FRAMES, min_origin=min_origin
    )
    if not np.array_equal(test_origins, z_arc["common_test_origins"]) or not np.array_equal(test_cids, z_arc["common_test_cycle_ids"]):
        raise h6_core.H6Failure(f"guarded test origins mismatch frozen archive in {record_id}_fold_{fold}", "support_failure")

    A1, B1, G1, b1 = z_arc["state_h_A"], z_arc["state_h_B"], z_arc["state_h_G"], z_arc["state_h_b"]
    Q1_1step = h6_core.b1_core._require_spd(z_arc["state_h_Q_scaled"], f"{record_id}_f{fold} state_h_Q_scaled")
    _, arm1_cov24_1step = h6_late.propagate_var2_k_step_generic(
        A1, B1, Q1_1step, np.zeros(3), np.zeros(3), np.zeros((h6_late.STRESS_STEPS, 3)), h6_late.STRESS_STEPS
    )

    mu1_fin_fit18 = h6_c1._propagate_k_step_x_means(
        A_d=A1, B_d=B1, G_d=G1, b_d=b1, state_all=x_fin, u_nom=u_nom, origins=orig_fit6, first_frame=first_frame, half_period=half_period, steps=h6_core.MACRO_STEPS
    )
    tgt18_fin_fit = np.concatenate([x_fin[orig_fit6 + (j + 1) * h6_core.H] for j in range(h6_core.MACRO_STEPS)], axis=1)
    e18_fin_fit = tgt18_fin_fit - mu1_fin_fit18

    mu1_fin_fit24 = h6_c1._propagate_k_step_x_means(
        A_d=A1, B_d=B1, G_d=G1, b_d=b1, state_all=x_fin, u_nom=u_nom, origins=orig_fit8, first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS
    )
    tgt78_fin_fit = np.concatenate([x_fin[orig_fit8 + j * h6_core.H] for j in (7, 8)], axis=1)
    e78_fin_fit = tgt78_fin_fit - mu1_fin_fit24[:, 18:24]

    mu1_cal18 = h6_c1._propagate_k_step_x_means(
        A_d=A1, B_d=B1, G_d=G1, b_d=b1, state_all=x_fin, u_nom=u_nom, origins=orig_cal6, first_frame=first_frame, half_period=half_period, steps=h6_core.MACRO_STEPS
    )
    mu1_tst24 = h6_c1._propagate_k_step_x_means(
        A_d=A1, B_d=B1, G_d=G1, b_d=b1, state_all=x_fin, u_nom=u_nom, origins=test_origins, first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS
    )

    tgt_cal_w46 = np.concatenate([x_fin[orig_cal6 + j * h6_core.H] for j in (4, 5, 6)], axis=1)
    tgt_tst_24 = np.concatenate([x_fin[test_origins + (j + 1) * h6_core.H] for j in range(h6_late.STRESS_STEPS)], axis=1)
    targets_by_win = {w: tgt_tst_24[:, s0:s1] for w, (s0, s1) in WINDOWS.items()}

    # Arm A: C4_hp_exog_linear
    exog_fin = fit_zero_dc_qhp_model(
        y_perp=y_perp_fin, cycle_frames=cycle_frames,
        fit_origins6=orig_fit6, fit_weights6=w_norm6, r18_fit=e18_fin_fit,
        fit_origins8=orig_fit8, fit_weights8=w_norm8, r_steps78_fit=e78_fin_fit,
        ds_sel=ds_sel, lam_sub=lam_sub, lam_exog=sel_lam_exog,
    )
    sh_cal18 = predict_zero_dc_qhp_shift(exog_fin, orig_cal6, steps=6)
    sh_tst24 = predict_zero_dc_qhp_shift(exog_fin, test_origins, steps=8)
    mu_hp_cal_w46 = mu1_cal18[:, 9:18] + sh_cal18[:, 9:18]
    mu_hp_tst24 = mu1_tst24 + sh_tst24

    cov9_cal_a1 = arm1_cov24_1step[9:18, 9:18]
    nll_hp_k1 = h6_c1._eval_cal_nll(tgt_cal_w46, mu_hp_cal_w46, cov9_cal_a1, cids_cal6, fin_cal_rng)
    kappa_hp, nll_hp_c1 = h6_slow._select_temp_cov(tgt_cal_w46, mu_hp_cal_w46, cov9_cal_a1, cids_cal6, fin_cal_rng, "C4_hp_kappa")
    cov24_hp_c1 = h6_core.b1_core._require_spd(float(kappa_hp) * arm1_cov24_1step, "C4_hp cov24 c1")

    hp_win_c1: dict[str, Any] = {}
    hp_win_1step: dict[str, Any] = {}
    for w, (s0, s1) in WINDOWS.items():
        res_c1, _ = h6_late._evaluate_window_gaussian(
            targets=targets_by_win[w], means=mu_hp_tst24[:, s0:s1], cov=cov24_hp_c1[s0:s1, s0:s1],
            origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng,
            record_id=record_id, fold=fold, model_tag="C4_hp_exog_linear", window_tag=w,
        )
        res_1s, _ = h6_late._evaluate_window_gaussian(
            targets=targets_by_win[w], means=mu_hp_tst24[:, s0:s1], cov=arm1_cov24_1step[s0:s1, s0:s1],
            origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng,
            record_id=record_id, fold=fold, model_tag="C4_hp_exog_linear", window_tag=w,
        )
        hp_win_c1[w] = res_c1
        hp_win_1step[w] = res_1s

    # Arm B: C4_semiparam_ito_3d (ControlledSDE)
    drv_fin1 = h6_core.b1_pipeline.driver_features(u_nom, orig_fit1, h6_core.H, first_frame, half_period)
    z_fin1 = np.column_stack((x_fin[orig_fit1], x_fin[orig_fit1 - h6_core.H], drv_fin1))
    mu1_fin1 = b1[None, :] + x_fin[orig_fit1] @ A1.T + x_fin[orig_fit1 - h6_core.H] @ B1.T + drv_fin1 @ G1.T
    r1_fin1 = x_fin[orig_fit1 + h6_core.H] - mu1_fin1

    rbf_fin = fit_zero_mean_bounded_rbf(z_fin1, w_norm1, r1_fin1, float(sel_lam_nl))
    e_semi_fin1 = x_fin[orig_fit1 + h6_core.H] - (mu1_fin1 + eval_bounded_rbf_np(rbf_fin, z_fin1))
    q_semi_fit = h6_core.b1_core._require_spd((e_semi_fin1.T @ (w_norm1[:, None] * e_semi_fin1)) + 1e-6 * np.eye(3), "C4_semi q_fit")
    diff_fin = fit_bounded_heteroskedastic_diff(z_fin1, w_norm1, e_semi_fin1, q_semi_fit, float(sel_lam_diff), rbf_fin, state_dim=3)

    # 1-step temperature T_semi on orig_cal1 using Gaussianised hetero-scaled logpdf
    drv_cal1 = h6_core.b1_pipeline.driver_features(u_nom, orig_cal1, h6_core.H, first_frame, half_period)
    z_cal1 = np.column_stack((x_fin[orig_cal1], x_fin[orig_cal1 - h6_core.H], drv_cal1))
    mu_semi_cal1 = b1[None, :] + x_fin[orig_cal1] @ A1.T + x_fin[orig_cal1 - h6_core.H] @ B1.T + drv_cal1 @ G1.T + eval_bounded_rbf_np(rbf_fin, z_cal1)
    m_cal1 = eval_diff_mult_np(diff_fin, z_cal1, rbf_fin)
    chol_fit = np.linalg.cholesky(q_semi_fit)
    res_cal1 = x_fin[orig_cal1 + h6_core.H] - mu_semi_cal1
    wh_cal1 = np.linalg.solve(chol_fit, res_cal1.T).T
    quad_cal1 = np.einsum("ij,ij->i", wh_cal1, wh_cal1) / m_cal1
    ldet_cal1 = 2.0 * float(np.sum(np.log(np.diag(chol_fit)))) + 3.0 * np.log(m_cal1)
    best_t1: tuple[float, float, float] | None = None
    for temp in h6_late.TEMPERATURE_GRID:
        nll_t = 0.5 * (3.0 * math.log(2.0 * math.pi) + ldet_cal1 + 3.0 * math.log(float(temp)) + quad_cal1 / float(temp))
        sc = float(h6_core.b1_pipeline._cycle_equal_mean(nll_t, cids_cal1, fin_cal_rng))
        cnd = (sc, abs(math.log(float(temp))), float(temp))
        if best_t1 is None or cnd < best_t1:
            best_t1 = cnd
    assert best_t1 is not None
    t_semi_1step = float(best_t1[2])
    q_semi_1step = h6_core.b1_core._require_spd(t_semi_1step * q_semi_fit, "C4_semi q_1step")

    # Calibration rollout on orig_cal6 at kappa=1.0 via ControlledSDE
    sde_k1, _ = build_macro_controlled_sde(
        A_lin=A1, B_lin=B1, G_lin=G1, b_lin=b1,
        rbf_model=rbf_fin, diff_model=diff_fin, Q_1step=q_semi_1step, dt=1.0, kappa=1.0,
    )
    cal_roll_k1 = rollout_macro_controlled_sde_particles(
        sde=sde_k1, state_all=x_fin, u_nom=u_nom, origins=orig_cal6,
        first_frame=first_frame, half_period=half_period, steps=h6_core.MACRO_STEPS,
        draws_per_block=C4_DRAWS_PER_BLOCK, record_id=record_id, fold=fold,
        model_tag="C4_semiparam_ito_3d", seed_stream="cal_k1",
    )
    kappa_semi, nll_semi_k1, nll_semi_c1 = select_c1_kappa_from_particles(
        cal_targets_w46=tgt_cal_w46, cal_pooled_w46=cal_roll_k1["pooled"][:, :, 9:18],
        cids_cal6=cids_cal6, fin_cal_rng=fin_cal_rng, label="C4_semi_kappa",
    )
    cal_semi_w46_shifted = cal_roll_k1["pooled"][:, :, 9:18] + sh_cal18[:, None, 9:18].astype(np.float32)
    del cal_roll_k1
    kappa_comb, nll_comb_k1, nll_comb_c1 = select_c1_kappa_from_particles(
        cal_targets_w46=tgt_cal_w46, cal_pooled_w46=cal_semi_w46_shifted,
        cids_cal6=cids_cal6, fin_cal_rng=fin_cal_rng, label="C4_comb_kappa",
    )
    del cal_semi_w46_shifted

    tst_semi_1s = rollout_macro_controlled_sde_particles(
        sde=sde_k1, state_all=x_fin, u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS,
        draws_per_block=C4_DRAWS_PER_BLOCK, record_id=record_id, fold=fold,
        model_tag="C4_semiparam_ito_3d", seed_stream="tst",
    )
    semi_win_1s = evaluate_particle_windows(
        draws_a=tst_semi_1s["draws_a"], draws_b=tst_semi_1s["draws_b"], ode_mean=tst_semi_1s["ode_mean"],
        targets_by_win=targets_by_win, origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng,
    )
    # In-place shift for comb_win_1s reuses allocated buffer without doubling RAM
    tst_semi_1s["pooled"] += sh_tst24.astype(np.float32)[:, None, :]
    tst_semi_1s["ode_mean"] += sh_tst24
    comb_win_1s = evaluate_particle_windows(
        draws_a=tst_semi_1s["draws_a"], draws_b=tst_semi_1s["draws_b"], ode_mean=tst_semi_1s["ode_mean"],
        targets_by_win=targets_by_win, origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng,
    )
    del tst_semi_1s
    gc.collect()

    sde_c1, _ = build_macro_controlled_sde(
        A_lin=A1, B_lin=B1, G_lin=G1, b_lin=b1,
        rbf_model=rbf_fin, diff_model=diff_fin, Q_1step=q_semi_1step, dt=1.0, kappa=kappa_semi,
    )
    tst_semi_c1 = rollout_macro_controlled_sde_particles(
        sde=sde_c1, state_all=x_fin, u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS,
        draws_per_block=C4_DRAWS_PER_BLOCK, record_id=record_id, fold=fold,
        model_tag="C4_semiparam_ito_3d", seed_stream="tst",
    )
    semi_win_c1 = evaluate_particle_windows(
        draws_a=tst_semi_c1["draws_a"], draws_b=tst_semi_c1["draws_b"], ode_mean=tst_semi_c1["ode_mean"],
        targets_by_win=targets_by_win, origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng,
    )
    del tst_semi_c1
    gc.collect()

    sde_comb_c1, _ = build_macro_controlled_sde(
        A_lin=A1, B_lin=B1, G_lin=G1, b_lin=b1,
        rbf_model=rbf_fin, diff_model=diff_fin, Q_1step=q_semi_1step, dt=1.0, kappa=kappa_comb,
    )
    tst_comb_c1 = rollout_macro_controlled_sde_particles(
        sde=sde_comb_c1, state_all=x_fin, u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS,
        draws_per_block=C4_DRAWS_PER_BLOCK, record_id=record_id, fold=fold,
        model_tag="C4_semiparam_plus_hp_exog", seed_stream="tst", additive_mean_shift=sh_tst24,
    )
    comb_win_c1 = evaluate_particle_windows(
        draws_a=tst_comb_c1["draws_a"], draws_b=tst_comb_c1["draws_b"], ode_mean=tst_comb_c1["ode_mean"],
        targets_by_win=targets_by_win, origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng,
    )
    del tst_comb_c1
    gc.collect()

    arms_out = {
        "C4_hp_exog_linear": {
            "config": {
                "ds": ds_sel,
                "lambda_sub": lam_sub,
                "lambda_exog": _finite_or_none(sel_lam_exog),
                "inner_val_w46_mse": inner_val_mse_exog,
                "exog_active": bool(np.isfinite(sel_lam_exog)),
                "kappa": float(kappa_hp),
                "cal_w46_nll_kappa1": float(nll_hp_k1),
                "cal_w46_nll_c1": float(nll_hp_c1),
            },
            "windows_c1": hp_win_c1,
            "windows_1step": hp_win_1step,
        },
        "C4_semiparam_ito_3d": {
            "config": {
                "lambda_nl": _finite_or_none(sel_lam_nl),
                "inner_val_w46_mse": inner_val_mse_nl,
                "nl_active": bool(np.isfinite(sel_lam_nl)),
                "lambda_diff": _finite_or_none(sel_lam_diff),
                "hetero_diff_active": bool(np.isfinite(sel_lam_diff)),
                "n_rbf_centers": RBF_CENTERS,
                "T_1step": float(t_semi_1step),
                "kappa": float(kappa_semi),
                "cal_w46_nll_kappa1": float(nll_semi_k1),
                "cal_w46_nll_c1": float(nll_semi_c1),
                "sde_contract": {"state_dim": 3, "control_dim": 3 + int(G1.shape[1]), "dt": 1.0, "diffusion_kind": "covariance_rate"},
            },
            "windows_c1": semi_win_c1,
            "windows_1step": semi_win_1s,
        },
        "C4_semiparam_plus_hp_exog": {
            "config": {
                "lambda_nl": _finite_or_none(sel_lam_nl),
                "lambda_diff": _finite_or_none(sel_lam_diff),
                "lambda_exog": _finite_or_none(sel_lam_exog),
                "nl_active": bool(np.isfinite(sel_lam_nl)),
                "hetero_diff_active": bool(np.isfinite(sel_lam_diff)),
                "exog_active": bool(np.isfinite(sel_lam_exog)),
                "kappa": float(kappa_comb),
                "cal_w46_nll_kappa1": float(nll_comb_k1),
                "cal_w46_nll_c1": float(nll_comb_c1),
            },
            "windows_c1": comb_win_c1,
            "windows_1step": comb_win_1s,
        },
    }

    # Paired contrasts vs Arm1_C1 and Arm3_C1
    c_start, c_stop = int(fin_tst_rng[0]), int(fin_tst_rng[1])
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    arm1_c1_wins = c1_task["arms_C1"]["Arm1_state_h"]["windows"]
    arm3_c1_wins = c1_task["arms_C1"]["Arm3_rrr_var2"]["windows"]
    contrasts: dict[str, Any] = {}
    for w in ("W_46", "W_68"):
        cw: dict[str, Any] = {}
        for arm in ARM_ORDER:
            cw[f"{arm}__minus__Arm1_C1"] = h6_late._paired_diff(arms_out[arm]["windows_c1"][w], arm1_c1_wins[w], cycle_keys)
            cw[f"{arm}__minus__Arm3_C1"] = h6_late._paired_diff(arms_out[arm]["windows_c1"][w], arm3_c1_wins[w], cycle_keys)
        cw["C4_semiparam_plus_hp_exog__minus__C4_semiparam_ito_3d"] = h6_late._paired_diff(
            arms_out["C4_semiparam_plus_hp_exog"]["windows_c1"][w], arms_out["C4_semiparam_ito_3d"]["windows_c1"][w], cycle_keys
        )
        contrasts[w] = cw

    # Save complete C4 operator archive
    models_dir.mkdir(parents=True, exist_ok=True)
    out_npz = models_dir / f"record_{record_id}_fold_{fold}_c4_operators.npz"
    npz_payload: dict[str, Any] = {
        "pca_mean": np.asarray(z_arc["pca_mean"], dtype=np.float64),
        "pca_scale": np.asarray(z_arc["pca_scale"], dtype=np.float64),
        "pca_components": np.asarray(z_arc["pca_components"], dtype=np.float64),
        "pca_eigenvalues": np.asarray(z_arc["pca_eigenvalues"], dtype=np.float64),
        "arm1_A": A1,
        "arm1_B": B1,
        "arm1_G": G1,
        "arm1_b": b1,
        "arm1_Q_1step": Q1_1step,
        "exog_scaler_u_mean": exog_fin["scaler_u_mean"],
        "exog_scaler_u_scale": exog_fin["scaler_u_scale"],
        "exog_u_hp_mean": exog_fin["u_hp_mean"],
        "exog_W_hp": exog_fin["W_hp"],
        "exog_feat_mean": exog_fin["feat_mean"],
        "exog_feat_scale": exog_fin["feat_scale"],
        "exog_m_steps16": exog_fin["m_steps16"],
        "exog_r_clip16": exog_fin["r_clip16"],
        "exog_m_steps78": exog_fin["m_steps78"],
        "exog_r_clip78": exog_fin["r_clip78"],
        "exog_lambda": np.array([sel_lam_exog], dtype=np.float64),
        "exog_kappa": np.array([kappa_hp], dtype=np.float64),
        "rbf_z_mean": rbf_fin["z_mean"],
        "rbf_z_scale": rbf_fin["z_scale"],
        "rbf_centers": rbf_fin["centers"],
        "rbf_ell": np.array([rbf_fin["ell"]], dtype=np.float64),
        "rbf_phi_mean": rbf_fin["phi_mean"],
        "rbf_w_nl": rbf_fin["w_nl"],
        "rbf_clip_scale": rbf_fin["clip_scale"],
        "rbf_lambda_nl": np.array([sel_lam_nl], dtype=np.float64),
        "diff_phi_mean": diff_fin["phi_mean"],
        "diff_phi_scale": diff_fin["phi_scale"],
        "diff_w": diff_fin["w_diff"],
        "diff_log_norm_shift": np.array([diff_fin["log_norm_shift"]], dtype=np.float64),
        "diff_lambda": np.array([sel_lam_diff], dtype=np.float64),
        "semi_Q_fit": q_semi_fit,
        "semi_Q_1step": q_semi_1step,
        "semi_T_1step": np.array([t_semi_1step], dtype=np.float64),
        "semi_kappa": np.array([kappa_semi], dtype=np.float64),
        "comb_kappa": np.array([kappa_comb], dtype=np.float64),
        "cycle_frames_L_r": np.array([int(cycle_frames)], dtype=np.int64),
        "common_test_origins": test_origins,
        "common_test_cycle_ids": test_cids,
    }
    np.savez_compressed(out_npz, **npz_payload)

    return {
        "record_id": record_id,
        "fold": int(fold),
        "cohort_role": "exploratory_replication" if record_id in h6_late.REPLICATION_RECORDS else "reference_baseline",
        "test_cycles": list(fin_tst_rng),
        "common_test_origin_count": int(test_origins.size),
        "operator_archive": {
            "path": out_npz.relative_to(h6_core.ROOT).as_posix(),
            "sha256": h6_core.sha256_file(out_npz),
            "bytes": int(out_npz.stat().st_size),
        },
        "arms": arms_out,
        "contrasts": contrasts,
    }


def _summarize_c4_cohort(tasks: Mapping[str, Any], role: str) -> dict[str, Any]:
    keys = [k for k, v in tasks.items() if v["cohort_role"] == role]
    n_t = len(keys)
    arms_sum: dict[str, Any] = {}
    for arm in ARM_ORDER:
        arms_sum[arm] = {"windows": {}}
        for w in WINDOWS:
            eqs = [tasks[k]["arms"][arm]["windows_c1"][w]["cycle_equal_summary"] for k in keys]
            arms_sum[arm]["windows"][w] = {
                "mean_trace_S_E": float(np.mean([e["mean_error"]["trace_S_E"] for e in eqs])),
                "mean_trace_D_mean": float(np.mean([e["mean_error"]["trace_D_mean"] for e in eqs])),
                "mean_trace_centered": float(np.mean([e["mean_error"]["trace_centered"] for e in eqs])),
                "mean_es_c1": float(np.mean([e["es_mean"] for e in eqs])),
                "mean_nll_c1": float(np.mean([e["calibration"]["nll_mean"] for e in eqs])),
                "mean_cov90_c1": float(np.mean([e["calibration"]["coverage_90"] for e in eqs])),
            }
    contrasts_sum: dict[str, Any] = {}
    sample_c = tasks[keys[0]]["contrasts"]
    for w in ("W_46", "W_68"):
        contrasts_sum[w] = {}
        for cname in sample_c[w]:
            dse = [float(tasks[k]["contrasts"][w][cname]["cycle_equal_delta_trace_S_E"]) for k in keys]
            des = [float(tasks[k]["contrasts"][w][cname]["cycle_equal_delta_es_mean"]) for k in keys]
            dnll = [float(tasks[k]["contrasts"][w][cname]["cycle_equal_delta_nll_mean"]) for k in keys]
            contrasts_sum[w][cname] = {
                "se_neg_tasks": int(sum(1 for x in dse if x < 0.0)),
                "es_neg_tasks": int(sum(1 for x in des if x < 0.0)),
                "nll_neg_tasks": int(sum(1 for x in dnll if x < 0.0)),
                "mean_delta_trace_S_E": float(np.mean(dse)),
                "mean_delta_es": float(np.mean(des)),
                "mean_delta_nll": float(np.mean(dnll)),
                "per_task_delta_trace_S_E": {k: float(tasks[k]["contrasts"][w][cname]["cycle_equal_delta_trace_S_E"]) for k in keys},
                "per_task_delta_es": {k: float(tasks[k]["contrasts"][w][cname]["cycle_equal_delta_es_mean"]) for k in keys},
            }
    return {"task_keys": keys, "n_tasks": n_t, "arms": arms_sum, "contrasts": contrasts_sum}


def run_c4_zero_dc_exogenous(
    replication_path: Path = h6_c2.DEFAULT_REPLICATION_RESULTS,
    c1_path: Path = h6_c2.DEFAULT_C1_RESULTS,
    c3_path: Path = h6_c3.DEFAULT_OUTPUT_PATH,
    output_path: Path = DEFAULT_C4_RESULTS,
    models_dir: Path = C4_MODELS_DIR,
) -> dict[str, Any]:
    """Run C4 Path 1 controls across all 10 tasks and write c4_zero_dc_exogenous_results.json."""
    prev_results = h6_core.strict_json_load(replication_path)
    c1_results = h6_core.strict_json_load(c1_path)
    c3_results = h6_core.strict_json_load(c3_path)
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()
    records_loaded = {rid: h6_late.load_verified_record(rid, manifest_rows[rid], b1_proto) for rid in h6_late.ALL_RECORDS}

    tasks: dict[str, Any] = {}
    for rid in h6_late.ALL_RECORDS:
        for fold in h6_late.OUTER_FOLDS:
            key = f"{rid}_fold_{fold}"
            print(f"[H6-C4] Running {key}...", flush=True)
            tasks[key] = evaluate_c4_task(
                rec=records_loaded[rid],
                b1_proto=b1_proto,
                prev_task=prev_results["tasks"][key],
                c1_task=c1_results["tasks"][key],
                c3_task=c3_results["tasks"][key],
                fold=fold,
                models_dir=models_dir,
            )

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c4_zero_dc_exogenous.v1",
        "status": "ok",
        "path_role": "Path 1: Strictly open-loop under frozen H6 PCA target (Zero-DC q_hp & Semiparametric 3D Ito SDE)",
        "primary_mean_criterion": "W_46 total MSE tr(S_E) in original frozen PCA coordinates",
        "stress_test_window": "W_68 (H8 extrapolation)",
        "operator_archives_dir": models_dir.relative_to(h6_core.ROOT).as_posix(),
        "exploratory_replication_records": list(h6_late.REPLICATION_RECORDS),
        "reference_records": list(h6_late.REFERENCE_RECORDS),
        "cohort_summaries": {
            "exploratory_replication": _summarize_c4_cohort(tasks, "exploratory_replication"),
            "reference_baseline": _summarize_c4_cohort(tasks, "reference_baseline"),
        },
        "tasks": tasks,
    }
    output_path.write_text(
        json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> None:
    payload = run_c4_zero_dc_exogenous()
    for role in ("exploratory_replication", "reference_baseline"):
        cs = payload["cohort_summaries"][role]
        print(f"=== C4 {role} (n={cs['n_tasks']}) ===")
        for arm in ARM_ORDER:
            w46 = cs["arms"][arm]["windows"]["W_46"]
            w68 = cs["arms"][arm]["windows"]["W_68"]
            print(
                f"  {arm:28s}: W46 tr(SE)={w46['mean_trace_S_E']:.4f} (Dm={w46['mean_trace_D_mean']:.4f}, "
                f"Ctr={w46['mean_trace_centered']:.4f}), ES_C1={w46['mean_es_c1']:.4f}, NLL_C1={w46['mean_nll_c1']:.4f} | "
                f"W68 tr(SE)={w68['mean_trace_S_E']:.4f}, ES_C1={w68['mean_es_c1']:.4f}"
            )
        for w in ("W_46", "W_68"):
            for cname, crow in cs["contrasts"][w].items():
                if "Arm1_C1" in cname or "Arm3_C1" in cname:
                    print(
                        f"  [{w}] {cname:42s}: dSE={crow['mean_delta_trace_S_E']:+.4f} ({crow['se_neg_tasks']}/{cs['n_tasks']}), "
                        f"dES={crow['mean_delta_es']:+.4f} ({crow['es_neg_tasks']}/{cs['n_tasks']}), per_task={crow['per_task_delta_trace_S_E']}"
                    )


if __name__ == "__main__":
    main()
