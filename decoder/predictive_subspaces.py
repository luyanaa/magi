"""Strictly causal predictive subspace encoders and linear-Gaussian SSM filters.

Implements five causal latent representation learners on identical training prefixes:
  - pca: instantaneous variance-optimal SVD
  - tde_pca: causal past-Hankel SVD
  - rrr: ridge Reduced-Rank Regression onto future block
  - cca: regularized Past-Future Canonical Correlation Analysis
  - subspace_id: positive-lag cross-Hankel (Stochastic Subspace ID / covariance SVD)

Also fits latent linear-Gaussian dynamics (A, Q, C_ctx, R_ctx, H_probe, probe_sd),
runs causal sequential information-form Kalman filtering returning (z_filt, P_seq),
supports G3.2 point vs posterior-distribution initialization N(z_0, P_0), and
computes G3.1 non-causal OBS-oracle latent floors.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, solve, solve_discrete_are

METHODS: tuple[str, ...] = ("pca", "tde_pca", "rrr", "cca", "subspace_id")


def build_past_hankel(X: np.ndarray, l_past: int) -> np.ndarray:
    """Build strictly causal lag-stacked matrix `[X[t], X[t-1], ..., X[t-L+1]]`.

    Row `t` reads only indices `<= t` (left boundary padded with `X[0]`).
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    if l_past < 1:
        raise ValueError(f"l_past must be >= 1, got {l_past}")
    if l_past == 1:
        return arr.copy()
    t_len, n_cols = arr.shape
    out = np.empty((t_len, l_past * n_cols), dtype=np.float64)
    for lag in range(l_past):
        idx = np.maximum(0, np.arange(t_len) - lag)
        out[:, lag * n_cols:(lag + 1) * n_cols] = arr[idx]
    return out


def build_future_hankel(X: np.ndarray, h_fut: int) -> np.ndarray:
    """Build training-only future horizon stack `[X[t+1], ..., X[t+H]]` for `t < T - H`."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or h_fut < 1:
        raise ValueError(f"Invalid future Hankel args: shape={arr.shape}, h_fut={h_fut}")
    n_valid = arr.shape[0] - h_fut
    if n_valid <= 1:
        raise ValueError(f"Series length {arr.shape[0]} too short for h_fut={h_fut}")
    n_cols = arr.shape[1]
    out = np.empty((n_valid, h_fut * n_cols), dtype=np.float64)
    for step in range(h_fut):
        out[:, step * n_cols:(step + 1) * n_cols] = arr[step + 1:step + 1 + n_valid]
    return out


def _inv_sqrt_psd(mat: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    vals, vecs = eigh(sym)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(vals, floor))
    return (vecs * inv_sqrt) @ vecs.T


def _whiten_latents(z_raw: np.ndarray, floor: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center and ZCA-whiten `(N, d)` latent coordinates to unit regularized covariance."""
    mean = z_raw.mean(axis=0)
    zc = z_raw - mean
    cov = (zc.T @ zc) / max(1, len(zc))
    tr = float(np.trace(cov))
    reg = max(floor, floor * tr / max(1, cov.shape[0]))
    w_white = _inv_sqrt_psd(cov + reg * np.eye(cov.shape[0]), floor=floor)
    return zc @ w_white, mean, w_white


@dataclass(frozen=True)
class SubspaceEncoder:
    """Strictly causal linear subspace encoder fitted on training observations."""

    method: str
    d: int
    l_past: int
    obs_mean: np.ndarray
    obs_std: np.ndarray
    hankel_mean: np.ndarray
    weight: np.ndarray  # (p_dim, d) including centering/whitening
    bias: np.ndarray    # (d,)

    def transform(self, X_raw: np.ndarray) -> np.ndarray:
        """Encode `(T, C)` raw context stream strictly causally into `(T, d)`."""
        arr = np.asarray(X_raw, dtype=np.float64)
        x_std = (arr - self.obs_mean) / self.obs_std
        feat = x_std if self.l_past == 1 else build_past_hankel(x_std, self.l_past)
        return (feat - self.hankel_mean) @ self.weight + self.bias


@dataclass(frozen=True)
class SubspaceWorkspace:
    """Reusable training cross-covariances so multiple `d` values share one Hankel SVD."""

    obs_mean: np.ndarray
    obs_std: np.ndarray
    x0: np.ndarray
    hp_mean: np.ndarray
    hp_c: np.ndarray
    raw_weights_by_method: dict[str, np.ndarray]  # method -> (p_dim, max_available_d)


def prepare_subspace_workspace(
    X_train: np.ndarray,
    *,
    l_past: int = 4,
    h_fut: int = 5,
    ridge: float = 1e-2,
    scale_floor: float = 1e-6,
    max_d: int | None = None,
) -> SubspaceWorkspace:
    """Compute ordered encoder directions once on `X_train` for all 5 subspace methods."""
    x_tr = np.asarray(X_train, dtype=np.float64)
    obs_mean = x_tr.mean(axis=0)
    obs_std = np.maximum(x_tr.std(axis=0), scale_floor)
    x0 = (x_tr - obs_mean) / obs_std
    t_len, n_cols = x0.shape

    # 1. Instantaneous PCA directions (C x min(T, C))
    x0_centered = x0 - x0.mean(axis=0)
    _, _, vt_pca = np.linalg.svd(x0_centered, full_matrices=False)
    cap_pca = vt_pca.shape[0] if max_d is None else min(max_d, vt_pca.shape[0])
    w_pca = vt_pca[:cap_pca].T

    # 2. Past & Future Hankel blocks
    hp_all = build_past_hankel(x0, l_past)
    hp_mean = hp_all.mean(axis=0)
    hp_c_full = hp_all - hp_mean
    hf_raw = build_future_hankel(x0, h_fut)
    n_valid = hf_raw.shape[0]
    hp_tr = hp_all[:n_valid] - hp_all[:n_valid].mean(axis=0)
    hf_tr = hf_raw - hf_raw.mean(axis=0)

    p_dim = hp_tr.shape[1]
    f_dim = hf_tr.shape[1]

    # 2a. TDE-PCA on full training past Hankel covariance
    g_pp_full = (hp_c_full.T @ hp_c_full) / max(1, t_len)
    vals_tde, vecs_tde = eigh(0.5 * (g_pp_full + g_pp_full.T))
    cap_p = p_dim if max_d is None else min(max_d, p_dim)
    w_tde = vecs_tde[:, ::-1][:, :cap_p]

    # Shared covariances on aligned (past, future) training pairs
    s_pp_raw = (hp_tr.T @ hp_tr) / n_valid
    s_ff_raw = (hf_tr.T @ hf_tr) / n_valid
    s_pf = (hp_tr.T @ hf_tr) / n_valid

    lam_p = max(1e-8, ridge * float(np.trace(s_pp_raw)) / max(1, p_dim))
    lam_f = max(1e-8, ridge * float(np.trace(s_ff_raw)) / max(1, f_dim))
    s_pp_reg = 0.5 * (s_pp_raw + s_pp_raw.T) + lam_p * np.eye(p_dim)
    s_ff_reg = 0.5 * (s_ff_raw + s_ff_raw.T) + lam_f * np.eye(f_dim)

    # 2b. RRR: B = S_pp^{-1} S_pf; top predicted output variance directions via SVD(S_pp_half @ B) or Y_hat
    b_ols = solve(s_pp_reg, s_pf, assume_a="pos")
    y_hat = hp_tr @ b_ols
    _, _, vt_rrr = np.linalg.svd(y_hat, full_matrices=False)
    cap_rrr = min(cap_p, vt_rrr.shape[0])
    w_rrr = b_ols @ vt_rrr[:cap_rrr].T

    # 2c. Past-Future CCA: U_p, s, Vt_f = svd(S_pp^{-1/2} S_pf S_ff^{-1/2})
    s_pp_inv_half = _inv_sqrt_psd(s_pp_reg, floor=1e-10)
    s_ff_inv_half = _inv_sqrt_psd(s_ff_reg, floor=1e-10)
    m_cca = s_pp_inv_half @ s_pf @ s_ff_inv_half
    u_cca, _, _ = np.linalg.svd(m_cca, full_matrices=False)
    cap_cca = min(cap_p, u_cca.shape[1])
    w_cca = s_pp_inv_half @ u_cca[:, :cap_cca]

    # 2d. Subspace ID (MOESP/N4SID diagonally scaled future Hankel projection)
    # Weight future coordinates by marginal std (preserving temporal trajectory structure
    # across future steps without full S_ff^{-1/2} temporal decorrelation) while projecting
    # strictly out of lag-0 distractor covariance via S_pp_reg^{-1}.
    f_diag_inv_half = 1.0 / np.sqrt(np.maximum(np.diag(s_ff_raw), 1e-8) + lam_f)
    y_hat_ssi = y_hat * f_diag_inv_half[None, :]
    _, _, vt_ssi = np.linalg.svd(y_hat_ssi, full_matrices=False)
    cap_ssi = min(cap_p, vt_ssi.shape[0])
    w_ssi = b_ols @ (f_diag_inv_half[:, None] * vt_ssi[:cap_ssi].T)

    return SubspaceWorkspace(
        obs_mean=obs_mean,
        obs_std=obs_std,
        x0=x0,
        hp_mean=hp_mean,
        hp_c=hp_c_full,
        raw_weights_by_method={
            "pca": w_pca,
            "tde_pca": w_tde,
            "rrr": w_rrr,
            "cca": w_cca,
            "subspace_id": w_ssi,
        },
    )


def fit_subspace_encoder(
    X_train: np.ndarray,
    method: str,
    d: int,
    *,
    l_past: int = 4,
    h_fut: int = 5,
    ridge: float = 1e-2,
    scale_floor: float = 1e-6,
    workspace: SubspaceWorkspace | None = None,
) -> SubspaceEncoder:
    """Fit a causal `SubspaceEncoder` of latent dimension `d` on `X_train`."""
    if method not in METHODS:
        raise ValueError(f"Unknown subspace method: {method!r}")
    if d < 1:
        raise ValueError(f"d must be >= 1, got {d}")
    ws = workspace or prepare_subspace_workspace(
        X_train, l_past=l_past, h_fut=h_fut, ridge=ridge, scale_floor=scale_floor, max_d=d
    )
    w_raw = ws.raw_weights_by_method[method]
    if w_raw.shape[1] < d:
        raise ValueError(
            f"Requested d={d} exceeds maximum rank {w_raw.shape[1]} for method {method!r}"
        )
    w_sub = w_raw[:, :d]
    if method == "pca":
        z_raw = (ws.x0 - ws.x0.mean(axis=0)) @ w_sub
        _, z_mean, w_white = _whiten_latents(z_raw)
        w_eff = w_sub @ w_white
        b_eff = -(z_mean @ w_white)
        return SubspaceEncoder(
            method=method,
            d=d,
            l_past=1,
            obs_mean=ws.obs_mean,
            obs_std=ws.obs_std,
            hankel_mean=ws.x0.mean(axis=0),
            weight=w_eff,
            bias=b_eff,
        )

    z_raw = ws.hp_c @ w_sub
    _, z_mean, w_white = _whiten_latents(z_raw)
    return SubspaceEncoder(
        method=method,
        d=d,
        l_past=l_past,
        obs_mean=ws.obs_mean,
        obs_std=ws.obs_std,
        hankel_mean=ws.hp_mean,
        weight=w_sub @ w_white,
        bias=-(z_mean @ w_white),
    )


@dataclass(frozen=True)
class LatentSSM:
    """Linear-Gaussian latent SSM paired with frozen context and probe readouts."""

    encoder: SubspaceEncoder
    A: np.ndarray         # (d, d) state transition
    Q: np.ndarray         # (d, d) SPD process noise covariance
    L_Q: np.ndarray       # (d, d) lower Cholesky factor of Q
    C_ctx: np.ndarray     # (C_ctx, d) context emission
    R_ctx: np.ndarray     # (C_ctx,) diagonal context variance
    J_info: np.ndarray    # (d, d) C_ctx^T R_ctx^{-1} C_ctx
    ctx_prec: np.ndarray  # (C_ctx, d) R_ctx^{-1} C_ctx
    H_probe: np.ndarray   # (C_probe, d) probe readout
    probe_sd: np.ndarray  # (C_probe,) diagonal measurement noise SD
    P_inf: np.ndarray     # (d, d) steady-state filtered posterior covariance
    spectral_radius: float


def fit_latent_ssm(
    encoder: SubspaceEncoder,
    X_train_raw: np.ndarray,
    Y_probe_train: np.ndarray,
    *,
    var_ridge: float = 1e-2,
    spectral_cap: float = 0.995,
    noise_floor: float = 1e-4,
) -> LatentSSM:
    """Fit dynamics (A, Q) and emissions (C_ctx, R_ctx, H_probe, probe_sd) on training data."""
    x_tr = np.asarray(X_train_raw, dtype=np.float64)
    y_tr = np.asarray(Y_probe_train, dtype=np.float64)
    z_tr = encoder.transform(x_tr)
    d = encoder.d

    # VAR(1) transition z_{t+1} = z_t @ A.T + eps_t
    z_prev, z_next = z_tr[:-1], z_tr[1:]
    cov_prev = (z_prev.T @ z_prev) / len(z_prev)
    lam_var = max(1e-8, var_ridge * float(np.trace(cov_prev)) / max(1, d))
    a_t = solve(cov_prev + lam_var * np.eye(d), (z_prev.T @ z_next) / len(z_prev), assume_a="pos")
    A = a_t.T

    # Enforce strict contraction spectral_radius(A) <= spectral_cap
    eig_vals = np.linalg.eigvals(A)
    rho = float(np.max(np.abs(eig_vals))) if eig_vals.size else 0.0
    if rho > spectral_cap and rho > 0.0:
        A = A * (spectral_cap / rho)
        rho = spectral_cap

    resid_z = z_next - z_prev @ A.T
    q_raw = (resid_z.T @ resid_z) / len(resid_z)
    q_vals, q_vecs = eigh(0.5 * (q_raw + q_raw.T))
    q_vals_clamped = np.maximum(q_vals, 1e-6)
    Q = (q_vecs * q_vals_clamped) @ q_vecs.T
    Q = 0.5 * (Q + Q.T)
    L_Q = np.linalg.cholesky(Q)

    # Context emission model: x_std_t = z_t @ C_ctx.T + nu_t
    x_std = (x_tr - encoder.obs_mean) / encoder.obs_std
    cov_z = (z_tr.T @ z_tr) / len(z_tr)
    lam_emit = max(1e-8, 1e-6 * float(np.trace(cov_z)) / max(1, d))
    C_ctx = solve(cov_z + lam_emit * np.eye(d), (z_tr.T @ x_std) / len(z_tr), assume_a="pos").T
    err_ctx = x_std - z_tr @ C_ctx.T
    R_ctx = np.maximum(np.mean(err_ctx * err_ctx, axis=0), noise_floor)
    ctx_prec = C_ctx / R_ctx[:, None]
    J_info = C_ctx.T @ ctx_prec
    J_info = 0.5 * (J_info + J_info.T)

    # Probe readout: y_tr_t = z_t @ H_probe.T + eta_t
    H_probe = solve(cov_z + lam_emit * np.eye(d), (z_tr.T @ y_tr) / len(z_tr), assume_a="pos").T
    err_probe = y_tr - z_tr @ H_probe.T
    var_probe = np.maximum(np.mean(err_probe * err_probe, axis=0), noise_floor)
    probe_sd = np.sqrt(var_probe)

    # Steady-state posterior covariance via DARE on predictive covariance P_pred:
    # P_inf = (P_pred^{-1} + J_info)^{-1}
    try:
        r_mat = np.diag(R_ctx)
        p_pred_ss = solve_discrete_are(A.T, C_ctx.T, Q, r_mat)
        p_pred_ss = 0.5 * (p_pred_ss + p_pred_ss.T)
        c_p = cho_factor(p_pred_ss + 1e-9 * np.eye(d), lower=True)
        inv_p_pred = cho_solve(c_p, np.eye(d))
        p_inf_inv = 0.5 * ((inv_p_pred + J_info) + (inv_p_pred + J_info).T)
        c_i = cho_factor(p_inf_inv + 1e-10 * np.eye(d), lower=True)
        P_inf = 0.5 * (cho_solve(c_i, np.eye(d)) + cho_solve(c_i, np.eye(d)).T)
    except Exception:
        # Fallback: direct forward iteration of information filter covariance
        p_cur = np.eye(d, dtype=np.float64)
        for _ in range(200):
            p_pred = A @ p_cur @ A.T + Q
            c_p = cho_factor(0.5 * (p_pred + p_pred.T) + 1e-9 * np.eye(d), lower=True)
            inv_p = cho_solve(c_p, np.eye(d))
            c_i = cho_factor(inv_p + J_info + 1e-10 * np.eye(d), lower=True)
            p_cur = 0.5 * (cho_solve(c_i, np.eye(d)) + cho_solve(c_i, np.eye(d)).T)
        P_inf = p_cur

    return LatentSSM(
        encoder=encoder,
        A=A,
        Q=Q,
        L_Q=L_Q,
        C_ctx=C_ctx,
        R_ctx=R_ctx,
        J_info=J_info,
        ctx_prec=ctx_prec,
        H_probe=H_probe,
        probe_sd=probe_sd,
        P_inf=P_inf,
        spectral_radius=rho,
    )


def filter_context(ssm: LatentSSM, X_seq_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run strictly causal sequential information-form Kalman filter over `X_seq_raw` `(T, C)`.

    Returns `(z_filt (T, d), P_seq (T, d, d))`. Frame `t` depends strictly on `X_seq_raw[:t+1]`.
    """
    arr = np.asarray(X_seq_raw, dtype=np.float64)
    t_len = arr.shape[0]
    d = ssm.encoder.d
    x_std = (arr - ssm.encoder.obs_mean) / ssm.encoder.obs_std
    obs_info = x_std @ ssm.ctx_prec  # (T, d)

    z_filt = np.empty((t_len, d), dtype=np.float64)
    p_seq = np.empty((t_len, d, d), dtype=np.float64)

    eye_d = np.eye(d, dtype=np.float64)
    m = np.zeros(d, dtype=np.float64)
    p_cur = eye_d.copy()
    converged = False
    gain_p_ss = None
    inv_p_prior_ss = None

    for t in range(t_len):
        if t == 0:
            m_prior = np.zeros(d, dtype=np.float64)
            p_prior = eye_d
        else:
            m_prior = ssm.A @ m
            p_prior = ssm.A @ p_cur @ ssm.A.T + ssm.Q if not converged else None

        if not converged:
            p_prior_sym = 0.5 * (p_prior + p_prior.T) + 1e-10 * eye_d
            cf_pr = cho_factor(p_prior_sym, lower=True)
            inv_pr = cho_solve(cf_pr, eye_d)
            post_prec = 0.5 * ((inv_pr + ssm.J_info) + (inv_pr + ssm.J_info).T) + 1e-10 * eye_d
            cf_po = cho_factor(post_prec, lower=True)
            p_next = cho_solve(cf_po, eye_d)
            p_next = 0.5 * (p_next + p_next.T)
            if t > 5 and float(np.max(np.abs(p_next - p_cur))) < 1e-11:
                converged = True
                gain_p_ss = p_next
                inv_p_prior_ss = inv_pr
            p_cur = p_next
            rhs = inv_pr @ m_prior + obs_info[t]
            m = p_cur @ rhs
        else:
            p_cur = gain_p_ss
            rhs = inv_p_prior_ss @ m_prior + obs_info[t]
            m = p_cur @ rhs

        z_filt[t] = m
        p_seq[t] = p_cur

    return z_filt, p_seq


def deterministic_forecast_paths(ssm: LatentSSM, z_init: np.ndarray, frames: int) -> np.ndarray:
    """Propagate mean trajectory `t = 1..frames` (`(frames, C_probe)`) with zero noise."""
    state = np.asarray(z_init, dtype=np.float64).copy()
    out = np.empty((frames, len(ssm.probe_sd)), dtype=np.float64)
    for t in range(frames):
        state = ssm.A @ state
        out[t] = state @ ssm.H_probe.T
    return out


def rollout_paths(
    ssm: LatentSSM,
    z_init: np.ndarray,
    frames: int,
    draws: int,
    rng: np.random.Generator,
    *,
    P_init: np.ndarray | None = None,
) -> np.ndarray:
    """Generate `(draws, frames, C_probe)` stochastic paths for `t = 1..frames` from `t=0`.

    If `P_init` is provided (G3.2), initial states are sampled `N(z_init, P_init)`.
    """
    d = ssm.encoder.d
    z0 = np.asarray(z_init, dtype=np.float64)
    state = np.broadcast_to(z0, (draws, d)).copy()
    if P_init is not None:
        sym = 0.5 * (P_init + P_init.T)
        vals, vecs = eigh(sym)
        sqrt_p = vecs * np.sqrt(np.maximum(vals, 0.0))
        state = state + rng.standard_normal((draws, d)) @ sqrt_p.T

    eps = rng.standard_normal((draws, frames, d))
    out = np.empty((draws, frames, len(ssm.probe_sd)), dtype=np.float64)
    for t in range(frames):
        state = state @ ssm.A.T + eps[:, t, :] @ ssm.L_Q.T
        out[:, t, :] = state @ ssm.H_probe.T
    out += rng.standard_normal(out.shape) * ssm.probe_sd
    return out


def obs_oracle_paths(
    ssm: LatentSSM,
    z_future_obs: np.ndarray,
    draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """G3.1 non-causal proxy reconstruction floor using future context latent projections."""
    mean_paths = np.asarray(z_future_obs, dtype=np.float64) @ ssm.H_probe.T
    noise = rng.standard_normal((draws, *mean_paths.shape)) * ssm.probe_sd
    return mean_paths[None, :, :] + noise
