"""MAGI-D Consolidation Batch 1: Strong stochastic baselines & path calibration metrics.

Implements strictly causal (`fit`/`cal` only) stochastic generative baselines:
  * ``StochasticPersistenceBaseline``: random-walk / damped-persistence with calibrated innovation scale.
  * ``StochasticPCAVAR2Baseline``: single-timescale PCA VAR(2) + Brownian-bridge substeps + AR(1) readout residual.
  * ``DynamicFactorModelBaseline``: rank-k linear Gaussian DFM (frame-level latent VAR(1) + AR(1) idiosyncratic residual).
  * ``evaluate_path_calibration``: Variogram Score (p=0.5), marginal/9D joint empirical coverage, and lag cross-covariance MSE.
"""
from __future__ import annotations

from typing import Optional, Sequence
import numpy as np

from .autonomous_realization import _norm_es, _safe_cholesky_cov, _stabilize_var2
from .chart import CausalPCAChart


def _stabilize_var1(A: np.ndarray, max_radius: float = 0.995) -> np.ndarray:
    """Radially scale square VAR(1) transition matrix if spectral radius exceeds max_radius."""
    M = np.asarray(A, dtype=np.float64).copy()
    rho = float(np.max(np.abs(np.linalg.eigvals(M)))) if M.size > 0 else 0.0
    if rho > max_radius and rho > 1e-12:
        M *= float(max_radius) / rho
    return M


def _select_cal_origins(fit_end: int, cal_end: int, step_frames: int, max_origins: int = 8) -> np.ndarray:
    max_off = 6 * int(step_frames)
    if cal_end - max_off <= max(fit_end, int(step_frames)):
        return np.empty(0, dtype=np.int64)
    cands = np.arange(max(fit_end, int(step_frames)), cal_end - max_off, int(step_frames), dtype=np.int64)
    if cands.size > max_origins:
        stride = max(1, int(np.ceil(cands.size / float(max_origins))))
        cands = cands[::stride][:max_origins]
    return cands


class StochasticPersistenceBaseline:
    """Per-channel damped random-walk / stochastic persistence baseline."""

    def __init__(
        self,
        phi_grid: Sequence[float] = (0.95, 0.98, 0.995, 1.0),
        temp_grid: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
    ):
        self.phi_grid = tuple(float(v) for v in phi_grid)
        self.temp_grid = tuple(float(v) for v in temp_grid)
        self.mu_fit_: Optional[np.ndarray] = None
        self.sigma_rw_: Optional[np.ndarray] = None
        self.phi_rw_: float = 0.995
        self.temp_: float = 0.75

    def fit(
        self,
        y_std_fit: np.ndarray,
        y_std_cal: np.ndarray,
        step_frames: int,
        eval_steps: Sequence[int] = (4, 5, 6),
        seed: int = 20261206,
    ) -> "StochasticPersistenceBaseline":
        yf = np.asarray(y_std_fit, dtype=np.float64)
        yc = np.asarray(y_std_cal, dtype=np.float64)
        C = yf.shape[1]
        self.mu_fit_ = np.mean(yf, axis=0)
        if yf.shape[0] >= 3:
            self.sigma_rw_ = np.maximum(np.std(np.diff(yf, axis=0), axis=0), 1e-4)
        else:
            self.sigma_rw_ = np.full(C, 0.1, dtype=np.float64)

        y_fc = np.concatenate([yf, yc], axis=0)
        origins = _select_cal_origins(yf.shape[0], y_fc.shape[0], step_frames)
        if origins.size == 0:
            self.phi_rw_ = 0.995
            self.temp_ = 0.75
            return self

        H = int(step_frames)
        n_roll = max(int(s) for s in eval_steps)
        offsets = np.asarray([int(s) * H for s in eval_steps], dtype=np.int64)
        tgt = np.concatenate([y_fc[u + offsets] for u in origins], axis=0)
        cal_std = np.maximum(np.std(tgt, axis=0), 1e-4)
        y_u = y_fc[origins]  # (N_u, C)

        best_score = float("inf")
        best_phi = 0.995
        best_temp = 0.75
        M_cal = 8
        y_u_rep = np.repeat(y_u[None, :, :], M_cal, axis=0).reshape(M_cal * y_u.shape[0], C)
        for phi in self.phi_grid:
            for temp in self.temp_grid:
                self.phi_rw_ = float(phi)
                self.temp_ = float(temp)
                rng = np.random.default_rng(seed)
                seq = self.rollout_simulate(y_u_rep, n_roll * H, rng=rng).reshape(M_cal, y_u.shape[0], n_roll * H, C)
                samples = seq[:, :, offsets - 1, :].reshape(M_cal, -1, C)
                es = _norm_es(samples, tgt)
                sr = float(np.median(np.std(samples, axis=1) / cal_std[None, :]))
                score = es + 0.10 * abs(float(np.log(np.clip(sr, 0.05, 20.0))))
                if score < best_score:
                    best_score = score
                    best_phi = float(phi)
                    best_temp = float(temp)
        self.phi_rw_ = best_phi
        self.temp_ = best_temp
        return self

    def rollout_simulate(
        self,
        y0: np.ndarray,
        n_frames: int,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Roll out from y0 (C,) or (M, C) for n_frames -> (M, n_frames, C)."""
        if self.mu_fit_ is None or self.sigma_rw_ is None:
            raise RuntimeError("StochasticPersistenceBaseline must be fitted before rollout_simulate")
        if rng is None:
            rng = np.random.default_rng(0)
        st = np.asarray(y0, dtype=np.float64).copy()
        if st.ndim == 1:
            st = st[None, :]
        M, C = st.shape
        mu = self.mu_fit_[None, :]
        phi = float(self.phi_rw_)
        sig = self.sigma_rw_[None, :] * float(self.temp_)
        out = np.empty((M, int(n_frames), C), dtype=np.float64)
        for t in range(int(n_frames)):
            if phi >= 1.0:
                st = st + rng.standard_normal((M, C)) * sig
            else:
                st = mu + phi * (st - mu) + rng.standard_normal((M, C)) * sig
            out[:, t, :] = st
        return out


class StochasticPCAVAR2Baseline:
    """Single-timescale stochastic PCA-VAR(2) + Brownian-bridge + channel AR(1) residual."""

    def __init__(
        self,
        dim: int = 3,
        temp_grid: Sequence[float] = (0.25, 0.5, 0.75, 1.0, 1.25),
        max_spectral_radius: float = 0.985,
    ):
        self.dim = int(dim)
        self.temp_grid = tuple(float(v) for v in temp_grid)
        self.max_spectral_radius = float(max_spectral_radius)

        self.pca_: Optional[CausalPCAChart] = None
        self.A1_: Optional[np.ndarray] = None
        self.A2_: Optional[np.ndarray] = None
        self.b_: Optional[np.ndarray] = None
        self.L_x_: Optional[np.ndarray] = None
        self.bridge_std_: Optional[np.ndarray] = None
        self.W_out_: Optional[np.ndarray] = None  # (d+1, C)
        self.phi_e_: Optional[np.ndarray] = None
        self.sig_e_: Optional[np.ndarray] = None
        self.step_frames_: int = 10
        self.temp_: float = 1.0

    def fit(
        self,
        y_std_fit: np.ndarray,
        y_std_cal: np.ndarray,
        step_frames: int,
        eval_steps: Sequence[int] = (4, 5, 6),
        seed: int = 20261206,
    ) -> "StochasticPCAVAR2Baseline":
        yf = np.asarray(y_std_fit, dtype=np.float64)
        yc = np.asarray(y_std_cal, dtype=np.float64)
        H = int(step_frames)
        self.step_frames_ = H
        C = yf.shape[1]
        d_eff = min(self.dim, C)
        self.pca_ = CausalPCAChart(dim=d_eff).fit(yf)
        xf = self.pca_.project_std(self.pca_.standardize(yf))
        y_fc = np.concatenate([yf, yc], axis=0)
        x_fc = self.pca_.project_std(self.pca_.standardize(y_fc))

        # Fit single-timescale macro VAR(2) on xf
        if yf.shape[0] > 2 * H + d_eff + 2:
            t_idx = np.arange(2 * H, yf.shape[0], dtype=np.int64)
            Phi = np.concatenate([xf[t_idx - H], xf[t_idx - 2 * H], np.ones((t_idx.size, 1))], axis=1)
            Y_tgt = xf[t_idx]
            lam = 1e-3
            W = np.linalg.solve(Phi.T @ Phi + lam * np.eye(Phi.shape[1]), Phi.T @ Y_tgt)
            A1 = W[:d_eff].T
            A2 = W[d_eff : 2 * d_eff].T
            b = W[-1]
            A1, A2 = _stabilize_var2(A1, A2, self.max_spectral_radius)
            res_x = Y_tgt - Phi @ W
            cov_x = (res_x.T @ res_x) / float(max(res_x.shape[0] - 1, 1))
        else:
            A1 = np.eye(d_eff) * 0.6
            A2 = np.zeros((d_eff, d_eff))
            b = np.zeros(d_eff)
            cov_x = np.eye(d_eff) * 1e-2

        self.A1_, self.A2_, self.b_ = A1, A2, b
        self.L_x_ = _safe_cholesky_cov(cov_x, min_var=1e-6)

        # Bridge residual scale from linear chord interpolation inside H frames
        if yf.shape[0] > H + 2:
            u_b = np.arange(0, yf.shape[0] - H, dtype=np.int64)
            mid = H // 2
            chord = (1.0 - mid / float(H)) * xf[u_b] + (mid / float(H)) * xf[u_b + H]
            dev = xf[u_b + mid] - chord
            self.bridge_std_ = np.maximum(np.std(dev, axis=0), 1e-4)
        else:
            self.bridge_std_ = np.full(d_eff, 0.05, dtype=np.float64)

        # Static linear readout x -> y_std_fit + per-channel AR(1) residual
        X_r = np.concatenate([xf, np.ones((xf.shape[0], 1))], axis=1)
        self.W_out_ = np.linalg.solve(X_r.T @ X_r + 1e-3 * np.eye(d_eff + 1), X_r.T @ yf)
        res_y = yf - X_r @ self.W_out_
        if res_y.shape[0] >= 4:
            num = np.sum(res_y[1:] * res_y[:-1], axis=0)
            den = np.sum(res_y[:-1] * res_y[:-1], axis=0) + 1e-8
            self.phi_e_ = np.clip(num / den, 0.0, 0.995)
            innov = res_y[1:] - self.phi_e_[None, :] * res_y[:-1]
            self.sig_e_ = np.maximum(np.std(innov, axis=0), 1e-4)
        else:
            self.phi_e_ = np.zeros(C, dtype=np.float64)
            self.sig_e_ = np.full(C, 0.1, dtype=np.float64)

        # Calibrate noise_temp on cal W_46
        origins = _select_cal_origins(yf.shape[0], y_fc.shape[0], H)
        if origins.size == 0:
            self.temp_ = 1.0
            return self

        n_roll = max(int(s) for s in eval_steps)
        offsets = np.asarray([int(s) * H for s in eval_steps], dtype=np.int64)
        tgt = np.concatenate([y_fc[u + offsets] for u in origins], axis=0)
        cal_std = np.maximum(np.std(tgt, axis=0), 1e-4)
        X_cal_r = np.concatenate([x_fc[origins], np.ones((origins.size, 1))], axis=1)
        e_u = y_fc[origins] - X_cal_r @ self.W_out_

        M_cal = 8
        x0_rep = np.repeat(x_fc[origins][None, :, :], M_cal, axis=0).reshape(M_cal * origins.size, d_eff)
        xp_rep = np.repeat(x_fc[origins - H][None, :, :], M_cal, axis=0).reshape(M_cal * origins.size, d_eff)
        eu_rep = np.repeat(e_u[None, :, :], M_cal, axis=0).reshape(M_cal * origins.size, C)

        best_score = float("inf")
        best_temp = 1.0
        for temp in self.temp_grid:
            self.temp_ = float(temp)
            seq = self.rollout_simulate(
                x0_rep, xp_rep, eu_rep, n_macro_steps=n_roll, rng=np.random.default_rng(seed)
            ).reshape(M_cal, origins.size, n_roll * H, C)
            samples = seq[:, :, offsets - 1, :].reshape(M_cal, -1, C)
            es = _norm_es(samples, tgt)
            sr = float(np.median(np.std(samples, axis=1) / cal_std[None, :]))
            score = es + 0.10 * abs(float(np.log(np.clip(sr, 0.05, 20.0))))
            if score < best_score:
                best_score = score
                best_temp = float(temp)
        self.temp_ = best_temp
        return self

    def project_x(self, y_std_seq: np.ndarray) -> np.ndarray:
        assert self.pca_ is not None
        return self.pca_.project_std(self.pca_.standardize(y_std_seq))

    def initial_e(self, x_u: np.ndarray, y_std_u: np.ndarray) -> np.ndarray:
        assert self.W_out_ is not None
        xr = np.concatenate([np.atleast_1d(x_u), [1.0]])
        return np.asarray(y_std_u, dtype=np.float64) - xr @ self.W_out_

    def rollout_simulate(
        self,
        x0: np.ndarray,
        x_prev: np.ndarray,
        e0: np.ndarray,
        n_macro_steps: int,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        assert self.A1_ is not None and self.A2_ is not None and self.b_ is not None
        assert self.L_x_ is not None and self.bridge_std_ is not None
        assert self.W_out_ is not None and self.phi_e_ is not None and self.sig_e_ is not None
        if rng is None:
            rng = np.random.default_rng(0)

        xc = np.asarray(x0, dtype=np.float64).copy()
        xp = np.asarray(x_prev, dtype=np.float64).copy()
        ec = np.asarray(e0, dtype=np.float64).copy()
        if xc.ndim == 1:
            xc = xc[None, :]
            xp = xp[None, :]
            ec = ec[None, :]
        M, d = xc.shape
        H = self.step_frames_
        T_out = int(n_macro_steps) * H
        C = ec.shape[1]
        temp = float(self.temp_)

        x_sub = np.empty((M, T_out, d), dtype=np.float64)
        taus = (np.arange(1, H + 1, dtype=np.float64)) / float(max(H, 1))
        b_mult = np.sqrt(np.maximum(4.0 * taus * (1.0 - taus), 0.0))

        for k in range(int(n_macro_steps)):
            x_next = xc @ self.A1_.T + xp @ self.A2_.T + self.b_[None, :]
            if temp > 0.0:
                x_next = x_next + (rng.standard_normal((M, d)) @ self.L_x_.T) * temp
            for j in range(H):
                t = k * H + j
                tau = taus[j]
                pt = (1.0 - tau) * xc + tau * x_next
                if j < H - 1 and temp > 0.0:
                    pt = pt + rng.standard_normal((M, d)) * (self.bridge_std_[None, :] * b_mult[j] * temp)
                x_sub[:, t, :] = pt
            xp = xc
            xc = x_next

        ones = np.ones((M, T_out, 1), dtype=np.float64)
        X_r = np.concatenate([x_sub, ones], axis=2)
        y_det = np.einsum("mtd,dc->mtc", X_r, self.W_out_)
        e_sub = np.empty((M, T_out, C), dtype=np.float64)
        phi = self.phi_e_[None, :]
        sig = self.sig_e_[None, :] * temp
        for t in range(T_out):
            ec = phi * ec + rng.standard_normal((M, C)) * sig
            e_sub[:, t, :] = ec
        return y_det + e_sub


class DynamicFactorModelBaseline:
    """Rank-k linear Gaussian Dynamic Factor Model (latent VAR(1) + AR(1) idiosyncratic noise)."""

    def __init__(
        self,
        rank: int = 6,
        temp_grid: Sequence[float] = (0.5, 0.75, 1.0, 1.25),
        max_spectral_radius: float = 0.995,
    ):
        self.rank = int(rank)
        self.temp_grid = tuple(float(v) for v in temp_grid)
        self.max_spectral_radius = float(max_spectral_radius)
        self.mu_: Optional[np.ndarray] = None
        self.C_load_: Optional[np.ndarray] = None  # (C, k)
        self.A_f_: Optional[np.ndarray] = None     # (k, k)
        self.b_f_: Optional[np.ndarray] = None     # (k,)
        self.L_f_: Optional[np.ndarray] = None     # (k, k)
        self.phi_e_: Optional[np.ndarray] = None   # (C,)
        self.sig_e_: Optional[np.ndarray] = None   # (C,)
        self.temp_: float = 1.0

    def fit(
        self,
        y_std_fit: np.ndarray,
        y_std_cal: np.ndarray,
        step_frames: int,
        eval_steps: Sequence[int] = (4, 5, 6),
        seed: int = 20261206,
    ) -> "DynamicFactorModelBaseline":
        yf = np.asarray(y_std_fit, dtype=np.float64)
        yc = np.asarray(y_std_cal, dtype=np.float64)
        T_fit, C = yf.shape
        k = min(self.rank, C - 1 if C > 1 else 1, T_fit - 2)
        k = max(k, 1)
        self.mu_ = np.mean(yf, axis=0)
        yc_fit = yf - self.mu_[None, :]
        _, _, vt = np.linalg.svd(yc_fit, full_matrices=False)
        self.C_load_ = np.ascontiguousarray(vt[:k].T, dtype=np.float64)  # (C, k)
        f_fit = yc_fit @ self.C_load_  # (T_fit, k)

        if T_fit >= k + 4:
            Phi = np.concatenate([f_fit[:-1], np.ones((T_fit - 1, 1))], axis=1)
            W = np.linalg.solve(Phi.T @ Phi + 1e-3 * np.eye(k + 1), Phi.T @ f_fit[1:])
            A_f = _stabilize_var1(W[:k].T, self.max_spectral_radius)
            b_f = W[-1]
            res_f = f_fit[1:] - (f_fit[:-1] @ A_f.T + b_f[None, :])
            cov_f = (res_f.T @ res_f) / float(max(res_f.shape[0] - 1, 1))
        else:
            A_f = np.eye(k) * 0.9
            b_f = np.zeros(k)
            cov_f = np.eye(k) * 1e-2
        self.A_f_, self.b_f_ = A_f, b_f
        self.L_f_ = _safe_cholesky_cov(cov_f, min_var=1e-6)

        # Idiosyncratic AR(1)
        e_fit = yc_fit - f_fit @ self.C_load_.T
        if T_fit >= 4:
            num = np.sum(e_fit[1:] * e_fit[:-1], axis=0)
            den = np.sum(e_fit[:-1] * e_fit[:-1], axis=0) + 1e-8
            self.phi_e_ = np.clip(num / den, 0.0, 0.995)
            innov = e_fit[1:] - self.phi_e_[None, :] * e_fit[:-1]
            self.sig_e_ = np.maximum(np.std(innov, axis=0), 1e-4)
        else:
            self.phi_e_ = np.zeros(C, dtype=np.float64)
            self.sig_e_ = np.full(C, 0.1, dtype=np.float64)

        y_fc = np.concatenate([yf, yc], axis=0)
        H = int(step_frames)
        origins = _select_cal_origins(T_fit, y_fc.shape[0], H)
        if origins.size == 0:
            self.temp_ = 1.0
            return self

        n_roll = max(int(s) for s in eval_steps)
        offsets = np.asarray([int(s) * H for s in eval_steps], dtype=np.int64)
        tgt = np.concatenate([y_fc[u + offsets] for u in origins], axis=0)
        cal_std = np.maximum(np.std(tgt, axis=0), 1e-4)
        y_u = y_fc[origins]
        M_cal = 8
        y_u_rep = np.repeat(y_u[None, :, :], M_cal, axis=0).reshape(M_cal * origins.size, C)

        best_score = float("inf")
        best_temp = 1.0
        for temp in self.temp_grid:
            self.temp_ = float(temp)
            seq = self.rollout_simulate(y_u_rep, n_roll * H, rng=np.random.default_rng(seed)).reshape(
                M_cal, origins.size, n_roll * H, C
            )
            samples = seq[:, :, offsets - 1, :].reshape(M_cal, -1, C)
            es = _norm_es(samples, tgt)
            sr = float(np.median(np.std(samples, axis=1) / cal_std[None, :]))
            score = es + 0.10 * abs(float(np.log(np.clip(sr, 0.05, 20.0))))
            if score < best_score:
                best_score = score
                best_temp = float(temp)
        self.temp_ = best_temp
        return self

    def rollout_simulate(
        self,
        y0: np.ndarray,
        n_frames: int,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        assert self.mu_ is not None and self.C_load_ is not None and self.A_f_ is not None
        assert self.b_f_ is not None and self.L_f_ is not None and self.phi_e_ is not None and self.sig_e_ is not None
        if rng is None:
            rng = np.random.default_rng(0)

        y_init = np.asarray(y0, dtype=np.float64)
        if y_init.ndim == 1:
            y_init = y_init[None, :]
        M, C = y_init.shape
        k = self.C_load_.shape[1]
        yc = y_init - self.mu_[None, :]
        fc = yc @ self.C_load_
        ec = yc - fc @ self.C_load_.T
        temp = float(self.temp_)

        out = np.empty((M, int(n_frames), C), dtype=np.float64)
        phi = self.phi_e_[None, :]
        sig = self.sig_e_[None, :] * temp
        for t in range(int(n_frames)):
            fc = fc @ self.A_f_.T + self.b_f_[None, :] + (rng.standard_normal((M, k)) @ self.L_f_.T) * temp
            ec = phi * ec + rng.standard_normal((M, C)) * sig
            out[:, t, :] = self.mu_[None, :] + fc @ self.C_load_.T + ec
        return out


def evaluate_path_calibration(
    samples: np.ndarray,          # (M, T, C)
    y_true: np.ndarray,           # (T, C)
    chart: Optional[CausalPCAChart] = None,
    w46_chunks: Optional[np.ndarray] = None,  # (N_u, M, 3, C)
    y_chunks: Optional[np.ndarray] = None,    # (N_u, 3, C)
    max_ch: int = 24,
    max_t_vs: int = 10,
) -> dict[str, float]:
    """Compute multivariate path distribution & joint-coverage calibration diagnostics."""
    samp = np.asarray(samples, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    M, T, C = samp.shape

    # Marginal empirical coverages
    q05 = np.percentile(samp, 5.0, axis=0)
    q25 = np.percentile(samp, 25.0, axis=0)
    q75 = np.percentile(samp, 75.0, axis=0)
    q95 = np.percentile(samp, 95.0, axis=0)
    marginal_cov50 = float(np.mean((yt >= q25) & (yt <= q75)))
    marginal_cov90 = float(np.mean((yt >= q05) & (yt <= q95)))

    # Subsample strided channels and times for vectorized Variogram Score (p=0.5)
    ch_idx = np.linspace(0, C - 1, num=min(C, int(max_ch)), dtype=int)
    t_idx = np.linspace(0, T - 1, num=min(T, int(max_t_vs)), dtype=int)
    s_sub = samp[:, t_idx][:, :, ch_idx].reshape(M, -1)  # (M, D)
    y_sub = yt[t_idx][:, ch_idx].reshape(-1)             # (D,)
    D = y_sub.shape[0]
    if D >= 2:
        diff_y = np.sqrt(np.abs(y_sub[:, None] - y_sub[None, :]))
        diff_s = np.sqrt(np.abs(s_sub[:, :, None] - s_sub[:, None, :]))
        mean_diff_s = np.mean(diff_s, axis=0)
        tri = np.triu_indices(D, k=1)
        vs_05 = float(np.mean((diff_y[tri] - mean_diff_s[tri]) ** 2))
    else:
        vs_05 = 0.0

    # Lag-1 and Lag-5 cross-covariance MSE over strided channels
    def _lag_cov_mse(lag: int) -> float:
        if T <= lag + 2:
            return 0.0
        y_c = yt[:, ch_idx] - np.mean(yt[:, ch_idx], axis=0, keepdims=True)
        c_true = (y_c[lag:].T @ y_c[:-lag]) / float(T - lag)
        s_c = samp[:, :, ch_idx] - np.mean(samp[:, :, ch_idx], axis=1, keepdims=True)
        errs = []
        for m in range(M):
            c_m = (s_c[m, lag:].T @ s_c[m, :-lag]) / float(T - lag)
            errs.append(float(np.mean((c_m - c_true) ** 2)))
        return float(np.mean(errs))

    lag1_cov_mse = _lag_cov_mse(1)
    lag5_cov_mse = _lag_cov_mse(min(5, max(T - 3, 1)))

    out = {
        "vs_05": vs_05,
        "marginal_cov50": marginal_cov50,
        "marginal_cov90": marginal_cov90,
        "lag1_cov_mse": lag1_cov_mse,
        "lag5_cov_mse": lag5_cov_mse,
    }

    # Optional empirical 9D joint Mahalanobis coverage over W_46 (4H, 5H, 6H) chunks
    if w46_chunks is not None and y_chunks is not None and chart is not None:
        wc = np.asarray(w46_chunks, dtype=np.float64)  # (N_u, M, 3, C)
        yc = np.asarray(y_chunks, dtype=np.float64)    # (N_u, 3, C)
        N_u, M_c, K_s, C_c = wc.shape
        x_s = chart.project_std(wc.reshape(-1, C_c)).reshape(N_u, M_c, -1)  # (N_u, M_c, 3*d)
        x_y = chart.project_std(yc.reshape(-1, C_c)).reshape(N_u, -1)       # (N_u, 3*d)
        D9 = x_y.shape[1]
        cov50_hits, cov90_hits = [], []
        eye_d = np.eye(D9, dtype=np.float64) * 1e-4
        for i in range(N_u):
            mu_i = np.mean(x_s[i], axis=0)
            xc_i = x_s[i] - mu_i[None, :]
            cov_i = (xc_i.T @ xc_i) / float(max(M_c - 1, 1)) + eye_d
            inv_cov = np.linalg.inv(cov_i)
            d2_s = np.einsum("md,df,mf->m", xc_i, inv_cov, xc_i)
            dy_i = x_y[i] - mu_i
            d2_y = float(dy_i @ inv_cov @ dy_i)
            cov50_hits.append(float(d2_y <= np.percentile(d2_s, 50.0)))
            cov90_hits.append(float(d2_y <= np.percentile(d2_s, 90.0)))
        out["joint_9d_cov50"] = float(np.mean(cov50_hits)) if cov50_hits else 0.0
        out["joint_9d_cov90"] = float(np.mean(cov90_hits)) if cov90_hits else 0.0

    return out
