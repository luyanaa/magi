"""Low-rank spatially coupled colored residual for MAGI-D D2.

Observation model:
    e_t = B f_t + d * eps_t
    f_t = Phi f_{t-1} + eta_t,   eta_t ~ N(0, Q)

The likelihood is evaluated with a low-rank Kalman filter using the Woodbury
identity, so the full C x C observation covariance is never formed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, solve_triangular

_JITTER = 1e-9


def _symmetrize(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.T)


def _safe_cholesky(a: np.ndarray, jitter: float = _JITTER) -> np.ndarray:
    a = _symmetrize(np.asarray(a, dtype=np.float64))
    for scale in (0.0, 1e-9, 1e-7, 1e-5, 1e-3):
        try:
            return np.linalg.cholesky(a + (jitter + scale) * np.eye(a.shape[0]))
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("matrix is not positive definite")


def fit_stationary_factor_cov(phi: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Solve Sigma = Phi Sigma Phi^T + Q for a stable Phi."""
    phi = np.asarray(phi, dtype=np.float64)
    q = _symmetrize(np.asarray(q, dtype=np.float64))
    if phi.size == 0:
        return np.zeros((0, 0), dtype=np.float64)
    sigma = solve_discrete_lyapunov(phi, q)
    sigma = _symmetrize(sigma)
    # Numerical cleanup: clip tiny negative eigenvalues.
    evals, evecs = np.linalg.eigh(sigma)
    evals = np.maximum(evals, 1e-10)
    return _symmetrize((evecs * evals[None, :]) @ evecs.T)


@dataclass
class FactorStateSpaceDistribution:
    """Spatially coupled colored Gaussian observation distribution.

    When ``ar1_phi`` is provided, each channel undergoes a diagonal AR(1)
    temporal recursion driven by the spatially coupled factor+diagonal innovation
    process u_t = B f_t + d * eps_t:
        e_0 = u_0 / sqrt(1 - phi^2),
        e_t = phi * e_{t-1} + u_t,
        y_t = mean_t + e_t.

    Attributes:
        mean: (T, C) observation mean sequence.
        diag_std: (C,) diagonal innovation standard deviations.
        B: (C, R) factor loading matrix.
        Phi: (R, R) factor transition matrix.
        Q: (R, R) factor innovation covariance.
        f0_mean: (R,) initial factor mean (typically zero).
        f0_cov: (R, R) initial factor covariance (stationary covariance).
        ar1_phi: Optional (C,) per-channel AR(1) temporal smoothing coefficients.
    """

    mean: np.ndarray
    diag_std: np.ndarray
    B: np.ndarray
    Phi: np.ndarray
    Q: np.ndarray
    f0_mean: Optional[np.ndarray] = None
    f0_cov: Optional[np.ndarray] = None
    ar1_phi: Optional[np.ndarray] = None

    @property
    def diag_var(self) -> np.ndarray:
        return np.square(np.maximum(self.diag_std, 1e-6))

    @property
    def rank(self) -> int:
        return int(self.B.shape[1])

    def _init_state(self) -> Tuple[np.ndarray, np.ndarray]:
        R = self.rank
        f0_mean = np.zeros(R, dtype=np.float64) if self.f0_mean is None else np.asarray(self.f0_mean, dtype=np.float64)
        if self.f0_cov is None:
            f0_cov = fit_stationary_factor_cov(self.Phi, self.Q)
        else:
            f0_cov = _symmetrize(np.asarray(self.f0_cov, dtype=np.float64))
        return f0_mean, f0_cov

    def log_prob_sequence(self, y_obs: np.ndarray, mean_seq: Optional[np.ndarray] = None) -> np.ndarray:
        mu = self.mean if mean_seq is None else np.asarray(mean_seq, dtype=np.float64)
        y = np.asarray(y_obs, dtype=np.float64)
        if y.shape != mu.shape:
            raise ValueError(f"y_obs shape {y.shape} != mean shape {mu.shape}")
        T, C = y.shape
        e = y - mu
        jac_logdet = 0.0
        if self.ar1_phi is not None and T >= 1:
            phi = np.clip(np.asarray(self.ar1_phi, dtype=np.float64), 0.0, 0.98)
            stat_scale = np.sqrt(np.maximum(1.0 - phi * phi, 1e-4))
            u = np.empty_like(e)
            u[0] = e[0] * stat_scale
            if T > 1:
                u[1:] = e[1:] - phi[None, :] * e[:-1]
            jac_logdet = float(np.sum(np.log(stat_scale)))
        else:
            u = e

        R = self.rank
        if R == 0:
            from .state import woodbury_gaussian_log_prob

            ll = woodbury_gaussian_log_prob(u, self.diag_var)
            if jac_logdet != 0.0 and T >= 1:
                ll[0] += jac_logdet
            return ll

        B = np.asarray(self.B, dtype=np.float64)
        Phi = np.asarray(self.Phi, dtype=np.float64)
        Q = _symmetrize(np.asarray(self.Q, dtype=np.float64))
        D_inv = 1.0 / np.maximum(self.diag_var, 1e-10)
        logdet_D = float(np.sum(np.log(np.maximum(self.diag_var, 1e-10))))
        BtDinv = B.T * D_inv[None, :]  # (R, C)
        f_mean, P = self._init_state()
        loglik = np.empty(T, dtype=np.float64)
        const = -0.5 * float(C) * np.log(2.0 * np.pi)

        for t in range(T):
            if t == 0:
                f_pred = f_mean.copy()
                P_pred = P.copy()
            else:
                f_pred = Phi @ f_mean
                P_pred = _symmetrize(Phi @ P @ Phi.T + Q)
            # Woodbury: S = D + B P_pred B^T
            P_inv = np.linalg.inv(P_pred + _JITTER * np.eye(R))
            M = _symmetrize(P_inv + BtDinv @ B)
            sign_P, logdet_P = np.linalg.slogdet(P_pred + _JITTER * np.eye(R))
            sign_M, logdet_M = np.linalg.slogdet(M)
            if sign_P <= 0 or sign_M <= 0:
                # Fall back to a tiny jittered factor covariance rather than returning NaN.
                P_pred = _symmetrize(P_pred + 1e-5 * np.eye(R))
                P_inv = np.linalg.inv(P_pred)
                M = _symmetrize(P_inv + BtDinv @ B)
                sign_M, logdet_M = np.linalg.slogdet(M)
                if sign_M <= 0:
                    raise np.linalg.LinAlgError("coupled residual Woodbury matrix is not positive definite")
            logdet_S = logdet_D + logdet_P + logdet_M

            r = u[t] - B @ f_pred
            u_proj = BtDinv @ r
            try:
                M_inv_u = np.linalg.solve(M, u_proj)
            except np.linalg.LinAlgError:
                M = _symmetrize(M + 1e-6 * np.eye(R))
                M_inv_u = np.linalg.solve(M, u_proj)
            quad = float(r @ (D_inv * r) - u_proj @ M_inv_u)
            loglik[t] = const - 0.5 * (logdet_S + max(quad, 0.0))

            # Kalman update with Woodbury gain.
            PBTDinv = P_pred @ BtDinv  # (R, C)
            K = PBTDinv - (PBTDinv @ B) @ np.linalg.solve(M, BtDinv)
            f_mean = f_pred + K @ r
            P = _symmetrize(P_pred - K @ B @ P_pred)
            P = _symmetrize(P + 1e-10 * np.eye(R))
        if jac_logdet != 0.0 and T >= 1:
            loglik[0] += jac_logdet
        return loglik

    def sample_sequence(
        self,
        mean_seq: np.ndarray,
        rng: np.random.Generator,
        num_samples: int = 1,
    ) -> np.ndarray:
        mu = np.asarray(mean_seq, dtype=np.float64)
        T, C = mu.shape
        R = self.rank
        d_std = np.maximum(self.diag_std, 1e-6)
        u = rng.standard_normal((num_samples, T, C)) * d_std[None, None, :]
        if R > 0:
            B = np.asarray(self.B, dtype=np.float64)
            Phi = np.asarray(self.Phi, dtype=np.float64)
            Q = _symmetrize(np.asarray(self.Q, dtype=np.float64))
            f0_mean, f0_cov = self._init_state()
            L0 = _safe_cholesky(f0_cov)
            Lq = _safe_cholesky(Q)
            f = f0_mean[None, :] + rng.standard_normal((num_samples, R)) @ L0.T
            factors = np.empty((num_samples, T, R), dtype=np.float64)
            for t in range(T):
                if t > 0:
                    f = f @ Phi.T + rng.standard_normal((num_samples, R)) @ Lq.T
                factors[:, t, :] = f
            u = u + np.einsum("mtr,cr->mtc", factors, B)

        if self.ar1_phi is not None and T >= 1:
            phi = np.clip(np.asarray(self.ar1_phi, dtype=np.float64), 0.0, 0.98)
            stat_scale = np.sqrt(np.maximum(1.0 - phi * phi, 1e-4))
            e = np.empty_like(u)
            e[:, 0, :] = u[:, 0, :] / stat_scale[None, :]
            for t in range(1, T):
                e[:, t, :] = phi[None, :] * e[:, t - 1, :] + u[:, t, :]
        else:
            e = u
        return mu[None, :, :] + e


class CoupledFactorResidual:
    """Fit and hold the spatially coupled low-rank colored residual parameters."""

    def __init__(
        self,
        rank_grid: Sequence[int] = (4, 8, 16),
        temp_grid: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0),
        ridge: float = 1e-4,
        use_ar1: bool = True,
        phi_clip: float = 0.98,
        factor_rho_clip: float = 0.95,
    ):
        self.rank_grid = tuple(int(r) for r in rank_grid)
        self.temp_grid = tuple(float(t) for t in temp_grid)
        self.ridge = float(ridge)
        self.use_ar1 = bool(use_ar1)
        self.phi_clip = float(phi_clip)
        self.factor_rho_clip = float(factor_rho_clip)
        self.diag_std_: Optional[np.ndarray] = None
        self.B_: Optional[np.ndarray] = None
        self.Phi_: Optional[np.ndarray] = None
        self.Q_: Optional[np.ndarray] = None
        self.f0_cov_: Optional[np.ndarray] = None
        self.ar1_phi_: Optional[np.ndarray] = None
        self.temp_: float = 1.0
        self.rank_: int = 0
        self.phi_spectral_radius_: float = 0.0

    def _fit_one_rank(
        self, res_fit: np.ndarray, rank: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        T, C = res_fit.shape
        r = min(int(rank), max(C - 1, 0))
        if r <= 0:
            raise ValueError("rank must be positive")
        centered = res_fit - np.mean(res_fit, axis=0, keepdims=True)
        cov = (centered.T @ centered) / float(max(T - 1, 1))
        cov = _symmetrize(cov)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evecs = evecs[:, order]
        B0 = np.ascontiguousarray(evecs[:, :r], dtype=np.float64)
        F = centered @ B0  # (T, R)
        if T >= 3:
            X = F[:-1]
            Y = F[1:]
            XtX = X.T @ X + self.ridge * np.eye(r)
            Phi = np.linalg.solve(XtX, X.T @ Y).T
            eta = Y - X @ Phi.T
            Q = _symmetrize((eta.T @ eta) / float(max(eta.shape[0] - 1, 1)))
        else:
            Phi = np.zeros((r, r), dtype=np.float64)
            Q = np.eye(r, dtype=np.float64) * 1e-4
        # Clip unstable spectra.
        rho = float(np.max(np.abs(np.linalg.eigvals(Phi)))) if r else 0.0
        if rho >= self.factor_rho_clip:
            Phi = Phi * (self.factor_rho_clip / rho)
        Q = _symmetrize(Q + 1e-8 * np.eye(r))
        Sigma_f = fit_stationary_factor_cov(Phi, Q)
        diag_cov = np.diag(B0 @ Sigma_f @ B0.T)
        d_var = np.maximum(np.diag(cov) - diag_cov, 1e-4)
        return B0, Phi, Q, np.sqrt(d_var), float(np.max(np.abs(np.linalg.eigvals(Phi))))

    def fit(self, res_fit: np.ndarray, res_cal: np.ndarray) -> "CoupledFactorResidual":
        res_fit = np.asarray(res_fit, dtype=np.float64)
        res_cal = np.asarray(res_cal, dtype=np.float64)
        if res_fit.ndim != 2 or res_fit.shape[0] < 4:
            raise ValueError("res_fit must be (T, C) with T >= 4")

        if self.use_ar1 and res_fit.shape[0] >= 4:
            num = np.sum(res_fit[1:] * res_fit[:-1], axis=0)
            den = np.sum(res_fit[:-1] * res_fit[:-1], axis=0) + 1e-8
            ar1_phi = np.clip(num / den, 0.0, self.phi_clip)
            stat_scale = np.sqrt(np.maximum(1.0 - ar1_phi * ar1_phi, 1e-4))
            innov_fit = np.vstack(
                [res_fit[:1] * stat_scale[None, :], res_fit[1:] - ar1_phi[None, :] * res_fit[:-1]]
            )
        else:
            ar1_phi = None
            innov_fit = res_fit
        self.ar1_phi_ = ar1_phi

        best_nll = float("inf")
        best: Optional[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = None
        for rank in self.rank_grid:
            if rank <= 0 or rank >= res_fit.shape[1]:
                continue
            B0, Phi, Q, d_std0, _ = self._fit_one_rank(innov_fit, rank)
            Sigma_f = fit_stationary_factor_cov(Phi, Q)
            for temp in self.temp_grid:
                B_t = B0 * np.sqrt(float(temp))
                d_std = d_std0 * np.sqrt(float(temp))
                dist = FactorStateSpaceDistribution(
                    mean=np.zeros_like(res_cal),
                    diag_std=d_std,
                    B=B_t,
                    Phi=Phi,
                    Q=Q,
                    f0_cov=Sigma_f,
                    ar1_phi=ar1_phi,
                )
                nll = float(-np.mean(dist.log_prob_sequence(res_cal)))
                if nll < best_nll:
                    best_nll = nll
                    best = (int(rank), B_t, Phi.copy(), Q.copy(), Sigma_f.copy(), d_std, float(temp))
        if best is None:
            raise RuntimeError("no valid coupled residual rank/temperature configuration")
        self.rank_, self.B_, self.Phi_, self.Q_, self.f0_cov_, self.diag_std_, self.temp_ = best
        self.phi_spectral_radius_ = float(np.max(np.abs(np.linalg.eigvals(self.Phi_))))
        return self

    def distribution(self, mean_seq: np.ndarray) -> FactorStateSpaceDistribution:
        if self.B_ is None or self.Phi_ is None or self.Q_ is None or self.diag_std_ is None:
            raise RuntimeError("CoupledFactorResidual must be fitted before distribution")
        return FactorStateSpaceDistribution(
            mean=np.asarray(mean_seq, dtype=np.float64),
            diag_std=self.diag_std_,
            B=self.B_,
            Phi=self.Phi_,
            Q=self.Q_,
            f0_cov=self.f0_cov_,
            ar1_phi=self.ar1_phi_,
        )
