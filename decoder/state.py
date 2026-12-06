"""Explicit Markov state and structured observation distribution for MAGI-D."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class RealizationState:
    """Explicit generative Markov state Z_t = (s_t, s_{t-1}, o_t, h_t, r_t).

    All temporal memory (macro lag, slow anchor, optional orthogonal complement,
    reporter calcium state, or future recurrent memory) lives explicitly here so
    autonomous rollout and closure audits cannot hide internal state.
    """

    s: np.ndarray
    s_prev: np.ndarray
    o: np.ndarray
    h: Optional[np.ndarray] = None
    r: Optional[np.ndarray] = None
    o_perp: Optional[np.ndarray] = None
    kda_mem: Optional[np.ndarray] = None

    def validate(self) -> None:
        for name, arr in (
            ("s", self.s),
            ("s_prev", self.s_prev),
            ("o", self.o),
            ("h", self.h),
            ("r", self.r),
            ("o_perp", self.o_perp),
            ("kda_mem", self.kda_mem),
        ):
            if arr is not None and not np.isfinite(arr).all():
                raise ValueError(f"RealizationState.{name} contains nonfinite values")
        if self.s.shape != self.s_prev.shape or self.s.shape != self.o.shape:
            raise ValueError(
                f"s {self.s.shape}, s_prev {self.s_prev.shape}, o {self.o.shape} must match"
            )

    def copy(self) -> "RealizationState":
        return RealizationState(
            s=self.s.copy(),
            s_prev=self.s_prev.copy(),
            o=self.o.copy(),
            h=None if self.h is None else self.h.copy(),
            r=None if self.r is None else self.r.copy(),
            o_perp=None if self.o_perp is None else self.o_perp.copy(),
            kda_mem=None if self.kda_mem is None else self.kda_mem.copy(),
        )


def woodbury_gaussian_log_prob(
    residuals: np.ndarray,
    diag_var: np.ndarray,
    low_rank_factor: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact multivariate Gaussian log-prob per frame using Woodbury identity.

    Covariance is Sigma = B @ B.T + diag(diag_var), where diag_var is (C,) > 0
    and low_rank_factor B is (C, R) or None.

    Args:
        residuals: (T, C) or (C,) array of residuals y - mean.
        diag_var: (C,) strictly positive diagonal variances.
        low_rank_factor: optional (C, R) spatial factor matrix.

    Returns:
        Per-frame log probability of shape (T,) or scalar float array.
    """
    squeeze = residuals.ndim == 1
    res = np.atleast_2d(np.asarray(residuals, dtype=np.float64))
    T, C = res.shape
    d_inv = 1.0 / np.maximum(np.asarray(diag_var, dtype=np.float64), 1e-10)
    log_det_d = float(np.sum(np.log(np.maximum(diag_var, 1e-10))))
    const_term = -0.5 * C * np.log(2.0 * np.pi)

    if low_rank_factor is None or low_rank_factor.size == 0 or low_rank_factor.shape[1] == 0:
        quad = np.sum((res * res) * d_inv[None, :], axis=1)
        out = const_term - 0.5 * (log_det_d + quad)
        return out[0] if squeeze else out

    B = np.asarray(low_rank_factor, dtype=np.float64)
    R = B.shape[1]
    # M = I_R + B^T D^{-1} B
    d_inv_B = d_inv[:, None] * B  # (C, R)
    M = np.eye(R, dtype=np.float64) + B.T @ d_inv_B
    sign, log_det_M = np.linalg.slogdet(M)
    if sign <= 0:
        raise ValueError("Woodbury capacitance matrix is not positive definite")
    M_inv_BT_Dinv = np.linalg.solve(M, d_inv_B.T)  # (R, C)

    # e^T Sigma^{-1} e = e^T D^{-1} e - (e^T D^{-1} B) M^{-1} (B^T D^{-1} e)
    d_inv_e = res * d_inv[None, :]  # (T, C)
    quad_diag = np.sum(res * d_inv_e, axis=1)
    proj = res @ d_inv_B  # (T, R)
    M_inv_proj = np.linalg.solve(M, proj.T).T  # (T, R)
    quad_lr = np.sum(proj * M_inv_proj, axis=1)
    quad = np.maximum(quad_diag - quad_lr, 0.0)
    out = const_term - 0.5 * (log_det_d + log_det_M + quad)
    return out[0] if squeeze else out


@dataclass
class ObservationDistribution:
    """Structured whole-brain observation distribution N(mean, Sigma) + optional AR(1) noise."""

    mean: np.ndarray
    diag_std: np.ndarray
    low_rank_factor: Optional[np.ndarray] = None
    ar1_phi: Optional[np.ndarray] = None

    @property
    def diag_var(self) -> np.ndarray:
        return np.square(np.maximum(self.diag_std, 1e-6))

    def log_prob_sequence(self, y_obs: np.ndarray, mean_seq: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute exact per-frame conditional log-prob (T,) under AR(1) + low-rank spatial cov."""
        mu = self.mean if mean_seq is None else np.asarray(mean_seq, dtype=np.float64)
        y = np.asarray(y_obs, dtype=np.float64)
        if y.shape != mu.shape:
            raise ValueError(f"y_obs shape {y.shape} != mean shape {mu.shape}")
        err = y - mu
        if self.ar1_phi is None:
            return woodbury_gaussian_log_prob(err, self.diag_var, self.low_rank_factor)

        phi = np.clip(np.asarray(self.ar1_phi, dtype=np.float64), 0.0, 0.99)
        innov = np.empty_like(err)
        # Initial frame scaled to innovation variance equivalent via stationary factor sqrt(1 - phi^2)
        stat_scale = np.sqrt(np.maximum(1.0 - phi * phi, 1e-4))
        innov[0] = err[0] * stat_scale
        if err.shape[0] > 1:
            innov[1:] = err[1:] - phi[None, :] * err[:-1]
        ll = woodbury_gaussian_log_prob(innov, self.diag_var, self.low_rank_factor)
        # Jacobian correction for t=0 stationary scaling: + sum log(stat_scale)
        ll[0] = ll[0] + float(np.sum(np.log(stat_scale)))
        return ll

    def sample_sequence(
        self,
        mean_seq: np.ndarray,
        rng: np.random.Generator,
        num_samples: int = 1,
    ) -> np.ndarray:
        """Sample (num_samples, T, C) trajectories with spatial cov and optional AR(1) color."""
        mu = np.asarray(mean_seq, dtype=np.float64)
        T, C = mu.shape
        d_std = np.maximum(self.diag_std, 1e-6)
        eps_diag = rng.standard_normal((num_samples, T, C)) * d_std[None, None, :]
        if self.low_rank_factor is not None and self.low_rank_factor.size > 0 and self.low_rank_factor.shape[1] > 0:
            R = self.low_rank_factor.shape[1]
            z_lr = rng.standard_normal((num_samples, T, R))
            eps = eps_diag + np.einsum("mtr,cr->mtc", z_lr, self.low_rank_factor)
        else:
            eps = eps_diag

        if self.ar1_phi is None:
            return mu[None, :, :] + eps

        phi = np.clip(np.asarray(self.ar1_phi, dtype=np.float64), 0.0, 0.99)
        stat_scale = np.sqrt(np.maximum(1.0 - phi * phi, 1e-4))
        noise = np.empty_like(eps)
        noise[:, 0, :] = eps[:, 0, :] / stat_scale[None, :]
        for t in range(1, T):
            noise[:, t, :] = phi[None, :] * noise[:, t - 1, :] + eps[:, t, :]
        return mu[None, :, :] + noise
