"""State-sized Gaussian filtering for the Z1 structured observation pilot."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .continuous_time_prior import van_loan_discretize


def position_velocity_calcium_step(
    stiffness: np.ndarray, damping: np.ndarray, acceleration_cov_rate: np.ndarray,
    dt_s: float, calcium_tau_s: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Discretize [z,v] or [z,v,c] without eliminating v or c.

    Per-mode calcium obeys dc/dt = (z-c)/tau and is read via cell loadings.
    This represents a shared optical decay, not independent cell states.
    """
    d = stiffness.shape[0]
    I = np.eye(d)
    m = d * (2 if calcium_tau_s is None else 3)
    F = np.zeros((m, m))
    F[:d, d:2 * d] = I
    F[d:2 * d, :d] = -stiffness
    F[d:2 * d, d:2 * d] = -damping
    cov_rate = np.zeros_like(F)
    cov_rate[d:2 * d, d:2 * d] = acceleration_cov_rate
    if calcium_tau_s is not None:
        if not np.isfinite(calcium_tau_s) or calcium_tau_s <= 0:
            raise ValueError("calcium_tau_s must be finite and positive")
        F[2 * d:, :d] = I / calcium_tau_s
        F[2 * d:, 2 * d:] = -I / calcium_tau_s
    A, _, Q = van_loan_discretize(F, cov_rate, dt_s)
    return A, Q


def _psd_root(P: np.ndarray) -> np.ndarray:
    P = 0.5 * (P + P.T)
    try:
        return np.linalg.cholesky(P)
    except np.linalg.LinAlgError:
        values, axes = np.linalg.eigh(P)
        if values[0] < -np.finfo(P.dtype).eps * len(values) * max(1.0, values[-1]):
            raise ValueError("Predicted covariance is not positive semidefinite") from None
        keep = values > 0
        return axes[:, keep] * np.sqrt(values[keep])


# Blocks contain only their own rows; mask=False rows are never assimilated.
ObservationBlock = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def update_latent_blocks(
    mean: np.ndarray, P: np.ndarray, blocks: Iterable[ObservationBlock],
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Exact posterior and global NIS for blocks (H, y, diagonal R, availability).

    With P=L L^T, accumulate I+sum V^T V and sum V^T w, where V and w
    are noise-whitened observation loadings H L and innovations y-H mean.
    No C×C innovation or m×C Kalman gain is built. Cross-block dependence
    through the jointly propagated latent covariance is retained.
    """
    L = _psd_root(P)
    info = np.eye(L.shape[1])
    cross = np.zeros(L.shape[1])
    noise_nis = 0.0
    n = 0
    for H, y, r, mask in blocks:
        count = int(mask.sum())
        if not count:
            continue
        if count != len(mask):
            H, y, r = H[mask], y[mask], r[mask]
        if not np.all(np.isfinite(r) & (r > 0)):
            raise ValueError("Observed noise variances must be finite and positive")
        inv_std = 1.0 / np.sqrt(r)
        w = (y - H @ mean) * inv_std
        V = H @ L
        V *= inv_std[:, None]
        info += V.T @ V
        cross += V.T @ w
        noise_nis += float(w @ w)
        n += count
    if not n or not L.shape[1]:
        return mean, P, noise_nis, n
    factor = cho_factor(info, lower=True, check_finite=True)
    shift = cho_solve(factor, cross, check_finite=True)
    post = L @ cho_solve(factor, L.T, check_finite=False)
    nis = noise_nis - float(cross @ shift)
    return mean + L @ shift, 0.5 * (post + post.T), max(nis, 0.0), n
