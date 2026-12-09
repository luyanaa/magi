"""NL3 generation-validation state-space machinery.

Implements exactly the sealed nl3 protocol on top of the NL2 primitives:
radius-exact stability rescale for the exact-state arms (operator-norm caps
abolished), the stochastic-persistence baseline, exact multi-step predictive
moments, posterior-predictive conditional rollouts, innovation/NIS extraction,
and the exact m3 simulator.  All decision-relevant numeric paths use per-frame
loops so a truncated input reproduces bitwise identical values strictly before
the cut; batching is used only where no cross-truncation comparison exists.
"""
from __future__ import annotations

import numpy as np

from .nl0_residual_diagnostics import DiagnosticError
from .nl1_models import floor_spd
from .nl2_statespace import (
    LGSSM, stationary_mean_cov, kalman_filter, gaussian_nll_series, _as64, _sym)

RADIUS_CAP = 0.999
SP_PHI_CAP = 0.999


# ---------------------------------------------------------------------------
# Radius-exact stability rescale (operator-norm caps abolished)


def rescale_radius_m0(A: np.ndarray, cap: float) -> tuple[np.ndarray, float, bool]:
    """Scale A by exactly cap/r when its spectral radius r exceeds the cap.

    Scalar scaling of the transition scales every eigenvalue linearly, so the
    rescaled radius is exactly cap (up to floating-point rounding).
    """
    A = _as64(A)
    r = float(np.abs(np.linalg.eigvals(A)).max())
    if not np.isfinite(r):
        raise DiagnosticError('Nonfinite transition spectral radius')
    if r > cap:
        return np.array(A * (cap / r), dtype=np.float64, order='C'), r, True
    return np.array(A, dtype=np.float64, order='C'), r, False


def rescale_radius_companion(A1: np.ndarray, A2: np.ndarray, cap: float) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Scale (A1, A2) to (c A1, c^2 A2) with c = cap/r when the companion radius r exceeds the cap.

    The companion eigenvalues are exactly c times the originals: substituting
    z = c lambda into the characteristic polynomial of the scaled companion
    recovers the original polynomial in lambda.  No operator norm is involved.
    """
    A1, A2 = _as64(A1), _as64(A2)
    d = A1.shape[0]
    companion = np.block([[A1, A2], [np.eye(d), np.zeros((d, d))]])
    r = float(np.abs(np.linalg.eigvals(companion)).max())
    if not np.isfinite(r):
        raise DiagnosticError('Nonfinite companion spectral radius')
    if r > cap:
        c = cap / r
        return np.array(c * A1, dtype=np.float64, order='C'), np.array(c * c * A2, dtype=np.float64, order='C'), r, True
    return np.array(A1, dtype=np.float64, order='C'), np.array(A2, dtype=np.float64, order='C'), r, False


def companion_matrix(A1: np.ndarray, A2: np.ndarray) -> np.ndarray:
    d = A1.shape[0]
    return np.block([[A1, A2], [np.eye(d), np.zeros((d, d))]])


# ---------------------------------------------------------------------------
# Exact-state arm fitting with the NL3 radius rule


def fit_m0_nl3(x: np.ndarray, ridge: float, qfloor: float) -> dict:
    """x_{t+1} = A x_t + b by ridge regression; radius-exact rescale safeguard."""
    x = _as64(x)
    x0, x1 = x[:-1], x[1:]
    n, d = x0.shape
    xa = np.column_stack((x0, np.ones(n)))
    gram = xa.T @ xa / n
    penalty = np.eye(d + 1) * ridge
    penalty[d, d] = 0.0
    B = np.linalg.solve(gram + penalty, xa.T @ x1 / n)
    A_raw, b = B[:d].T.copy(order='C'), B[d].copy(order='C')
    A, radius, capped = rescale_radius_m0(A_raw, RADIUS_CAP)
    # residuals of the final (possibly rescaled) coefficients, frame by frame
    residual = np.empty_like(x1)
    for t in range(len(x1)):
        residual[t] = x1[t] - A @ x0[t] - b
    Q = floor_spd(residual.T @ residual / len(residual), qfloor)
    return {'A': A, 'b': b, 'Q': Q, 'radius_before_rescale': radius,
            'radius_rescaled': capped, 'residual': residual}


def fit_m0h_nl3(x: np.ndarray, ridge: float, qfloor: float) -> dict:
    """x_{t+1} = A1 x_t + A2 x_{t-1} + b by ridge regression; exact companion rescale."""
    x = _as64(x)
    x0, x1, y = x[1:-1], x[:-2], x[2:]
    n, d = x0.shape
    xa = np.column_stack((x0, x1, np.ones(n)))
    gram = xa.T @ xa / n
    penalty = np.eye(2 * d + 1) * ridge
    penalty[-1, -1] = 0.0
    B = np.linalg.solve(gram + penalty, xa.T @ y / n)
    A1r = B[:d].T.copy(order='C')
    A2r = B[d:2 * d].T.copy(order='C')
    br = B[2 * d].copy(order='C')
    A1, A2, radius, capped = rescale_radius_companion(A1r, A2r, RADIUS_CAP)
    residual = np.empty_like(y)
    for t in range(len(y)):
        residual[t] = y[t] - A1 @ x0[t] - A2 @ x1[t] - br
    Q = floor_spd(residual.T @ residual / len(residual), qfloor)
    return {'A1': A1, 'A2': A2, 'b': br, 'Q': Q, 'radius_before_rescale': radius,
            'radius_rescaled': capped, 'residual': residual}


# ---------------------------------------------------------------------------
# Stochastic persistence baseline (chart-space diagonal OU)


def fit_sp(x: np.ndarray, qfloor: float) -> dict:
    """Per-dimension damped persistence on the fit phase; no calibration tuning."""
    x = _as64(x)
    n, d = x.shape
    mu = x.mean(axis=0)
    centered = x - mu
    var = np.einsum('ti,ti->i', centered, centered) / n
    lag1 = np.einsum('ti,ti->i', centered[:-1], centered[1:]) / (n - 1)
    phi = np.divide(lag1, var, out=np.zeros_like(var), where=var > 0)
    phi = np.clip(phi, 0.0, SP_PHI_CAP)
    # per-dimension one-step residual variance, frame by frame
    sigma2 = np.empty(d)
    for j in range(d):
        acc = 0.0
        for t in range(n - 1):
            r = x[t + 1, j] - mu[j] - phi[j] * (x[t, j] - mu[j])
            acc += r * r
        sigma2[j] = max(acc / (n - 1), qfloor)
    return {'mu': mu.copy(order='C'), 'phi': phi.copy(order='C'), 'sigma2': sigma2,
            'phi_uncapped': np.divide(lag1, var, out=np.zeros_like(var), where=var > 0).copy(order='C')}


def sp_frame_nll(x: np.ndarray, sp: dict) -> np.ndarray:
    """frame_nll[t] = -log p(x_{t+1} | x_t) summed over independent dimensions."""
    x = _as64(x)
    mu, phi, sigma2 = sp['mu'], sp['phi'], sp['sigma2']
    logdet = float(np.log(sigma2).sum())
    half = 0.5 * x.shape[1] * np.log(2.0 * np.pi) + 0.5 * logdet
    out = np.empty(len(x) - 1)
    for t in range(len(x) - 1):
        e = x[t + 1] - mu - phi * (x[t] - mu)
        out[t] = half + 0.5 * float(np.sum(e * e / sigma2))
    return out


# ---------------------------------------------------------------------------
# Simulation (parametric bootstrap and free generation)


def simulate_m3(params: dict, n_frames: int, burn: int, rng: np.random.Generator) -> np.ndarray:
    """Exact joint-noise simulation: augmented (s,w) dynamics plus measurement noise R."""
    A, b, rho, Qs, Qw, R = params['A'], params['b'], float(params['rho']), params['Qs'], params['Qw'], params['R']
    d = A.shape[0]
    Z = np.zeros((d, d))
    F = np.block([[A, np.eye(d)], [Z, rho * np.eye(d)]])
    c = np.concatenate((b, np.zeros(d)))
    QQ = np.zeros((2 * d, 2 * d))
    QQ[:d, :d] = Qs
    QQ[d:, d:] = Qw
    mean0, cov0 = stationary_mean_cov(F, c, QQ)
    total = n_frames + burn
    u = np.empty((total, 2 * d))
    u[0] = mean0 + rng.multivariate_normal(np.zeros(2 * d), cov0)
    noise = rng.multivariate_normal(np.zeros(2 * d), QQ, size=total)
    for t in range(total - 1):
        u[t + 1] = F @ u[t] + c + noise[t + 1]
    x = u[:, :d] + rng.multivariate_normal(np.zeros(d), R, size=total)
    return x[burn:].copy(order='C')


def simulate_sp(sp: dict, n_frames: int, burn: int, rng: np.random.Generator) -> np.ndarray:
    """Exact diagonal-OU simulation from the per-dimension stationary distribution."""
    mu, phi, sigma2 = sp['mu'], sp['phi'], sp['sigma2']
    total = n_frames + burn
    stat_sd = np.sqrt(sigma2 / np.maximum(1.0 - phi * phi, 1e-300))
    x = np.empty((total, len(mu)))
    x[0] = mu + rng.standard_normal(len(mu)) * stat_sd
    noise = rng.standard_normal((total, len(mu))) * np.sqrt(sigma2)
    for t in range(total - 1):
        x[t + 1] = mu + phi * (x[t] - mu) + noise[t + 1]
    return x[burn:]


# ---------------------------------------------------------------------------
# Innovation extraction (NIS, whitening) for state-space arms


def innovation_moments(x: np.ndarray, model: LGSSM) -> dict:
    """Causal innovation residuals and covariances, recomputed frame by frame.

    innov[t] = x_{t+1} - H (F filt_mean[t] + c);  S[t] = H pred_cov[t+1] H^T + RR.
    Entry t aligns with frame_nll[t]: the one-step prediction of x_{t+1}.
    The recomputation uses the same operations as the filter loop, bitwise.
    """
    x = _as64(x)
    filt = kalman_filter(x, model)
    F, c, H, RR = model.F, model.c, model.H, model.RR
    n = len(x) - 1
    d = x.shape[1]
    innov = np.empty((n, d))
    whitened = np.empty((n, d))
    nis = np.empty(n)
    logdet = np.empty(n)
    Ht = H.T
    for t in range(n):
        mu_p = F @ filt.filt_mean[t] + c
        P_p = _sym(F @ filt.filt_cov[t] @ F.T + model.QQ)
        r = x[t + 1] - H @ mu_p
        S = _sym(H @ P_p @ Ht + RR)
        eig, vec = np.linalg.eigh(S)
        if eig[0] <= 1e-13 or not np.isfinite(eig).all():
            raise DiagnosticError('Innovation covariance degenerate in whitening extraction')
        Sinv = (vec / eig) @ vec.T
        innov[t] = r
        nis[t] = float(r @ Sinv @ r)
        logdet[t] = float(np.log(eig).sum())
        # symmetric whitening S^{-1/2} r
        whitened[t] = (vec / np.sqrt(eig)) @ vec.T @ r
    return {'innovation': innov, 'whitened': whitened, 'nis': nis, 'logdet': logdet,
            'filter': filt}


# ---------------------------------------------------------------------------
# Exact multi-step predictive moments


def multistep_m0(x_t: np.ndarray, m0: dict, h: int) -> tuple[np.ndarray, np.ndarray]:
    """h-step predictive mean/covariance of x given exact state x_t."""
    A, b, Q = m0['A'], m0['b'], m0['Q']
    mu = np.array(x_t, dtype=np.float64, order='C')
    P = np.zeros_like(Q)
    for _ in range(h):
        mu = A @ mu + b
        P = _sym(A @ P @ A.T + Q)
    return mu, P


def multistep_m0h(x_t: np.ndarray, x_tm1: np.ndarray, m0h: dict, h: int) -> tuple[np.ndarray, np.ndarray]:
    """h-step predictive mean/covariance via the companion form."""
    A1, A2, b, Q = m0h['A1'], m0h['A2'], m0h['b'], m0h['Q']
    d = len(x_t)
    F = companion_matrix(A1, A2)
    c = np.concatenate((b, np.zeros(d)))
    QQ = np.zeros((2 * d, 2 * d))
    QQ[:d, :d] = Q
    z = np.concatenate((x_t, x_tm1))
    P = np.zeros((2 * d, 2 * d))
    for _ in range(h):
        z = F @ z + c
        P = _sym(F @ P @ F.T + QQ)
    return z[:d].copy(order='C'), P[:d, :d].copy(order='C')


def multistep_sp(x_t: np.ndarray, sp: dict, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-dimension exact h-step moments."""
    mu, phi, sigma2 = sp['mu'], sp['phi'], sp['sigma2']
    mean = np.array(x_t, dtype=np.float64, order='C')
    var = np.zeros_like(sigma2)
    for _ in range(h):
        mean = mu + phi * (mean - mu)
        var = phi * phi * var + sigma2
    return mean, np.diag(var)


def multistep_state_space(filt_mean_t: np.ndarray, filt_cov_t: np.ndarray, model: LGSSM, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact h-step predictive moments of x given the filter posterior at the origin."""
    F, c, H, RR = model.F, model.c, model.H, model.RR
    mu = F @ filt_mean_t + c
    P = _sym(F @ filt_cov_t @ F.T + model.QQ)
    for _ in range(h - 1):
        mu = F @ mu + c
        P = _sym(F @ P @ F.T + model.QQ)
    return H @ mu, _sym(H @ P @ H.T + RR)


def multistep_nll(x_target: np.ndarray, mu: np.ndarray, P: np.ndarray) -> float:
    """-log N(x_target; mu, P) evaluated once."""
    P = _sym(_as64(P))
    d = len(mu)
    eig, vec = np.linalg.eigh(P)
    if eig[0] <= 1e-13 or not np.isfinite(eig).all():
        raise DiagnosticError('Degenerate multi-step predictive covariance')
    e = x_target - mu
    return 0.5 * d * np.log(2.0 * np.pi) + 0.5 * float(np.log(eig).sum()) + 0.5 * float(e @ ((vec / eig) @ vec.T) @ e)


# ---------------------------------------------------------------------------
# Posterior-predictive conditional rollouts


def conditional_rollout_state_space(filt_mean_t: np.ndarray, filt_cov_t: np.ndarray, model: LGSSM,
                                    frames: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Sample latent paths forward from the exact causal filter posterior.

    Returns latent x-space paths (draws, frames, d): the s block of the
    simulated state plus independent measurement noise for arms with nonzero
    RR, so that rollout paths live in the same x-space as the chart truth.
    Frame 0 of the output is the first frame AFTER the origin.
    """
    F, c, QQ, H, RR = model.F, model.c, model.QQ, model.H, model.RR
    m = F.shape[0]
    d = RR.shape[0]
    mean = np.array(filt_mean_t, dtype=np.float64, order='C')
    cov = _sym(np.array(filt_cov_t, dtype=np.float64, order='C'))
    paths = np.empty((draws, frames, d))
    has_R = bool(np.any(np.abs(RR) > 0.0))
    for k in range(draws):
        u = rng.multivariate_normal(mean, cov)
        for t in range(frames):
            u = F @ u + c + rng.multivariate_normal(np.zeros(m), QQ)
            x = H @ u
            if has_R:
                x = x + rng.multivariate_normal(np.zeros(d), RR)
            paths[k, t] = x
    return paths


def conditional_rollout_m0(x_t: np.ndarray, m0: dict, frames: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    A, b, Q = m0['A'], m0['b'], m0['Q']
    d = len(x_t)
    paths = np.empty((draws, frames, d))
    for k in range(draws):
        xcur = np.array(x_t, dtype=np.float64, order='C')
        for t in range(frames):
            xcur = A @ xcur + b + rng.multivariate_normal(np.zeros(d), Q)
            paths[k, t] = xcur
    return paths


def conditional_rollout_m0h(x_t: np.ndarray, x_tm1: np.ndarray, m0h: dict, frames: int, draws: int,
                            rng: np.random.Generator) -> np.ndarray:
    A1, A2, b, Q = m0h['A1'], m0h['A2'], m0h['b'], m0h['Q']
    d = len(x_t)
    paths = np.empty((draws, frames, d))
    for k in range(draws):
        cur = np.array(x_t, dtype=np.float64, order='C')
        prev = np.array(x_tm1, dtype=np.float64, order='C')
        for t in range(frames):
            nxt = A1 @ cur + A2 @ prev + b + rng.multivariate_normal(np.zeros(d), Q)
            paths[k, t] = nxt
            prev, cur = cur, nxt
    return paths


def conditional_rollout_sp(x_t: np.ndarray, sp: dict, frames: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    mu, phi, sigma2 = sp['mu'], sp['phi'], sp['sigma2']
    d = len(mu)
    sd = np.sqrt(sigma2)
    paths = np.empty((draws, frames, d))
    for k in range(draws):
        xcur = np.array(x_t, dtype=np.float64, order='C')
        for t in range(frames):
            xcur = mu + phi * (xcur - mu) + rng.standard_normal(d) * sd
            paths[k, t] = xcur
    return paths


# ---------------------------------------------------------------------------
# Free (stationary) rollouts


def stationary_rollout_m0(m0: dict, frames: int, burn: int, rng: np.random.Generator) -> np.ndarray:
    """Start at the exact stationary mean, burn in, retain frames; deterministic start."""
    A, b, Q = m0['A'], m0['b'], m0['Q']
    mean0, _ = stationary_mean_cov(A, b, Q)
    d = len(mean0)
    total = frames + burn
    x = np.empty((total, d))
    x[0] = mean0
    for t in range(total - 1):
        x[t + 1] = A @ x[t] + b + rng.multivariate_normal(np.zeros(d), Q)
    out = x[burn:]
    if not np.isfinite(out).all():
        raise DiagnosticError('Nonfinite stationary rollout')
    return out.copy(order='C')


def stationary_rollout_m0h(m0h: dict, frames: int, burn: int, rng: np.random.Generator) -> np.ndarray:
    A1, A2, b, Q = m0h['A1'], m0h['A2'], m0h['b'], m0h['Q']
    F = companion_matrix(A1, A2)
    d = len(b)
    c = np.concatenate((b, np.zeros(d)))
    QQ = np.zeros((2 * d, 2 * d))
    QQ[:d, :d] = Q
    mean0, _ = stationary_mean_cov(F, c, QQ)
    total = frames + burn
    z = np.empty((total, 2 * d))
    z[0] = mean0
    noise = rng.multivariate_normal(np.zeros(d), Q, size=total)
    for t in range(total - 1):
        zn = F @ z[t] + c
        zn[:d] += noise[t + 1]
        z[t + 1] = zn
    out = z[burn:, :d]
    if not np.isfinite(out).all():
        raise DiagnosticError('Nonfinite stationary rollout')
    return out.copy(order='C')


def stationary_rollout_sp(sp: dict, frames: int, burn: int, rng: np.random.Generator) -> np.ndarray:
    mu, phi, sigma2 = sp['mu'], sp['phi'], sp['sigma2']
    d = len(mu)
    sd = np.sqrt(sigma2)
    total = frames + burn
    x = np.empty((total, d))
    x[0] = mu
    for t in range(total - 1):
        x[t + 1] = mu + phi * (x[t] - mu) + rng.standard_normal(d) * sd
    out = x[burn:]
    if not np.isfinite(out).all():
        raise DiagnosticError('Nonfinite stationary rollout')
    return out.copy(order='C')


def stationary_rollout_state_space(model: LGSSM, frames: int, burn: int, rng: np.random.Generator) -> np.ndarray:
    """x-space stationary rollout of the LGSSM starting at the latent stationary mean.

    Output is the s block plus measurement noise where RR is nonzero.
    """
    F, c, QQ, H, RR = model.F, model.c, model.QQ, model.H, model.RR
    m = F.shape[0]
    d = RR.shape[0]
    total = frames + burn
    u = np.empty((total, m))
    u[0] = model.mean0
    has_R = bool(np.any(np.abs(RR) > 0.0))
    x = np.empty((total, d))
    for t in range(total):
        if t > 0:
            u[t] = F @ u[t - 1] + c + rng.multivariate_normal(np.zeros(m), QQ)
        xt = H @ u[t]
        if has_R:
            xt = xt + rng.multivariate_normal(np.zeros(d), RR)
        x[t] = xt
    out = x[burn:]
    if not np.isfinite(out).all():
        raise DiagnosticError('Nonfinite stationary rollout')
    return out.copy(order='C')
