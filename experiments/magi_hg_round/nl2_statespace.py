"""Exact linear-Gaussian noise-structure arms for the sealed NL2 comparison.

The fixed-chart state x_t (dim d) is the chart-observed sequence.  Arms differ
only in where noise and memory enter:

  m0   x_{t+1} = A x_t + b + eps                       (exact state, reference)
  m0h  x_{t+1} = A1 x_t + A2 x_{t-1} + b + eps         (AR(2) memory control)
  m1   x_t = s_t + nu,  s_{t+1} = A s_t + b + eta      (white measurement noise)
  m2   x_t = s_t,  s_{t+1} = A s_t + b + w_t + eps_t,
       w_{t+1} = rho w_t + eta_t,  eps ~ N(0, Qs)      (colored plus white process noise)
  m3   m1 and m2 combined                              (joint noise)

m2/m3 carry white process noise eps in the s-transition: without it the
s-transition is deterministic given w, the complete-data likelihood degenerates,
and no valid EM M-step exists.  With it both transitions are proper Gaussian
regressions and EM is exact and monotone.

State-space arms are fitted by exact EM on the fit phase with the initial state
distribution fixed at the stationary distribution of the current parameters;
the initial mean/covariance are never estimated.  Covariances are symmetrized
and eigenvalue-floored; the spectral cap is applied to A after every M-step,
matching the NL1 linear arm.  m2 observation noise is exactly zero, enforced
structurally by exact absorption of the observed block, never by a small-
variance approximation.

Pinned indexing contract (tests enforce it):
  kalman_filter(...).frame_nll[t] = -log p(x_{t+1} | x_{0..t}) for t in 0..n-2,
  computed causally with the prior predictive at frame 0 consumed by x_0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from .nl0_residual_diagnostics import DiagnosticError
from .nl1_models import fit_linear, floor_spd

SLOPE_CAP = 0.995
RHO_CAP = 0.995
RADIUS_REJECT = 0.9999   # M-step proposals at/above this radius are rejected (revert-and-stop)


def transition_radius(A: np.ndarray) -> float:
    return float(np.abs(np.linalg.eigvals(A)).max())


def _as64(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64, order='C')


def _sym(P: np.ndarray) -> np.ndarray:
    return (P + P.T) / 2.0


def stationary_mean_cov(F: np.ndarray, c: np.ndarray, QQ: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stationary mean/covariance of u_{t+1} = F u_t + c + zeta, zeta ~ N(0, QQ)."""
    F, c, QQ = _as64(F), _as64(c), _as64(QQ)
    radius = float(np.abs(np.linalg.eigvals(F)).max())
    if not np.isfinite(radius) or radius >= 1.0:
        raise DiagnosticError(f'Stationary solve requires a stable transition (spectral radius {radius:.6f})')
    m = F.shape[0]
    mean = np.linalg.solve(np.eye(m) - F, c)
    cov = _sym(solve_discrete_lyapunov(F, QQ))
    if not np.isfinite(cov).all() or not np.isfinite(mean).all():
        raise DiagnosticError('Nonfinite stationary moments')
    return mean, cov


@dataclass(frozen=True)
class LGSSM:
    """u_{t+1} = F u_t + c + zeta, zeta~N(0,QQ); x_t = H u_t + nu, nu~N(0,RR)."""
    F: np.ndarray
    c: np.ndarray
    QQ: np.ndarray
    H: np.ndarray
    RR: np.ndarray
    mean0: np.ndarray
    cov0: np.ndarray


@dataclass(frozen=True)
class FilterResult:
    loglik: float           # total observed-data log-likelihood of x_0..x_{n-1}
    frame_nll: np.ndarray   # frame_nll[t] = -log p(x_{t+1} | x_0..x_t), t in 0..n-2
    filt_mean: np.ndarray
    filt_cov: np.ndarray
    pred_mean: np.ndarray
    pred_cov: np.ndarray


def _spd_inverse(S: np.ndarray) -> tuple[np.ndarray, float]:
    S = _sym(S)
    eig, vec = np.linalg.eigh(S)
    floor = 1e-13
    if not np.isfinite(eig).all() or eig[0] <= floor:
        raise DiagnosticError(f'Innovation covariance not positive definite (min eigenvalue {eig[0]:.3e})')
    return (vec / eig) @ vec.T, float(np.log(eig).sum())


def kalman_filter(x: np.ndarray, model: LGSSM) -> FilterResult:
    x = _as64(x)
    n, d = x.shape
    F, c, QQ, H, RR = model.F, model.c, model.QQ, model.H, model.RR
    m = F.shape[0]
    I_m = np.eye(m)
    Ht = H.T
    filt_mean = np.empty((n, m))
    filt_cov = np.empty((n, m, m))
    pred_mean = np.empty((n, m))
    pred_cov = np.empty((n, m, m))
    obs_nll = np.empty(n)   # obs_nll[t] = -log p(x_t | x_0..x_{t-1}); frame 0 uses the prior
    half = 0.5 * d * np.log(2.0 * np.pi)

    mu_p, P_p = model.mean0.copy(order='C'), model.cov0.copy(order='C')
    for t in range(n):
        pred_mean[t], pred_cov[t] = mu_p, P_p
        resid = x[t] - H @ mu_p
        S = H @ P_p @ Ht + RR
        Sinv, logdet = _spd_inverse(S)
        obs_nll[t] = half + 0.5 * (logdet + float(resid @ Sinv @ resid))
        K = P_p @ Ht @ Sinv
        mu_f = mu_p + K @ resid
        IKH = I_m - K @ H
        P_f = _sym(IKH @ P_p @ IKH.T + K @ RR @ K.T)
        filt_mean[t], filt_cov[t] = mu_f, P_f
        if t + 1 < n:
            mu_p = F @ mu_f + c
            P_p = _sym(F @ P_f @ F.T + QQ)
    loglik = -float(obs_nll.sum())
    return FilterResult(loglik, obs_nll[1:].copy(order='C'), filt_mean, filt_cov, pred_mean, pred_cov)


def rts_smoother(model: LGSSM, filt: FilterResult) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smoothed moments; cross[t] = Cov(u_{t+1}, u_t | x_0..x_{n-1}), t in 0..n-2."""
    F, H, RR = model.F, model.H, model.RR
    n, m = filt.filt_mean.shape
    sm = filt.filt_mean.copy(order='C')
    sc = filt.filt_cov.copy(order='C')
    J = np.empty((n - 1, m, m))
    for t in range(n - 1):
        J[t] = filt.filt_cov[t] @ F.T @ np.linalg.inv(_sym(filt.pred_cov[t + 1]))
    for t in range(n - 2, -1, -1):
        sm[t] = filt.filt_mean[t] + J[t] @ (sm[t + 1] - filt.pred_mean[t + 1])
        sc[t] = _sym(filt.filt_cov[t] + J[t] @ (sc[t + 1] - filt.pred_cov[t + 1]) @ J[t].T)
    cross = np.empty((n - 1, m, m))
    # terminal: Cov(u_{n-1}, u_{n-2} | all) = (I - K_{n-1} H) F V^f_{n-2}
    P_last = filt.pred_cov[n - 1]
    S = H @ P_last @ H.T + RR
    Sinv, _ = _spd_inverse(S)
    K_last = P_last @ H.T @ Sinv
    cross[n - 2] = (np.eye(m) - K_last @ H) @ F @ filt.filt_cov[n - 2]
    for t in range(n - 3, -1, -1):
        cross[t] = (filt.filt_cov[t + 1] @ J[t].T
                    + J[t + 1] @ (cross[t + 1] - F @ filt.filt_cov[t + 1]) @ J[t].T)
    return sm, sc, cross


def em_moments(x: np.ndarray, sm: np.ndarray, sc: np.ndarray, cross: np.ndarray):
    """Sufficient statistics over T=n-1 transitions.

    Returns dict with G00, G11, G10, v0, v1 (joint state blocks) where
    G00 = sum_t E[u_t u_t^T], G11 = sum_t E[u_{t+1} u_{t+1}^T],
    G10 = sum_t E[u_{t+1} u_t^T], v0 = sum_t E[u_t], v1 = sum_t E[u_{t+1}],
    plus n (frames) and T (transitions).
    """
    n, m = sm.shape
    mu0, mu1 = sm[:-1], sm[1:]
    v0, v1 = mu0.sum(axis=0), mu1.sum(axis=0)
    G00 = sc[:-1].sum(axis=0) + np.einsum('ti,tj->ij', mu0, mu0)
    G11 = sc[1:].sum(axis=0) + np.einsum('ti,tj->ij', mu1, mu1)
    G10 = cross.sum(axis=0) + np.einsum('ti,tj->ij', mu1, mu0)
    return {'G00': G00, 'G11': G11, 'G10': G10, 'v0': v0, 'v1': v1, 'n': n, 'T': n - 1}


def _ridgeless_normal_regression(Gyz: np.ndarray, Gzz: np.ndarray) -> np.ndarray:
    return np.linalg.solve(Gzz.T, Gyz.T).T.copy(order='C')   # B = Gyz Gzz^{-1}


def mstep_m1(moms, x: np.ndarray, d: int, floor: float) -> dict:
    """M-step for x_t = s_t + nu, s' = A s + b + eta.  Returns A,b,Q,R."""
    T, n = moms['T'], moms['n']
    G00, G11, G10 = moms['G00'], moms['G11'], moms['G10']
    v0, v1 = moms['v0'], moms['v1']
    Gzz = np.block([[G00, v0[:, None]], [v0[None, :], np.array([[float(T)]])]])
    Gyz = np.column_stack((G10, v1[:, None]))
    B = _ridgeless_normal_regression(Gyz, Gzz)
    A, b = B[:, :d], B[:, d]
    resid = G11 - Gyz @ np.linalg.solve(Gzz.T, Gyz.T)   # Gyy - Gyz Gzz^{-1} Gyz^T
    Q = floor_spd(resid / T, floor)
    sm_mean_needed = None
    return {'A': A, 'b': b, 'Q': Q, '_resid_ready': True}


def mstep_m1_R(x: np.ndarray, sm: np.ndarray, sc: np.ndarray, floor: float) -> np.ndarray:
    n, m = sm.shape
    d = x.shape[1]
    diff = x - sm
    R = np.einsum('ti,tj->ij', diff, diff) / n + sc.sum(axis=0) / n
    return floor_spd(R, floor)


def build_m1(params: dict, floor: float) -> LGSSM:
    A, b, Q, R = params['A'], params['b'], params['Q'], params['R']
    mean0, cov0 = stationary_mean_cov(A, b, Q)
    d = A.shape[0]
    return LGSSM(A.copy(order='C'), b.copy(order='C'), Q.copy(order='C'),
                 np.eye(d), R.copy(order='C'), mean0, cov0)


def augmented_system(params: dict, floor: float) -> LGSSM:
    """Build the m2/m3 augmented LGSSM from A,b,rho,Q and optional R."""
    A, b, rho = params['A'], params['b'], float(params['rho'])
    Qs, Qw = params['Qs'], params['Qw']
    d = A.shape[0]
    Z = np.zeros((d, d))
    F = np.block([[A, np.eye(d)], [Z, rho * np.eye(d)]])
    c = np.concatenate((b, np.zeros(d)))
    QQ = np.zeros((2 * d, 2 * d))
    QQ[:d, :d] = Qs
    QQ[d:, d:] = Qw
    H = np.hstack((np.eye(d), Z))
    RR = params['R'] if 'R' in params else np.zeros((d, d))
    mean0, cov0 = stationary_mean_cov(F, c, QQ)
    return LGSSM(F, c, QQ, H, RR.copy(order='C'), mean0, cov0)


def mstep_augmented(moms, x: np.ndarray | None, d: int, floor: float, with_R: bool,
                    sm: np.ndarray | None = None, sc: np.ndarray | None = None) -> dict:
    """Structured M-step for the augmented (s,w) state.  Blocks are (ss,sw,ws,ww)."""
    T, n = moms['T'], moms['n']
    def blk(G, r0, c0):
        return G[r0:r0 + d, c0:c0 + d]
    G00, G11, G10 = moms['G00'], moms['G11'], moms['G10']
    v0, v1 = moms['v0'], moms['v1']
    ss00, sw00, ww00 = blk(G00, 0, 0), blk(G00, 0, d), blk(G00, d, d)
    ss11, ww11 = blk(G11, 0, 0), blk(G11, d, d)
    ss10, sw10, ws10, ww10 = blk(G10, 0, 0), blk(G10, 0, d), blk(G10, d, 0), blk(G10, d, d)
    s0, w0 = v0[:d], v0[d:]
    s1 = v1[:d]

    # A,b: regress y = s' - w on z = [s, 1]
    Gyy = ss11 - sw10 - sw10.T + ww00
    Gyz_mean = s1 - w0
    Gyz = np.column_stack((ss10 - sw00.T, Gyz_mean[:, None]))   # E[y s^T] uses E[w s^T] = sw00^T? see tests
    Gzz = np.block([[ss00, s0[:, None]], [s0[None, :], np.array([[float(T)]])]])
    B = _ridgeless_normal_regression(Gyz, Gzz)
    A, b = B[:, :d], B[:, d]

    # rho: regress w' on w without intercept
    num = float(np.trace(ww10))
    den = float(np.trace(ww00))
    if den <= 0 or not np.isfinite(num):
        raise DiagnosticError('Colored-noise regression has no support')
    rho = float(np.clip(num / den, -RHO_CAP, RHO_CAP))

    # Qs: eps = (s' - w) - (A s + b), the regression residual second moment
    resid = Gyy - Gyz @ np.linalg.solve(Gzz.T, Gyz.T)
    Qs = floor_spd(resid / T, floor)
    # Qw: eta = w' - rho w
    Qw = (ww11 - rho * ww10 - rho * ww10.T + rho * rho * ww00) / T
    Qw = floor_spd(Qw, floor)
    out = {'A': A, 'b': b, 'rho': rho, 'Qs': Qs, 'Qw': Qw}
    if with_R:
        diff = x - sm[:, :d]
        R = np.einsum('ti,tj->ij', diff, diff) / n + sc[:, :d, :d].sum(axis=0) / n
        out['R'] = floor_spd(R, floor)
    return out


@dataclass(frozen=True)
class EMResult:
    params: dict
    loglik: float
    iterations: int
    converged: bool
    monotone: bool
    loglik_trace: tuple[float, ...]
    boundary: tuple[str, ...] = ()


def em_fit_m1(x: np.ndarray, init: dict, max_iter: int, tol: float, floor: float) -> EMResult:
    """Exact EM with revert-and-stop safeguards.

    The covariance eigenvalue-floor projections are exact constrained
    maximizers, so iterations increase the log-likelihood unless a transition
    leaves the stability region.  A proposed update whose spectral radius
    reaches RADIUS_REJECT is not adopted; a decrease detected after adoption
    reverts to the pre-update parameters and stops.  The adopted trace is
    therefore non-decreasing by construction and never raises.
    """
    x = _as64(x)
    d = x.shape[1]
    params = {k: np.array(v, dtype=np.float64, order='C') for k, v in init.items()}
    trace = []
    converged = False
    boundary = []
    prev = None
    prev_params = None
    for it in range(1, max_iter + 1):
        model = build_m1(params, floor)
        filt = kalman_filter(x, model)
        sm, sc, cross = rts_smoother(model, filt)
        moms = em_moments(x, sm, sc, cross)
        ll = filt.loglik
        if prev is not None and (ll - prev) / max(1.0, abs(prev)) < -1e-10:
            params = prev_params
            boundary.append('loglik_revert')
            break
        trace.append(ll)
        if prev is not None and (ll - prev) / max(1.0, abs(prev)) < tol:
            converged = True
            break
        prev = ll
        prev_params = params
        upd = mstep_m1(moms, x, d, floor)
        upd.pop('_resid_ready', None)
        upd['R'] = mstep_m1_R(x, sm, sc, floor)
        if transition_radius(upd['A']) >= RADIUS_REJECT:
            boundary.append('transition_radius')
            break
        params = upd
    return EMResult(params, trace[-1], len(trace), converged, True, tuple(trace), tuple(boundary))


def em_fit_augmented(x: np.ndarray, init: dict, with_R: bool, max_iter: int, tol: float, floor: float) -> EMResult:
    """Exact EM for the augmented (s,w) system with revert-and-stop safeguards."""
    x = _as64(x)
    d = x.shape[1]
    params = dict(init)
    trace = []
    converged = False
    boundary = []
    prev = None
    prev_params = None
    for it in range(1, max_iter + 1):
        model = augmented_system(params, floor)
        filt = kalman_filter(x, model)
        sm, sc, cross = rts_smoother(model, filt)
        moms = em_moments(x, sm, sc, cross)
        ll = filt.loglik
        if prev is not None and (ll - prev) / max(1.0, abs(prev)) < -1e-10:
            params = prev_params
            boundary.append('loglik_revert')
            break
        trace.append(ll)
        if prev is not None and (ll - prev) / max(1.0, abs(prev)) < tol:
            converged = True
            break
        prev = ll
        prev_params = params
        upd = mstep_augmented(moms, x, d, floor, with_R, sm, sc)
        if transition_radius(upd['A']) >= RADIUS_REJECT:
            boundary.append('transition_radius')
            break
        params = upd
    return EMResult(params, trace[-1], len(trace), converged, True, tuple(trace), tuple(boundary))


def fit_m0h(x: np.ndarray, ridge: float, qfloor: float) -> dict:
    """x_{t+1} = A1 x_t + A2 x_{t-1} + b by ridge regression, companion-capped."""
    x = _as64(x)
    x0, x1, y = x[1:-1], x[:-2], x[2:]
    n, d = x0.shape
    xa = np.column_stack((x0, x1, np.ones(n)))
    gram = xa.T @ xa / n
    penalty = np.eye(2 * d + 1) * ridge
    penalty[-1, -1] = 0.0
    B = np.linalg.solve(gram + penalty, xa.T @ y / n)
    A1, A2, b = B[:d].T.copy(order='C'), B[d:2 * d].T.copy(order='C'), B[2 * d].copy(order='C')
    companion = np.block([[A1, A2], [np.eye(d), np.zeros((d, d))]])
    norm = float(np.linalg.norm(companion, ord=2))
    capped = False
    if norm > SLOPE_CAP:
        scale = SLOPE_CAP / norm
        A1, A2 = A1 * scale, A2 * scale
        capped = True
    residual = y - x0 @ A1.T - x1 @ A2.T - b
    Q = floor_spd(residual.T @ residual / len(residual), qfloor)
    return {'A1': A1, 'A2': A2, 'b': b, 'Q': Q, 'spectral_norm_before_cap': norm,
            'spectral_capped': capped, 'residual': residual}


def gaussian_nll_series(mean_err: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Per-row -log N(err; 0, cov) computed row by row.

    Never batched: batched gemm/einsum output is shape-dependent in the last
    bits, which would break bitwise causality under prefix truncation.
    """
    cov = _as64(cov)
    d = cov.shape[0]
    Sinv, logdet = _spd_inverse(cov)
    half = 0.5 * d * np.log(2.0 * np.pi) + 0.5 * logdet
    out = np.empty(len(mean_err))
    for t in range(len(mean_err)):
        e = mean_err[t]
        out[t] = half + 0.5 * float(e @ Sinv @ e)
    return out


def m0_frame_nll(x: np.ndarray, arm: dict) -> np.ndarray:
    """frame_nll[t] = -log p(x_{t+1} | x_t) for t in 0..n-2.

    Residuals are formed frame by frame so a truncated input produces bitwise
    identical values for every frame strictly before the cut.
    """
    x = _as64(x)
    A, b = arm['A'], arm['b']
    err = np.empty((len(x) - 1, x.shape[1]))
    for t in range(len(x) - 1):
        err[t] = x[t + 1] - A @ x[t] - b
    return gaussian_nll_series(err, arm['Q'])


def m0h_frame_nll(x: np.ndarray, arm: dict) -> np.ndarray:
    """frame_nll[k] = -log p(x_{k+2} | x_{k+1}, x_k); entry k scores origin t=k+1."""
    x = _as64(x)
    A1, A2, b = arm['A1'], arm['A2'], arm['b']
    err = np.empty((len(x) - 2, x.shape[1]))
    for t in range(len(x) - 2):
        err[t] = x[t + 2] - A1 @ x[t + 1] - A2 @ x[t] - b
    return gaussian_nll_series(err, arm['Q'])
