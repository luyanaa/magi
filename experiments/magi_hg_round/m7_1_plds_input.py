"""M7-1 I3 arm: Poisson LDS with additive input drive (PLDS+B).

Model: z_{t+1} = A z_t + B u_t + w_t,  w_t ~ N(0, Q)
       y_{i,t} | z_t ~ Poisson(dt * exp(c_i z_t + b_i))

u_t is the (causally constructed) input vector at the START of bin t; the
transition from bin s to bin s+1 consumes u at the start of bin s.

Extends the frozen m6_plds Laplace-EM machinery (block-tridiagonal Newton
E-step, inner emission updates, gauge normalization) WITHOUT modifying it:
all shared pure functions are imported from m6_plds.  Frozen module
`m6_plds.py` is never edited.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from experiments.magi_hg_round.m6_plds import (
    _ETA_CLIP, _TWO_PI_LOG, _require, _as64, _copy_params, _make_rng, _safe_exp,
    _sym, _sym_floor, _cap_spectral, _block_factor, _block_solve, _block_cov,
    _update_emission_poisson, _check_counts, _check_arm, initialize,
)


# ------------------------------------------------------------------ E-step ctx

def _make_ctx_input(Y, U, params, arm, dt):
    T, n = Y.shape
    k = params['A'].shape[0]
    m_u = params['B'].shape[1]
    _require(U.shape == (T, m_u), 'U must have shape (T, n_inputs)')
    Q = _sym_floor(params['Q'], 1e-12)
    V0 = _sym_floor(params['V0'], 1e-12)
    logdetQ = float(np.linalg.slogdet(Q)[1])
    logdetV0 = float(np.linalg.slogdet(V0)[1])
    Qinv = np.linalg.solve(Q, np.eye(k))
    V0inv = np.linalg.solve(V0, np.eye(k))
    A = _as64(params['A'])
    B = _as64(params['B'])
    C = _as64(params['C'])
    b = _as64(params['b'])
    mu0 = _as64(params['mu0'])
    ATQinv = A.T @ Qinv
    return {
        'arm': arm, 'dt': float(dt), 'k': k, 'T': T, 'n': n,
        'A': A, 'B': B, 'C': C, 'b': b, 'mu0': mu0,
        'U': _as64(U),
        'Qinv': Qinv, 'V0inv': V0inv,
        'ATQinvA': _sym(ATQinv @ A), 'Eblock': -ATQinv,
        'logdetQ': float(logdetQ), 'logdetV0': float(logdetV0),
        'log_dt': float(np.log(dt)),
        'sum_gammaln_y1': float(gammaln(Y + 1.0).sum()),
    }


def _residuals(z, ctx):
    """R[t] = z[t+1] - A z[t] - B u[t], t = 0..T-2."""
    T = z.shape[0]
    if T <= 1:
        return np.zeros((0, ctx['k']))
    return z[1:] - z[:-1] @ ctx['A'].T - ctx['U'][:-1] @ ctx['B'].T


def _log_joint_input(Y, z, ctx):
    T, k = z.shape
    C, b = ctx['C'], ctx['b']
    eta = z @ C.T + b
    eta_c = np.clip(eta, -_ETA_CLIP, _ETA_CLIP)
    mu = ctx['dt'] * np.exp(eta_c)
    obs = np.sum(Y * (eta_c + ctx['log_dt']) - mu) - ctx['sum_gammaln_y1']
    A, Qinv, V0inv, mu0 = ctx['A'], ctx['Qinv'], ctx['V0inv'], ctx['mu0']
    diff0 = z[0] - mu0
    lp = -0.5 * (k * _TWO_PI_LOG + ctx['logdetV0'] + float(diff0 @ V0inv @ diff0))
    if T > 1:
        R = _residuals(z, ctx)
        q = float(np.sum((R @ Qinv) * R))
        lp += -0.5 * ((T - 1) * (k * _TWO_PI_LOG + ctx['logdetQ']) + q)
    return float(obs + lp)


def _grad_hess_input(Y, z, ctx):
    """Gradient and block-tridiagonal Hessian pieces.

    The input term B u_t is constant in z, so the Hessian is identical to the
    input-free case; only the gradient residuals change.
    """
    T, k = z.shape
    C, b = ctx['C'], ctx['b']
    eta = z @ C.T + b
    eta_c = np.clip(eta, -_ETA_CLIP, _ETA_CLIP)
    mu = ctx['dt'] * np.exp(eta_c)
    r_obs = Y - mu
    wgt = mu
    P_obs = np.einsum('tu,ui,uj->tij', wgt, C, C, optimize=True)
    grad = r_obs @ C
    Qinv, V0inv, mu0 = ctx['Qinv'], ctx['V0inv'], ctx['mu0']
    grad[0] += -V0inv @ (z[0] - mu0)
    if T > 1:
        R = _residuals(z, ctx)
        RQ = R @ Qinv
        grad[:-1] += RQ @ ctx['A']
        grad[1:] -= RQ
    D = P_obs
    if T > 1:
        D[:-1] += ctx['ATQinvA'][None]
        D[1:] += Qinv[None]
    D[0] += V0inv
    E = np.broadcast_to(ctx['Eblock'], (max(T - 1, 0), k, k))
    return grad, D, E


def _laplace_estep_input(Y, U, params, arm, dt, z_init=None, max_newton=50, tol=1e-9):
    ctx = _make_ctx_input(Y, U, params, arm, dt)
    T, k = Y.shape[0], ctx['k']
    z = np.zeros((T, k)) if z_init is None else _as64(z_init).copy()
    f_cur = _log_joint_input(Y, z, ctx)
    newton_conv = False
    nit = 0
    for nit in range(1, max_newton + 1):
        grad, D, E = _grad_hess_input(Y, z, ctx)
        Ls, Ys, _, _ = _block_factor(D, E, need_inv=False)
        delta = _block_solve(Ls, Ys, E, grad)
        if not np.isfinite(delta).all():
            raise ValueError('Nonfinite Newton step in I3 E-step')
        max_delta = float(np.max(np.abs(delta)))
        if max_delta < tol:
            newton_conv = True
            break
        gd = float(np.sum(grad * delta))
        step = 1.0
        accepted = False
        for _ in range(30):
            if np.max(np.abs(step * delta)) < tol:
                accepted = True
                z = z + step * delta
                f_cur = _log_joint_input(Y, z, ctx)
                newton_conv = True
                break
            z_try = z + step * delta
            f_try = _log_joint_input(Y, z_try, ctx)
            if f_try >= f_cur + 1e-4 * step * gd or f_try >= f_cur:
                z = z_try
                f_cur = f_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            z = z + step * delta
            f_cur = _log_joint_input(Y, z, ctx)
        if newton_conv:
            break
    grad, D, E = _grad_hess_input(Y, z, ctx)
    Ls, Ys, invS, logdet = _block_factor(D, E, need_inv=True)
    Sigma, cross = _block_cov(invS, Ys)
    logjoint = _log_joint_input(Y, z, ctx)
    ll = logjoint - 0.5 * logdet + 0.5 * T * k * _TWO_PI_LOG
    return {
        'mode': z, 'Sigma': Sigma, 'cross': cross,
        'loglik': float(ll), 'logdet': float(logdet),
        'logjoint': float(logjoint), 'newton_iters': nit,
        'newton_converged': bool(newton_conv),
    }


# ------------------------------------------------------------------ M-step

def _m_step_input(Y, U, est, params, arm, dt, cfg):
    """Joint ridge regression of z_{t+1} on [z_t; u_t] plus emission update.

    Regression statistics (u deterministic):
      Gram = [[Sxx, Gz_u],[Gz_u^T, Suu]] + ridge I,   E[z' [z;u]^T] = [Syx | Mu]
      Theta = Rhs @ inv(Gram);  A = Theta[:, :k], B = Theta[:, k:]
    Residual covariance from the same sufficient statistics.
    """
    m = est['mode']
    Sig = est['Sigma']
    cross = est['cross']
    T, n = Y.shape
    k = m.shape[1]
    m_u = U.shape[1]
    ridge = float(cfg['ridge'])
    floor = max(ridge, 1e-8)
    Ezz = Sig + np.einsum('ti,tj->tij', m, m, optimize=True)
    Sxx = Ezz[:-1].sum(axis=0)
    Syy = Ezz[1:].sum(axis=0)
    E_xy = cross.sum(axis=0) + m[:-1].T @ m[1:]   # sum_t E[z_t z_{t+1}^T]
    Syx = E_xy.T                                   # sum_t E[z_{t+1} z_t^T]
    Ut = U[:-1]                                    # input rows consumed by transitions t -> t+1
    Gzu = m[:-1].T @ Ut                            # sum_t E[z_t] u_t^T  (k x m_u)
    Suu = Ut.T @ Ut                                # m_u x m_u
    Mu = m[1:].T @ Ut                              # sum_t E[z_{t+1}] u_t^T (k x m_u)
    gram = np.zeros((k + m_u, k + m_u))
    gram[:k, :k] = Sxx
    gram[:k, k:] = Gzu
    gram[k:, :k] = Gzu.T
    gram[k:, k:] = Suu
    gram = gram + ridge * np.eye(k + m_u)
    rhs = np.zeros((k, k + m_u))
    rhs[:, :k] = Syx
    rhs[:, k:] = Mu
    Theta = np.linalg.solve(gram, rhs.T).T         # k x (k + m_u)
    A = Theta[:, :k]
    B = Theta[:, k:]
    A = _cap_spectral(A, cfg['spectral_cap'])
    # residual covariance: E[(z' - Theta x)(z' - Theta x)^T] with x = [z;u]
    xstat = gram - ridge * np.eye(k + m_u)         # unregularized E[x x^T]
    Q_raw = (Syy - rhs @ Theta.T - Theta @ rhs.T + Theta @ xstat @ Theta.T) / float(T - 1)
    Q = _sym_floor(Q_raw, floor)
    mu0 = m[0].copy()
    V0 = _sym_floor(Sig[0], floor)
    C_old = _as64(params['C'])
    b_old = _as64(params['b'])
    C_new, b_new = _update_emission_poisson(
        Y, m, Sig, C_old, b_old, dt,
        inner=int(cfg['m_inner']), tol=float(cfg['m_tol']))
    new_params = {'A': A, 'B': B, 'Q': Q, 'mu0': mu0, 'V0': V0, 'C': C_new, 'b': b_new}
    # Gauge normalization identical to m6_plds: z -> s z leaves the model
    # invariant; B scales with the latent (s), Q/V0 with s^2, C with 1/s.
    Ezz_mean = float(np.mean(np.trace(Sig, axis1=1, axis2=2))
                     + np.mean(np.sum(m * m, axis=1)))
    if np.isfinite(Ezz_mean) and Ezz_mean > 1e-12:
        s = float(np.sqrt(k / Ezz_mean))
        if s > 0.0 and np.isfinite(s):
            new_params['Q'] = _sym_floor(new_params['Q'] * (s * s), floor)
            new_params['V0'] = _sym_floor(new_params['V0'] * (s * s), floor)
            new_params['mu0'] = new_params['mu0'] * s
            new_params['C'] = new_params['C'] / s
            new_params['B'] = new_params['B'] * s
    return new_params


def fit_plds_input(Y, U, k, dt, cfg=None, rng_init=None):
    """Laplace-EM fit of the additive-input PLDS (I3 arm).  Poisson arm only."""
    Y = _check_counts(Y)
    T, n = Y.shape
    U = _as64(U)
    _require(U.ndim == 2 and U.shape[0] == T, 'U rows must match Y rows')
    k = int(k)
    arm = 'poisson'
    cfg_in = dict(cfg) if cfg is not None else {}
    cfg = {
        'max_iterations': int(cfg_in.get('max_iterations', 50)),
        'rel_tol': float(cfg_in.get('rel_tol', 1e-5)),
        'ridge': float(cfg_in.get('ridge', 1e-6)),
        'spectral_cap': float(cfg_in.get('spectral_cap', 0.995)),
        'm_inner': int(cfg_in.get('m_inner', 25)),
        'm_tol': float(cfg_in.get('m_tol', 1e-8)),
        'max_newton': int(cfg_in.get('max_newton', 50)),
        'newton_tol': float(cfg_in.get('newton_tol', 1e-9)),
    }
    m_u = U.shape[1]
    if 'init_params' in cfg_in:
        params = _copy_params(cfg_in['init_params'])
    else:
        method = cfg_in.get('init_method',
                            'jitter' if isinstance(rng_init, np.random.Generator) else 'moment')
        params = initialize(Y, k, dt, method, rng_init)
    params = {key: _as64(val) for key, val in params.items() if key != 'r'}
    params['B'] = np.zeros((k, m_u))
    params['A'] = _cap_spectral(params['A'], cfg['spectral_cap'])
    params['Q'] = _sym_floor(params['Q'], max(cfg['ridge'], 1e-10))
    params['V0'] = _sym_floor(params['V0'], max(cfg['ridge'], 1e-10))

    z_warm = None
    ll_prev = None
    converged = False
    em_iter = 0
    est = None
    for it in range(1, cfg['max_iterations'] + 1):
        est = _laplace_estep_input(
            Y, U, params, arm, dt, z_init=z_warm,
            max_newton=cfg['max_newton'], tol=cfg['newton_tol'])
        z_warm = est['mode']
        ll = est['loglik']
        em_iter = it
        if ll_prev is not None:
            rel = abs(ll - ll_prev) / max(1.0, abs(ll_prev))
            if rel < cfg['rel_tol']:
                converged = True
                break
        ll_prev = ll
        if it == cfg['max_iterations']:
            break
        params = _m_step_input(Y, U, est, params, arm, dt, cfg)
    return {
        'params': _copy_params(params),
        'fit_loglik_laplace': float(est['loglik']),
        'em_iterations': int(em_iter),
        'converged': bool(converged),
        'z_mean': np.array(est['mode'], dtype=np.float64, copy=True),
        'z_var': np.array(est['Sigma'], dtype=np.float64, copy=True),
        'cross_cov': np.array(est['cross'], dtype=np.float64, copy=True),
        'arm': 'poisson', 'dt': float(dt),
    }


# ------------------------------------------------------------------ filtering

def _filter_history_input(Yhist, Uhist, params, dt, max_newton=25, tol=1e-9,
                          return_series=False):
    """Causal filter with input-driven transitions.

    After updating with y_t the state propagates m = A m + B u_t,
    P = A P A^T + Q.  u_t is the input row at the start of bin t.
    Mirrors m6_plds._filter_history exactly apart from the input term.
    """
    Yh = _check_counts(Yhist)
    T, n = Yh.shape
    U = _as64(Uhist)
    _require(U.shape[0] == T, 'Uhist rows must match Yhist rows')
    A = _as64(params['A'])
    B = _as64(params['B'])
    Q = _sym_floor(params['Q'], 1e-12)
    mu0 = _as64(params['mu0'])
    V0 = _sym_floor(params['V0'], 1e-12)
    C = _as64(params['C'])
    b = _as64(params['b'])
    k = A.shape[0]
    m = mu0.copy()
    P = V0.copy()
    m_filt = m
    P_filt = P
    series_m = [] if return_series else None
    series_P = [] if return_series else None
    for t in range(T):
        y = Yh[t]
        P_pre = _sym_floor(P, 1e-12)
        Pinv = np.linalg.solve(P_pre, np.eye(k))
        z = m.copy()
        for _ in range(max_newton):
            eta = C @ z + b
            mu = dt * _safe_exp(eta)
            rob = y - mu
            w = mu
            grad = C.T @ rob - Pinv @ (z - m)
            D = Pinv + (C.T * w[None, :]) @ C
            delta = np.linalg.solve(D, grad)
            if float(np.max(np.abs(delta))) < tol:
                z = z + delta
                break
            def lpost(zz):
                eta_z = C @ zz + b
                eta_c = np.clip(eta_z, -_ETA_CLIP, _ETA_CLIP)
                mu_z = dt * np.exp(eta_c)
                ll = np.sum(y * (eta_c + np.log(dt)) - mu_z - gammaln(y + 1.0))
                d = zz - m
                return float(ll - 0.5 * d @ Pinv @ d)
            f0 = lpost(z)
            step = 1.0
            for _ls in range(25):
                zt = z + step * delta
                ft = lpost(zt)
                if ft >= f0 + 1e-4 * step * float(grad @ delta) or ft >= f0:
                    z = zt
                    break
                step *= 0.5
            if float(np.max(np.abs(step * delta))) < tol:
                break
        eta = C @ z + b
        mu = dt * _safe_exp(eta)
        w = mu
        D = Pinv + (C.T * w[None, :]) @ C
        P_filt = _sym_floor(np.linalg.solve(D, np.eye(k)), 1e-12)
        m_filt = z.copy()
        if return_series:
            series_m.append(m_filt.copy())
            series_P.append(P_filt.copy())
        if t < T - 1:
            m = A @ m_filt + B @ U[t]
            P = _sym_floor(A @ P_filt @ A.T + Q, 1e-12)
    if return_series:
        return m_filt, P_filt, np.stack(series_m, axis=0), np.stack(series_P, axis=0)
    return m_filt, P_filt


# ------------------------------------------------------------------ prediction

def predictive_pmf_input(m0, P0, u_first, U_roll, params, horizon, n_grid_max, seed, mc_draws):
    """Predictive count pmf sequence for the I3 arm.

    m0, P0: filtered posterior at the last history bin (bin O-1).
    u_first: true as-of input row at bin O-1, consumed by the transition into bin O.
    U_roll: frozen rollout input rows (z-scored), row r consumed by the
            transition into bin O+1+r  (r = 0 .. horizon-2).
    Returns (horizon, n_units, n_grid_max+1), rows normalized like m6_plds.
    Seeds/MC replication identical in structure to m6_plds.predictive_count_pmf.
    """
    from experiments.magi_hg_round.m6_plds import _pmf_from_gaussian
    A = _as64(params['A'])
    B = _as64(params['B'])
    Q = _sym_floor(params['Q'], 1e-12)
    C = _as64(params['C'])
    b = _as64(params['b'])
    dt = float(params.get('dt', 0.05))
    N = int(n_grid_max)
    S = int(mc_draws)
    h = int(horizon)
    rng = _make_rng(seed)
    pmfs = []
    m_cur = _as64(m0).copy()
    P_cur = _sym_floor(P0, 1e-12)
    for s in range(h):
        u = _as64(u_first) if s == 0 else _as64(U_roll[s - 1])
        m_cur = A @ m_cur + B @ u
        P_cur = _sym_floor(A @ P_cur @ A.T + Q, 1e-12)
        pmfs.append(_pmf_from_gaussian(m_cur, P_cur, C, b, dt, 'poisson', None, N, S, rng))
    return np.stack(pmfs, axis=0)
