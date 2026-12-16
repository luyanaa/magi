"""M7-2 I4 arm: Poisson LDS with input-dependent transition matrix (PLDS+A(u)).

Model: z_{t+1} = (A0 + sum_m u_{m,t} A_m) z_t + B u_t + w_t,  w_t ~ N(0, Q)
       y_{i,t} | z_t ~ Poisson(dt * exp(c_i z_t + b_i))

u_t is the (causally constructed, z-scored) input vector at the START of bin t;
the transition from bin s to bin s+1 consumes u at the start of bin s.  The
interaction set J is a fixed index list into the input channels; A_m acts only
for m in J.  params['Am'] has shape (len(J), k, k); params['A'] is A0.

Extends the M7-1 additive-input machine WITHOUT modifying it: all shared pure
functions are imported from m6_plds / m7_1_plds_input.  Frozen modules are
never edited.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from experiments.magi_hg_round.m6_plds import (
    _ETA_CLIP, _TWO_PI_LOG, _require, _as64, _copy_params, _make_rng, _safe_exp,
    _sym, _sym_floor, _cap_spectral, _block_factor, _block_solve, _block_cov,
    _update_emission_poisson, _check_counts, initialize,
)
from experiments.magi_hg_round.m7_1_plds_input import fit_plds_input  # noqa: F401  (re-export)


# ------------------------------------------------------------------ helpers

def interaction_mats(params, U):
    """A_t for t = 0..T-1: (T, k, k) with A_t = A0 + sum_j u[jidx,t] A_j.

    Row t is the matrix consumed by the transition OUT of bin t (t -> t+1);
    the last row (never consumed inside a window of length T) is included for
    uniform indexing.
    """
    A0 = _as64(params['A'])
    Am = _as64(params['Am'])
    J = np.asarray(params['J'], dtype=int)
    U64 = _as64(U)
    T = U64.shape[0]
    k = A0.shape[0]
    At = np.broadcast_to(A0, (T, k, k)).copy()
    for jj in range(Am.shape[0]):
        At += U64[:, J[jj], None, None] * Am[jj][None, :, :]
    return At


def support_spectral_max(A0, Am, J, U):
    """Max spectral radius of A_t over the given input support rows."""
    At = interaction_mats({'A': A0, 'Am': Am, 'J': J}, U)
    return float(np.abs(np.linalg.eigvals(At)).max())


def enforce_support_stability(A0, Am, J, U_support, cap):
    """Scale A0 / all Am jointly so max_t rho(A_t) <= cap over the support rows.

    A0 is first capped alone; if the input-modulated worst case still exceeds
    the cap, the Am stack is shrunk by bisection on a joint factor s in [0,1].
    Deterministic; returns (A0, Am, s_shrink, worst_before, worst_after).
    """
    A0 = _cap_spectral(_as64(A0), cap)
    Am = _as64(Am).copy()
    worst = support_spectral_max(A0, Am, J, U_support)
    if worst <= cap:
        return A0, Am, 1.0, worst, worst
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        w = support_spectral_max(A0, Am * mid, J, U_support)
        if w > cap:
            hi = mid
        else:
            lo = mid
    s = lo
    Am = Am * s
    after = support_spectral_max(A0, Am, J, U_support)
    return A0, Am, s, worst, after


# ------------------------------------------------------------------ E-step ctx

def _make_ctx_inputdep(Y, U, params, dt):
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
    A0 = _as64(params['A'])
    Am = _as64(params['Am'])
    J = np.asarray(params['J'], dtype=int)
    B = _as64(params['B'])
    C = _as64(params['C'])
    b = _as64(params['b'])
    mu0 = _as64(params['mu0'])
    U64 = _as64(U)
    At = interaction_mats(params, U64)          # (T, k, k); row T-1 unused in transitions
    Att = At[:-1]                                # transition matrices t -> t+1, t = 0..T-2
    # per-time precision pieces: M_t = A_t^T Qinv A_t ; E_t = -A_t^T Qinv
    MTQA = np.einsum('tqp,qr,trs->tps', Att, Qinv, Att, optimize=True)
    MTQA = 0.5 * (MTQA + np.swapaxes(MTQA, 1, 2))
    Et = -np.einsum('tqp,qr->tpr', Att, Qinv, optimize=True)
    return {
        'dt': float(dt), 'k': k, 'T': T, 'n': n,
        'A0': A0, 'Am': Am, 'J': J, 'B': B, 'C': C, 'b': b, 'mu0': mu0,
        'U': U64, 'At': At,
        'Qinv': Qinv, 'V0inv': V0inv,
        'MTQA': MTQA, 'Et': Et,
        'logdetQ': float(logdetQ), 'logdetV0': float(logdetV0),
        'log_dt': float(np.log(dt)),
        'sum_gammaln_y1': float(gammaln(Y + 1.0).sum()),
    }


def _residuals_inputdep(z, ctx):
    """R[t] = z[t+1] - A_t z[t] - B u[t], t = 0..T-2 (column-convention A_t)."""
    T = z.shape[0]
    if T <= 1:
        return np.zeros((0, ctx['k']))
    Az = np.einsum('tqp,tp->tq', ctx['At'][:-1], z[:-1], optimize=True)
    return z[1:] - Az - ctx['U'][:-1] @ ctx['B'].T


def _log_joint_inputdep(Y, z, ctx):
    T, k = z.shape
    C, b = ctx['C'], ctx['b']
    eta = z @ C.T + b
    eta_c = np.clip(eta, -_ETA_CLIP, _ETA_CLIP)
    mu = ctx['dt'] * np.exp(eta_c)
    obs = np.sum(Y * (eta_c + ctx['log_dt']) - mu) - ctx['sum_gammaln_y1']
    Qinv, V0inv, mu0 = ctx['Qinv'], ctx['V0inv'], ctx['mu0']
    diff0 = z[0] - mu0
    lp = -0.5 * (k * _TWO_PI_LOG + ctx['logdetV0'] + float(diff0 @ V0inv @ diff0))
    if T > 1:
        R = _residuals_inputdep(z, ctx)
        q = float(np.sum((R @ Qinv) * R))
        lp += -0.5 * ((T - 1) * (k * _TWO_PI_LOG + ctx['logdetQ']) + q)
    return float(obs + lp)


def _grad_hess_inputdep(Y, z, ctx):
    """Gradient and block-tridiagonal Hessian pieces for the time-varying chain.

    Negative-Hessian blocks (same convention as m6_plds / m7_1):
      D[t]   = P_obs[t] (+ A_t^T Qinv A_t for t<T-1) (+ Qinv for t>0) (+ V0inv at t=0)
      E[t]   = -A_t^T Qinv     (couples z[t], z[t+1])
    Reduces EXACTLY to _grad_hess_input when all A_m = 0.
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
        R = _residuals_inputdep(z, ctx)
        RQ = R @ Qinv
        grad[:-1] += np.einsum('tq,tqp->tp', RQ, ctx['At'][:-1], optimize=True)
        grad[1:] -= RQ
    D = P_obs
    if T > 1:
        D[:-1] += ctx['MTQA']
        D[1:] += Qinv[None]
    D[0] += V0inv
    E = ctx['Et'] if T > 1 else np.zeros((0, k, k))
    return grad, D, E


def _laplace_estep_inputdep(Y, U, params, dt, z_init=None, max_newton=50, tol=1e-9):
    """Block-tridiagonal Newton Laplace E-step with time-varying A_t.

    Mirrors _laplace_estep_input line for line; only ctx/grad/hess differ.
    """
    ctx = _make_ctx_inputdep(Y, U, params, dt)
    T, k = Y.shape[0], ctx['k']
    z = np.zeros((T, k)) if z_init is None else _as64(z_init).copy()
    f_cur = _log_joint_inputdep(Y, z, ctx)
    newton_conv = False
    nit = 0
    for nit in range(1, max_newton + 1):
        grad, D, E = _grad_hess_inputdep(Y, z, ctx)
        Ls, Ys, _, _ = _block_factor(D, E, need_inv=False)
        delta = _block_solve(Ls, Ys, E, grad)
        if not np.isfinite(delta).all():
            raise ValueError('Nonfinite Newton step in I4 E-step')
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
                f_cur = _log_joint_inputdep(Y, z, ctx)
                newton_conv = True
                break
            z_try = z + step * delta
            f_try = _log_joint_inputdep(Y, z_try, ctx)
            if f_try >= f_cur + 1e-4 * step * gd or f_try >= f_cur:
                z = z_try
                f_cur = f_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            z = z + step * delta
            f_cur = _log_joint_inputdep(Y, z, ctx)
        if newton_conv:
            break
    grad, D, E = _grad_hess_inputdep(Y, z, ctx)
    Ls, Ys, invS, logdet = _block_factor(D, E, need_inv=True)
    Sigma, cross = _block_cov(invS, Ys)
    logjoint = _log_joint_inputdep(Y, z, ctx)
    ll = logjoint - 0.5 * logdet + 0.5 * T * k * _TWO_PI_LOG
    return {
        'mode': z, 'Sigma': Sigma, 'cross': cross,
        'loglik': float(ll), 'logdet': float(logdet),
        'logjoint': float(logjoint), 'newton_iters': nit,
        'newton_converged': bool(newton_conv),
    }


# ------------------------------------------------------------------ M-step

def _m_step_inputdep(Y, U, est, params, dt, cfg):
    """Augmented ridge regression of z_{t+1} on x_t = [z_t; u_{j1} z_t; ...; u_{jJ} z_t; u_t].

    Theta rows: [A0 | A_{j1} .. A_{jJ} | B].  All interaction moments use the
    exact posterior moments E[z z^T] = Sigma + m m^T and cross covariances;
    inputs are deterministic.  Residual covariance from the same statistics.
    Support-stability enforcement over the fit-window input rows follows the
    regression (documented in the protocol).
    """
    m = est['mode']
    Sig = est['Sigma']
    cross = est['cross']          # cross[t] = Cov(z_t, z_{t+1}) at the mode (k x k)
    T, n = Y.shape
    k = m.shape[1]
    m_u = U.shape[1]
    Am_old = _as64(params['Am'])
    J = np.asarray(params['J'], dtype=int)
    nJ = len(J)
    ridge = float(cfg['ridge'])
    floor = max(ridge, 1e-8)
    U64 = _as64(U)
    Ut = U64[:-1]                                # rows consumed by transitions t -> t+1
    Ezz = Sig + np.einsum('ti,tj->tij', m, m, optimize=True)   # (T,k,k)
    # unweighted transition sums
    Sxx = Ezz[:-1].sum(axis=0)
    Syy = Ezz[1:].sum(axis=0)
    E_xy_sum = cross.sum(axis=0) + m[:-1].T @ m[1:]            # sum_t E[z_t z_{t+1}^T]
    Syx_sum = E_xy_sum.T                                       # sum_t E[z_{t+1} z_t^T]
    # per-channel interaction regressors: w_t^(j) = u_{j,t} z_t
    Wt = []                                        # list of (T-1, k) regressor rows
    for jj in range(nJ):
        uj = U64[:-1, J[jj]][:, None]              # (T-1, 1)
        Wt.append(uj * m[:-1])
    # ---- Gram blocks
    dim = k + nJ * k + m_u
    gram = np.zeros((dim, dim))
    rhs = np.zeros((k, dim))
    # block (z,z)
    gram[:k, :k] = Sxx
    rhs[:, :k] = Syx_sum
    # blocks (z, wj) and (wj, wj'): moments weighted by scalar inputs
    m1 = m[1:]
    for jj in range(nJ):
        uj = U64[:-1, J[jj]]
        c0 = k + jj * k
        # G[z, wj] = sum_t u_j E[z_t z_t^T]
        Gzwj = np.einsum('t,tpq->pq', uj, Ezz[:-1], optimize=True)
        gram[:k, c0:c0 + k] = Gzwj
        gram[c0:c0 + k, :k] = Gzwj.T
        # rhs[:, wj] = sum_t u_j E[z_{t+1} z_t^T];  the mean part already has z_{t+1}
        # in the row index (q) and z_t in the column index (r) -- no transpose -- and the
        # covariance part needs Cov(z_{t+1}, z_t) = cross[t]^T, i.e. element (q,r) = cross[t][r,q].
        Exy_w = np.einsum('t,trp->pr', uj, cross, optimize=True) + (m1 * uj[:, None]).T @ m[:-1]
        rhs[:, c0:c0 + k] = Exy_w
        for jj2 in range(jj, nJ):
            uj2 = U64[:-1, J[jj2]]
            c1 = k + jj2 * k
            Gww = np.einsum('t,tpq->pq', uj * uj2, Ezz[:-1], optimize=True)
            gram[c0:c0 + k, c1:c1 + k] = Gww
            gram[c1:c1 + k, c0:c0 + k] = Gww.T
    # blocks with additive inputs u_t
    Gzu = m[:-1].T @ Ut
    Suu = Ut.T @ Ut
    ca = k + nJ * k
    gram[:k, ca:] = Gzu
    gram[ca:, :k] = Gzu.T
    gram[ca:, ca:] = Suu
    rhs[:, ca:] = m1.T @ Ut                       # sum_t E[z_{t+1}] u_t^T
    for jj in range(nJ):
        uj = U64[:-1, J[jj]]
        c0 = k + jj * k
        Gwu = (m[:-1] * uj[:, None]).T @ Ut        # sum_t u_j E[z_t] u_t^T
        gram[c0:c0 + k, ca:] = Gwu
        gram[ca:, c0:c0 + k] = Gwu.T
    gram_reg = gram + ridge * np.eye(dim)
    Theta = np.linalg.solve(gram_reg, rhs.T).T     # k x dim
    A0 = Theta[:, :k]
    Am_new = np.zeros_like(Am_old)
    for jj in range(nJ):
        Am_new[jj] = Theta[:, k + jj * k:k + (jj + 1) * k]
    B = Theta[:, ca:]
    # support stability over the fit-window input rows
    A0, Am_new, s_shrink, worst_before, worst_after = enforce_support_stability(
        A0, Am_new, J, U64, float(cfg['spectral_cap']))
    # residual covariance: Q = (Syy - 2 sym(Theta rhs^T) + Theta G Theta^T)/(T-1)
    xstat = gram                                   # unregularized sum_t E[x x^T]
    Q_raw = (Syy - rhs @ Theta.T - Theta @ rhs.T + Theta @ xstat @ Theta.T) / float(T - 1)
    Q = _sym_floor(Q_raw, floor)
    mu0 = m[0].copy()
    V0 = _sym_floor(Sig[0], floor)
    C_old = _as64(params['C'])
    b_old = _as64(params['b'])
    C_new, b_new = _update_emission_poisson(
        Y, m, Sig, C_old, b_old, dt,
        inner=int(cfg['m_inner']), tol=float(cfg['m_tol']))
    new_params = {'A': A0, 'Am': Am_new, 'J': J, 'B': B, 'Q': Q,
                  'mu0': mu0, 'V0': V0, 'C': C_new, 'b': b_new}
    # gauge normalization identical to m7_1: z -> s z leaves A(u) invariant
    # (A0, Am unchanged), scales B with s, Q/V0 with s^2, C with 1/s.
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
    new_params['_mstep_diag'] = {
        'am_shrink_factor': float(s_shrink),
        'support_worst_before': float(worst_before),
        'support_worst_after': float(worst_after),
    }
    return new_params


def fit_plds_inputdep(Y, U, k, dt, J, cfg=None, rng_init=None):
    """Laplace-EM fit of the input-dependent-transition PLDS (I4 arm).  Poisson only.

    J: list of input channel indices entering A(u).  Am initialized at zeros so
    the first E-step is exactly the I3 recursion.
    """
    Y = _check_counts(Y)
    T, n = Y.shape
    U = _as64(U)
    _require(U.ndim == 2 and U.shape[0] == T, 'U rows must match Y rows')
    k = int(k)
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
    J = np.asarray(J, dtype=int)
    nJ = len(J)
    m_u = U.shape[1]
    if 'init_params' in cfg_in:
        params = _copy_params(cfg_in['init_params'])
    else:
        method = cfg_in.get('init_method',
                            'jitter' if isinstance(rng_init, np.random.Generator) else 'moment')
        params = initialize(Y, k, dt, method, rng_init)
    params = {key: _as64(val) for key, val in params.items() if key != 'r'}
    params['B'] = np.zeros((k, m_u))
    params['Am'] = np.zeros((nJ, k, k))
    params['J'] = J
    params['A'] = _cap_spectral(params['A'], cfg['spectral_cap'])
    params['Q'] = _sym_floor(params['Q'], max(cfg['ridge'], 1e-10))
    params['V0'] = _sym_floor(params['V0'], max(cfg['ridge'], 1e-10))

    z_warm = None
    ll_prev = None
    converged = False
    em_iter = 0
    est = None
    shrink_log = []
    for it in range(1, cfg['max_iterations'] + 1):
        est = _laplace_estep_inputdep(
            Y, U, params, dt, z_init=z_warm,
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
        params = _m_step_inputdep(Y, U, est, params, dt, cfg)
        shrink_log.append(params.pop('_mstep_diag'))
    return {
        'params': _copy_params(params),
        'fit_loglik_laplace': float(est['loglik']),
        'em_iterations': int(em_iter),
        'converged': bool(converged),
        'z_mean': np.array(est['mode'], dtype=np.float64, copy=True),
        'z_var': np.array(est['Sigma'], dtype=np.float64, copy=True),
        'cross_cov': np.array(est['cross'], dtype=np.float64, copy=True),
        'arm': 'poisson', 'dt': float(dt),
        'mstep_stability_log': shrink_log,
    }


# ------------------------------------------------------------------ filtering

def _filter_history_inputdep(Yhist, Uhist, params, dt, max_newton=25, tol=1e-9,
                             return_series=False):
    """Causal filter with input-dependent transitions.

    After updating with y_t the state propagates m = A_t m + B u_t,
    P = A_t P A_t^T + Q with A_t built from the input row at the start of bin t.
    Mirrors _filter_history_input apart from the time-varying matrix.
    """
    Yh = _check_counts(Yhist)
    T, n = Yh.shape
    U = _as64(Uhist)
    _require(U.shape[0] == T, 'Uhist rows must match Yhist rows')
    A0 = _as64(params['A'])
    Am = _as64(params['Am'])
    J = np.asarray(params['J'], dtype=int)
    B = _as64(params['B'])
    Q = _sym_floor(params['Q'], 1e-12)
    mu0 = _as64(params['mu0'])
    V0 = _sym_floor(params['V0'], 1e-12)
    C = _as64(params['C'])
    b = _as64(params['b'])
    k = A0.shape[0]
    At = interaction_mats(params, U)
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
            At_t = At[t]
            m = At_t @ m_filt + B @ U[t]
            P = _sym_floor(At_t @ P_filt @ At_t.T + Q, 1e-12)
    if return_series:
        return m_filt, P_filt, np.stack(series_m, axis=0), np.stack(series_P, axis=0)
    return m_filt, P_filt


# ------------------------------------------------------------------ prediction

def predictive_pmf_inputdep(m0, P0, u_first, U_roll, params, horizon, n_grid_max, seed, mc_draws):
    """Predictive count pmf sequence for the I4 arm.

    Same contract as predictive_pmf_input; A_t inside the rollout is built from
    the same input rows (u_first for the transition into bin O, then the frozen
    rollout rows), so horizon interactions follow the frozen rollout semantics.
    """
    from experiments.magi_hg_round.m6_plds import _pmf_from_gaussian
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
        At_s = interaction_mats(params, u[None, :])[0]
        m_cur = At_s @ m_cur + B @ u
        P_cur = _sym_floor(At_s @ P_cur @ At_s.T + Q, 1e-12)
        pmfs.append(_pmf_from_gaussian(m_cur, P_cur, C, b, dt, 'poisson', None, N, S, rng))
    return np.stack(pmfs, axis=0)


# ------------------------------------------------------------------ simulation

def simulate_inputdep_plds(params, U, T, dt, seed):
    """Simulate the I4 generative model on z-scored input rows U (T, m_u)."""
    rng = np.random.default_rng(seed)
    B, Q = params['B'], params['Q']
    C, b = params['C'], params['b']
    k = Q.shape[0]
    LQ = np.linalg.cholesky(Q)
    At = interaction_mats(params, U)
    z = np.empty((T, k))
    z[0] = params['mu0'] + np.linalg.cholesky(params['V0']) @ rng.standard_normal(k)
    for t in range(T - 1):
        z[t + 1] = At[t] @ z[t] + B @ U[t] + LQ @ rng.standard_normal(k)
    eta = z @ C.T + b[None, :]
    mu = dt * np.exp(np.clip(eta, -30.0, 30.0))
    Y = rng.poisson(mu).astype(np.int64)
    return Y, z
