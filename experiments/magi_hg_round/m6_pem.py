"""PEM (prediction-error-method) estimation of nonlinear latent dynamics.

M6-3 machinery: the nonlinear transition f(z) = A z + D tanh(z) is estimated
by maximizing the causal filtering predictive likelihood — the sum over bins
of Laplace-approximated log p(y_t | y_{<t}) — rather than by posterior path
inference. Filtering is a strictly causal pass; it cannot see future counts,
so the posterior-smoothing artifacts that terminated M6-2 are absent by
construction.

Prediction step: unscented propagation of the filtered Gaussian through the
nonlinear transition (alpha=1, beta=2, kappa=1). Update step: per-bin Laplace
correction identical to the linear machine's _filter_history. At exactly-zero
D the prediction reduces to linear propagation and every state is bit-
identical to the linear filter (the fast path reproduces its arithmetic).
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from . import m6_plds as lin
from .m6_plds import _as64, _sym_floor, _safe_exp, _require, _ETA_CLIP

UKF_ALPHA = 1.0
UKF_BETA = 2.0
UKF_KAPPA = 1.0


def ukf_weights(dim):
    lam = UKF_ALPHA ** 2 * (dim + UKF_KAPPA) - dim
    c = dim + lam
    wm = np.full(2 * dim + 1, 1.0 / (2.0 * c))
    wc = wm.copy()
    wm[0] = lam / c
    wc[0] = lam / c + (1.0 - UKF_ALPHA ** 2 + UKF_BETA)
    return wm, wc, c


def unscented_predict(m, P, A, D, Q):
    """Sigma-point propagation of N(m,P) through z' = A z + D tanh(z) + w."""
    k = m.shape[0]
    wm, wc, c = ukf_weights(k)
    Pf = _sym_floor(P, 1e-12)
    try:
        L = np.linalg.cholesky(c * Pf)
    except np.linalg.LinAlgError:
        L = np.linalg.cholesky(c * _sym_floor(P, 1e-9))
    pts = np.empty((2 * k + 1, k))
    pts[0] = m
    pts[1:k + 1] = m[None, :] + L.T
    pts[k + 1:] = m[None, :] - L.T
    fpts = pts @ A.T + np.tanh(pts) @ D.T
    mp = wm @ fpts
    dev = fpts - mp[None, :]
    Pp = np.einsum('s,si,sj->ij', wc, dev, dev, optimize=True) + Q
    return mp, _sym_floor(Pp, 1e-12)


def filter_history_nl(Yhist, params, dt, max_newton=25, tol=1e-9,
                      return_series=False, return_pred_ll=False):
    """Causal nonlinear filter; replicates the linear machine bit-for-bit at D=0.

    Returns (m_filt, P_filt[, series]) like the linear _filter_history.
    With return_pred_ll=True additionally returns the per-bin Laplace
    predictive log-likelihood array used as the PEM objective components.
    """
    Yh = lin._check_counts(Yhist)
    T, n = Yh.shape
    A = _as64(params['A'])
    D = _as64(params['D'])
    Q = _sym_floor(params['Q'], 1e-12)
    mu0 = _as64(params['mu0'])
    V0 = _sym_floor(params['V0'], 1e-12)
    C = _as64(params['C'])
    b = _as64(params['b'])
    k = A.shape[0]
    linear_path = bool(np.array_equal(D, np.zeros_like(D)))
    m = mu0.copy()
    P = V0.copy()
    series_m = [] if return_series else None
    series_P = [] if return_series else None
    pred_ll = np.zeros(T) if return_pred_ll else None
    for t in range(T):
        y = Yh[t]
        P_pre = _sym_floor(P, 1e-12)
        Pinv = np.linalg.solve(P_pre, np.eye(k))
        sign, logdetP = np.linalg.slogdet(P_pre)
        z = m.copy()
        for _ in range(max_newton):
            eta = C @ z + b
            mu = dt * _safe_exp(eta)
            rob = y - mu
            w = mu
            grad = C.T @ rob - Pinv @ (z - m)
            Dh = Pinv + (C.T * w[None, :]) @ C
            delta = np.linalg.solve(Dh, grad)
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
        eta_c = np.clip(eta, -_ETA_CLIP, _ETA_CLIP)
        mu = dt * _safe_exp(eta)
        w = mu
        Dh = Pinv + (C.T * w[None, :]) @ C
        P_filt = _sym_floor(np.linalg.solve(Dh, np.eye(k)), 1e-12)
        m_filt = z.copy()
        if return_pred_ll:
            # Laplace approximation of log p(y_t | y_<t): full Poisson ll at the
            # corrected mode + Gaussian prior penalties + normalization constants.
            ll_y = float(np.sum(y * (eta_c + np.log(dt)) - mu - gammaln(y + 1.0)))
            d = z - m
            sign2, logdetD = np.linalg.slogdet(Dh)
            pred_ll[t] = (ll_y - 0.5 * float(d @ Pinv @ d)
                          - 0.5 * logdetP - 0.5 * logdetD)
        if return_series:
            series_m.append(m_filt.copy())
            series_P.append(P_filt.copy())
        if t < T - 1:
            if linear_path:
                m = A @ m_filt
                P = _sym_floor(A @ P_filt @ A.T + Q, 1e-12)
            else:
                m, P = unscented_predict(m_filt, P_filt, A, D, Q)
    out = [m_filt, P_filt]
    if return_series:
        out += [np.stack(series_m, axis=0), np.stack(series_P, axis=0)]
    if return_pred_ll:
        out.append(pred_ll)
    return tuple(out) if len(out) > 2 else (out[0], out[1])


def pem_objective(Dvec, base_params, Yfit, dt, ridge_d, shape):
    """Negative PEM objective: -(sum of causal predictive ll - ridge||D||^2)."""
    D = Dvec.reshape(shape)
    params = dict(base_params)
    params['D'] = D
    _, _, pll = filter_history_nl(Yfit, params, dt, return_pred_ll=True)
    return -float(pll.sum() - ridge_d * float(np.sum(Dvec * Dvec)))


def fit_pem_nl(base_params, Yfit, dt, ridge_d, maxiter=200, ftol=1e-9, gtol=1e-5):
    """L-BFGS-B optimization of D over the causal predictive likelihood.

    base_params: converged linear-fit params (A,Q,C,b,mu0,V0 frozen).
    Returns dict with D, objective value, optimizer diagnostics.
    """
    from scipy.optimize import minimize
    from . import m6_pem_fast
    k = base_params['A'].shape[0]
    x0 = np.zeros(k * k)
    shape = (k, k)
    # fast numba objective inside the optimizer loop; the archived final value
    # is re-evaluated below on the exact numpy reference path.
    def fun(x):
        pll = m6_pem_fast.pem_predll_fast(x, base_params, Yfit, dt, shape)
        return -(pll - ridge_d * float(np.sum(x * x)))
    res = minimize(fun, x0, method='L-BFGS-B',
                   options={'maxiter': int(maxiter), 'ftol': float(ftol), 'gtol': float(gtol),
                            'maxfun': int(30 * maxiter), 'eps': 1e-6})
    D = res.x.reshape(shape)
    params = dict(base_params)
    params['D'] = D
    _, _, pll = filter_history_nl(Yfit, params, dt, return_pred_ll=True)
    return {'D': D, 'pem_loglik': float(pll.sum()), 'negobjective': float(res.fun),
            'nfev': int(res.nfev), 'nit': int(res.nit), 'converged': bool(res.status == 0),
            'message': str(res.message)}


def predictive_count_pmf_nl(params, m0, P0, horizon, n_grid_max, seed, mc_draws, dt):
    """Nonlinear-dynamics open-loop predictive count pmf sequence.

    Replicates the linear predictive_count_pmf structure exactly, with the
    per-step Gaussian propagation replaced by unscented propagation through
    f(z) = A z + D tanh(z). At D=0 the propagation is bit-identical to the
    linear machine's (fast path), hence the whole pmf sequence is.
    """
    arm = 'poisson'
    A = _as64(params['A'])
    D = _as64(params['D'])
    Q = _sym_floor(params['Q'], 1e-12)
    C = _as64(params['C'])
    b = _as64(params['b'])
    k = A.shape[0]
    n = C.shape[0]
    N = int(n_grid_max)
    S = int(mc_draws)
    rng = lin._make_rng(seed)
    linear_path = bool(np.array_equal(D, np.zeros_like(D)))
    pmfs = []
    m_cur, P_cur = _as64(m0).copy(), _sym_floor(P0, 1e-12)
    for _ in range(int(horizon)):
        if linear_path:
            m_cur = A @ m_cur
            P_cur = _sym_floor(A @ P_cur @ A.T + Q, 1e-12)
        else:
            m_cur, P_cur = unscented_predict(m_cur, P_cur, A, D, Q)
        pmfs.append(lin._pmf_from_gaussian(m_cur, P_cur, C, b, dt, arm, None, N, S, rng))
    return np.stack(pmfs, axis=0)
