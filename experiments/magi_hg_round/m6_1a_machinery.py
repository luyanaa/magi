"""M6-1A predictive-information-horizon machinery.

Comparator arms (causal EWMA, per-unit history GLM, PLDS+history) and
multi-horizon / per-lag scoring, all sharing the frozen v3/M6-1 integration
discipline (n_grid cap, mc_draws=256, paired per-origin seeds).  Frozen PLDS
fits are never re-estimated; H5 adds per-unit count-history offsets fitted
afterwards (disclosed two-stage approximation).
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from . import m6_plds

_ETA_CLIP = 30.0
HALFLIFE_GRID_MS = (100.0, 250.0, 500.0, 1000.0, 2000.0)
GLM_RIDGE = 1.0


def _as64(a):
    return np.asarray(a, dtype=np.float64)


# --------------------------------------------------------------------------
# H1: causal EWMA rate predictor
# --------------------------------------------------------------------------

def ewma_select_halflife(fit_counts: np.ndarray, dt: float) -> dict:
    """Select per-unit EWMA half-life on the fit split by one-step predictive LL.

    Frozen grid HALFLIFE_GRID_MS.  Returns dict with per-unit half-life (s),
    alpha, and the fit-window mean rate mubar (counts per bin units).
    """
    Y = _as64(fit_counts)
    T, n = Y.shape
    mubar = Y.mean(axis=0)
    best_ll = np.full(n, -np.inf)
    best_alpha = np.zeros(n)
    best_hl = np.zeros(n)
    for hl_ms in HALFLIFE_GRID_MS:
        hl_bins = (hl_ms / 1000.0) / dt
        alpha = 1.0 - 0.5 ** (1.0 / hl_bins)
        ll = np.zeros(n)
        for i in range(n):
            s = mubar[i]
            for t in range(1, T):
                s = alpha * Y[t - 1, i] + (1.0 - alpha) * s  # s(t-1): counts through bin t-1
                pred = mubar[i] + (s - mubar[i]) * (1.0 - alpha)
                mu = max(pred, 1e-12)  # counts-per-bin units throughout: mu IS pred
                ll[i] += Y[t, i] * np.log(mu) - mu - gammaln(Y[t, i] + 1.0)
        better = ll > best_ll
        best_ll = np.where(better, ll, best_ll)
        best_alpha = np.where(better, alpha, best_alpha)
        best_hl = np.where(better, hl_ms / 1000.0, best_hl)
    return {"halflife_s": best_hl, "alpha": best_alpha, "mubar": mubar, "fit_ll": best_ll}


def ewma_states(counts: np.ndarray, alpha: np.ndarray, mubar: np.ndarray) -> np.ndarray:
    """Causal EWMA state series: S[t] uses counts up to and including bin t."""
    Y = _as64(counts)
    T, n = Y.shape
    S = np.empty((T, n))
    s = mubar.copy()
    for t in range(T):
        s = alpha * Y[t] + (1.0 - alpha) * s
        S[t] = s
    return S


def ewma_predict_nll(s_origin: np.ndarray, alpha: np.ndarray, mubar: np.ndarray,
                     obs_rows: np.ndarray, dt: float, n_grid_max: int) -> np.ndarray:
    """Exact Poisson predictive NLL per unit per lag.

    s_origin: EWMA state at the origin index (counts through origin-1 consumed).
    obs_rows: (horizon, n) observed counts starting AT the origin bin.
    Returns (horizon, n) NLL (positive).  Exact integration, no MC.
    """
    horizon, n = obs_rows.shape
    out = np.zeros((horizon, n))
    for h in range(horizon):
        pred = mubar + (s_origin - mubar) * (1.0 - alpha) ** (h + 1)
        mu = pred  # counts-per-bin units: mu IS the predicted bin count
        capped = np.minimum(obs_rows[h], n_grid_max)
        pmf_edge = mu ** capped * np.exp(-mu) / np.exp(gammaln(capped + 1.0))
        # tail-event cap semantics: final lattice bin is P(N >= n_grid_max)
        edge = capped == n_grid_max
        if np.any(edge):
            from scipy.special import gammainc
            pmf_edge = np.where(edge, gammainc(n_grid_max, mu), pmf_edge)
        out[h] = -np.log(np.maximum(pmf_edge, 1e-300))
    return out


# --------------------------------------------------------------------------
# H4: per-unit count-history GLM
# --------------------------------------------------------------------------

def build_history_features(counts: np.ndarray, lags: int) -> np.ndarray:
    """X[t, i, l] = log1p(y_i(t - (l+1))) with zero padding before the panel start."""
    Y = _as64(counts)
    T, n = Y.shape
    X = np.zeros((T, n, lags))
    for l in range(lags):
        shift = l + 1
        X[shift:, :, l] = np.log1p(Y[:-shift])
    return X


def fit_poisson_ridge(X2d: np.ndarray, y: np.ndarray, ridge: float,
                      fit_intercept: bool = True, offset: np.ndarray | None = None,
                      maxiter: int = 100) -> tuple:
    """Ridge-penalized Poisson regression (log link) via Newton.

    X2d (T,p) design WITHOUT intercept column; intercept appended internally
    when fit_intercept.  offset: added to linear predictor (fixed).  Ridge
    excludes intercept.  Returns (intercept, coef, converged); intercept 0.0
    when not fitted.
    """
    T, p = X2d.shape
    Xa = np.column_stack([np.ones(T), X2d]) if fit_intercept else X2d.copy()
    ncol = p + 1 if fit_intercept else p
    beta = np.zeros(ncol)
    if offset is None:
        offset = np.zeros(T)
    pen = np.ones(ncol) * ridge
    if fit_intercept:
        pen[0] = 0.0
    converged = False
    for _ in range(maxiter):
        eta = Xa @ beta + offset
        eta = np.clip(eta, -_ETA_CLIP, _ETA_CLIP)
        mu = np.exp(eta)
        g = Xa.T @ (y - mu) - pen * beta
        w = mu
        H = (Xa.T * w[None, :]) @ Xa + np.diag(pen)
        try:
            delta = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(H, g, rcond=None)[0]
        step = 1.0
        f0 = float(np.sum(y * np.clip(Xa @ beta + offset, -_ETA_CLIP, _ETA_CLIP)
                            - np.exp(np.clip(Xa @ beta + offset, -_ETA_CLIP, _ETA_CLIP)))
                   - 0.5 * np.sum(pen * beta * beta))
        for _ls in range(30):
            bn = beta + step * delta
            eta_n = np.clip(Xa @ bn + offset, -_ETA_CLIP, _ETA_CLIP)
            f1 = float(np.sum(y * eta_n - np.exp(eta_n)) - 0.5 * np.sum(pen * bn * bn))
            if f1 >= f0:
                beta = bn
                break
            step *= 0.5
        else:
            beta = beta + delta
        if float(np.max(np.abs(step * delta))) < 1e-9:
            converged = True
            break
    if fit_intercept:
        return float(beta[0]), beta[1:], converged
    return 0.0, beta, converged



# --------------------------------------------------------------------------
# direct multistep prediction (H4, H5) — no rollout, exact Poisson scoring
# --------------------------------------------------------------------------

def fit_direct_multistep(fit_counts: np.ndarray, dt: float, lags: int,
                         horizon: int) -> dict:
    """H4 arm: per unit, per prediction offset h in 0..horizon-1, ridge-Poisson
    regression of y_i(t+h) on history features x(t) = log1p(y_i(t-1..t-L)).
    Fit rows restricted to the fit window (target t+h < T_fit).
    Returns a (H,n), W (H,n,lags).
    """
    Y = _as64(fit_counts)
    T, n = Y.shape
    X = build_history_features(Y, lags)  # X[t] uses counts strictly before t
    logdt = np.log(dt)
    a = np.zeros((horizon, n))
    W = np.zeros((horizon, n, lags))
    conv = np.zeros((horizon, n), dtype=bool)
    for h in range(horizon):
        rows = np.arange(0, T - h)
        tgt = Y[rows + h]
        Xr = X[rows]
        for i in range(n):
            ai, wi, ci = fit_poisson_ridge(Xr[:, i, :], tgt[:, i], GLM_RIDGE,
                                           fit_intercept=True,
                                           offset=np.full(len(rows), logdt))
            a[h, i], W[h, i], conv[h, i] = ai, wi, ci
    return {"a": a, "W": W, "converged": conv, "lags": lags, "horizon": horizon}


def fit_h5_direct(fit_counts: np.ndarray, params: dict, dt: float, lags: int,
                  horizon: int) -> dict:
    """H5 arm: per unit, per offset h, coefficients-only ridge-Poisson regression
    of y_i(t+h) on x(t) with fixed offset C_i.(A^h m_t) + b_i + log dt, where
    m_t is the plain PLDS filter posterior over the fit window."""
    Y = _as64(fit_counts)
    T, n = Y.shape
    arm = 'nb' if 'r' in params else 'poisson'
    _, _, sm, sP = m6_plds._filter_history(Y, params, arm, dt, return_series=True)
    A = _as64(params['A'])
    C = _as64(params['C'])
    b = _as64(params['b'])
    X = build_history_features(Y, lags)
    logdt = np.log(dt)
    # precompute A^h m_t for all rows and needed h
    W = np.zeros((horizon, n, lags))
    conv = np.zeros((horizon, n), dtype=bool)
    Ah = np.eye(A.shape[0])
    for h in range(horizon):
        rows = np.arange(0, T - h)
        tgt = Y[rows + h]
        Xr = X[rows]
        mroll = sm[rows] @ Ah.T  # (len(rows), k): A^h m_t
        for i in range(n):
            off = mroll @ C[i] + b[i] + logdt
            ai, wi, ci = fit_poisson_ridge(Xr[:, i, :], tgt[:, i], GLM_RIDGE,
                                           fit_intercept=False, offset=off)
            W[h, i], conv[h, i] = wi, ci
        Ah = Ah @ A
    return {"W": W, "converged": conv, "lags": lags, "horizon": horizon}


def direct_multistep_nll(a_h: np.ndarray, W_h: np.ndarray, x_origin: np.ndarray,
                         obs_rows: np.ndarray, dt: float, n_grid_max: int) -> np.ndarray:
    """H4 exact per-lag NLL.  a_h/W_h: (H,n)/(H,n,lags); x_origin: (n,lags)
    history features at the origin (counts strictly before origin);
    obs_rows: (H,n).  Returns (H,n) exact Poisson NLL with v3 cap semantics."""
    H, n = obs_rows.shape
    out = np.zeros((H, n))
    capped = np.minimum(obs_rows, n_grid_max)
    for h in range(H):
        eta = a_h[h] + np.einsum('nl,nl->n', x_origin, W_h[h])  # (n,)
        mu = dt * np.exp(np.clip(eta, -_ETA_CLIP, _ETA_CLIP))
        out[h] = _poisson_nll_capped(mu, capped[h], n_grid_max)
    return out


def h5_direct_nll(params: dict, W_h: np.ndarray, m_origin: np.ndarray,
                  x_origin: np.ndarray, obs_rows: np.ndarray, dt: float,
                  n_grid_max: int) -> np.ndarray:
    """H5 exact per-lag NLL: mu = dt*exp(C.(A^h m_origin) + b + w_h . x_origin)."""
    A = _as64(params['A'])
    C = _as64(params['C'])
    b = _as64(params['b'])
    H, n = obs_rows.shape
    out = np.zeros((H, n))
    capped = np.minimum(obs_rows, n_grid_max)
    Ah = np.eye(A.shape[0])
    mrol = m_origin.copy()
    for h in range(H):
        eta_lat = C @ mrol + b  # (n,)
        eta = eta_lat + np.einsum('nl,nl->n', x_origin, W_h[h])
        mu = dt * np.exp(np.clip(eta, -_ETA_CLIP, _ETA_CLIP))
        out[h] = _poisson_nll_capped(mu, capped[h], n_grid_max)
        mrol = A @ mrol
    return out


def _poisson_nll_capped(mu: np.ndarray, capped_obs: np.ndarray, n_grid_max: int) -> np.ndarray:
    """Poisson NLL under v3 cap semantics: final lattice bin = tail event."""
    from scipy.special import gammainc
    mu = np.maximum(mu, 1e-12)
    pmf = np.exp(capped_obs * np.log(mu) - mu - gammaln(capped_obs + 1.0))
    edge = capped_obs == n_grid_max
    if np.any(edge):
        pmf = np.where(edge, gammainc(n_grid_max, mu), pmf)
    return -np.log(np.maximum(pmf, 1e-300))
