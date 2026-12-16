"""M6-1A predictive-information-horizon machinery, v3 (audit revision).

New sibling of ``m6_1a_machinery.py`` (v2 chain stays archived untouched).
Identical unchanged parts: H1 causal EWMA, H4 per-unit history GLM
(``fit_poisson_ridge``, ``build_history_features``, ``fit_direct_multistep``,
``direct_multistep_nll``), and the v3 cap semantics Poisson NLL helper.

Audit fixes implemented here:
  * H5N (nested latent+history arm) replaces the v2 legacy H5 arm:
      N_{i,t+h} | z_{t+h} ~ Poisson(dt * exp(c_i.z_{t+h} + b_i + beta_{i,h}.x_t))
    At beta = 0 this is H3's predictive probability law EXACTLY (same
    (A,Q) propagation, same latent-uncertainty MC integration, same draw
    construction/seed consumption -> verified bitwise by the B0 acceptance).
    beta_{i,h} is fitted by ridge Poisson regression on the exact
    expected-complete-data log-likelihood (Laplace/EM-style):
      E_z[ y eta - dt exp(eta) ],  z ~ N(zt, Sigma)
    = y (c_i.zt + b_i + log dt + 0.5 c_i' Sigma c_i + beta.x)
      - exp(c_i.zt + b_i + log dt + 0.5 c_i' Sigma c_i + beta.x)
    where (zt, Sigma) are the h+1-step open-loop predictive moments
    propagated from the pre-origin filter posterior m_{t-1} (process noise Q
    accumulated every step).  The variance correction 0.5 c_i' Sigma c_i is
    therefore a fixed per-row offset fed to the unchanged
    ``fit_poisson_ridge`` (no MC inside fitting).
  * Training alignment: for target bin t+h the predictor state is the filter
    posterior at bin t-1 (which has consumed observations up through t-1,
    strictly before the origin bin t) propagated h+1 steps.  Rows with
    t < lags are excluded for BOTH latent and history features (full causal
    L-lag window y[t-L..t-1] available; the origin+history span is L+1 bins;
    no zero-padded feature rows, no prior-initialized latent rows).
  * Scoring propagation: bin b (0-indexed horizon) uses A^{b+1} m_{origin-1}
    and covariance propagated b+1 steps with Q accumulated, matching H3's
    ``predictive_count_pmf`` loop exactly.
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
# H1: causal EWMA rate predictor (unchanged from v2)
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
# H4: per-unit count-history GLM (unchanged from v2)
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
# direct multistep prediction — H4 (unchanged) and H5N (audit-corrected)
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


def _propagate_gaussian_batch(m: np.ndarray, P: np.ndarray, A: np.ndarray,
                              Q: np.ndarray, steps: int):
    """Vectorized mirror of m6_plds._propagate_gaussian over a batch of rows.

    m: (R,k), P: (R,k,k).  Each step: P <- sym(A P A' + Q), m <- A m
    (exact same order as _propagate_gaussian: covariance first, Q accumulated
    every step).  Final covariance symmetrized and floored exactly like
    _propagate_gaussian when needed.
    """
    m_cur = _as64(m).copy()
    P_cur = np.array(P, dtype=np.float64, copy=True)
    for _ in range(int(steps)):
        P_cur = 0.5 * (A @ P_cur @ A.T + Q + np.swapaxes(A @ P_cur @ A.T + Q, -1, -2))
        m_cur = m_cur @ A.T
    try:
        np.linalg.cholesky(P_cur)
    except np.linalg.LinAlgError:
        P_cur = np.stack([m6_plds._sym_floor(P_cur[r], 1e-12)
                          for r in range(P_cur.shape[0])], axis=0)
    return m_cur, P_cur


def fit_h5n_direct(fit_counts: np.ndarray, params: dict, dt: float, lags: int,
                   horizon: int) -> dict:
    """H5N nested arm: per unit i and lag h, ridge-Poisson regression of
    y_i(t+h) on x_i(t) with fixed variance-corrected latent offset:

        offset_{r,i} = C_i . zhat_{r} + 0.5 C_i' Sigma_r C_i + b_i + log(dt)

    where (zhat_r, Sigma_r) are the (h+1)-step open-loop predictive moments
    propagated from the pre-origin filter posterior m_{t-1} (filter consumed
    observations through bin t-1, strictly before the origin bin t; process
    noise Q accrued every step).  Rows used: origins t >= lags with target
    t+h < T_fit (full L-lag causal history window available for both the
    history features and the latent filter state; excludes zero-padded early
    rows and any prior-initialized latent state).

    Ridge penalty 1.0 on beta, no intercept (frozen PLDS b_i is in the offset).
    """
    Y = _as64(fit_counts)
    T, n = Y.shape
    arm = 'nb' if 'r' in params else 'poisson'
    _, _, sm, sP = m6_plds._filter_history(Y, params, arm, dt, return_series=True)
    A = _as64(params['A'])
    Q = m6_plds._sym_floor(params['Q'], 1e-12)
    C = _as64(params['C'])
    b = _as64(params['b'])
    X = build_history_features(Y, lags)
    logdt = np.log(dt)
    W = np.zeros((horizon, n, lags))
    conv = np.zeros((horizon, n), dtype=bool)
    min_origin = int(lags)
    for h in range(horizon):
        rows = np.arange(min_origin, T - h)
        tgt = Y[rows + h]
        Xr = X[rows]
        # pre-origin filter posterior at bin t-1, propagated (h+1) steps
        m_prev = sm[rows - 1]
        P_prev = sP[rows - 1]
        m_pred, P_pred = _propagate_gaussian_batch(m_prev, P_prev, A, Q, h + 1)
        eta_lat = m_pred @ C.T + b[None, :]                       # (R, n)
        var_corr = 0.5 * np.einsum('ik,rkl,il->ri', C, P_pred, C)  # (R, n)
        offset = eta_lat + var_corr + logdt
        for i in range(n):
            _, wi, ci = fit_poisson_ridge(Xr[:, i, :], tgt[:, i], GLM_RIDGE,
                                          fit_intercept=False,
                                          offset=offset[:, i])
            W[h, i], conv[h, i] = wi, ci
    return {"W": W, "converged": conv, "lags": lags, "horizon": horizon,
            "min_origin": min_origin, "first_row_count": int(T - min_origin - (horizon - 1))}


def h5n_predictive_pmf(params: dict, W_h: np.ndarray, m_origin: np.ndarray,
                       P_origin: np.ndarray, x_origin: np.ndarray, dt: float,
                       horizon: int, n_grid_max: int, seed, mc_draws: int) -> np.ndarray:
    """H5N predictive count pmf per horizon bin and unit, MC latent mixture.

    Mirrors m6_plds.predictive_count_pmf's propagation and draw construction
    EXACTLY (same _propagate_gaussian step, same _sym/cholesky fallback, same
    rng = _make_rng(seed), same sequential standard_normal consumption, same
    _mixture_pmf call).  Each draw's linear predictor is shifted by the fixed
    per-unit history term beta_{i,h} . x_origin.  With W_h = 0 the returned
    pmf is bitwise identical to H3's predictive_count_pmf for the same seed.

    Returns (horizon, n_units, n_grid_max + 1).
    """
    A = _as64(params['A'])
    Q = m6_plds._sym_floor(params['Q'], 1e-12)
    C = _as64(params['C'])
    b = _as64(params['b'])
    N = int(n_grid_max)
    S = int(mc_draws)
    hh = int(horizon)
    W_h = _as64(W_h)
    x_origin = _as64(x_origin)
    rng = m6_plds._make_rng(seed)
    m_cur = _as64(m_origin).copy()
    P_cur = m6_plds._sym_floor(_as64(P_origin), 1e-12)
    pmfs = []
    for b_idx in range(hh):
        m_cur, P_cur = m6_plds._propagate_gaussian(m_cur, P_cur, A, Q, 1)
        P_ = m6_plds._sym(np.asarray(P_cur, dtype=np.float64))
        try:
            L = np.linalg.cholesky(P_)
        except np.linalg.LinAlgError:
            P_ = m6_plds._sym_floor(P_, 1e-12)
            L = np.linalg.cholesky(P_)
        z_draw = m_cur[None, :] + rng.standard_normal((S, m_cur.shape[0])) @ L.T
        eta = z_draw @ C.T + b[None, :]
        beta_x = np.einsum('nl,nl->n', x_origin, W_h[b_idx])
        eta = eta + beta_x[None, :]
        lam = dt * m6_plds._safe_exp(eta)
        pmfs.append(m6_plds._mixture_pmf(lam, None, N, 'poisson', S))
    return np.stack(pmfs, axis=0)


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


def _poisson_nll_capped(mu: np.ndarray, capped_obs: np.ndarray, n_grid_max: int) -> np.ndarray:
    """Poisson NLL under v3 cap semantics: final lattice bin = tail event."""
    from scipy.special import gammainc
    mu = np.maximum(mu, 1e-12)
    pmf = np.exp(capped_obs * np.log(mu) - mu - gammaln(capped_obs + 1.0))
    edge = capped_obs == n_grid_max
    if np.any(edge):
        pmf = np.where(edge, gammainc(n_grid_max, mu), pmf)
    return -np.log(np.maximum(pmf, 1e-300))


# --------------------------------------------------------------------------
# B0 acceptance: beta=0 bitwise reduction of H5N to H3
# --------------------------------------------------------------------------

def accept_h5n_beta0_bitwise(params: dict, m_origin: np.ndarray, P_origin: np.ndarray,
                             x_origin: np.ndarray, dt: float, horizon: int,
                             n_grid_max: int, seed, mc_draws: int) -> dict:
    """Force beta=0 and verify H5N pmf is bitwise equal to H3's pmf.

    H3 is produced by the unchanged frozen m6_plds.predictive_count_pmf with
    the same origin state, seed and draw count; H5N with W_h = zeros uses
    h5n_predictive_pmf.  Returns exact-equality evidence.
    """
    res_h3 = m6_plds.predictive_count_pmf(
        {"params": params, "z_mean": m_origin[None, :], "z_var": P_origin[None, :, :],
         "arm": "poisson", "dt": dt},
        None, horizon, n_grid_max, seed, mc_draws)
    W_zero = np.zeros((horizon, x_origin.shape[0], x_origin.shape[1]))
    res_h5n = h5n_predictive_pmf(params, W_zero, m_origin, P_origin, x_origin,
                                 dt, horizon, n_grid_max, seed, mc_draws)
    eq = bool(np.array_equal(res_h3, res_h5n))
    maxdiff = float(np.max(np.abs(res_h3 - res_h5n)))
    return {"bitwise_equal": eq, "max_abs_diff": maxdiff,
            "shape": list(res_h3.shape), "seed": int(seed) if np.isscalar(seed) else seed}
