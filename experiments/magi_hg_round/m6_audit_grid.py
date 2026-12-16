"""M6-specificity audit: exact grid reference inference for k=1 latent dynamics.

Exact Bayesian filtering/smoothing/prediction on a fixed grid for the scalar
nonlinear model  z' = a z + d tanh(z) + eps,  eps ~ N(0, Q),
emissions Poisson with rate dt*exp(c_i z + b_i) per unit.

Grid machines are inference-reference implementations, not production code.

Performance revision (pre-scoring machine optimization, no semantics change):
  - emission_loglik vectorized over time (single BLAS matmul; was a T-step loop)
  - predictive_count_pmf_exact hoists the horizon-invariant conditional count
    pmf out of the lag loop (it depends only on the rate grid, not the lag)
  - pem_predll_grid: numba core over a precomputed emission table; the table
    and prior are invariant in d and were rebuilt every optimizer evaluation
"""
from __future__ import annotations

import numpy as np

from .m6_plds import _as64

try:
    from numba import njit
    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False

    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (len(a) == 1 and callable(a[0])) else a[0]


def make_grid(zmax=6.0, M=241):
    z = np.linspace(-zmax, zmax, M)
    dz = z[1] - z[0]
    return z, dz


def transition_matrix(a, d, Q, z, dz):
    """T[i, j] = p(z' = z_j | z = z_i) dz, rows normalized."""
    f = a * z + d * np.tanh(z)
    diff = z[None, :] - f[:, None]  # (M, M): z'_j - f(z_i)
    T = np.exp(-0.5 * diff ** 2 / Q) / np.sqrt(2.0 * np.pi * Q) * dz
    T /= T.sum(axis=1, keepdims=True)
    return T


def emission_loglik(Y, C, b, dt, z):
    """log p(Y[t] | z) per unit summed over units -> (T, M) additive table."""
    Y = _as64(Y)
    Tn, n = Y.shape
    M = z.shape[0]
    C1 = np.asarray(C, dtype=np.float64).reshape(n, -1)[:, 0]
    b1 = np.asarray(b, dtype=np.float64).reshape(-1)[:n]
    eta = z[:, None] * C1[None, :] + b1[None, :]  # (M, n)
    lam = dt * np.exp(np.clip(eta, -30, 30))  # (M, n)
    loglam = np.log(np.maximum(lam, 1e-300))
    # sum_i y_i log lam_i - lam_i (constants in y dropped: cancel in normalization)
    return Y @ loglam.T - lam.sum(axis=1)[None, :]


def filter_exact(Y, Tmat, C, b, dt, z, dz, mu0, V0, ll_tab=None):
    """Exact forward filtering.  Returns (zm, zvar, series_posts) with
    series_posts the (T, M) normalized posteriors.  ll_tab may be precomputed
    emission_loglik output."""
    ll = emission_loglik(Y, C, b, dt, z) if ll_tab is None else ll_tab
    Tn = Y.shape[0]
    M = z.shape[0]
    prior0 = np.exp(-0.5 * (z - mu0_scalar(mu0)) ** 2 / v0_scalar(V0)) / np.sqrt(
        2 * np.pi * v0_scalar(V0)) * dz
    prior0 /= prior0.sum()
    posts = np.empty((Tn, M))
    p = prior0.copy()
    for t in range(Tn):
        w = p * np.exp(ll[t] - ll[t].max())
        s = w.sum()
        if s <= 0:
            w = np.full(M, 1.0 / M)
        else:
            w /= s
        posts[t] = w
        if t + 1 < Tn:
            p = w @ Tmat
    zm = posts @ z
    zvar = (posts @ (z ** 2)) - zm ** 2
    return zm, zvar, posts


def mu0_scalar(mu0):
    return float(np.asarray(mu0, dtype=np.float64).reshape(-1)[0])


def v0_scalar(V0):
    return float(np.asarray(V0, dtype=np.float64).reshape(-1)[0])


def posterior_at_origin_dist(post_row):
    return post_row


def predictive_count_pmf_exact(post, Tmat, C, b, dt, z, dz, horizon, n_grid_max):
    """Exact predictive count pmf per horizon bin per unit via transition-matrix
    power iteration of the grid mixture.  Returns (horizon, n, n_grid_max+1).
    Bin n_grid_max is the tail event {N >= n_grid_max} (v3 cap semantics).

    The conditional count pmf given z is horizon-invariant (depends only on the
    rate grid); it is computed once and reused at every lag.
    """
    from scipy.special import gammaln, gammainc
    n = int(np.asarray(C).shape[0])
    M = z.shape[0]
    C1 = np.asarray(C, dtype=np.float64).reshape(n, -1)[:, 0]
    b1 = np.asarray(b, dtype=np.float64).reshape(-1)[:n]
    eta = z[:, None] * C1[None, :] + b1[None, :]  # (M, n)
    lam = dt * np.exp(np.clip(eta, -30, 30))  # (M, n)
    grid = np.arange(n_grid_max + 1)
    loglam = np.log(np.maximum(lam, 1e-300))  # (M, n)
    # conditional count pmf given z: (M, n, K) — invariant across lags
    klogl = (grid[None, None, :] * loglam[:, :, None] - lam[:, :, None]
             - gammaln(grid[None, None, :] + 1.0))
    pmf_z = np.exp(klogl)  # (M, n, K)
    gtail = np.asarray(gammainc(n_grid_max, lam))  # (M, n): P(N >= K | z)
    out = np.zeros((horizon, n, n_grid_max + 1))
    dist = post.copy()
    for h in range(horizon):
        pmf_mix = np.einsum('m,mnk->nk', dist, pmf_z)
        tail = dist @ gtail  # (n,)
        pmf_mix[:, n_grid_max] = tail
        out[h] = pmf_mix
        dist = dist @ Tmat
    return out


def grid_filter_nll_scoring(Yfit, Yev, params, dt, z, dz, Tmat, n_origins=9,
                            horizon=20, n_grid_max=200, spacing=40):
    """Exact-inference replica of m6_3_pem.gate_scoring with grid rollout
    integration.  Returns mean NLL per unit per bin."""
    Tfit = Yfit.shape[0]
    n = Yev.shape[1]
    max_r0 = min(spacing * (n_origins - 1), Yev.shape[0] - horizon)
    hist = np.vstack([Yfit, Yev[:max_r0]]).astype(np.float64)
    zm, zvar, posts = filter_exact(hist, Tmat, params['C'], params['b'], dt, z, dz,
                                   params['mu0'], params['V0'])
    nll = np.zeros(n)
    n_used = 0
    for oi in range(n_origins):
        r0 = oi * spacing
        if r0 + horizon > Yev.shape[0]:
            break
        n_used += 1
        state_idx = Tfit + r0 - 1
        pmf_seq = predictive_count_pmf_exact(posts[state_idx], Tmat, params['C'], params['b'],
                                             dt, z, dz, horizon, n_grid_max)
        for bb in range(horizon):
            obs = Yev[r0 + bb]
            capped = np.minimum(obs, n_grid_max).astype(np.int64)
            nll += -np.log(np.maximum(pmf_seq[bb][np.arange(n), capped], 1e-300))
    return float(nll.sum() / (n * horizon * max(n_used, 1)))


@njit(cache=True)
def _pem_filter_core_numba(ll_tab, Tmat, prior):
    """Causal predictive filtering loop; returns sum of one-step predictive
    log-likelihoods up to constants depending on y only."""
    Tn = ll_tab.shape[0]
    M = prior.shape[0]
    p = prior.copy()
    predll = 0.0
    for t in range(Tn):
        if t > 0:
            p = p @ Tmat
        row = ll_tab[t]
        mx = row[0]
        for j in range(1, M):
            if row[j] > mx:
                mx = row[j]
        s = 0.0
        w = np.empty(M)
        for j in range(M):
            wj = p[j] * np.exp(row[j] - mx)
            w[j] = wj
            s += wj
        if s <= 0.0:
            s = 1e-300
        predll += np.log(s) + mx
        inv = 1.0 / s
        for j in range(M):
            p[j] = w[j] * inv
    return predll


def _pem_filter_core_py(ll_tab, Tmat, prior):
    Tn = ll_tab.shape[0]
    p = prior.copy()
    predll = 0.0
    for t in range(Tn):
        if t > 0:
            p = p @ Tmat
        row = ll_tab[t]
        mx = row.max()
        w = p * np.exp(row - mx)
        s = w.sum()
        if s <= 0.0:
            s = 1e-300
        predll += np.log(s) + mx
        p = w / s
    return predll


def pem_predll_grid(d, base_params, Yfit, dt, z, dz, ridge, ll_tab=None, prior=None):
    """PEM-style predictive log-likelihood objective over the fit window with
    exact grid filtering; returns NEGATIVE (for minimization) plus ridge.
    ll_tab/prior are invariant in d and may be precomputed by the caller."""
    a = float(base_params['A'][0, 0]) if base_params['A'].ndim == 2 else float(base_params['A'])
    Q = float(np.asarray(base_params['Q']).reshape(-1)[0])
    Tmat = transition_matrix(a, float(d), Q, z, dz)
    if ll_tab is None:
        ll_tab = emission_loglik(Yfit, base_params['C'], base_params['b'], dt, z)
    if prior is None:
        mu0 = mu0_scalar(base_params['mu0'])
        V0 = v0_scalar(base_params['V0'])
        prior = np.exp(-0.5 * (z - mu0) ** 2 / V0) / np.sqrt(2 * np.pi * V0) * dz
        prior /= prior.sum()
    core = _pem_filter_core_numba if _HAS_NUMBA else _pem_filter_core_py
    predll = core(np.ascontiguousarray(ll_tab), Tmat, np.ascontiguousarray(prior))
    return -(float(predll) - ridge * float(d) ** 2)
