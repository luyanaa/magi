"""M6-0 Poisson/Negative-Binomial linear dynamical system (PLDS) by Laplace-EM.

Model
-----
Latent state z_t in R^k, t=0..T-1:
    z_0 ~ N(mu0, V0);
    z_{t+1} = A z_t + w_t,   w_t ~ N(0, Q),   t=0..T-2.
Observations y[t] in Z_{>=0}^n (counts in bins of width dt):
    Poisson arm: y_{i,t} | z_t ~ Poisson(dt * exp((C z_t + b)_i));
    NB arm:      y_{i,t} | z_t ~ NegBin(mean = dt*exp((C z_t + b)_i),
                                        dispersion r_i),
                 variance = mu + mu^2/r_i, success p = r/(r+mu),
                 log pmf = lgamma(y+r)-lgamma(r)-lgamma(y+1)
                           + r*log(r/(r+mu)) + y*log(mu/(r+mu)).
Parameters: A (k,k), Q (k,k), mu0 (k,), V0 (k,k), C (n,k), b (n,), and
r (n,) for the NB arm only.  All computations are float64 and deterministic
given the supplied seeds.

Exact Laplace-EM approximations (frozen-protocol text)
------------------------------------------------------
E-step (Laplace): The joint posterior log density
    log p(Y,z) = sum_t log p(y_t|z_t) + log N(z_0; mu0, V0)
                 + sum_{t=0}^{T-2} log N(z_{t+1}; A z_t, Q)
is strictly concave in the stacked z.  Its mode z* is found by damped Newton
with exact analytic gradient and Hessian (block-tridiagonal precision
Lambda = -Hessian at z*, diagonal k x k blocks D_t, upper off-diagonal blocks
E_t = -A^T Q^{-1}).  The linear system and the determinant are solved by a
symmetric block LDL^T / Thomas factorization of Lambda.  Posterior means are
the Laplace mode, m_t = z*_t.  Marginal posterior covariance blocks Sigma_t =
Cov(z_t,z_t) and lag-one cross-covariance blocks Cov(z_t,z_{t+1}) are computed
exactly from the block-tridiagonal precision by backward recursion:
    Sigma_{T-1} = S_{T-1}^{-1},
    Sigma_t = S_t^{-1} + Y_t Sigma_{t+1} Y_t^T,
    Cov(z_t,z_{t+1}) = -Y_t Sigma_{t+1},
where S_t are the block Schur complements and Y_t = S_t^{-1} E_t.  The
Laplace-approximated marginal log likelihood is
    log p(Y) ~= log p(Y,z*) - 0.5*logdet(Lambda) + 0.5*T*k*log(2*pi).
Linear predictors are clipped to [-40, 40] before exponentiation solely as an
overflow guard; this is inactive on realistic firing rates and is applied
consistently in the log density and its derivatives.

M-step linear-Gaussian parameters: standard EM sufficient statistics using
E[z_t z_t^T] = Sigma_t + m_t m_t^T and E[z_t z_{t+1}^T] = Cov(z_t,z_{t+1}) +
m_t m_{t+1}^T:
    mu0 = m_0,  V0 = Sigma_0,
    A = Syx (Sxx + ridge I)^{-1},  Q = mean residual covariance,
with ridge added on the diagonal of Sxx, covariance eigenvalue floor = max(ridge, 1e-8)
(and ridge added to the covariance by the floor), and spectral norm of A
capped at cfg['spectral_cap'] (default 0.995) for numerical stability.

M-step Poisson C,b (per-unit Newton, unit i independent): maximize
    sum_t [ y_{i,t} (c_i^T m_t + b_i)
            - dt * exp(c_i^T m_t + b_i + 0.5 c_i^T Sigma_t c_i) ]
using the lognormal moment E[exp(v)] = exp(m + s/2) for Gaussian z_t.  The
exact Newton Hessian of this objective is used; line search keeps the
objective non-decreasing.

M-step linear-Gaussian gauge normalization: after each M-step the exact
reparameterization z -> s z, mu0 -> s mu0, Q -> s^2 Q, V0 -> s^2 V0,
C -> C/s, b -> b, A -> A (with s chosen so the mean latent posterior second
moment per dimension is 1) is applied.  It leaves the observation distribution,
the latent process distribution and the Laplace log likelihood exactly
invariant (verified to floating roundoff) while removing drift along the flat
latent-scale direction.

M-step NB C,b (per-unit Newton): the NB expected complete-data log likelihood
uses the same lognormal moment approximation as the Poisson arm for the
dispersion-dependent term: E[log mu_t] = c_i^T m_t + b_i + log(dt) is exact
(log mu is linear in z_t), while E[log(r_i + mu_{i,t})] is approximated by the
plug-in log(r_i + E[mu_{i,t}]) with E[mu_{i,t}] =
dt*exp(c_i^T m_t + b_i + 0.5 c_i^T Sigma_t c_i) (no further expectation over z
is computed, and the Gaussian posterior variance enters through the same
lognormal moment as the Poisson arm).  Each unit maximizes
    sum_t [ y_{i,t} (c_i^T m_t + b_i)
            - (y_{i,t} + r_i) log(r_i + dt*exp(c_i^T m_t + b_i
                                              + 0.5 c_i^T Sigma_t c_i)) ]
plus terms independent of (c_i,b_i) by Newton with the exact Hessian of this
objective and line search.
The dispersion r_i is updated per unit by safeguarded scalar Newton on
    sum_t [ lgamma(y+r) - lgamma(r) + r log r
            - (y+r) log(r + lambda_t) ],
where lambda_t = dt*exp(c_i^T m_t + b_i + 0.5 c_i^T Sigma_t c_i) is the same
lognormal expected rate, with bounds [r_min, r_max] (defaults 1e-2, 1e3) and
objective-monotone backtracking when the local second derivative is non-negative.

Predictive count pmf: if a history array is supplied, a causal Laplace
(extended-information) filter runs forward over that history using the fitted
parameters and returns the filtered Gaussian posterior at the last history
time; if history is None, the terminal fitted posterior stored in result is
used.  The latent state is propagated `horizon` steps by the Gaussian linear
dynamics (for horizon=1: m = A m_f, P = A P_f A^T + Q), S=mc_draws samples
are drawn from N(m,P) with numpy default_rng(seed), rates lambda_i =
dt*exp(C z_s + b)_i are computed per draw, and the predictive pmf for counts
n=0..n_grid_max is the Monte-Carlo mixture over Poisson (or NB) pmfs.  The
lattice is capped at n_grid_max with all residual upper-tail mass assigned to
the final bin, so every row sums to 1 within 1e-9 (exact to float roundoff).
For horizon > 1 the function returns the open-loop one-step-ahead sequence
(horizon, n_units, n_grid_max+1), each row normalized the same way; horizon=1
returns exactly the single (n_units, n_grid_max+1) array above.

Initialization: `moment` computes rates Y/dt, takes PCA (SVD) of log1p rates
across units, sets C to the top-k right singular vectors, uses the centered PC
scores as latent states, fits A by lag-1 regression, Q from residuals, mu0 =
mean score, V0 = 1.1*Q, and matches b to each unit's mean rate.  `jitter`
adds iid N(0, 0.1^2) noise to the emission log-rate parameters C and b.
`fit_plds` performs ONE EM fit from ONE initialization; callers handle n_inits.
Its initialization method is cfg['init_method'] when supplied, otherwise
jitter when rng_init is already an RNG object and moment otherwise.
"""
from __future__ import annotations

import os
for _env_name in (
    'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
):
    os.environ.setdefault(_env_name, '1')

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve
from scipy.special import digamma, gammaln, polygamma

_ETA_CLIP = 40.0
_ARM_ALIASES = {
    'poisson': 'poisson', 'p': 'poisson', 'pois': 'poisson',
    'nb': 'nb', 'nbinom': 'nb', 'negbinom': 'nb',
    'negative_binomial': 'nb', 'neg_binomial': 'nb',
}
_TWO_PI_LOG = float(np.log(2.0 * np.pi))


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _as64(x):
    return np.asarray(x, dtype=np.float64, order='C')


def _copy_params(params):
    return {key: np.array(val, dtype=np.float64, copy=True) for key, val in params.items()}


def _make_rng(rng):
    if rng is None:
        return np.random.default_rng(0)
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def _safe_exp(eta):
    return np.exp(np.clip(eta, -_ETA_CLIP, _ETA_CLIP))


def _sym(M):
    return 0.5 * (M + M.T)


def _sym_floor(M, floor):
    M = _sym(np.asarray(M, dtype=np.float64))
    try:
        np.linalg.cholesky(M)
        if floor <= 0.0:
            return M
    except np.linalg.LinAlgError:
        pass
    vals, vecs = np.linalg.eigh(M)
    _require(np.isfinite(vals).all(), 'Nonfinite covariance eigenvalue')
    vals = np.maximum(vals, float(floor))
    out = (vecs * vals) @ vecs.T
    return _sym(out)


def _chol_info(M):
    M = _sym(M)
    L = np.linalg.cholesky(M)
    return L, float(2.0 * np.log(np.diag(L)).sum())


def _cap_spectral(A, cap):
    A = _as64(A)
    _require(np.isfinite(A).all(), 'Nonfinite transition matrix')
    if cap is None or cap <= 0.0:
        return A
    norm = float(np.linalg.norm(A, ord=2))
    if not np.isfinite(norm):
        raise ValueError('Nonfinite transition spectral norm')
    if norm > cap:
        return A * (float(cap) / norm)
    return A


def _chol_solve(L, B):
    return cho_solve((L, True), B, check_finite=False)


def _block_factor(D, E, need_inv=False):
    """Block LDL^T for symmetric block-tridiagonal precision.

    D: (T,k,k) diagonal blocks; E: (T-1,k,k) upper off-diagonal blocks.
    Returns (L_chol, Y, invS, logdet) with Y[t]=S_t^{-1} E_t.
    """
    T, k, _ = D.shape
    Ls = np.empty((T, k, k))
    Ys = np.empty((max(T - 1, 0), k, k))
    invS = np.empty((T, k, k)) if need_inv else None
    logdet = 0.0
    eye = np.eye(k)
    for t in range(T):
        if t == 0:
            S = np.array(D[0], copy=True)
        else:
            S = D[t] - E[t - 1].T @ Ys[t - 1]
        S = _sym(S)
        try:
            L = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            S = _sym_floor(S, 1e-10)
            L = np.linalg.cholesky(S)
        Ls[t] = L
        logdet += float(2.0 * np.log(np.diag(L)).sum())
        if need_inv:
            inv = _chol_solve(L, eye)
            invS[t] = _sym(inv)
        if t < T - 1:
            Ys[t] = _chol_solve(L, E[t])
    return Ls, Ys, invS, logdet


def _block_solve(Ls, Ys, E, rhs):
    T, k = rhs.shape
    rp = np.empty((T, k))
    rp[0] = _chol_solve(Ls[0], rhs[0])
    for t in range(1, T):
        b = rhs[t] - E[t - 1].T @ rp[t - 1]
        rp[t] = _chol_solve(Ls[t], b)
    x = np.empty((T, k))
    x[T - 1] = rp[T - 1]
    for t in range(T - 2, -1, -1):
        x[t] = rp[t] - Ys[t] @ x[t + 1]
    return x


def _block_cov(invS, Ys):
    T, k, _ = invS.shape
    Sig = np.empty((T, k, k))
    cross = np.empty((max(T - 1, 0), k, k))
    Sig[T - 1] = _sym(invS[T - 1])
    for t in range(T - 2, -1, -1):
        Sig[t] = _sym(invS[t] + Ys[t] @ Sig[t + 1] @ Ys[t].T)
        cross[t] = -Ys[t] @ Sig[t + 1]
    return Sig, cross


def initialize(Y, k, dt, method='moment', rng=None):
    """Moment or jittered moment initialization; returns parameter dict."""
    Y = _check_counts(Y)
    T, n = Y.shape
    k = int(k)
    _require(k >= 1, 'k must be positive')
    _require(k <= n and k <= T, 'k must not exceed n or T')
    _require(np.isfinite(dt) and dt > 0.0, 'dt must be positive and finite')
    _require(method in ('moment', 'jitter'), f'Unknown init method {method!r}')
    rates = Y / float(dt)
    X = np.log1p(rates)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    V = Vt[:k].T.copy()
    for j in range(k):
        idx = int(np.argmax(np.abs(V[:, j])))
        if V[idx, j] < 0.0:
            V[:, j] *= -1.0
    Z = Xc @ V
    Z0, Z1 = Z[:-1], Z[1:]
    ridge = 1e-6
    Gram = Z0.T @ Z0 + ridge * np.eye(k)
    A = np.linalg.solve(Gram, Z1.T @ Z0).T
    A = _cap_spectral(A, 0.995)
    W = Z1 - Z0 @ A.T
    Q = _sym_floor((W.T @ W) / max(T - 1, 1) + 1e-8 * np.eye(k), 1e-8)
    mu0 = Z.mean(axis=0)
    V0 = _sym_floor(1.1 * Q, 1e-8)
    C = V.copy()
    mean_rate = Y.mean(axis=0) / float(dt)
    eta0 = np.clip(Z @ C.T, -30.0, 30.0)
    mean_exp = np.mean(np.exp(eta0), axis=0)
    b = np.log(np.maximum(mean_rate, 1e-3) / np.maximum(mean_exp, 1e-12))
    params = {'A': A, 'Q': Q, 'mu0': mu0, 'V0': V0, 'C': C, 'b': b}
    if method == 'jitter':
        rng = _make_rng(rng)
        params['C'] = params['C'] + rng.normal(0.0, 0.1, size=params['C'].shape)
        params['b'] = params['b'] + rng.normal(0.0, 0.1, size=params['b'].shape)
    return params


def _moment_r(Y):
    mean = Y.mean(axis=0)
    var = Y.var(axis=0)
    denom = np.maximum(var - mean, 0.1 * mean + 1e-3)
    r = np.where(mean > 1e-6, (mean * mean) / denom, 1.0)
    return np.clip(r, 0.1, 100.0)


def _make_ctx(Y, params, arm, dt):
    T, n = Y.shape
    k = params['A'].shape[0]
    Q = _sym_floor(params['Q'], 1e-12)
    V0 = _sym_floor(params['V0'], 1e-12)
    _, logdetQ = _chol_info(Q)
    _, logdetV0 = _chol_info(V0)
    Qinv = np.linalg.solve(Q, np.eye(k))
    V0inv = np.linalg.solve(V0, np.eye(k))
    A = _as64(params['A'])
    C = _as64(params['C'])
    b = _as64(params['b'])
    mu0 = _as64(params['mu0'])
    ATQinv = A.T @ Qinv
    ctx = {
        'arm': arm, 'dt': float(dt), 'k': k, 'T': T, 'n': n,
        'A': A, 'C': C, 'b': b, 'mu0': mu0,
        'Qinv': Qinv, 'V0inv': V0inv,
        'ATQinvA': _sym(ATQinv @ A), 'Eblock': -ATQinv,
        'logdetQ': logdetQ, 'logdetV0': logdetV0,
        'log_dt': float(np.log(dt)),
        'sum_gammaln_y1': float(gammaln(Y + 1.0).sum()),
    }
    if arm == 'nb':
        r = _as64(params['r'])
        _require(r.shape == (n,), 'NB r must have shape (n,)')
        _require(np.all(r > 0.0) and np.isfinite(r).all(), 'NB r must be positive')
        ctx['r'] = r
        ctx['nb_const'] = (gammaln(Y + r[None, :]) - gammaln(r)[None, :]
                             + (r * np.log(r))[None, :] - gammaln(Y + 1.0))
    return ctx


def _log_joint_ctx(Y, z, ctx):
    T, k = z.shape
    C, b = ctx['C'], ctx['b']
    eta = z @ C.T + b
    eta_c = np.clip(eta, -_ETA_CLIP, _ETA_CLIP)
    mu = ctx['dt'] * np.exp(eta_c)
    if ctx['arm'] == 'poisson':
        obs = np.sum(Y * (eta_c + ctx['log_dt']) - mu) - ctx['sum_gammaln_y1']
    else:
        r = ctx['r'][None, :]
        obs = np.sum(ctx['nb_const'] + Y * (eta_c + ctx['log_dt'])
                     - (Y + r) * np.log(r + mu))
    A, Qinv, V0inv, mu0 = ctx['A'], ctx['Qinv'], ctx['V0inv'], ctx['mu0']
    diff0 = z[0] - mu0
    lp = -0.5 * (k * _TWO_PI_LOG + ctx['logdetV0'] + float(diff0 @ V0inv @ diff0))
    if T > 1:
        R = z[1:] - z[:-1] @ A.T
        q = float(np.sum((R @ Qinv) * R))
        lp += -0.5 * ((T - 1) * (k * _TWO_PI_LOG + ctx['logdetQ']) + q)
    return float(obs + lp)


def _grad_hess_ctx(Y, z, ctx):
    T, k = z.shape
    C, b = ctx['C'], ctx['b']
    eta = z @ C.T + b
    eta_c = np.clip(eta, -_ETA_CLIP, _ETA_CLIP)
    mu = ctx['dt'] * np.exp(eta_c)
    if ctx['arm'] == 'poisson':
        r_obs = Y - mu
        wgt = mu
    else:
        r = ctx['r'][None, :]
        denom = r + mu
        r_obs = r * (Y - mu) / denom
        wgt = r * (Y + r) * mu / (denom * denom)
    P_obs = np.einsum('tu,ui,uj->tij', wgt, C, C, optimize=True)
    grad = r_obs @ C
    A, Qinv, V0inv, mu0 = ctx['A'], ctx['Qinv'], ctx['V0inv'], ctx['mu0']
    grad[0] += -V0inv @ (z[0] - mu0)
    if T > 1:
        R = z[1:] - z[:-1] @ A.T
        RQ = R @ Qinv
        grad[:-1] += RQ @ A
        grad[1:] -= RQ
    D = P_obs
    if T > 1:
        D[:-1] += ctx['ATQinvA'][None]
        D[1:] += Qinv[None]
    D[0] += V0inv
    E = np.broadcast_to(ctx['Eblock'], (max(T - 1, 0), k, k))
    return grad, D, E


def _solve_spd(P, g):
    try:
        return np.linalg.solve(P, g)
    except np.linalg.LinAlgError:
        kk = P.shape[-1]
        Pj = P + 1e-10 * np.eye(kk)
        return np.linalg.lstsq(Pj, g, rcond=None)[0]


def _laplace_estep(Y, params, arm, dt, z_init=None, max_newton=50, tol=1e-9):
    ctx = _make_ctx(Y, params, arm, dt)
    T, k = Y.shape[0], ctx['k']
    z = np.zeros((T, k)) if z_init is None else _as64(z_init).copy()
    f_cur = _log_joint_ctx(Y, z, ctx)
    newton_conv = False
    nit = 0
    for nit in range(1, max_newton + 1):
        grad, D, E = _grad_hess_ctx(Y, z, ctx)
        Ls, Ys, _, _ = _block_factor(D, E, need_inv=False)
        delta = _block_solve(Ls, Ys, E, grad)
        if not np.isfinite(delta).all():
            raise ValueError('Nonfinite Newton step in E-step')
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
                f_cur = _log_joint_ctx(Y, z, ctx)
                newton_conv = True
                break
            z_try = z + step * delta
            f_try = _log_joint_ctx(Y, z_try, ctx)
            if f_try >= f_cur + 1e-4 * step * gd or f_try >= f_cur:
                z = z_try
                f_cur = f_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            z = z + step * delta
            f_cur = _log_joint_ctx(Y, z, ctx)
        if newton_conv:
            break
    grad, D, E = _grad_hess_ctx(Y, z, ctx)
    Ls, Ys, invS, logdet = _block_factor(D, E, need_inv=True)
    Sigma, cross = _block_cov(invS, Ys)
    logjoint = _log_joint_ctx(Y, z, ctx)
    ll = logjoint - 0.5 * logdet + 0.5 * T * k * _TWO_PI_LOG
    return {
        'mode': z, 'Sigma': Sigma, 'cross': cross,
        'loglik': float(ll), 'logdet': float(logdet),
        'logjoint': float(logjoint), 'newton_iters': nit,
        'newton_converged': bool(newton_conv),
    }



def _check_counts(Y):
    Y = _as64(Y)
    _require(Y.ndim == 2, 'Y must have shape (T, n)')
    _require(Y.shape[0] >= 1 and Y.shape[1] >= 1, 'Y must be nonempty')
    _require(np.isfinite(Y).all(), 'Y contains nonfinite values')
    _require(np.all(Y >= 0.0), 'Y must be nonnegative counts')
    return Y


def _check_arm(arm):
    key = str(arm).strip().lower()
    _require(key in _ARM_ALIASES, f'Unknown arm {arm!r}')
    return _ARM_ALIASES[key]


def _poisson_emission_obj(Y, m, Sigma, theta, dt):
    n = Y.shape[1]
    k = m.shape[1]
    Cc = theta[:, :k]
    bb = theta[:, k]
    eta_lin = m @ Cc.T + bb[None, :]
    Sc = np.einsum('tij,uj->tui', Sigma, Cc, optimize=True)
    quad = 0.5 * np.einsum('ui,tui->tu', Cc, Sc, optimize=True)
    mu = dt * _safe_exp(eta_lin + quad)
    return np.sum(Y * eta_lin - mu, axis=0)


def _update_emission_poisson(Y, m, Sigma, C, b, dt, inner=25, tol=1e-8):
    T, n = Y.shape
    k = m.shape[1]
    theta = np.concatenate([_as64(C), _as64(b)[:, None]], axis=1)
    xi = np.concatenate([m, np.ones((T, 1))], axis=1)
    L_cur = _poisson_emission_obj(Y, m, Sigma, theta, dt)
    for _ in range(inner):
        Cc = theta[:, :k]
        bb = theta[:, k]
        eta_lin = m @ Cc.T + bb[None, :]
        Sc = np.einsum('tij,uj->tui', Sigma, Cc, optimize=True)
        quad = 0.5 * np.einsum('ui,tui->tu', Cc, Sc, optimize=True)
        mu = dt * _safe_exp(eta_lin + quad)
        x = np.empty((T, n, k + 1))
        x[:, :, :k] = m[:, None, :] + Sc
        x[:, :, k] = 1.0
        grad = np.einsum('tu,tj->uj', Y, xi, optimize=True) \
            - np.einsum('tu,tuj->uj', mu, x, optimize=True)
        P = np.einsum('tu,tua,tub->uab', mu, x, x, optimize=True)
        P[:, :k, :k] += np.einsum('tu,tij->uij', mu, Sigma, optimize=True)
        delta = np.empty_like(theta)
        for u in range(n):
            delta[u] = _solve_spd(P[u], grad[u])
        if not np.isfinite(delta).all():
            raise ValueError('Nonfinite Newton step in Poisson M-step')
        step = np.ones(n)
        for _ls in range(25):
            cand = theta + step[:, None] * delta
            L_try = _poisson_emission_obj(Y, m, Sigma, cand, dt)
            bad = L_try < L_cur - 1e-10 * np.maximum(1.0, np.abs(L_cur))
            if not np.any(bad):
                break
            step[bad] *= 0.5
        theta = theta + step[:, None] * delta
        L_cur = _poisson_emission_obj(Y, m, Sigma, theta, dt)
        if np.max(np.abs(step[:, None] * delta)) < tol:
            break
    return theta[:, :k].copy(), theta[:, k].copy()


def _nb_emission_obj(Y, m, Sigma, theta, r, dt):
    k = m.shape[1]
    Cc = theta[:, :k]
    bb = theta[:, k]
    eta_lin = m @ Cc.T + bb[None, :]
    Sc = np.einsum('tij,uj->tui', Sigma, Cc, optimize=True)
    quad = 0.5 * np.einsum('ui,tui->tu', Cc, Sc, optimize=True)
    lam = dt * _safe_exp(eta_lin + quad)
    rr = r[None, :]
    return np.sum(Y * eta_lin - (Y + rr) * np.log(rr + lam), axis=0)


def _update_emission_nb(Y, m, Sigma, C, b, r, dt, inner=25, tol=1e-8):
    T, n = Y.shape
    k = m.shape[1]
    theta = np.concatenate([_as64(C), _as64(b)[:, None]], axis=1)
    xi = np.concatenate([m, np.ones((T, 1))], axis=1)
    rr = _as64(r)[None, :]
    L_cur = _nb_emission_obj(Y, m, Sigma, theta, r, dt)
    for _ in range(inner):
        Cc = theta[:, :k]
        bb = theta[:, k]
        eta_lin = m @ Cc.T + bb[None, :]
        Sc = np.einsum('tij,uj->tui', Sigma, Cc, optimize=True)
        quad = 0.5 * np.einsum('ui,tui->tu', Cc, Sc, optimize=True)
        lam = dt * _safe_exp(eta_lin + quad)
        x = np.empty((T, n, k + 1))
        x[:, :, :k] = m[:, None, :] + Sc
        x[:, :, k] = 1.0
        denom = rr + lam
        s = (Y + rr) * lam / denom
        w = (Y + rr) * rr * lam / (denom * denom)
        grad = np.einsum('tu,tj->uj', Y, xi, optimize=True) \
            - np.einsum('tu,tua->ua', s, x, optimize=True)
        P = np.einsum('tu,tua,tub->uab', w, x, x, optimize=True)
        P[:, :k, :k] += np.einsum('tu,tij->uij', s, Sigma, optimize=True)
        delta = np.empty_like(theta)
        for u in range(n):
            delta[u] = _solve_spd(P[u], grad[u])
        if not np.isfinite(delta).all():
            raise ValueError('Nonfinite Newton step in NB M-step')
        step = np.ones(n)
        for _ls in range(25):
            cand = theta + step[:, None] * delta
            L_try = _nb_emission_obj(Y, m, Sigma, cand, r, dt)
            bad = L_try < L_cur - 1e-10 * np.maximum(1.0, np.abs(L_cur))
            if not np.any(bad):
                break
            step[bad] *= 0.5
        theta = theta + step[:, None] * delta
        L_cur = _nb_emission_obj(Y, m, Sigma, theta, r, dt)
        if np.max(np.abs(step[:, None] * delta)) < tol:
            break
    return theta[:, :k].copy(), theta[:, k].copy()


def _r_obj(Y, mu, r):
    rr = r[None, :]
    return np.sum(gammaln(Y + rr) - gammaln(rr) + rr * np.log(rr)
                  - (Y + rr) * np.log(rr + mu), axis=0)


def _update_r_nb(Y, mu, r_old, r_min, r_max, inner=30, tol=1e-8):
    n = Y.shape[1]
    r = np.clip(_as64(r_old), r_min, r_max)
    L_cur = _r_obj(Y, mu, r)
    active = np.ones(n, dtype=bool)
    for _ in range(inner):
        if not active.any():
            break
        rr = r[None, :]
        g = np.sum(digamma(Y + rr) - digamma(rr)
                   + np.log(rr / (rr + mu)) + (mu - Y) / (rr + mu), axis=0)
        gp = np.sum(polygamma(1, Y + rr) - polygamma(1, rr)
                    + 1.0 / rr - 1.0 / (rr + mu)
                    + (Y - mu) / ((rr + mu) ** 2), axis=0)
        delta_newton = np.where(gp < -1e-12, -g / gp, 0.0)
        delta_grad = g * np.maximum(r, 0.1) / np.maximum(1.0, np.abs(g))
        delta = np.where(gp < -1e-12, delta_newton, delta_grad)
        delta = np.where(active, delta, 0.0)
        step = np.ones(n)
        for _ls in range(25):
            cand = np.clip(r + step * delta, r_min, r_max)
            cand = np.where(active, cand, r)
            L_try = _r_obj(Y, mu, cand)
            bad = (L_try < L_cur - 1e-11 * np.maximum(1.0, np.abs(L_cur))) & active
            if not np.any(bad):
                break
            step[bad] *= 0.5
        cand = np.clip(r + step * delta, r_min, r_max)
        cand = np.where(active, cand, r)
        moved = np.abs(cand - r)
        L_new = _r_obj(Y, mu, cand)
        r = cand
        L_cur = np.where(active, L_new, L_cur)
        active &= moved > tol
    return r


@dataclass
class FitResult:
    params: dict
    fit_loglik_laplace: float
    em_iterations: int
    converged: bool
    z_mean: np.ndarray
    z_var: np.ndarray
    cross_cov: np.ndarray
    arm: str = 'poisson'
    dt: float = 1.0

    def __getitem__(self, key):
        if key in self.__dataclass_fields__:
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __contains__(self, key):
        return key in self.__dataclass_fields__


def _m_step(Y, est, params, arm, dt, cfg):
    m = est['mode']
    Sig = est['Sigma']
    cross = est['cross']
    T, n = Y.shape
    k = m.shape[1]
    ridge = float(cfg['ridge'])
    floor = max(ridge, 1e-8)
    Ezz = Sig + np.einsum('ti,tj->tij', m, m, optimize=True)
    Sxx = Ezz[:-1].sum(axis=0)
    Syy = Ezz[1:].sum(axis=0)
    E_xy = cross.sum(axis=0) + m[:-1].T @ m[1:]
    Syx = E_xy.T
    gram = Sxx + ridge * np.eye(k)
    A = np.linalg.solve(gram, Syx.T).T
    A = _cap_spectral(A, cfg['spectral_cap'])
    Q_raw = (Syy - Syx @ A.T - A @ Syx.T + A @ Sxx @ A.T) / float(T - 1)
    Q = _sym_floor(Q_raw, floor)
    mu0 = m[0].copy()
    V0 = _sym_floor(Sig[0], floor)
    C_old = _as64(params['C'])
    b_old = _as64(params['b'])
    if arm == 'poisson':
        C_new, b_new = _update_emission_poisson(
            Y, m, Sig, C_old, b_old, dt,
            inner=int(cfg['m_inner']), tol=float(cfg['m_tol']))
        new_params = {'A': A, 'Q': Q, 'mu0': mu0, 'V0': V0, 'C': C_new, 'b': b_new}
    else:
        r_old = _as64(params['r'])
        C_new, b_new = _update_emission_nb(
            Y, m, Sig, C_old, b_old, r_old, dt,
            inner=int(cfg['m_inner']), tol=float(cfg['m_tol']))
        Sc_new = np.einsum('tij,uj->tui', Sig, C_new, optimize=True)
        quad_new = 0.5 * np.einsum('ui,tui->tu', C_new, Sc_new, optimize=True)
        mu_plug = dt * _safe_exp(m @ C_new.T + b_new[None, :] + quad_new)
        r_new = _update_r_nb(
            Y, mu_plug, r_old, float(cfg['r_min']), float(cfg['r_max']),
            inner=int(cfg['r_inner']), tol=float(cfg['m_tol']))
        new_params = {'A': A, 'Q': Q, 'mu0': mu0, 'V0': V0,
                      'C': C_new, 'b': b_new, 'r': r_new}
    # Exact gauge normalization: z -> s z, C -> C/s, Q,V0 -> s^2 Q,s^2 V0,
    # mu0 -> s mu0 leaves the observation and latent model distributions
    # unchanged.  It prevents numerical drift along the flat latent-scale
    # direction; the Laplace log likelihood is invariant to this transform.
    Ezz_mean = float(np.mean(np.trace(Sig, axis1=1, axis2=2))
                     + np.mean(np.sum(m * m, axis=1)))
    if np.isfinite(Ezz_mean) and Ezz_mean > 1e-12:
        s = float(np.sqrt(k / Ezz_mean))
        if s > 0.0 and np.isfinite(s):
            new_params['Q'] = _sym_floor(new_params['Q'] * (s * s), floor)
            new_params['V0'] = _sym_floor(new_params['V0'] * (s * s), floor)
            new_params['mu0'] = new_params['mu0'] * s
            new_params['C'] = new_params['C'] / s
    return new_params


def _laplace_loglik(Y, params, arm, dt):
    return float(_laplace_estep(Y, params, arm, dt)['loglik'])


def _validate_params_for(Y, params, k, arm):
    n = Y.shape[1]
    _require(params['A'].shape == (k, k), 'A has wrong shape')
    _require(params['Q'].shape == (k, k), 'Q has wrong shape')
    _require(params['mu0'].shape == (k,), 'mu0 has wrong shape')
    _require(params['V0'].shape == (k, k), 'V0 has wrong shape')
    _require(params['C'].shape == (n, k), 'C has wrong shape')
    _require(params['b'].shape == (n,), 'b has wrong shape')
    if arm == 'nb':
        _require('r' in params and params['r'].shape == (n,), 'NB r missing or wrong shape')


def fit_plds(Y, k, dt, arm, cfg=None, rng_init=None):
    """One Laplace-EM fit from one initialization.

    cfg keys (defaults): max_iterations=50, rel_tol=1e-5, ridge=1e-6,
    init_method='moment' (or 'jitter'; default jitter when rng_init is
    already an RNG object, otherwise moment), optional init_params dict,
    spectral_cap=0.995, m_inner=25, m_tol=1e-8, r_inner=30,
    r_min=1e-2, r_max=1e3, init_r optional per-unit r array.
    max_newton=50, newton_tol=1e-9 for inner E-step Newton.
    Callers implement n_inits by calling fit_plds once per initialization.
    arm accepts the aliases 'p'/'poisson' and 'nb'/'negbinom'.
    """
    Y = _check_counts(Y)
    T, n = Y.shape
    _require(T >= 2, 'fit_plds requires T >= 2')
    k = int(k)
    _require(k >= 1 and k <= n and k <= T, 'k must satisfy 1 <= k <= min(n,T)')
    _require(np.isfinite(dt) and dt > 0.0, 'dt must be positive and finite')
    arm = _check_arm(arm)
    cfg_in = dict(cfg) if cfg is not None else {}
    cfg = {
        'max_iterations': int(cfg_in.get('max_iterations', 50)),
        'rel_tol': float(cfg_in.get('rel_tol', 1e-5)),
        'ridge': float(cfg_in.get('ridge', 1e-6)),
        'init_method': cfg_in.get('init_method', 'moment'),
        'spectral_cap': float(cfg_in.get('spectral_cap', 0.995)),
        'm_inner': int(cfg_in.get('m_inner', 25)),
        'm_tol': float(cfg_in.get('m_tol', 1e-8)),
        'r_inner': int(cfg_in.get('r_inner', 30)),
        'r_min': float(cfg_in.get('r_min', 1e-2)),
        'r_max': float(cfg_in.get('r_max', 1e3)),
        'max_newton': int(cfg_in.get('max_newton', 50)),
        'newton_tol': float(cfg_in.get('newton_tol', 1e-9)),
    }
    _require(cfg['max_iterations'] >= 1, 'max_iterations must be >= 1')
    _require(cfg['rel_tol'] > 0.0, 'rel_tol must be positive')
    _require(cfg['ridge'] >= 0.0, 'ridge must be nonnegative')
    if 'init_params' in cfg_in:
        params = _copy_params(cfg_in['init_params'])
    else:
        if 'init_method' in cfg_in:
            method = cfg['init_method']
        else:
            method = 'jitter' if isinstance(rng_init, np.random.Generator) else 'moment'
        params = initialize(Y, k, dt, method, rng_init)
    params = {key: _as64(val) for key, val in params.items()}
    if arm == 'nb':
        if 'r' not in params or params['r'].shape != (n,):
            if 'init_r' in cfg_in:
                r_init = np.asarray(cfg_in['init_r'], dtype=np.float64)
                _require(r_init.shape == (n,), 'init_r must have shape (n,)')
            else:
                r_init = _moment_r(Y)
            params['r'] = r_init.copy()
        params['r'] = np.clip(params['r'], cfg['r_min'], cfg['r_max'])
    else:
        params.pop('r', None)
    _validate_params_for(Y, params, k, arm)
    params['A'] = _cap_spectral(params['A'], cfg['spectral_cap'])
    params['Q'] = _sym_floor(params['Q'], max(cfg['ridge'], 1e-10))
    params['V0'] = _sym_floor(params['V0'], max(cfg['ridge'], 1e-10))

    z_warm = None
    ll_prev = None
    converged = False
    em_iter = 0
    est = None
    for it in range(1, cfg['max_iterations'] + 1):
        est = _laplace_estep(
            Y, params, arm, dt, z_init=z_warm,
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
        params = _m_step(Y, est, params, arm, dt, cfg)
    _validate_params_for(Y, params, k, arm)
    return FitResult(
        params=_copy_params(params),
        fit_loglik_laplace=float(est['loglik']),
        em_iterations=int(em_iter),
        converged=bool(converged),
        z_mean=np.array(est['mode'], dtype=np.float64, copy=True),
        z_var=np.array(est['Sigma'], dtype=np.float64, copy=True),
        cross_cov=np.array(est['cross'], dtype=np.float64, copy=True),
        arm=arm, dt=float(dt),
    )


def _filter_history(Yhist, params, arm, dt, max_newton=25, tol=1e-9, return_series=False):
    Yh = _check_counts(Yhist)
    T, n = Yh.shape
    A = _as64(params['A'])
    Q = _sym_floor(params['Q'], 1e-12)
    mu0 = _as64(params['mu0'])
    V0 = _sym_floor(params['V0'], 1e-12)
    C = _as64(params['C'])
    b = _as64(params['b'])
    k = A.shape[0]
    r = _as64(params['r']) if arm == 'nb' else None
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
        f_cur = 0.0
        for _ in range(max_newton):
            eta = C @ z + b
            mu = dt * _safe_exp(eta)
            if arm == 'poisson':
                rob = y - mu
                w = mu
            else:
                rr = r
                denom = rr + mu
                rob = rr * (y - mu) / denom
                w = rr * (y + rr) * mu / (denom * denom)
            grad = C.T @ rob - Pinv @ (z - m)
            D = Pinv + (C.T * w[None, :]) @ C
            delta = np.linalg.solve(D, grad)
            if float(np.max(np.abs(delta))) < tol:
                z = z + delta
                break
            # line search on local posterior
            def lpost(zz):
                eta_z = C @ zz + b
                eta_c = np.clip(eta_z, -_ETA_CLIP, _ETA_CLIP)
                mu_z = dt * np.exp(eta_c)
                if arm == 'poisson':
                    ll = np.sum(y * (eta_c + np.log(dt)) - mu_z - gammaln(y + 1.0))
                else:
                    ll = np.sum(gammaln(y + rr) - gammaln(rr) - gammaln(y + 1.0)
                                + (rr * np.log(rr))[None, :]
                                + y * (eta_c + np.log(dt)) - (y + rr) * np.log(rr + mu_z))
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
        if arm == 'poisson':
            w = mu
        else:
            rr = r
            denom = rr + mu
            w = rr * (y + rr) * mu / (denom * denom)
        D = Pinv + (C.T * w[None, :]) @ C
        P_filt = _sym_floor(np.linalg.solve(D, np.eye(k)), 1e-12)
        m_filt = z.copy()
        if return_series:
            series_m.append(m_filt.copy())
            series_P.append(P_filt.copy())
        if t < T - 1:
            m = A @ m_filt
            P = _sym_floor(A @ P_filt @ A.T + Q, 1e-12)
    if return_series:
        return m_filt, P_filt, np.stack(series_m, axis=0), np.stack(series_P, axis=0)
    return m_filt, P_filt


def _propagate_gaussian(m, P, A, Q, horizon):
    h = int(horizon)
    _require(h >= 1, 'horizon must be >= 1')
    k = A.shape[0]
    m_pred = m.copy()
    P_pred = _sym(P)
    for _ in range(h):
        P_pred = _sym(A @ P_pred @ A.T + Q)
        m_pred = A @ m_pred
    return m_pred, _sym_floor(P_pred, 1e-12)


def _mixture_pmf(lam, r, N, arm, mc_draws):
    """Mixture pmf of counts on the lattice 0..N with the tail mass at N.

    Fully vectorized arithmetic; deterministic within a runtime (fixed shapes
    and reduction order).  Semantically identical to a per-grid-point loop.
    """
    S, n = lam.shape
    pmf = np.zeros((n, N + 1))
    if N == 0:
        pmf[:, 0] = 1.0
        return pmf
    j = np.arange(1, N, dtype=np.float64)
    lg_j1 = gammaln(j + 1.0)
    if arm == 'poisson':
        pmf[:, 0] = np.mean(np.exp(-lam), axis=0)
        log_lam = np.where(lam > 0.0, np.log(np.where(lam > 0.0, lam, 1.0)), -np.inf)
        if N > 1:
            logp = (j[None, None, :] * log_lam[:, :, None]
                    - lam[:, :, None] - lg_j1[None, None, :])
            pmf[:, 1:N] = np.mean(np.exp(logp), axis=0)
    else:
        rr = r[None, :]
        log_r = np.log(rr)
        denom = rr + lam
        log_r_frac = log_r - np.log(denom)
        pmf[:, 0] = np.mean(np.exp(rr * log_r_frac), axis=0)
        log_lam_frac = np.where(
            lam > 0.0,
            np.log(np.where(lam > 0.0, lam, 1.0)) - np.log(denom),
            -np.inf)
        if N > 1:
            lgj = gammaln(j[None, :] + rr[:, :, None])
            logp = (lgj - gammaln(rr)[:, :, None] - lg_j1[None, None, :]
                    + rr[:, :, None] * log_r_frac[:, :, None]
                    + j[None, None, :] * log_lam_frac[:, :, None])
            pmf[:, 1:N] = np.mean(np.exp(logp), axis=0)
    tail = np.maximum(1.0 - np.sum(pmf[:, :N], axis=1), 0.0)
    pmf[:, N] = tail
    return pmf


def _pmf_from_gaussian(m, P, C, b, dt, arm, r, N, S, rng):
    P = _sym(np.asarray(P, dtype=np.float64))
    try:
        L = np.linalg.cholesky(P)
    except np.linalg.LinAlgError:
        P = _sym_floor(P, 1e-12)
        L = np.linalg.cholesky(P)
    z_draw = m[None, :] + rng.standard_normal((S, m.shape[0])) @ L.T
    eta = z_draw @ C.T + b[None, :]
    lam = dt * _safe_exp(eta)
    return _mixture_pmf(lam, r, N, arm, S)


def predictive_count_pmf(result, Y_hist_upto_t, horizon, n_grid_max, seed, mc_draws):
    """Predictive count pmf per unit at one origin.

    result: FitResult (or a dict with 'params' and optional 'arm', 'dt',
    'z_mean', 'z_var').  Y_hist_upto_t: history counts through origin t,
    shape (T_h,n).  If None, use the terminal fitted posterior stored in
    result.  horizon=1 returns (n_units, n_grid_max+1), rows summing to 1
    within 1e-9.  horizon>1 returns the open-loop one-step-ahead sequence
    (horizon, n_units, n_grid_max+1), each row normalized the same way; this
    extension is used by the M6 scoring runner.  If a legacy result dict has
    no dt, 0.05 s is assumed.
    """
    if isinstance(result, dict):
        params = result.get('params')
        arm_raw = result.get('arm', None)
        dt_raw = result.get('dt', None)
        z_mean = result.get('z_mean', None)
        z_var = result.get('z_var', None)
    else:
        params = getattr(result, 'params', None)
        arm_raw = getattr(result, 'arm', None)
        dt_raw = getattr(result, 'dt', None)
        z_mean = getattr(result, 'z_mean', None)
        z_var = getattr(result, 'z_var', None)
    _require(isinstance(params, dict), 'result must carry a params dict')
    if arm_raw is None:
        arm = 'nb' if 'r' in params else 'poisson'
    else:
        arm = _check_arm(arm_raw)
    if dt_raw is None:
        dt_raw = params.get('dt', 0.05)
    dt = float(dt_raw)
    _require(np.isfinite(dt) and dt > 0.0, 'dt must be positive and finite')
    A = _as64(params['A'])
    Q = _sym_floor(params['Q'], 1e-12)
    C = _as64(params['C'])
    b = _as64(params['b'])
    k = A.shape[0]
    n = C.shape[0]
    N = int(n_grid_max)
    S = int(mc_draws)
    _require(N >= 0, 'n_grid_max must be >= 0')
    _require(S >= 1, 'mc_draws must be >= 1')
    h = 1 if horizon is None else int(horizon)
    _require(h >= 1, 'horizon must be >= 1')
    if Y_hist_upto_t is None:
        _require(z_mean is not None and z_var is not None,
                 'history is None and result has no z_mean/z_var')
        m0 = _as64(z_mean[-1])
        P0 = _sym_floor(z_var[-1], 1e-12)
    else:
        Yh = np.asarray(Y_hist_upto_t, dtype=np.float64)
        _require(Yh.ndim == 2 and Yh.shape[1] == n, 'history has wrong shape')
        _require(np.isfinite(Yh).all() and np.all(Yh >= 0.0),
                 'history must contain finite nonnegative counts')
        if Yh.shape[0] == 0:
            m0 = _as64(params['mu0'])
            P0 = _sym_floor(params['V0'], 1e-12)
        else:
            m0, P0 = _filter_history(Yh, params, arm, dt)
    r = _as64(params['r']) if arm == 'nb' else None
    if arm == 'nb':
        _require(r is not None and r.shape == (n,), 'NB r missing or wrong shape')
    rng = _make_rng(seed)
    if h == 1:
        m_pred, P_pred = _propagate_gaussian(m0, P0, A, Q, 1)
        return _pmf_from_gaussian(m_pred, P_pred, C, b, dt, arm, r, N, S, rng)
    pmfs = []
    m_cur, P_cur = m0, P0
    for _ in range(h):
        m_cur, P_cur = _propagate_gaussian(m_cur, P_cur, A, Q, 1)
        pmfs.append(_pmf_from_gaussian(m_cur, P_cur, C, b, dt, arm, r, N, S, rng))
    return np.stack(pmfs, axis=0)


def _simulate_counts(params, T, dt, rng, arm='poisson', z_fixed=None):
    A = _as64(params['A'])
    Q = _sym_floor(params['Q'], 1e-12)
    mu0 = _as64(params['mu0'])
    V0 = _sym_floor(params['V0'], 1e-12)
    C = _as64(params['C'])
    b = _as64(params['b'])
    k = A.shape[0]
    n = C.shape[0]
    LQ = np.linalg.cholesky(Q)
    LV0 = np.linalg.cholesky(V0)
    z = np.empty((T, k))
    if z_fixed is None:
        z[0] = mu0 + LV0 @ rng.standard_normal(k)
    else:
        z[0] = np.asarray(z_fixed[0], dtype=np.float64)
    for t in range(T - 1):
        if z_fixed is None:
            z[t + 1] = A @ z[t] + LQ @ rng.standard_normal(k)
        else:
            z[t + 1] = np.asarray(z_fixed[t + 1], dtype=np.float64)
    eta = z @ C.T + b[None, :]
    mu = dt * np.exp(np.clip(eta, -_ETA_CLIP, _ETA_CLIP))
    if arm == 'poisson':
        Y = rng.poisson(mu).astype(np.int64)
    else:
        r = _as64(params['r'])[None, :]
        p = r / (r + mu)
        Y = rng.negative_binomial(r, p).astype(np.int64)
    return Y, z


def _dense_reference(Y, params, arm, dt, tol=1e-13):
    T, n = Y.shape
    k = params['A'].shape[0]
    ctx = _make_ctx(Y, params, arm, dt)
    z = np.zeros((T, k))
    f_cur = _log_joint_ctx(Y, z, ctx)
    for _ in range(100):
        grad, D, E = _grad_hess_ctx(Y, z, ctx)
        Lam = np.zeros((T * k, T * k))
        for t in range(T):
            Lam[t * k:(t + 1) * k, t * k:(t + 1) * k] = D[t]
            if t < T - 1:
                Lam[t * k:(t + 1) * k, (t + 1) * k:(t + 2) * k] = E[t]
                Lam[(t + 1) * k:(t + 2) * k, t * k:(t + 1) * k] = E[t].T
        delta = np.linalg.solve(Lam, grad.reshape(-1)).reshape(T, k)
        if np.max(np.abs(delta)) < tol:
            break
        step = 1.0
        for _ in range(30):
            zt = z + step * delta
            ft = _log_joint_ctx(Y, zt, ctx)
            if ft >= f_cur + 1e-4 * step * float(np.sum(grad * delta)) or ft >= f_cur:
                z = zt
                f_cur = ft
                break
            step *= 0.5
    grad, D, E = _grad_hess_ctx(Y, z, ctx)
    Lam = np.zeros((T * k, T * k))
    for t in range(T):
        Lam[t * k:(t + 1) * k, t * k:(t + 1) * k] = D[t]
        if t < T - 1:
            Lam[t * k:(t + 1) * k, (t + 1) * k:(t + 2) * k] = E[t]
            Lam[(t + 1) * k:(t + 2) * k, t * k:(t + 1) * k] = E[t].T
    invLam = np.linalg.inv(Lam)
    arr = invLam.reshape(T, k, T, k).transpose(0, 2, 1, 3)
    Sig = arr[np.arange(T), np.arange(T)]
    cross = arr[np.arange(T - 1), np.arange(1, T)]
    Ld = np.linalg.cholesky(Lam)
    logdet = float(2.0 * np.log(np.diag(Ld)).sum())
    return z, Sig, cross, logdet


def _report(name, ok, detail):
    print(('PASS' if ok else 'FAIL') + ' ' + name + ': ' + detail)
    return bool(ok)


def _selftest():
    checks = {}
    print('=== m6_plds selftest ===')

    # ---- 1. tiny dense brute-force correctness gate ----
    k, T, n = 2, 30, 4
    dt = 0.05
    rng = np.random.default_rng(101)
    A = np.array([[0.85, 0.12], [-0.08, 0.78]])
    Q = _sym_floor(np.array([[0.08, 0.02], [0.02, 0.06]]), 1e-9)
    V0 = _sym_floor(1.2 * Q, 1e-9)
    mu0 = np.array([0.1, -0.2])
    C = rng.normal(0.0, 0.45, size=(n, k))
    b = np.log(np.array([2.0, 3.0, 4.5, 6.0]))
    params_p = {'A': A, 'Q': Q, 'mu0': mu0, 'V0': V0, 'C': C, 'b': b}
    Ytiny, _ = _simulate_counts(params_p, T, dt, np.random.default_rng(102), 'poisson')
    # NB tiny uses the same counts with a fixed dispersion vector (likelihood concave)
    r_nb = np.array([1.5, 2.0, 3.0, 1.0])
    params_nb = dict(params_p)
    params_nb['r'] = r_nb
    tiny_ok = True
    tiny_details = []
    for arm, p_use in (('poisson', params_p), ('nb', params_nb)):
        est = _laplace_estep(Ytiny, p_use, arm, dt, max_newton=100, tol=1e-12)
        z_d, Sig_d, cross_d, ld_d = _dense_reference(Ytiny, p_use, arm, dt)
        dm = float(np.max(np.abs(est['mode'] - z_d)))
        ds = float(np.max(np.abs(est['Sigma'] - Sig_d)))
        dx = float(np.max(np.abs(est['cross'] - cross_d)))
        dl = float(abs(est['logdet'] - ld_d))
        ok_arm = max(dm, ds, dx, dl) < 1e-8
        tiny_ok &= ok_arm
        tiny_details.append(f'{arm} mode={dm:.2e} var={ds:.2e} cross={dx:.2e} logdet={dl:.2e}')
    checks['tiny_dense'] = {
        'ok': bool(tiny_ok),
        'detail': '; '.join(tiny_details),
        'threshold': 1e-8,
        'details': tiny_details,
    }
    _report('tiny_dense', tiny_ok,
            f'k=2 T=30 n=4 maxabs<1e-8; {"; ".join(tiny_details)}')

    # ---- 2. determinism ----
    k2, T2, n2 = 2, 100, 8
    rng2 = np.random.default_rng(201)
    A2 = np.array([[0.88, 0.05], [-0.04, 0.80]])
    Q2 = _sym_floor(np.array([[0.06, 0.01], [0.01, 0.05]]), 1e-9)
    V02 = _sym_floor(1.2 * Q2, 1e-9)
    C2 = rng2.normal(0.0, 0.5, size=(n2, k2))
    b2 = np.log(np.linspace(2.5, 8.0, n2))
    pdet = {'A': A2, 'Q': Q2, 'mu0': np.zeros(k2), 'V0': V02, 'C': C2, 'b': b2}
    Ydet, _ = _simulate_counts(pdet, T2, dt, np.random.default_rng(202), 'poisson')
    cfg_det = {'max_iterations': 6, 'rel_tol': 1e-5, 'init_method': 'jitter'}
    r1 = fit_plds(Ydet, k2, dt, 'poisson', cfg_det, rng_init=777)
    r2 = fit_plds(Ydet, k2, dt, 'poisson', cfg_det, rng_init=777)
    det_ok = (r1.fit_loglik_laplace == r2.fit_loglik_laplace
              and r1.em_iterations == r2.em_iterations
              and r1.converged == r2.converged)
    key_list = list(r1.params.keys())
    det_ok = det_ok and (key_list == list(r2.params.keys()))
    max_param_diff = 0.0
    for key in key_list:
        eq = np.array_equal(r1.params[key], r2.params[key])
        det_ok = det_ok and eq
        max_param_diff = max(max_param_diff, float(np.max(np.abs(r1.params[key] - r2.params[key]))))
    for arr1, arr2 in ((r1.z_mean, r2.z_mean), (r1.z_var, r2.z_var),
                       (r1.cross_cov, r2.cross_cov)):
        det_ok = det_ok and np.array_equal(arr1, arr2)
    hist = Ydet[:40]
    pmf1 = predictive_count_pmf(r1, hist, 1, 30, 999, 16)
    pmf2 = predictive_count_pmf(r1, hist, 1, 30, 999, 16)
    det_ok = det_ok and np.array_equal(pmf1, pmf2)
    pmf3 = predictive_count_pmf(r1, hist, 1, 30, 1000, 16)
    pmf_diff_seed = float(np.max(np.abs(pmf1 - pmf3)))
    row_err = float(np.max(np.abs(np.sum(pmf1, axis=1) - 1.0)))
    det_ok = det_ok and row_err < 1e-9
    checks['determinism'] = {
        'ok': bool(det_ok), 'max_param_diff': max_param_diff,
        'pmf_row_err': row_err, 'seed_diff': pmf_diff_seed,
    }
    _report('determinism', det_ok,
            f'bitwise params/posterior/pmf identical; max_param_diff={max_param_diff:.1e}; '
            f'pmf_row_err={row_err:.2e}; different_seed_maxdiff={pmf_diff_seed:.2e}')

    # ---- 3. simulation recovery ----
    rec = _selftest_recovery()
    checks['recovery'] = rec['checks']
    for name, info in rec['checks'].items():
        _report('recovery.' + name, info['ok'], info['detail'])
    all_ok = all(info['ok'] for info in checks.values() if 'ok' in info) \
        and all(info['ok'] for info in checks['recovery'].values())
    print('OVERALL: ' + ('PASS' if all_ok else 'FAIL'))
    return {'ok': bool(all_ok), 'checks': checks}


def _selftest_recovery():
    k, T, n = 3, 1500, 30
    dt = 0.05
    rng_p = np.random.default_rng(20261216)
    A = np.array([[0.90, 0.10, 0.02],
                  [-0.08, 0.82, 0.06],
                  [0.01, -0.05, 0.76]])
    A = _cap_spectral(A, 0.995)
    Q = _sym_floor(2.0 * np.array([[0.05, 0.010, 0.000],
                                    [0.010, 0.040, 0.005],
                                    [0.000, 0.005, 0.030]]), 1e-8)
    V0 = np.zeros((k, k))
    for _ in range(500):
        V0 = A @ V0 @ A.T + Q
    V0 = _sym_floor(V0, 1e-8)
    mu0 = np.zeros(k)
    C = rng_p.normal(0.0, 0.825, size=(n, k))
    base = rng_p.uniform(3.0, 10.0, size=n)
    b = np.log(base)
    true_params = {'A': A, 'Q': Q, 'mu0': mu0, 'V0': V0, 'C': C, 'b': b}
    Y, z_true = _simulate_counts(true_params, T, dt, np.random.default_rng(20261217), 'poisson')
    res = fit_plds(Y, k, dt, 'poisson',
                   {'max_iterations': 50, 'rel_tol': 1e-5,
                    'init_method': 'moment'}, rng_init=0)
    true_ll = _laplace_loglik(Y, true_params, 'poisson', dt)
    fit_ll = float(res.fit_loglik_laplace)
    ok_a = fit_ll > true_ll
    detail_a = (f'true_ll={true_ll:.6f} fitted_ll={fit_ll:.6f} '
                f'delta={fit_ll - true_ll:.6f} em_iter={res.em_iterations} '
                f'converged={res.converged}')

    zt = z_true - z_true.mean(axis=0, keepdims=True)
    zr = res.z_mean - res.z_mean.mean(axis=0, keepdims=True)
    q1, _ = np.linalg.qr(zt)
    q2, _ = np.linalg.qr(zr)
    canon = np.linalg.svd(q1.T @ q2, compute_uv=False)
    canon = np.clip(canon, 0.0, 1.0)
    n_high = int(np.sum(canon > 0.8))
    ok_b = n_high >= k - 1
    detail_b = 'canonical_corr=' + ','.join(f'{c:.4f}' for c in canon) \
        + f' n>0.8={n_high} (need>={k - 1})'

    T_h = 240
    Yh, _ = _simulate_counts(true_params, T_h, dt,
                             np.random.default_rng(20261218), 'poisson')
    true_res = FitResult(
        params=_copy_params(true_params), fit_loglik_laplace=float(true_ll),
        em_iterations=0, converged=True,
        z_mean=np.zeros((1, k)), z_var=np.zeros((1, k, k)),
        cross_cov=np.zeros((0, k, k)), arm='poisson', dt=dt)
    origins = list(range(20, 220, 10))
    N_grid = 40
    S_draws = 64
    seed_base = 424242

    def score(obj):
        total = 0.0
        cnt = 0
        for org in origins:
            pmf = predictive_count_pmf(
                obj, Yh[:org + 1], 1, N_grid, seed_base + org, S_draws)
            ynext = Yh[org + 1]
            p = pmf[np.arange(n), np.minimum(ynext, N_grid)]
            total += float(np.sum(np.log(np.maximum(p, 1e-300))))
            cnt += n
        return total / cnt

    true_score = score(true_res)
    fit_score = score(res)
    rel_gap = (true_score - fit_score) / max(1e-12, abs(fit_score))
    ok_c = (fit_score >= true_score) or (rel_gap <= 0.05)
    detail_c = (f'true_score={true_score:.5f} fitted_score={fit_score:.5f} '
                f'rel_gap={rel_gap:.4f} origins={len(origins)}')
    return {'checks': {
        'loglik': {'ok': bool(ok_a), 'detail': detail_a},
        'subspace': {'ok': bool(ok_b), 'detail': detail_b},
        'predictive': {'ok': bool(ok_c), 'detail': detail_c},
    }}


if __name__ == '__main__':
    import sys
    result = _selftest()
    sys.exit(0 if result['ok'] else 1)

