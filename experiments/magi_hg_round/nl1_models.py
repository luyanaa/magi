"""Exact fixed-chart switching and smooth nonlinear dynamics for sealed NL1.

The continuous chart coordinate x_t is observed during fitting/filtering.  Regime
z_t governs the transition x_t -> x_{t+1} for t = 0..n-2.  There is no hidden
continuous-state posterior outside the fixed chart; this module implements exactly
that contract.

Indexing conventions (do not change; tests pin them):
  L[t, k]    = log p(x_{t+1} | x_t, z_t=k), t = 0..n-2
  T[t, i, j] = p(z_{t+1}=j | z_t=i, x_t),   t = 0..n-3 inside one observed window
  alpha[s]   = p(z_s | x_{0:s+1}),          s = 0..n-2  (filtered posterior)
  beta[t]    = p(z_t | x_{0:t}),            t = 0..n-1  (one-step regime prediction)
The final beta row beta[n-1] is the predictive distribution of the regime
governing the next, unobserved transition x_{n-1} -> x_n.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .nl0_residual_diagnostics import DiagnosticError

ARM_ORDER = ('linear', 'switch_mean', 'switch_cov', 'slds', 'rslds', 'smooth_nonlinear')
ARM_INDEX = {name: i for i, name in enumerate(ARM_ORDER)}
SWITCHING_ARMS = ('switch_mean', 'switch_cov', 'slds', 'rslds')
SLOPE_CAP = 0.995


def _as64(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64, order='C')


def spectral_cap(A: np.ndarray, cap: float = SLOPE_CAP) -> tuple[np.ndarray, float, bool]:
    norm = float(np.linalg.norm(A, ord=2))
    if not np.isfinite(norm):
        raise DiagnosticError('Nonfinite transition spectral norm')
    if norm > cap:
        return np.array(A * (cap / norm), dtype=np.float64, order='C'), norm, True
    return np.array(A, dtype=np.float64, order='C'), norm, False


def floor_spd(cov: np.ndarray, floor: float) -> np.ndarray:
    cov = (cov + cov.T) / 2.0
    eig, vec = np.linalg.eigh(cov)
    if not np.isfinite(eig).all():
        raise DiagnosticError('Nonfinite covariance eigenvalue')
    eig = np.maximum(eig, floor)
    return (vec * eig) @ vec.T


def fit_linear(x: np.ndarray, ridge: float, qfloor: float) -> dict:
    """Fit x_{t+1} = A x_t + b by ridge regression and residual covariance."""
    x = _as64(x)
    x0, x1 = x[:-1], x[1:]
    n, d = x0.shape
    xa = np.column_stack((x0, np.ones(n)))
    gram = xa.T @ xa / n
    penalty = np.eye(d + 1) * ridge
    penalty[d, d] = 0.0
    B = np.linalg.solve(gram + penalty, xa.T @ x1 / n)
    A_raw, b = B[:d].T.copy(order='C'), B[d].copy(order='C')
    A, norm, capped = spectral_cap(A_raw)
    residual = x1 - x0 @ A.T - b
    Q = floor_spd(residual.T @ residual / len(residual), qfloor)
    return {'A': A, 'b': b, 'Q': Q, 'spectral_norm_before_cap': norm, 'spectral_capped': capped,
            'residual': residual}


def _weighted_regression(x0: np.ndarray, x1: np.ndarray, w: np.ndarray, ridge: float) -> tuple[np.ndarray, np.ndarray]:
    sw = float(w.sum())
    if not np.isfinite(sw) or sw <= 1e-12:
        raise DiagnosticError('Weighted regression has no regime support')
    d = x0.shape[1]
    xa = np.column_stack((x0, np.ones(len(x0))))
    wxa = xa * w[:, None]
    gram = xa.T @ wxa / sw
    penalty = np.eye(d + 1) * ridge
    penalty[d, d] = 0.0
    B = np.linalg.solve(gram + penalty, wxa.T @ x1 / sw)
    return B[:d].T.copy(order='C'), B[d].copy(order='C')


def _chol_batch(covs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    chols, logdets = [], []
    for k, cov in enumerate(covs):
        try:
            c = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as exc:
            raise DiagnosticError(f'Regime covariance {k} is not positive definite') from exc
        diag = np.diag(c)
        if not np.isfinite(c).all() or np.any(diag <= 0):
            raise DiagnosticError(f'Regime covariance {k} has invalid Cholesky factor')
        chols.append(c)
        logdets.append(float(2.0 * np.log(diag).sum()))
    return np.stack(chols), np.array(logdets)


def gaussian_logpdf_batch(x: np.ndarray, means: np.ndarray, chols: np.ndarray, logdets: np.ndarray) -> np.ndarray:
    """Log N(x_t; mean_k, cov_k); x rows t, means rows (t,k,d). Returns (t,k)."""
    diff = x[:, None, :] - means[None, :, :] if means.ndim == 2 else x[:, None, :] - means
    dim = x.shape[1]
    K = chols.shape[0]
    solve = np.empty((len(x), K, dim))
    for k in range(K):
        solve[:, k, :] = np.linalg.solve(chols[k], diff[:, k, :].T).T
    sq = np.einsum('tkd,tkd->tk', solve, solve)
    return -0.5 * (dim * np.log(2.0 * np.pi) + logdets[None, :] + sq)


def softmax_last(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def recurrent_matrix(params: np.ndarray, xrows: np.ndarray) -> np.ndarray:
    """Transition tensor T[t,i,j] from parameter block (K, K-1, d+1); last class baseline."""
    K, _, width = params.shape
    xa = np.column_stack((xrows, np.ones(len(xrows))))
    T = np.empty((len(xrows), K, K))
    zeros = np.zeros(len(xrows))
    for i in range(K):
        nonbase = xa @ params[i].T
        logits = np.column_stack((nonbase, zeros))
        T[:, i, :] = softmax_last(logits)
    return T


def nonrecurrent_tensor(P: np.ndarray, n: int) -> np.ndarray:
    return np.broadcast_to(P, (n, *P.shape)).copy(order='C')


@dataclass(frozen=True)
class Emission:
    """Regime-conditional linear-Gaussian transition density.

    A (K,d,d), b (K,d), Q (K,d,d).  For switch_mean/switch_cov, A and b carry a
    single shared row while Q carries the regime count; means() broadcasts the
    shared linear part and adds delta when present.
    """
    kind: str
    A: np.ndarray
    b: np.ndarray
    delta: np.ndarray | None
    Q: np.ndarray
    chols: np.ndarray
    logdets: np.ndarray

    def means(self, xrows: np.ndarray) -> np.ndarray:
        K = self.Q.shape[0]
        d = self.A.shape[-1]
        out = np.empty((len(xrows), K, d))
        if self.kind == 'linear':
            out[:, 0, :] = xrows @ self.A[0].T + self.b[0]
        elif self.kind in ('switch_mean', 'switch_cov'):
            shared = xrows @ self.A[0].T + self.b[0]
            for k in range(K):
                out[:, k, :] = shared if self.delta is None else shared + self.delta[k]
        elif self.kind == 'slds':
            for k in range(K):
                out[:, k, :] = xrows @ self.A[k].T + self.b[k]
        else:
            raise DiagnosticError(f'Unknown emission kind {self.kind}')
        return out

    def logpdf(self, xnext: np.ndarray, xrows: np.ndarray) -> np.ndarray:
        return gaussian_logpdf_batch(xnext, self.means(xrows), self.chols, self.logdets)


def make_emission(kind: str, A: np.ndarray, b: np.ndarray, Q: np.ndarray, qfloor: float,
                  delta: np.ndarray | None = None) -> Emission:
    if kind in ('linear', 'switch_mean', 'switch_cov'):
        A3 = A[None, :, :] if A.ndim == 2 else A
        b2 = b[None, :] if b.ndim == 1 else b
    elif kind == 'slds':
        A3, b2 = A, b
    else:
        raise DiagnosticError(f'Unknown emission kind {kind}')
    if Q.ndim == 2:
        Q = Q[None, :, :]
    K = Q.shape[0]
    if kind == 'slds' and A3.shape[0] != K:
        raise DiagnosticError('Emission slope/covariance regime count mismatch')
    Qf = np.stack([floor_spd(Q[k], qfloor) for k in range(K)])
    chols, logdets = _chol_batch(Qf)
    return Emission(kind, np.ascontiguousarray(A3), np.ascontiguousarray(b2),
                    None if delta is None else np.ascontiguousarray(delta), Qf, chols, logdets)


@dataclass(frozen=True)
class ArmParameters:
    name: str
    K: int
    emission: Emission | None
    transition_kind: str  # 'markov' (K,K) or 'recurrent' (K,K-1,d+1)
    transition: np.ndarray
    nonlinear: dict | None
    support: np.ndarray | None
    converged: bool
    iterations: int
    loglik: float
    spectral_norms: tuple[float, ...]

    def transition_tensor(self, xrows: np.ndarray) -> np.ndarray:
        """T[t,i,j] = p(z_{t+1}=j | z_t=i, xrows[t])."""
        if self.transition_kind == 'markov':
            return nonrecurrent_tensor(self.transition, len(xrows))
        return recurrent_matrix(self.transition, xrows)

    def emission_means(self, xrows: np.ndarray) -> np.ndarray:
        if self.emission is not None:
            return self.emission.means(xrows)
        nl = self.nonlinear
        z = np.tanh(xrows @ nl['V'].T)
        mean = xrows @ nl['A'].T + nl['b'] + z @ nl['U'].T
        return mean[:, None, :]

    def emission_chols(self) -> tuple[np.ndarray, np.ndarray]:
        if self.emission is not None:
            return self.emission.chols, self.emission.logdets
        return self.nonlinear['chol'][None, :, :], np.array([self.nonlinear['logdet']])

    def emission_covs(self) -> np.ndarray:
        if self.emission is not None:
            return self.emission.Q
        return self.nonlinear['Q'][None, :, :]

    def emission_logpdf(self, xnext: np.ndarray, xrows: np.ndarray) -> np.ndarray:
        means = self.emission_means(xrows)
        chols, logdets = self.emission_chols()
        return gaussian_logpdf_batch(xnext, means, chols, logdets)


def forward_filter(model: ArmParameters, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Causal filtered posteriors alpha and regime predictions beta for one window."""
    x = _as64(x)
    n = len(x)
    K = model.K
    if n < 2:
        raise DiagnosticError('Need at least two chart frames for causal filtering')
    L = model.emission_logpdf(x[1:], x[:-1])
    # beta[t+1] needs transition z_t -> z_{t+1} for t up to n-2, input x_t.
    T = model.transition_tensor(x[:-1]) if K > 1 else np.ones((n - 1, 1, 1))
    alpha = np.empty((n - 1, K))
    beta = np.empty((n, K))
    row = np.full(K, 1.0 / K)
    beta[0] = row
    loglik = 0.0
    for t in range(n - 1):
        shift = float(L[t].max())
        obs = row * np.exp(L[t] - shift)
        total = float(obs.sum())
        if not np.isfinite(total) or total <= 0:
            raise DiagnosticError('Causal filter encountered zero predictive support')
        alpha[t] = obs / total
        loglik += np.log(total) + shift
        # T[t] (input x_t) governs z_t -> z_{t+1}; T rows exist through t = n-2,
        # so every iteration also yields beta[t+1], including the final row.
        row = alpha[t] @ T[t]
        s = float(row.sum())
        if not np.isfinite(s) or s <= 0:
            raise DiagnosticError('Causal filter produced invalid regime prediction')
        row /= s
        beta[t + 1] = row
    return alpha, beta, float(loglik)


def forward_backward(model: ArmParameters, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Exact scaled forward-backward for the regime chain of one observed window.

    Returns gamma rows over z_t (t=0..n-2), xi[t,i,j]=p(z_t=i,z_{t+1}=j|x) for
    t=0..n-3, the observed log-likelihood, and the emission log-density matrix.
    """
    x = _as64(x)
    n = len(x)
    K = model.K
    if n < 3:
        raise DiagnosticError('Need at least three chart frames for switching EM')
    m = n - 1  # number of emissions / regime times
    L = model.emission_logpdf(x[1:], x[:-1])
    T = model.transition_tensor(x[:-2]) if K > 1 else np.ones((n - 2, 1, 1))
    shifts = L.max(axis=1)
    E = np.exp(L - shifts[:, None])

    alpha = np.zeros((m, K))
    scale = np.zeros(m)
    row = np.full(K, 1.0 / K)
    loglik = 0.0
    for t in range(m):
        obs = row * E[t]
        c = float(obs.sum())
        if not np.isfinite(c) or c <= 0:
            raise DiagnosticError('Forward recursion hit zero support')
        alpha[t] = obs / c
        scale[t] = c
        loglik += np.log(c) + float(shifts[t])
        if t < m - 1:
            row = alpha[t] @ T[t]

    beta = np.ones((m, K))
    xi = np.zeros((m - 1, K, K))
    back = np.ones(K)
    for t in range(m - 2, -1, -1):
        # beta[t](i) = (1/c_{t+1}) sum_j T[t,i,j] E[t+1,j] beta[t+1](j)
        back = (T[t] @ (E[t + 1] * back)) / scale[t + 1]
        beta[t] = back
    gamma = alpha * beta
    gs = gamma.sum(axis=1, keepdims=True)
    if not np.isfinite(gs).all() or np.any(gs <= 0):
        raise DiagnosticError('Backward posterior has zero support')
    gamma /= gs
    for t in range(m - 1):
        joint = alpha[t][:, None] * T[t] * (E[t + 1] * beta[t + 1])[None, :]
        s = float(joint.sum())
        if not np.isfinite(s) or s <= 0:
            raise DiagnosticError('Pairwise regime posterior has zero support')
        xi[t] = joint / s
    return gamma, xi, float(loglik), L


def _initial_labels(residual: np.ndarray, K: int, mode: str) -> np.ndarray:
    if mode == 'cov':
        feature = np.log(np.einsum('ij,ij->i', residual, residual) / residual.shape[1] + 1e-12)
    else:
        cov = residual.T @ residual / len(residual)
        vals, vecs = np.linalg.eigh(cov)
        u = vecs[:, -1].copy()
        j = int(np.argmax(np.abs(u)))
        if u[j] < 0:
            u = -u
        feature = residual @ u
    order = np.argsort(feature, kind='stable')
    ranks = np.empty(len(feature), dtype=np.intp)
    ranks[order] = np.arange(len(feature))
    labels = np.minimum((ranks * K) // len(feature), K - 1).astype(np.intp)
    magnitude = np.einsum('ij,ij->i', residual, residual)
    farthest = np.argsort(-magnitude, kind='stable')
    cursor = 0
    for k in range(K):
        if not np.any(labels == k):
            while cursor < len(farthest) and np.sum(labels == labels[farthest[cursor]]) <= 1:
                cursor += 1
            if cursor >= len(farthest):
                raise DiagnosticError('Cannot construct non-empty initial regime bins')
            labels[farthest[cursor]] = k
            cursor += 1
    return labels


def _initial_transition(labels: np.ndarray, K: int, pseudocount: float) -> np.ndarray:
    counts = np.full((K, K), pseudocount)
    for a, b in zip(labels[:-1], labels[1:]):
        counts[a, b] += 1.0
    return counts / counts.sum(axis=1, keepdims=True)


def _fit_recurrent(xi: np.ndarray, xtrans: np.ndarray, l2: float) -> tuple[np.ndarray, bool]:
    """Weighted multinomial logistic recurrence, final class as baseline.

    Objective: -sum_t,i,j xi[t,i,j] log p(z_{t+1}=j|z_t=i,x_t) + l2 * sum slopes^2.
    For source row i with per-time total weight W, the derivative wrt the nonbase
    logit coefficients of class l is sum_t (p_l * W - w_l) * xa_t.
    """
    K = xi.shape[2]
    d = xtrans.shape[1]
    xa = np.column_stack((xtrans, np.ones(len(xtrans))))
    size = K * (K - 1) * (d + 1)

    def unpack(theta: np.ndarray) -> np.ndarray:
        return theta.reshape(K, K - 1, d + 1)

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        params = unpack(theta)
        grad = np.zeros_like(params)
        value = 0.0
        for i in range(K):
            wrow = xi[:, i, :]  # (rows, K) expected counts
            W = wrow.sum(axis=1)  # total count of source regime i per time
            logits = np.column_stack((xa @ params[i].T, np.zeros(len(xa))))
            logp = logits - logsumexp(logits, axis=1, keepdims=True)
            value -= float((wrow * logp).sum())
            probs = np.exp(logp)
            coeff = probs[:, :K - 1] * W[:, None] - wrow[:, :K - 1]
            grad[i] = coeff.T @ xa
        pen = params[:, :, :d]
        value += l2 * float(np.einsum('ijk,ijk->', pen, pen))
        grad[:, :, :d] += 2.0 * l2 * pen
        return float(value), grad.reshape(size)

    result = minimize(objective, np.zeros(size), jac=True, method='L-BFGS-B',
                      options={'maxiter': 300, 'ftol': 1e-10, 'gtol': 1e-6, 'maxls': 30})
    return unpack(result.x), bool(result.success)


def fit_switching(arm: str, x: np.ndarray, K: int, linear: dict, cfg: dict) -> ArmParameters:
    """Fit one nonrecurrent switching control or SLDS by exact observed-state EM.

    Each iteration performs one M-step at the current posterior followed by the
    exact E-step; retained parameters are those that produced the final posterior
    and log-likelihood.  No restarts, no post-hoc repair.
    """
    x = _as64(x)
    n, d = x.shape
    qfloor = cfg['covariance_eigenvalue_floor']
    shrinkage = cfg['regime_covariance_shrinkage_to_linear']
    ridge = cfg['regression_ridge']
    pseudocount = cfg['initial_transition_pseudocount']
    mode = 'cov' if arm == 'switch_cov' else 'mean'
    labels = _initial_labels(linear['residual'], K, mode)
    P = _initial_transition(labels, K, pseudocount)
    A, b, Qlin, res = linear['A'], linear['b'], linear['Q'], linear['residual']
    gamma = np.zeros((n - 1, K))
    gamma[np.arange(n - 1), labels] = 1.0
    xi = np.zeros((n - 2, K, K))
    for t in range(n - 2):
        xi[t, labels[t], labels[t + 1]] = 1.0
    prev_ll = -np.inf
    converged, iterations, loglik = False, 0, -np.inf
    norms: list[float] = []
    model: ArmParameters | None = None

    for iteration in range(1, int(cfg['max_iterations']) + 1):
        iterations = iteration
        if arm == 'switch_mean':
            delta = np.zeros((K, d))
            for k in range(K):
                sw = float(gamma[:, k].sum())
                if sw <= 1e-12:
                    raise DiagnosticError(f'{arm}: regime {k} lost all support during EM')
                delta[k] = (gamma[:, k] @ res) / (sw + cfg['mean_offset_ridge'])
            emission = make_emission('switch_mean', A, b, np.broadcast_to(Qlin, (K, d, d)).copy(), qfloor, delta=delta)
        elif arm == 'switch_cov':
            qs = []
            for k in range(K):
                w = gamma[:, k]
                sw = float(w.sum())
                if sw <= 1e-12:
                    raise DiagnosticError(f'{arm}: regime {k} lost all support during EM')
                raw = (res * w[:, None]).T @ res / sw
                qs.append((1.0 - shrinkage) * raw + shrinkage * Qlin)
            emission = make_emission('switch_cov', A, b, np.stack(qs), qfloor)
        elif arm == 'slds':
            As, bs, qs, norms = [], [], [], []
            for k in range(K):
                w = gamma[:, k]
                if float(w.sum()) <= 1e-12:
                    raise DiagnosticError(f'{arm}: regime {k} lost all support during EM')
                Ak, bk = _weighted_regression(x[:-1], x[1:], w, ridge)
                Ak, norm, _ = spectral_cap(Ak)
                rk = x[1:] - x[:-1] @ Ak.T - bk
                sw = float(w.sum())
                raw = (rk * w[:, None]).T @ rk / sw
                As.append(Ak)
                bs.append(bk)
                qs.append((1.0 - shrinkage) * raw + shrinkage * Qlin)
                norms.append(norm)
            emission = make_emission('slds', np.stack(As), np.stack(bs), np.stack(qs), qfloor)
        else:
            raise DiagnosticError(f'{arm} is not a nonrecurrent switching fit')

        counts = xi.sum(axis=0) + pseudocount
        P = counts / counts.sum(axis=1, keepdims=True)
        model = ArmParameters(arm, K, emission, 'markov', P, None, None, False, iteration, -np.inf, tuple(norms))
        gamma, xi, ll, _ = forward_backward(model, x)
        loglik = ll
        if iteration > 1 and np.isfinite(prev_ll):
            rel = (ll - prev_ll) / max(1.0, abs(prev_ll))
            if rel < float(cfg['relative_loglik_tolerance']):
                converged = True
                break
        prev_ll = ll
    if model is None:
        raise DiagnosticError(f'{arm}: no EM iteration completed')
    support = gamma.sum(axis=0)
    return ArmParameters(arm, K, model.emission, 'markov', model.transition, None, support,
                         converged, iterations, float(loglik), model.spectral_norms)


def fit_rslds(x: np.ndarray, slds: ArmParameters, cfg: dict) -> ArmParameters:
    """Recurrent transition EM with emissions inherited bitwise from matched SLDS."""
    x = _as64(x)
    K = slds.K
    gamma0, xi0, _, _ = forward_backward(slds, x)
    labels = gamma0.argmax(axis=1)
    xi = np.zeros_like(xi0)
    for t in range(len(xi)):
        xi[t, labels[t], labels[t + 1]] = 1.0
    prev_ll = -np.inf
    converged, iterations, loglik = False, 0, -np.inf
    params = np.zeros((K, K - 1, x.shape[1] + 1))
    xtrans = x[:-2]
    model = ArmParameters('rslds', K, slds.emission, 'recurrent', params, None, None, False, 0, -np.inf, ())
    gamma = gamma0
    for iteration in range(1, int(cfg['max_iterations']) + 1):
        iterations = iteration
        params, _ = _fit_recurrent(xi, xtrans, cfg['recurrent_transition_l2'])
        model = ArmParameters('rslds', K, slds.emission, 'recurrent', params, None, None, False, iteration, -np.inf, ())
        gamma, xi, ll, _ = forward_backward(model, x)
        loglik = ll
        if iteration > 1 and np.isfinite(prev_ll):
            rel = (ll - prev_ll) / max(1.0, abs(prev_ll))
            if rel < float(cfg['relative_loglik_tolerance']):
                converged = True
                break
        prev_ll = ll
    support = gamma.sum(axis=0)
    return ArmParameters('rslds', K, slds.emission, 'recurrent', params, None, support,
                         converged, iterations, float(loglik), ())


def _nonlinear_unpack(theta: np.ndarray, d: int, r: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pos = 0
    A = theta[pos:pos + d * d].reshape(d, d); pos += d * d
    b = theta[pos:pos + d].copy(); pos += d
    U = theta[pos:pos + d * r].reshape(d, r); pos += d * r
    V = theta[pos:pos + r * d].reshape(r, d)
    return A, b, U, V


def fit_smooth_nonlinear(x: np.ndarray, linear: dict, rank: int, ridge: float, qfloor: float) -> ArmParameters:
    """Fit x_{t+1} = A x_t + b + U tanh(V x_t) + eps by deterministic L-BFGS-B."""
    x = _as64(x)
    x0, x1 = x[:-1], x[1:]
    n, d = x0.shape
    A0, b0 = linear['A'], linear['b']
    U0 = np.zeros((d, rank))
    V0 = np.zeros((rank, d))
    for j in range(rank):
        V0[j, j % d] = 0.1
        U0[:, j] = 0.01 if j % 2 == 0 else -0.01
    theta0 = np.concatenate((A0.reshape(-1), b0, U0.reshape(-1), V0.reshape(-1))).astype(np.float64)

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        A, b, U, V = _nonlinear_unpack(theta, d, rank)
        H = np.tanh(x0 @ V.T)
        mean = x0 @ A.T + b + H @ U.T
        R = mean - x1
        mse = float(np.einsum('ij,ij->', R, R) / (n * d))
        pen = sum(float(np.einsum('ij,ij->', B, B) / B.size) for B in (A, U, V))
        value = mse + ridge * pen
        G = (2.0 / (n * d)) * R
        dA = G.T @ x0
        db = G.sum(axis=0)
        dH = G @ U
        dZ = dH * (1.0 - H * H)
        dU = G.T @ H
        dV = dZ.T @ x0
        grad = np.concatenate((dA.reshape(-1) + 2 * ridge * A.reshape(-1) / A.size,
                               db,
                               dU.reshape(-1) + 2 * ridge * U.reshape(-1) / U.size,
                               dV.reshape(-1) + 2 * ridge * V.reshape(-1) / V.size))
        return float(value), grad

    result = minimize(objective, theta0, jac=True, method='L-BFGS-B',
                      options={'maxiter': 300, 'ftol': 1e-10, 'gtol': 1e-6, 'maxls': 30})
    A, b, U, V = _nonlinear_unpack(result.x, d, rank)
    A, norm, capped = spectral_cap(A)
    residual = x1 - (x0 @ A.T + b + np.tanh(x0 @ V.T) @ U.T)
    Q = floor_spd(residual.T @ residual / len(residual), qfloor)
    chol = np.linalg.cholesky(Q)
    logdet = float(2.0 * np.log(np.diag(chol)).sum())
    solve = np.linalg.solve(chol, residual.T).T
    sq = np.einsum('ij,ij->i', solve, solve)
    loglik = float((-0.5 * (d * np.log(2.0 * np.pi) + logdet + sq)).sum())
    nonlinear = {'A': A.copy(order='C'), 'b': b.copy(order='C'), 'U': U.copy(order='C'), 'V': V.copy(order='C'),
                 'Q': Q, 'chol': chol, 'logdet': logdet, 'optimizer_success': bool(result.success),
                 'optimizer_iterations': int(result.nit), 'objective': float(result.fun),
                 'spectral_norm_before_cap': norm, 'spectral_capped': capped}
    return ArmParameters('smooth_nonlinear', 1, None, 'markov', np.ones((1, 1)), nonlinear,
                         np.array([float(n - 1)]), bool(result.success), int(result.nit), loglik, (norm,))


def make_linear_model(linear: dict, qfloor: float = 1e-6) -> ArmParameters:
    emission = make_emission('linear', linear['A'], linear['b'], linear['Q'][None, :, :], qfloor)
    return ArmParameters('linear', 1, emission, 'markov', np.ones((1, 1)), None,
                         None, True, 1, 0.0, (linear['spectral_norm_before_cap'],))


def sample_categories(probs: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    c = np.cumsum(probs, axis=-1)
    c[..., -1] = 1.0
    return np.sum(uniforms[..., None] >= c, axis=-1).astype(np.intp)


def rollout(model: ArmParameters, initial_x: np.ndarray, initial_regime_probs: np.ndarray, frames: int,
            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Simulate latent paths for `frames` transitions after the origin.

    initial_x (draws, d) is the state at the origin.  initial_regime_probs
    (draws, K) is the predictive distribution of the regime governing the first
    transition.  Returns paths (draws, frames, d) and regimes (draws, frames)
    where regimes[:, s] governed the transition producing paths[:, s].
    """
    x = _as64(initial_x)
    draws, d = x.shape
    K = model.K
    probs = np.asarray(initial_regime_probs, dtype=np.float64)
    z = sample_categories(probs, rng.random((draws,)))
    paths = np.empty((draws, frames, d))
    regimes = np.empty((draws, frames), dtype=np.intp)
    chols, _ = model.emission_chols()
    current = x.copy(order='C')
    for t in range(frames):
        means = model.emission_means(current)
        mean = means[np.arange(draws), z]
        noise = rng.standard_normal((draws, d))
        chol_rows = chols[z]
        stepped = np.einsum('nij,nj->ni', chol_rows, noise) + mean
        if not np.isfinite(stepped).all():
            raise DiagnosticError('Nonfinite rollout state')
        paths[:, t, :] = stepped
        regimes[:, t] = z
        if t < frames - 1 and K > 1:
            T = model.transition_tensor(current)  # z_t -> z_{t+1} uses x_t, the pre-update state
            trans_probs = T[np.arange(draws), z]
            z = sample_categories(trans_probs, rng.random((draws,)))
        current = stepped
    return paths, regimes


def predictive_moment(model: ArmParameters, x_at_origin: np.ndarray, regime_probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact one-step predictive mean and covariance for a batch of origins."""
    x = _as64(x_at_origin)
    probs = np.asarray(regime_probs, dtype=np.float64)
    means = model.emission_means(x)
    mean = np.einsum('nk,nkd->nd', probs, means)
    covs = model.emission_covs()
    d = x.shape[1]
    cov = np.zeros((len(x), d, d))
    for ni in range(len(x)):
        for k in range(model.K):
            diff = means[ni, k] - mean[ni]
            cov[ni] += probs[ni, k] * (covs[k] + np.outer(diff, diff))
    return mean, cov


def mixture_logpdf_rows(xnext: np.ndarray, xrows: np.ndarray, model: ArmParameters, regime_probs: np.ndarray) -> np.ndarray:
    L = model.emission_logpdf(xnext, xrows)
    lw = np.log(np.maximum(regime_probs, 1e-300))
    return logsumexp(L + lw, axis=1)


def mean_prediction_log_nll(model: ArmParameters, x: np.ndarray, origins_relative: np.ndarray) -> float:
    """Mean one-step mixture predictive NLL at phase-relative origins t (target x[t+1])."""
    _, beta, _ = forward_filter(model, x)
    vals = []
    for t in origins_relative:
        t = int(t)
        if t < 0 or t + 1 > len(x) - 1:
            continue
        vals.append(-float(mixture_logpdf_rows(x[t + 1:t + 2], x[t:t + 1], model, beta[t:t + 1])[0]))
    if not vals or not np.isfinite(vals).all():
        raise DiagnosticError('No finite calibration predictive NLL')
    return float(np.mean(vals))
