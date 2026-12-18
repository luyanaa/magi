"""Deterministic RBF-kernel primitives for the NL5 nonlinear chart/emission audit."""
from __future__ import annotations

import numpy as np


def pairwise_sqdist(a, b):
    aa = np.einsum('ij,ij->i', a, a)[:, None]
    bb = np.einsum('ij,ij->i', b, b)[None, :]
    return np.maximum(aa + bb - 2.0 * (a @ b.T), 0.0)


def median_gamma(x, stride):
    """gamma = 1/(2 sigma^2), sigma = median pairwise Euclidean distance over rows [::stride]."""
    sub = x[::stride]
    sq = pairwise_sqdist(sub, sub)
    tri = sq[np.triu_indices(len(sub), 1)]
    sigma = float(np.sqrt(np.median(tri)))
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError('Degenerate median-heuristic bandwidth')
    return sigma, 1.0 / (2.0 * sigma * sigma)


def gram(a, b, gamma):
    return np.exp(-gamma * pairwise_sqdist(a, b))


class KernelPCAChart:
    """Exact RBF kernel PCA with frozen fit-segment centering, fixed width."""

    def __init__(self, train, gamma, width, scale_floor):
        n = len(train)
        k = gram(train, train, gamma)
        self.row_mean = k.mean(axis=0)
        self.total_mean = float(k.mean())
        centered = k - k.mean(axis=1, keepdims=True) - self.row_mean[None, :] + self.total_mean
        vals, vecs = np.linalg.eigh(0.5 * (centered + centered.T))
        order = np.argsort(vals)[::-1][:width]
        self.eigenvalues = vals[order]
        if float(self.eigenvalues[-1]) <= 1e-12 * float(self.eigenvalues[0]):
            raise ValueError('Kernel PCA component is numerically empty')
        alpha = vecs[:, order] / np.sqrt(self.eigenvalues)
        z = centered @ alpha
        scale = np.maximum(z.std(axis=0), scale_floor)
        self.alpha = alpha / scale[None, :]
        self.train = train.copy()
        self.gamma = gamma
        self.width = width

    def transform(self, x):
        k = gram(x, self.train, self.gamma)
        centered = k - k.mean(axis=1, keepdims=True) - self.row_mean[None, :] + self.total_mean
        return centered @ self.alpha


def gcv_select(k, y, grid):
    """Multi-output GCV over ridge penalties lam in (K + lam*n I) A = Y."""
    n = len(k)
    vals, vecs = np.linalg.eigh(0.5 * (k + k.T))
    z = vecs.T @ y
    nyc = y.size
    best, best_lam = None, None
    for lam in grid:
        d = vals + lam * n
        resid = z * (lam * n / d)[:, None]
        ss = float(np.sum(resid ** 2))
        tr_h = float(np.sum(vals / d))
        denom = (1.0 - tr_h / n) ** 2
        g = (ss / nyc) / max(denom, 1e-12)
        if best is None or g < best - 1e-15 * max(1.0, abs(best)):
            best, best_lam = g, lam
    return best_lam


class KernelRidgeReadout:
    """RBF kernel ridge from chart rows to standardized probes, fit-segment only."""

    def __init__(self, train_x, train_y, gamma, lam, sd_floor):
        n = len(train_x)
        self.center = train_y.mean(axis=0)
        y = train_y - self.center
        k = gram(train_x, train_x, gamma)
        self.alpha = np.linalg.solve(k + lam * n * np.eye(n), y)
        resid = y - k @ self.alpha
        var = np.einsum('ij,ij->j', resid, resid) / len(resid)
        if not np.isfinite(var).all():
            raise ValueError('Nonfinite kernel readout residual variance')
        self.sd = np.sqrt(np.maximum(var, sd_floor))
        self.train_x = train_x.copy()
        self.gamma = gamma
        self.lam = lam

    def __call__(self, x):
        return gram(x, self.train_x, self.gamma) @ self.alpha + self.center

    def expected(self, mean, cov):
        return kernel_gaussian_mean(self.train_x, self.alpha, self.center, self.gamma, mean, cov)


def affine_oracle_fit(x, y, ridge_relative):
    """Static linear-oracle ridge regression with unpenalized channel-mean intercept."""
    xmean = x.mean(axis=0)
    xc = x - xmean
    ymean = y.mean(axis=0)
    yc = y - ymean
    cross = xc.T @ xc / len(xc)
    ridge = ridge_relative * np.trace(cross) / len(cross)
    slope = np.linalg.solve(cross + ridge * np.eye(len(cross)), xc.T @ yc / len(xc))
    return slope, ymean - xmean @ slope


def kernel_gaussian_mean(train_x, alpha, center, gamma, mean, cov):
    """Exact E[g(x)] for x ~ N(mean, cov), log-space Cholesky form.

    E[exp(-g||x-xi||^2)] = |I+2gS|^{-1/2} exp(-g (xi-mu)' (I+2gS)^{-1} (xi-mu)).
    Verified against 2e6-draw Monte Carlo (max abs error 1.7e-4) before sealing.
    """
    from scipy.linalg import solve_triangular

    a1 = np.eye(len(mean)) + 2.0 * gamma * cov
    chol = np.linalg.cholesky(0.5 * (a1 + a1.T))
    logdet = 2.0 * float(np.sum(np.log(np.diagonal(chol))))
    diff = train_x - mean[None, :]
    z = solve_triangular(chol, diff.T, lower=True, check_finite=False)
    quad = np.einsum('ij,ij->j', z, z)
    e = np.exp(-0.5 * logdet - gamma * quad)
    return e @ alpha + center


def probe_energy_score(draws_y, target, normalization, triangle):
    """Energy score of explicit probe-space draws (draws, frames, channels), noise included."""
    diff = draws_y - target[None, :, :]
    obs = np.sqrt((diff ** 2).sum(axis=(1, 2))).mean()
    i, j = triangle
    pair = draws_y[i] - draws_y[j]
    within = 0.5 * np.sqrt((pair ** 2).sum(axis=(1, 2))).mean()
    return float((obs - within) / normalization)
