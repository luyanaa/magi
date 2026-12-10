"""Deterministic reduced-RBF kernel machinery with blocked time-series cross-validation.

NL5-Fix repair instruments: per-input-space bandwidths, K=5 contiguous blocked CV with
descending tie-broken selection, honest out-of-fold residual estimation, and nested
linear+kernel-residual oracles. Centers are a fixed subset of fit rows; every machine
in a fish shares the same time grid so folds are aligned across spaces.
"""
from __future__ import annotations

import numpy as np

from .nl5_kernel import pairwise_sqdist, gram, affine_oracle_fit, kernel_gaussian_mean

N_CENTERS = 1024
N_FOLDS = 5
MULT_GRID = (4.0, 1.0, 0.25)  # descending: ties retain the larger multiplier
LAM_GRID = (10.0, 1.0, 0.1, 0.01, 0.001, 0.0001)  # descending: ties then retain the larger penalty
TIE_RELATIVE = 1e-12


def center_indices(n_rows):
    """Near-uniform indices over [0, n_rows): unique(round(linspace(0, n-1, 1024)))."""
    idx = np.unique(np.round(np.linspace(0, n_rows - 1, N_CENTERS)).astype(np.int64))
    if len(idx) < N_CENTERS:
        raise ValueError(f'Center grid degenerate: {len(idx)} unique rows of {n_rows}')
    return idx


def fold_blocks(n_centers):
    """Five contiguous center-row blocks; remainder rows go one extra to the earliest folds."""
    base, rem = divmod(n_centers, N_FOLDS)
    blocks, start = [], 0
    for f in range(N_FOLDS):
        size = base + (1 if f < rem else 0)
        blocks.append(np.arange(start, start + size))
        start += size
    return blocks


class ReducedKernelRidge:
    """RBF kernel ridge on a fixed center subset with blocked-CV hyperparameter selection.

    Inputs are exactly the center rows (x) and their targets (y). Bandwidth anchor:
    sigma = median pairwise Euclidean distance over center rows; candidates gamma0*mult
    for mult in (4, 1, 0.25). Penalty lam*n_train*I for lam in (10,...,1e-4). Selection
    minimizes mean held-out squared error over the five folds, iterating mult and lam in
    descending order and updating only on strict improvement (relative tolerance 1e-12),
    so ties retain the larger multiplier and then the larger penalty. The final machine
    refits on all center rows at the selected hyperparameters.
    """

    def __init__(self, center_x, center_y, folds):
        n = len(center_x)
        if n < N_FOLDS * 8:
            raise ValueError('Center row count too small for blocked selection')
        if len(center_y) != n:
            raise ValueError('Center target row count mismatch')
        self.center = center_y.mean(axis=0)
        y = center_y - self.center
        d2 = pairwise_sqdist(center_x, center_x)
        tri = d2[np.triu_indices(n, 1)]
        self.sigma = float(np.sqrt(np.median(tri)))
        if not np.isfinite(self.sigma) or self.sigma <= 0.0:
            raise ValueError('Degenerate median-heuristic bandwidth')
        self.gamma0 = 1.0 / (2.0 * self.sigma * self.sigma)
        all_idx = np.arange(n)
        best, best_key, best_oof = None, None, None
        errors = {}
        for mult in MULT_GRID:
            gamma = self.gamma0 * mult
            k_full = np.exp(-gamma * d2)
            fold_state = []
            for f in folds:
                tr = np.setdiff1d(all_idx, f)
                ktt = k_full[np.ix_(tr, tr)]
                vals, vecs = np.linalg.eigh(0.5 * (ktt + ktt.T))
                z = vecs.T @ y[tr]
                fold_state.append((f, tr, vals, vecs, z))
            for lam in LAM_GRID:
                ss, count = 0.0, 0
                oof = np.empty_like(y)
                for f, tr, vals, vecs, z in fold_state:
                    d = vals + lam * len(tr)
                    alpha = vecs @ (z / d[:, None])
                    pred = k_full[np.ix_(f, tr)] @ alpha
                    resid = y[f] - pred
                    ss += float(np.sum(resid ** 2))
                    count += resid.size
                    oof[f] = pred
                err = ss / count
                errors[f'mult{mult:g}_lam{lam:g}'] = err
                if best is None or err < best * (1.0 - TIE_RELATIVE):
                    best, best_key, best_oof = err, (mult, lam), oof
        self.mult, self.lam = best_key
        self.gamma = self.gamma0 * self.mult
        self.cv_error = best
        self.cv_errors = errors
        self.oof_resid = y - best_oof
        k_sel = np.exp(-self.gamma * d2)
        self.alpha = np.linalg.solve(k_sel + self.lam * n * np.eye(n), y)
        self.train_x = center_x.copy()

    def residual_sd(self, floor):
        """Diagonal sd of out-of-fold residuals at the selected hyperparameters."""
        var = np.einsum('ij,ij->j', self.oof_resid, self.oof_resid) / len(self.oof_resid)
        if not np.isfinite(var).all():
            raise ValueError('Nonfinite out-of-fold residual variance')
        return np.sqrt(np.maximum(var, floor))

    def __call__(self, x):
        return gram(x, self.train_x, self.gamma) @ self.alpha + self.center

    def expected(self, mean, cov):
        return kernel_gaussian_mean(self.train_x, self.alpha, self.center, self.gamma, mean, cov)


def nested_oracle_fit(fit_x, fit_y, center_row_positions, center_x, center_y, folds, ridge_relative):
    """Nested linear+kernel-residual oracle; kernel stage fits blocked out-of-fold residuals.

    fit_x/fit_y: ALL fit-segment input rows and probe targets (linear stage).
    center_row_positions: fit-row index of each center row.
    center_x/center_y: center rows and their targets; folds: center-index blocks.
    The final linear stage is affine_oracle_fit on all fit rows. Kernel-stage targets
    are blocked out-of-fold linear residuals on center rows: per fold the linear ridge
    refits on all fit rows outside the closed time span of the fold's center rows and
    residuals of the held-out center rows are collected. Evaluation composes
    full-linear(x) + machine(x); the machine's channel-mean intercept folds back the
    residual mean (near zero in expectation).
    """
    full_slope, full_shift = affine_oracle_fit(fit_x, fit_y, ridge_relative)
    resid = np.empty_like(center_y)
    for f in folds:
        lo = int(center_row_positions[f[0]])
        hi = int(center_row_positions[f[-1]])
        keep = np.ones(len(fit_x), dtype=bool)
        keep[lo:hi + 1] = False
        slope, shift = affine_oracle_fit(fit_x[keep], fit_y[keep], ridge_relative)
        resid[f] = center_y[f] - (center_x[f] @ slope + shift)
    machine = ReducedKernelRidge(center_x, resid, folds)
    return full_slope, full_shift, machine
