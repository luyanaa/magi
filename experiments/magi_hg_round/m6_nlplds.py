"""Nonlinear latent-dynamics helpers for M6-2 (termination-archived experiment).

Only the ground-truth simulator survived the M6-2 gate-stage investigation:
the Gauss-Newton/exact-Hessian Laplace EM and one-shot posterior readouts all
failed simulation evidence (see results/magi_hg/m6_2_nonlinear_v1_termination_diagnostics.json
and docs/MAGI_HG_M6_2_NONLINEAR_RESULTS.zh-CN.md). The estimation/filtering/rollout
machinery was deleted with the termination; the diagnostics runner
experiments/magi_hg_round/m6_2_nonlinear.py carries self-contained copies of
the exact code paths that produced the archived numbers.
"""
from __future__ import annotations

import numpy as np

from .m6_plds import _as64, _sym_floor, _safe_exp


def _f_nl(z, A, D):
    """Nonlinear transition mean, z (...,k) -> (...,k): f(z) = A z + D tanh(z)."""
    return z @ A.T + np.tanh(z) @ D.T


def simulate_counts_nl(params, T, dt, rng, arm='poisson'):
    """Exact frozen-equation simulator for the nonlinear model (gate S1/S2)."""
    A = _as64(params['A'])
    D = _as64(params['D'])
    Q = _sym_floor(params['Q'], 1e-12)
    mu0 = _as64(params['mu0'])
    V0 = _sym_floor(params['V0'], 1e-12)
    C = _as64(params['C'])
    b = _as64(params['b'])
    k = A.shape[0]
    n = C.shape[0]
    Lq = np.linalg.cholesky(Q)
    Lv = np.linalg.cholesky(V0)
    z = np.empty((T, k))
    z[0] = mu0 + Lv @ rng.standard_normal(k)
    for t in range(T - 1):
        z[t + 1] = _f_nl(z[t], A, D) + Lq @ rng.standard_normal(k)
    eta = z @ C.T + b[None, :]
    lam = dt * _safe_exp(eta)
    if arm == 'poisson':
        Y = rng.poisson(np.maximum(lam, 1e-12)).astype(np.int32)
    else:
        r = _as64(params['r'])
        p = r[None, :] / (r[None, :] + lam)
        Y = rng.negative_binomial(r[None, :] * np.ones_like(lam), p).astype(np.int32)
    return Y, z

