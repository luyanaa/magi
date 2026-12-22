"""Wave-4 Z-P0-D1 model: decision-complexity scaling semi-synthetic validation.

Core structural fact (linear-Gaussian): the Kalman covariance trajectory given a subset S
is data-independent, so both the TRUE risk J(S) (deterministic) and the innovation sequence
statistics are exactly computable; only the mean realization depends on the simulated
trajectory. Implementation exploits this: covariances/gains are computed once per member
(to the maximum window, since nested windows share the trajectory prefix) and shared
across all replicates; mean propagation is vectorized over replicates.

Risk functional J(S): exact expectation of the validation estimator device — time-average
over t = 0..n-1 of the held-out (19 target channels) one-step prediction error, where the
error at time t has covariance C_held P_{t|t-1} C_held' + R_held, P_{0|-1} = p0. The only
noise in Ĵ_n is the variance of the quadratic form; there is no systematic bias, so
excess risk = J(Ŝ_n) - min_{S in bank} J(S) is measured with a consistent functional.
"""
from __future__ import annotations

import numpy as np


def subset_kalman_gains(a, q, c_anc, r_diag, sub, p0, n_steps):
    """Deterministic covariance propagation for a fixed observed subset.

    Returns k_gain (n_steps, d, len(sub)): the Kalman gain sequence. Data-independent
    (linear-Gaussian), so it is computed once per member and shared across replicates.
    k_gain[t] is the gain used when assimilating observation y_t.
    """
    d = a.shape[0]
    cs = c_anc[sub]
    rs = r_diag[sub]
    p = np.array(p0, dtype=np.float64, copy=True)
    k_gain = np.empty((n_steps, d, len(sub)))
    for t in range(n_steps):
        cpx = cs @ p
        s_inn = cpx @ cs.T + np.diag(rs)
        k = p @ cs.T @ np.linalg.inv(s_inn)
        p_post = p - k @ cpx
        p_post = 0.5 * (p_post + p_post.T)
        p_next = a @ p_post @ a.T + q
        p_next = 0.5 * (p_next + p_next.T)
        k_gain[t] = k
        p = p_next
    return k_gain


def true_online_mse(a, q, c_anc, c_held, r_diag, r_d1_held, sub, p0, n_steps):
    """True held-out one-step prediction MSE for subset S — fully deterministic.

    Exact expectation of the validation estimator device: time-average over
    t = 0..n_steps-1 of the held-out one-step prediction error, whose covariance
    is C_held P_{t|t-1} C_held' + R_held with P_{0|-1} = p0.
    """
    cs = c_anc[sub]
    rs = r_diag[sub]
    p = np.array(p0, dtype=np.float64, copy=True)
    acc = 0.0
    n_held = c_held.shape[0]
    for t in range(n_steps):
        # error at time t uses P_{t|t-1} BEFORE the t-th assimilation update
        cov_held = c_held @ p @ c_held.T
        acc += float(np.trace(cov_held)) + n_held * r_d1_held
        cpx = cs @ p
        s_inn = cpx @ cs.T + np.diag(rs)
        k = p @ cs.T @ np.linalg.inv(s_inn)
        p_post = p - k @ cpx
        p_post = 0.5 * (p_post + p_post.T)
        p_next = a @ p_post @ a.T + q
        p_next = 0.5 * (p_next + p_next.T)
        p = p_next
    return acc / (n_steps * n_held)


def simulate_validation_mse(a, q, c_anc, c_held, r_diag, r_d1_held, sub, p0, k_gain, n_steps, n_rep, rng):
    """Vectorized replicate simulation + filtering + held-out one-step validation MSE.

    Pre-simulates n_rep independent true trajectories (x0 ~ N(0, p0), matching the
    filter prior), runs the subset Kalman filter with the fixed precomputed gains
    (shared across replicates), and records the realized one-step-ahead prediction
    error on the HELD-OUT channels — Ĵ_n(S) measures the same functional as the
    true risk J(S), estimated on n samples of one noise realization.

    Returns (n_rep, n_steps) per-time held-out mean squared one-step prediction error.
    """
    d = a.shape[0]
    n_sub = len(sub)
    cs = c_anc[sub]
    rs = r_diag[sub]

    la = np.linalg.cholesky(p0 + 1e-12 * np.eye(d))
    lq = np.linalg.cholesky(q + 1e-12 * np.eye(d))

    # --- pre-simulate true trajectories and subset observations ---
    x = rng.standard_normal((n_rep, d)) @ la.T
    xs = np.empty((n_rep, n_steps, d))
    ys = np.empty((n_rep, n_steps, n_sub))
    for t in range(n_steps):
        v = rng.standard_normal((n_rep, n_sub)) * np.sqrt(rs)
        ys[:, t] = x @ cs.T + v
        xs[:, t] = x
        x = x @ a.T + rng.standard_normal((n_rep, d)) @ lq.T

    # --- filter with fixed gains; record held-out one-step prediction errors ---
    m = np.zeros((n_rep, d))
    errsq = np.zeros((n_rep, n_steps))
    m_pred = np.zeros((n_rep, d))  # one-step-ahead mean prediction for time 0 (zero init)
    for t in range(n_steps):
        err_h = xs[:, t] @ c_held.T - m_pred @ c_held.T
        errsq[:, t] = np.mean(err_h ** 2, axis=1) + r_d1_held
        innov = ys[:, t] - m_pred @ cs.T
        m = m_pred + innov @ k_gain[t].T
        m_pred = m @ a.T
    return errsq
