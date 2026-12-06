#!/usr/bin/env python3
"""A3c C1-C4: covariance-driven Gaussian innovations realization (analytic).

Everything here is computed from the exact projected autocovariance
``R_Z(k) = Cov(Z_{t+k}, Z_t)`` of the delay-projected process -- no Monte
Carlo.  For each environment and order ``n`` the tool builds a recursive
innovations realization in the prediction-state convention

    a_{t+1} = A a_t + K nu_t,   Z_t = C a_t + nu_t,
    nu_t ~ N(0, Omega),  a_t = E[H_t | Z_{<t}],

via a canonical-correlation (stochastic-subspace) construction of the
finite-past state, and checks:

* C1  finite-past oracle: one-step innovation covariance and multi-horizon
      conditional risk versus past length ``p`` (convergence);
* C2  block-Hankel singular spectrum versus ``(p, f)`` (candidate order);
* C3  legality of the realization: ``rho(A) < 1``, ``Omega`` PSD, and the
      state-covariance defect ``I - (A A^T + K Omega K^T)`` (exact zero only
      for an exact state; otherwise the model's stationary ``P`` is solved
      from ``P = A P A^T + K Omega K^T`` and the fit is measured by E_R);
* C4  closed-form output covariances
      ``Rhat(0) = C P C^T + Omega``,
      ``Rhat(k) = C A^{k-1} (A P C^T + K Omega)``,  k >= 1,
      the relative error ``E_R(n)``, the multi-horizon conditional
      prediction error ``E_pred(n)`` against the finite-past oracle, and the
      innovation diagnostics ``E_innov(n)`` (calibration versus the exact
      one-step innovation covariance, whiteness residual, PSD margin).

Environments (all Gaussian, so the oracle is exact):

* ``identity_markov``  -- ``Z_t = X_t`` (first-order VAR): r*(history) = 0
  but the recursive state order is the state dimension;
* ``white_ma``         -- ``F = 0``: no dynamics, yet a finite moving-average
  projection with a nontrivial realization;
* ``var1_delay``       -- data-calibrated Gaussian surrogate: VAR(1) fitted
  to the recording's calcium plus the fitted TDE-RICA projector.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


# --------------------------------------------------------------------------
# exact projected autocovariance
# --------------------------------------------------------------------------
def projected_autocovariance(operator: np.ndarray, stationary: np.ndarray,
                             projector: np.ndarray, width: int,
                             lags: int) -> np.ndarray:
    """``R_Z(k)`` for k = 0..lags, exact from the delay-projected VAR(1)."""
    channels = operator.shape[0]
    components = projector.shape[1]
    blocks = [projector[a * channels:(a + 1) * channels, :]
              for a in range(width)]

    def gamma(lag: int) -> np.ndarray:
        if lag >= 0:
            return np.linalg.matrix_power(operator, lag) @ stationary
        return (np.linalg.matrix_power(operator, -lag) @ stationary).T

    assert projector.shape[0] == width * channels

    result = np.zeros((lags + 1, components, components))
    for k in range(lags + 1):
        total = np.zeros((components, components))
        for a in range(width):
            for b in range(width):
                total += blocks[a].T @ gamma(k + a - b) @ blocks[b]
        # R_Z(k) is symmetric only for k = 0; for k >= 1 it is the
        # (generally asymmetric) cross-covariance Cov(Z_{t+k}, Z_t)
        result[k] = (total + total.T) * 0.5 if k == 0 else total
    return result


def _block_matrix(rows: list[int], cols: list[int],
                  autocovariance: np.ndarray, shift: int = 0) -> np.ndarray:
    """Cov(Z_{t+r_i}, Z_{t+c_j}) = R_Z(r_i - c_j + shift).

    ``R_Z(k) = Cov(Z_{t+k}, Z_t)`` is asymmetric for k >= 1, so the lag sign
    matters: Cov(Z_{t+r}, Z_{t+c}) = R_Z(r - c), with R_Z(-k) = R_Z(k)^T.
    """
    components = autocovariance.shape[1]
    out = np.zeros((len(rows) * components, len(cols) * components))
    for i, r_i in enumerate(rows):
        for j, c_j in enumerate(cols):
            lag = r_i - c_j + shift
            block = autocovariance[abs(lag)]
            out[i * components:(i + 1) * components,
                j * components:(j + 1) * components] = (
                block if lag >= 0 else block.T)
    return out


def finite_past_oracle(autocovariance: np.ndarray, past: int,
                       horizons: list[int],
                       include_current: bool = False) -> dict[str, Any]:
    """C1: optimal Gaussian predictor using the last ``past`` frames of Z.

    ``include_current=False`` (default) conditions on ``Z_{t-1..t-p}``, i.e.
    the *pre-observation* information set of the prediction state ``a_t``;
    ``include_current=True`` conditions on ``Z_{t..t-p+1}``, matching the
    *post-observation* set used by ``Zhat_{t+h|t} = C A^{h-1} a_{t+1}``.
    The two differ by one observation, which is worth ~24% of the 8-frame
    risk on the surrogate -- mixing them was the source of the apparent
    "better than optimal" prediction ratio.
    """
    rows_future = horizons
    rows_past = ([0] + [-1 - i for i in range(past - 1)]
                 if include_current else [-1 - i for i in range(past)])
    sigma_ff = _block_matrix(rows_future, rows_future, autocovariance)
    sigma_fp = _block_matrix(rows_future, rows_past, autocovariance)
    sigma_pp = _block_matrix(rows_past, rows_past, autocovariance)
    jitter = 1e-12 * max(
        float(np.trace(sigma_pp)) / sigma_pp.shape[0], 1e-300)
    sigma_pp = sigma_pp + jitter * np.eye(sigma_pp.shape[0])
    gain = np.linalg.solve(sigma_pp, sigma_fp.T)
    conditional = sigma_ff - sigma_fp @ gain
    conditional = (conditional + conditional.T) * 0.5
    components = autocovariance.shape[1]
    innovation = conditional[:components, :components]
    return {
        "past": int(past),
        "innovation_covariance": innovation,
        "innovation_trace": float(np.trace(innovation)),
        "conditional_covariance": conditional,
        "unexplained_trace": float(np.trace(conditional)),
        "jitter": float(jitter),
    }


def hankel_singular_values(autocovariance: np.ndarray, past: int,
                           future: int) -> np.ndarray:
    """C2: singular values of the positive-lag block Hankel matrix."""
    rows = [i for i in range(past)]
    cols = [j for j in range(future)]
    # H_{i,j} = R_Z(i + j + 1)
    components = autocovariance.shape[1]
    hankel = np.zeros((past * components, future * components))
    for i in rows:
        for j in cols:
            lag = i + j + 1
            if lag <= autocovariance.shape[0] - 1:
                hankel[i * components:(i + 1) * components,
                       j * components:(j + 1) * components] = \
                    autocovariance[lag]
    return np.linalg.svd(hankel, compute_uv=False)


def cca_realization(autocovariance: np.ndarray, past: int, order: int,
                    future: int) -> dict[str, Any]:
    """C3: canonical-correlation (stochastic-subspace) innovations model.

    The state is ``a_t = W^T P_t`` with ``P_t = (Z_{t-1}, ..., Z_{t-p})`` and
    ``W`` the top-``order`` past-side canonical directions between the past
    and the future window ``(Z_t, ..., Z_{t+f-1})`` (state covariance I).
    All system matrices follow from the covariance sequence alone.
    """
    components = autocovariance.shape[1]
    rows_past = [-1 - i for i in range(past)]
    rows_next = [0] + rows_past[:-1]          # past window shifted by one
    rows_future = list(range(future))
    sigma_pp = _block_matrix(rows_past, rows_past, autocovariance)
    sigma_np = _block_matrix(rows_next, rows_past, autocovariance)
    jitter = 1e-12 * max(float(np.trace(sigma_pp)) / sigma_pp.shape[0], 1e-300)
    sigma_pp = sigma_pp + jitter * np.eye(sigma_pp.shape[0])
    sigma_fp = _block_matrix([0], rows_past, autocovariance)
    sigma_pf = _block_matrix(rows_past, rows_future, autocovariance)
    sigma_ff = _block_matrix(rows_future, rows_future, autocovariance)
    sigma_ff = sigma_ff + jitter * np.eye(sigma_ff.shape[0])
    # whitened past and future -> CCA; past-side directions are left vectors
    lower = np.linalg.cholesky(sigma_pp)
    lower_future = np.linalg.cholesky(sigma_ff)
    whitened_cross = np.linalg.solve(
        lower, np.linalg.solve(lower_future, sigma_pf.T).T)
    u_full, singular, vh_full = np.linalg.svd(whitened_cross, full_matrices=False)
    order_effective = min(int(order), len(singular))
    w_matrix = np.linalg.solve(lower.T, u_full[:, :order_effective])
    a_matrix = w_matrix.T @ sigma_np @ w_matrix       # Cov(a_{t+1}, a_t)
    c_matrix = sigma_fp @ w_matrix                    # Cov(Z_t, a_t)
    cross_next = w_matrix.T @ _block_matrix(rows_next, [0], autocovariance)
    omega = autocovariance[0] - c_matrix @ c_matrix.T
    omega = (omega + omega.T) * 0.5
    # Cov(a_{t+1}, nu_t) = K Omega, so the state-update gain is K
    covariance_next = cross_next - a_matrix @ c_matrix.T
    spectrum, vectors = np.linalg.eigh(omega)
    inverse_omega = (vectors / np.maximum(spectrum, 1e-300)) @ vectors.T
    gain = covariance_next @ inverse_omega
    return {
        "order": int(order_effective),
        "A": a_matrix, "C": c_matrix, "K": gain, "Omega": omega,
        "covariance_next": covariance_next,
        "canonical_correlations": singular.tolist(),
        "canonical_tail": float(singular[order_effective - 1])
        if order_effective else 0.0,
        "state_covariance_defect": float(np.linalg.norm(
            np.eye(order_effective)
            - (a_matrix @ a_matrix.T + gain @ omega @ gain.T))),
        "lyapunov_conditioning": float(
            1.0 / max(1.0 - max(abs(np.linalg.eigvals(a_matrix))) ** 2, 1e-300))
        if order_effective else float("inf"),
    }


def predictor_state_realization(autocovariance: np.ndarray, past: int,
                               future: int, order: int,
                               jitter_scale: float = 1e-12) -> dict[str, Any]:
    """C3 (primary): multi-step predictor-state innovations realization.

    The state stacks the optimal multi-step predictions from the past,

        a_t = M P_t,  M = Cov(F_t, P_t) Cov(P_t)^-1,
        F_t = (Z_t, ..., Z_{t+f-1}),  P_t = (Z_{t-1}, ..., Z_{t-p}),

    so its first block is exactly the optimal one-step predictor
    ``E[Z_t | Z_{<t}]``.  After whitening and truncation to ``order``
    directions the model is

        s_{t+1} = A s_t + K nu_t,   Z_t = C s_t + nu_t,

    with ``nu_t`` the true one-step innovation (orthogonal to the past by
    construction), hence white, calibrated and causal -- the legality that a
    plain Hankel truncation does not provide.
    """
    components = autocovariance.shape[1]
    rows_past = [-1 - i for i in range(past)]
    rows_next = [0] + rows_past[:-1]
    rows_future = list(range(future))
    sigma_pp = _block_matrix(rows_past, rows_past, autocovariance)
    jitter = jitter_scale * max(
        float(np.trace(sigma_pp)) / sigma_pp.shape[0], 1e-300)
    sigma_pp = sigma_pp + jitter * np.eye(sigma_pp.shape[0])
    sigma_fp = _block_matrix(rows_future, rows_past, autocovariance)
    prediction = np.linalg.solve(sigma_pp, sigma_fp.T).T      # M (f*dz x p*dz)
    sigma_aa = prediction @ sigma_pp @ prediction.T
    sigma_aa = (sigma_aa + sigma_aa.T) * 0.5
    values, vectors = np.linalg.eigh(sigma_aa)
    order_full = np.argsort(values)[::-1]
    values, vectors = values[order_full], vectors[:, order_full]
    # numerical rank of the predictor covariance = McMillan degree estimate;
    # report the threshold sensitivity and the spectral gap at the cut
    rank_by_threshold = {
        f"{threshold:g}": int(np.sum(
            values > threshold * max(values[0], 1e-300)))
        for threshold in (1e-6, 1e-8, 1e-10, 1e-12)}
    rank_numeric = rank_by_threshold["1e-10"]
    order_effective = int(min(int(order), rank_numeric))
    window = 4
    low = max(rank_numeric - window, 0)
    high = min(rank_numeric + window, len(values))
    spectrum_window = [float(v / max(values[0], 1e-300))
                       for v in values[low:high]]
    gap_ratio = (float(values[rank_numeric - 1]
                       / max(values[rank_numeric], 1e-300))
                 if 0 < rank_numeric < len(values) else float("inf"))
    rank_report = {
        "n_requested": int(order),
        "n_effective": order_effective,
        "rank_by_threshold": rank_by_threshold,
        "spectrum_window_normalized": spectrum_window,
        "gap_ratio_at_rank": gap_ratio,
        "spectrum_window_start": low,
    }
    if order_effective < 1:
        return {"order": 0, "A": np.zeros((0, 0)), "C": np.zeros((0, 0)),
                "K": np.zeros((0, 0)), "Omega": np.zeros((0, 0)),
                "covariance_next": np.zeros((0, 0)),
                "canonical_correlations": [], "canonical_tail": 0.0,
                "predictor_rank": rank_numeric, "rank_report": rank_report,
                "state_covariance_defect": 0.0,
                "lyapunov_conditioning": float("inf")}
    values, vectors = (values[:order_effective],
                       vectors[:, :order_effective])
    values = np.maximum(values, 1e-12 * max(values[0], 1e-300))
    whitening = vectors / np.sqrt(values)  # T
    # re-whiten the *truncated* state so that its covariance is exactly I
    # (otherwise A need not be a contraction and the Lyapunov solve fails)
    truncated_covariance = whitening.T @ sigma_aa @ whitening
    truncated_covariance = (truncated_covariance
                            + truncated_covariance.T) * 0.5
    scales, rotation = np.linalg.eigh(truncated_covariance)
    scales = np.maximum(scales, 1e-12 * max(scales.max(), 1e-300))
    whitening = whitening @ (rotation / np.sqrt(scales))
    # cross covariances of the shifted past window
    sigma_next_past = _block_matrix(rows_next, rows_past, autocovariance)
    sigma_aa_next = prediction @ sigma_next_past @ prediction.T
    sigma_z_past = _block_matrix([0], rows_past, autocovariance)
    sigma_next_z = _block_matrix(rows_next, [0], autocovariance)
    a_matrix = whitening.T @ sigma_aa_next @ whitening
    c_matrix = sigma_z_past @ prediction.T @ whitening
    omega = autocovariance[0] - c_matrix @ c_matrix.T
    omega = (omega + omega.T) * 0.5
    covariance_next = whitening.T @ (prediction @ sigma_next_z) \
        - a_matrix @ c_matrix.T
    spectrum, vectors_omega = np.linalg.eigh(omega)
    inverse_omega = (vectors_omega / np.maximum(spectrum, 1e-300)) \
        @ vectors_omega.T
    gain = covariance_next @ inverse_omega
    return {
        "order": int(order_effective),
        "A": a_matrix, "C": c_matrix, "K": gain, "Omega": omega,
        "covariance_next": covariance_next,
        "predictor_rank": rank_numeric,
        "rank_report": rank_report,
        "canonical_correlations": (values / max(values[0], 1e-300)).tolist(),
        "canonical_tail": float(values[-1] / max(values[0], 1e-300))
        if len(values) else 0.0,
        "state_covariance_defect": float(np.linalg.norm(
            np.eye(order_effective)
            - (a_matrix @ a_matrix.T + gain @ omega @ gain.T))),
        "lyapunov_conditioning": float(min(
            1.0 / max(1.0 - min(max(abs(np.linalg.eigvals(a_matrix))), 1.0)
                      ** 2, 1e-12), 1e12)),
    }


def model_covariances(realization: dict[str, Any], lags: int
                      ) -> tuple[np.ndarray, np.ndarray]:
    """C4 closed forms: stationary P and Rhat_Z(k) for k = 0..lags."""
    a_matrix, c_matrix = realization["A"], realization["C"]
    gain, omega = realization["K"], realization["Omega"]
    state_covariance = solve_discrete_lyapunov(
        a_matrix, gain @ omega @ gain.T)
    state_covariance = (state_covariance + state_covariance.T) * 0.5
    components = c_matrix.shape[0]
    out = np.zeros((lags + 1, components, components))
    out[0] = c_matrix @ state_covariance @ c_matrix.T + omega
    predictor = a_matrix @ state_covariance @ c_matrix.T + gain @ omega
    power = np.eye(a_matrix.shape[0])
    for k in range(1, lags + 1):
        out[k] = c_matrix @ power @ predictor
        power = power @ a_matrix
    return state_covariance, out


def innovation_risk_identity(realization: dict[str, Any], horizon: int
                             ) -> float:
    """Analytic h-step risk of the post-observation predictor.

    ``Z_{t+h} - C A^{h-1} a_{t+1} = nu_{t+h} + sum_{j=0}^{h-2} C A^j K
    nu_{t+h-1-j}``, hence

        Sigma_h = Omega + sum_{j=0}^{h-2} C A^j K Omega K^T (A^j)^T C^T,

    independent of the finite-past oracle and of Monte Carlo.
    """
    if horizon <= 0:
        return 0.0                     # Z_{t|t} is observed exactly
    a_matrix, c_matrix = realization["A"], realization["C"]
    gain, omega = realization["K"], realization["Omega"]
    total = omega.copy()
    power = np.eye(a_matrix.shape[0])
    for _ in range(max(horizon - 1, 0)):
        term = c_matrix @ power @ gain @ omega @ gain.T @ power.T \
            @ c_matrix.T
        total = total + term
        power = power @ a_matrix
    return float(np.trace(total))


def model_multi_horizon_covariance(realization: dict[str, Any],
                                   horizons: list[int]) -> np.ndarray:
    """Conditional covariance of (Z_t, Z_{t+h1}, ...) given the state a_t.

    With ``a_t`` the prediction state *before* ``Z_t``:

        Z_t = C a_t + nu_t,   Z_{t+step} = C A^step a_t
            + sum_{index=1..step} (C A^{step-index} K + [index=step] I)
              nu_{t+index},

    so the tau = 0 block is ``Omega``, the tau = 0 cross blocks vanish
    (``nu_t`` is orthogonal to the future innovations), and the rest is the
    sum over shared innovations.  ``horizons`` must therefore start at 0.
    """
    a_matrix, c_matrix = realization["A"], realization["C"]
    gain, omega = realization["K"], realization["Omega"]
    order = a_matrix.shape[0]
    components = c_matrix.shape[0]
    steps = list(horizons)
    size = len(steps) * components
    out = np.zeros((size, size))
    power = {0: np.eye(order)}
    for step in range(1, max(steps) + 1):
        power[step] = power[step - 1] @ a_matrix

    def coefficient(step: int, index: int) -> np.ndarray:
        """coefficient of nu_{t+index} in Z_{t+step}, index >= 0.

        a_{t+h} = A^h a_t + sum_{j=0..h-1} A^{h-1-j} K nu_{t+j}, so the
        nu_{t+index} coefficient is C A^{step-1-index} K for
        index <= step-1 and the identity for index = step (direct term).
        """
        if step == 0:
            return np.eye(components) if index == 0 \
                else np.zeros((components, components))
        if index > step:
            return np.zeros((components, components))
        if index == step:
            return np.eye(components)
        return c_matrix @ power[step - 1 - index] @ gain

    for i, step_i in enumerate(steps):
        for j, step_j in enumerate(steps):
            block = np.zeros((components, components))
            for index in range(0, max(step_i, step_j) + 1):
                block += coefficient(step_i, index) @ omega \
                    @ coefficient(step_j, index).T
            out[i * components:(i + 1) * components,
                j * components:(j + 1) * components] = block
    return out


def _psd_margin(matrix: np.ndarray) -> float:
    eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) * 0.5)
    return float(eigenvalues.min())


def relative_error(reference: np.ndarray, candidate: np.ndarray) -> float:
    denominator = np.linalg.norm(reference)
    return float(np.linalg.norm(candidate - reference)
                 / max(denominator, 1e-300))


def direction_asymmetry(autocovariance: np.ndarray,
                        lags: int | None = None) -> dict[str, Any]:
    """Orientation contract: D(k) = ||R_Z(k) - R_Z(k)^T||_F / ||R_Z(k)||_F.

    A reversed delay window preserves R_Z(0) but maps R_Z(k) -> R_Z(k)^T for
    k >= 1; for multivariate projections the positive-lag cross-covariance is
    generally asymmetric, so the time orientation is identifiable from
    second-order statistics and must be verified for every reference
    trajectory before it is used in a causal-filter test.
    """
    horizon = autocovariance.shape[0] - 1 if lags is None else min(
        lags, autocovariance.shape[0] - 1)
    values = {}
    for k in range(1, horizon + 1):
        norm = float(np.linalg.norm(autocovariance[k]))
        if norm <= 1e-12:
            continue
        values[str(k)] = float(np.linalg.norm(
            autocovariance[k] - autocovariance[k].T) / norm)
    return {"asymmetry_by_lag": values,
            "max_asymmetry": float(max(values.values())) if values else 0.0,
            "identifiable": bool(values and max(values.values()) > 1e-6)}


def hinfinity_gain(realization: dict[str, Any], kind: str = "prediction",
                    coarse: int = 256, refine_rounds: int = 3,
                    refine_points: int = 64) -> dict[str, float]:
    """Adaptive-grid H-infinity gain of a causal-filter transfer function.

    ``kind='prediction'``: ``G(z) = C (zI - F_c)^-1 K`` (observation
    disturbance -> predicted output); ``kind='innovation'``:
    ``G_nu(z) = I - C (zI - F_c)^-1 K`` (observation disturbance -> recovered
    innovation).  Both are worst-case l2 gains, i.e. they bound the
    steady-state error spectrum for any disturbance with that frequency, not
    just transient amplification.  The grid is refined around the coarse
    peaks so a finite-grid maximum is not reported as a strict supremum.
    """
    a_matrix, c_matrix = realization["A"], realization["C"]
    gain = realization["K"]
    closed_loop = a_matrix - gain @ c_matrix
    order = closed_loop.shape[0]
    identity = np.eye(order)
    components = c_matrix.shape[0]

    def value(frequency: float) -> float:
        z = np.exp(1j * frequency)
        resolvent = np.linalg.solve(z * identity - closed_loop, gain)
        transfer = c_matrix @ resolvent
        if kind == "innovation":
            transfer = np.eye(components) - transfer
        return float(np.linalg.norm(transfer, ord=2))

    grid = np.linspace(0.0, 2.0 * np.pi, coarse, endpoint=False)
    evaluations = [(float(w), value(float(w))) for w in grid]
    for _ in range(refine_rounds):
        top = sorted(evaluations, key=lambda pair: -pair[1])[:3]
        refined = []
        for frequency, _ in top:
            span = 2.0 * np.pi / coarse * (2.0 ** -len(refined))
            offsets = np.linspace(-span, span, refine_points)
            refined += [(float(frequency + offset),
                         value(float(frequency + offset)))
                        for offset in offsets]
        evaluations += refined
        coarse *= 2
    best_frequency, best = max(evaluations, key=lambda pair: pair[1])
    radius = max(abs(np.linalg.eigvals(closed_loop))) if order else 0.0
    return {"gain": float(best), "argmax_frequency": float(best_frequency),
            "evaluations": len(evaluations),
            "closed_loop_radius": radius,
            "one_over_one_minus_rho": (
                float(1.0 / (1.0 - radius)) if radius < 1.0
                else float("inf"))}


def causal_gain(realization: dict[str, Any]) -> dict[str, float]:
    """Prediction and innovation H-infinity gains (adaptive frequency grid)."""
    prediction = hinfinity_gain(realization, "prediction")
    innovation = hinfinity_gain(realization, "innovation")
    return {"gamma_causal": prediction["gain"],
            "gamma_causal_argmax_frequency": prediction["argmax_frequency"],
            "gamma_nu": innovation["gain"],
            "gamma_nu_argmax_frequency": innovation["argmax_frequency"],
            "grid_evaluations": prediction["evaluations"]
            + innovation["evaluations"],
            "closed_loop_radius": prediction["closed_loop_radius"],
            "one_over_one_minus_rho": prediction["one_over_one_minus_rho"]}


def analytic_innovation_prescreen(realization: dict[str, Any],
                                  autocovariance: np.ndarray,
                                  max_lag: int = 20,
                                  max_terms: int = 4000,
                                  tail_tolerance: float = 1e-3
                                  ) -> dict[str, Any]:
    """Analytic C5b pre-screen from the impulse response of the causal filter.

    With ``F_c = A - K C`` the recovered innovation is

        nu_hat_t = sum_{j>=0} L_j Z_{t-j},   L_0 = I,
        L_j = -C F_c^{j-1} K  (j >= 1),

    so the target covariances give, without any Monte Carlo,

        Cov(nu_hat_t, Z_{t-k}) = sum_{j>=0} L_j R_Z(k - j),
        Cov(nu_hat)            = sum_{j,j'} L_j R_Z(j - j') L_{j'}^T.

    The sum is truncated when ``||L_J|| <= tail_tolerance * ||L_0||`` (with
    an explicit cap), so the truncation error is controlled for
    near-unit-circle ``F_c``.  This is a pre-screen, not a replacement for
    the held-out reference-trajectory acceptance.
    """
    a_matrix, c_matrix = realization["A"], realization["C"]
    gain, omega = realization["K"], realization["Omega"]
    closed_loop = a_matrix - gain @ c_matrix
    order = closed_loop.shape[0]
    components = c_matrix.shape[0]
    if order == 0:
        return {"status": "empty_realization"}
    scale = max(float(np.linalg.norm(omega)), 1e-300)
    impulse = [np.eye(components)]
    power = np.eye(order)
    terms = 0
    for j in range(1, max_terms + 1):
        current = -c_matrix @ power @ gain
        impulse.append(current)
        terms = j
        if np.linalg.norm(current) <= tail_tolerance * max(
                np.linalg.norm(impulse[0]), 1e-300):
            break
        power = power @ closed_loop
    tail = float(np.linalg.norm(impulse[-1]))

    def lagged(lag: int) -> np.ndarray:
        if lag >= 0:
            return autocovariance[lag]
        return autocovariance[-lag].T

    max_index = autocovariance.shape[0] - 1
    whiteness = {}
    for k in range(1, max_lag + 1):
        total = np.zeros((components, components))
        for j in range(0, terms + 1):
            index = k - j
            if abs(index) > max_index:
                continue
            total = total + impulse[j] @ lagged(index)
        whiteness[str(k)] = float(np.linalg.norm(total) / scale)
    innovation_covariance = np.zeros((components, components))
    for j in range(0, terms + 1):
        for j2 in range(0, terms + 1):
            index = j - j2
            if abs(index) > max_index:
                continue
            innovation_covariance = innovation_covariance + impulse[j] \
                @ lagged(index) @ impulse[j2].T
    return {
        "status": "ok",
        "terms_used": int(terms),
        "impulse_tail_norm": tail,
        "tail_tolerance": float(tail_tolerance),
        "whiteness_vs_past_max": float(max(whiteness.values()))
        if whiteness else 0.0,
        "whiteness_by_lag": whiteness,
        "innovation_covariance_relative_error": relative_error(
            omega, innovation_covariance),
        "innovation_variance_trace": float(np.trace(innovation_covariance)),
        "omega_trace": float(np.trace(omega)),
    }


def canonical_innovations(realization: dict[str, Any]) -> dict[str, Any]:
    """Stabilizing Riccati spectral factorization of an innovations model.

    The model ``a_{t+1} = A a_t + K nu_t``, ``Z_t = C a_t + nu_t`` is the
    innovations form of the state-space with correlated noise
    ``Q_w = K Omega K^T``, ``R_v = Omega``, ``N = K Omega``.  The stabilizing
    solution ``Pi`` of the filter DARE gives the *canonical* (minimum-phase)
    form

        Omega_* = C Pi C^T + R_v,   K_* = (A Pi C^T + N) Omega_*^-1,

    which represents the same stationary Gaussian output process but whose
    causal inverse ``A - K_* C`` is stable.  This is the property C5b tests.
    """
    from scipy.linalg import solve_discrete_are
    a_matrix, c_matrix = realization["A"], realization["C"]
    gain, omega = realization["K"], realization["Omega"]
    order = a_matrix.shape[0]
    if order == 0:
        return {"status": "empty_realization"}
    q_w = gain @ omega @ gain.T
    r_v = (omega + omega.T) * 0.5
    cross = gain @ omega
    try:
        pi = solve_discrete_are(a_matrix.T, c_matrix.T, q_w, r_v,
                                s=cross, balanced=True)
    except Exception as error:                       # noqa: BLE001
        return {"status": "dare_failed", "detail": str(error)[:200]}
    pi = (pi + pi.T) * 0.5
    omega_star = c_matrix @ pi @ c_matrix.T + r_v
    omega_star = (omega_star + omega_star.T) * 0.5
    spectrum, vectors = np.linalg.eigh(omega_star)
    if spectrum.min() <= 1e-12:
        return {"status": "singular_innovation_covariance",
                "min_eigenvalue": float(spectrum.min())}
    inverse = (vectors / spectrum) @ vectors.T
    gain_star = (a_matrix @ pi @ c_matrix.T + cross) @ inverse
    closed_loop = a_matrix - gain_star @ c_matrix
    return {
        "status": "ok",
        "Pi": pi,
        "Omega_star": omega_star,
        "K_star": gain_star,
        "rho_A_minus_KC_original": float(max(abs(np.linalg.eigvals(
            a_matrix - gain @ c_matrix)))),
        "rho_A_minus_KstarC": float(max(abs(np.linalg.eigvals(closed_loop)))),
        "riccati_residual": float(np.linalg.norm(
            pi - (a_matrix @ pi @ a_matrix.T + q_w
                  - (a_matrix @ pi @ c_matrix.T + cross) @ inverse
                  @ (a_matrix @ pi @ c_matrix.T + cross).T))),
        "realization": {"order": order, "A": a_matrix, "C": c_matrix,
                        "K": gain_star, "Omega": omega_star,
                        "covariance_next": a_matrix @ pi @ c_matrix.T + cross,
                        "predictor_rank": realization.get("predictor_rank"),
                        "canonical_tail": realization.get("canonical_tail"),
                        "state_covariance_defect": float(np.linalg.norm(
                            np.eye(order) - (a_matrix @ a_matrix.T
                                             + gain_star @ omega_star
                                             @ gain_star.T))),
                        "lyapunov_conditioning": realization.get(
                            "lyapunov_conditioning")},
    }


# --------------------------------------------------------------------------
# C5: autonomous generation and held-out causal filtering
# --------------------------------------------------------------------------
def _psd_sample(matrix: np.ndarray, size: tuple[int, ...],
                rng: np.random.Generator) -> np.ndarray:
    """Draw from N(0, matrix) with negative eigenvalues clipped to zero."""
    values, vectors = np.linalg.eigh((matrix + matrix.T) * 0.5)
    values = np.clip(values, 0.0, None)
    root = vectors * np.sqrt(values)
    return rng.standard_normal(size + (matrix.shape[0],)) @ root.T


def simulate_model(realization: dict[str, Any], trajectories: int, frames: int,
                   burn_in: int, seed: int) -> dict[str, Any]:
    """C5a: autonomous trajectories from the model's own innovations only."""
    a_matrix, c_matrix = realization["A"], realization["C"]
    gain, omega = realization["K"], realization["Omega"]
    state_covariance = solve_discrete_lyapunov(
        a_matrix, gain @ omega @ gain.T)
    state_covariance = (state_covariance + state_covariance.T) * 0.5
    components = c_matrix.shape[0]
    order = a_matrix.shape[0]
    rng = np.random.default_rng(seed)
    states = _psd_sample(state_covariance, (trajectories,), rng)
    observations = np.zeros((trajectories, frames, components))
    state_path = np.zeros((trajectories, frames, order))
    for t in range(burn_in + frames):
        innovations = _psd_sample(omega, (trajectories,), rng)
        observations_t = states @ c_matrix.T + innovations
        if t >= burn_in:
            observations[:, t - burn_in] = observations_t
            state_path[:, t - burn_in] = states
        states = states @ a_matrix.T + innovations @ gain.T
    return {"observations": observations, "states": state_path,
            "stationary_state_covariance": state_covariance}


def simulate_target(operator: np.ndarray, stationary: np.ndarray,
                    projector: np.ndarray, width: int, trajectories: int,
                    frames: int, seed: int) -> np.ndarray:
    """Independent reference trajectories of the exact projected process."""
    channels = operator.shape[0]
    rng = np.random.default_rng(seed)
    raw = np.zeros((trajectories, frames + width - 1, channels))
    values, vectors = np.linalg.eigh(
        (stationary + stationary.T) * 0.5)
    root = vectors * np.sqrt(np.clip(values, 0.0, None))
    raw[:, 0] = rng.standard_normal((trajectories, channels)) @ root.T
    noise_covariance = stationary - operator @ stationary @ operator.T
    noise_covariance = (noise_covariance + noise_covariance.T) * 0.5
    # a perturbed (F, Sigma) pair can leave this indefinite; clip instead of
    # failing so the mismatch sweep always produces a valid reference
    values, vectors = np.linalg.eigh(noise_covariance)
    values = np.clip(values, 1e-9 * max(float(values.max()), 1e-300), None)
    noise_root = vectors * np.sqrt(values)
    for t in range(1, frames + width - 1):
        noise = rng.standard_normal((trajectories, channels)) @ noise_root.T
        raw[:, t] = raw[:, t - 1] @ operator.T + noise
    components = projector.shape[1]
    observations = np.zeros((trajectories, frames, components))
    for t in range(frames):
        # orientation must match projected_autocovariance, where projector
        # block a multiplies x_{t+a}: Z_t = sum_a x_{t+a}^T P_a.  Reversing
        # the window preserves R_Z(0) but corrupts every lag >= 1 (53% at
        # lag 1 in the white-MA environment), which a near-critical causal
        # inverse (rho(A - K C) = 0.9914) then amplifies into a spurious
        # C5b failure.
        window = raw[:, t:t + width]
        observations[:, t] = window.reshape(trajectories, -1) @ projector
    return observations


def empirical_covariances(series: np.ndarray, lags: int) -> np.ndarray:
    """Pooled sample covariances Cov(Z_{t+k}, Z_t), k = 0..lags."""
    trajectories, frames, components = series.shape
    centered = series - series.mean(axis=(0, 1), keepdims=True)
    out = np.zeros((lags + 1, components, components))
    for k in range(lags + 1):
        left = centered[:, k:].reshape(-1, components)
        right = centered[:, :frames - k].reshape(-1, components)
        out[k] = (left.T @ right) / (trajectories * (frames - k))
    return out


def filter_reference(realization: dict[str, Any], reference: np.ndarray,
                     burn_in: int) -> dict[str, Any]:
    """C5b: causal filtering of held-out observations with the candidate."""
    a_matrix, c_matrix = realization["A"], realization["C"]
    gain = realization["K"]
    trajectories, frames, components = reference.shape
    states = np.zeros((trajectories, a_matrix.shape[0]))
    innovations = np.zeros((trajectories, frames, components))
    state_path = np.zeros((trajectories, frames, a_matrix.shape[0]))
    for t in range(frames):
        innovation = reference[:, t] - states @ c_matrix.T
        if t >= burn_in:
            innovations[:, t - burn_in] = innovation
            state_path[:, t - burn_in] = states
        states = states @ a_matrix.T + innovation @ gain.T
    return {"innovations": innovations[:, :frames - burn_in],
            "states": state_path[:, :frames - burn_in]}


def empirical_covariances_per_trajectory(series: np.ndarray,
                                         lags: int) -> np.ndarray:
    """Sample covariances per trajectory: (n_traj, lags+1, dz, dz)."""
    trajectories, frames, components = series.shape
    centered = series - series.mean(axis=(0, 1), keepdims=True)
    out = np.zeros((trajectories, lags + 1, components, components))
    for k in range(lags + 1):
        left = centered[:, k:].reshape(-1, components)
        right = centered[:, :frames - k].reshape(-1, components)
        out[:, k] = 0.0
        for trajectory in range(trajectories):
            a = centered[trajectory, k:]
            b = centered[trajectory, :frames - k]
            out[trajectory, k] = (a.T @ b) / (frames - k)
    return out


def sampling_tolerance(per_trajectory: np.ndarray,
                       reference: np.ndarray) -> float:
    """MC standard error of the pooled autocovariance estimate.

    The trajectories are independent, so the standard error of the pooled
    estimate is std(per-trajectory estimates) / sqrt(n_traj); the tolerance
    is three standard errors, normalized by the zero-lag norm.
    """
    trajectories = per_trajectory.shape[0]
    standard_error = per_trajectory.std(axis=0) / np.sqrt(trajectories)
    scale = max(float(np.linalg.norm(reference[0])), 1e-300)
    return float(3.0 * np.sqrt(np.sum(standard_error ** 2)) / scale)


# --------------------------------------------------------------------------
# environments
# --------------------------------------------------------------------------
def environment_identity(dimension: int, radius: float = 0.8):
    rng = np.random.default_rng(5)
    operator = rng.standard_normal((dimension, dimension)) / np.sqrt(dimension)
    operator *= radius / max(abs(np.linalg.eigvals(operator)))
    covariance = np.eye(dimension)
    stationary = solve_discrete_lyapunov(operator, covariance)
    projector = np.eye(dimension)
    return operator, stationary, projector, 1


def environment_white_ma(dimension: int, width: int, components: int):
    rng = np.random.default_rng(7)
    operator = np.zeros((dimension, dimension))
    covariance = np.eye(dimension)
    stationary = covariance.copy()
    projector = rng.standard_normal((width * dimension, components))
    return operator, stationary, projector, width


def environment_var1_delay(args) -> tuple[np.ndarray, np.ndarray,
                                          np.ndarray, int, dict[str, Any]]:
    import csv
    from analytic_projection_oracle import (
        _fit_single_recording_basis, _fit_var1, _load_recording_local)
    from toyoshima_transfer import shared_basis_projection, split_raw_time
    data_root = args.data_root.resolve()
    profile = json.loads(args.profile.resolve().read_text(encoding="utf-8"))
    rows = {row["sample_id"]: row for row in csv.DictReader(
        (data_root / "manifest.csv").open(newline="", encoding="utf-8"))}
    recording = _load_recording_local(data_root, rows[args.sample_id])
    split = split_raw_time(
        recording["calcium"], recording["stimulus"], recording["trials"],
        train_fraction=0.60, calibration_fraction=0.20,
        min_train_frames=int(profile["embed_width"]) + 200,
        min_calibration_frames=int(profile["embed_width"]) + 200,
        min_test_frames=int(profile["embed_width"]) + 200)
    coefficients, names, _ = _fit_single_recording_basis(
        split.train_calcium, recording["names"], int(args.width),
        int(profile["components"]), args.seed, args.rica_max_iter)
    shared, projector, rank, condition, _ = shared_basis_projection(
        coefficients, names, (recording["names"],))
    if rank < coefficients.shape[0]:
        raise SystemExit("rank-deficient shared basis")
    index = [recording["names"].index(name) for name in shared]
    operator, covariance = _fit_var1(recording["calcium"])
    stationary = solve_discrete_lyapunov(operator, covariance)
    stationary = (stationary + stationary.T) * 0.5
    info = {"sample_id": args.sample_id, "width": int(args.width),
            "channels": len(shared), "condition": float(condition)}
    return (operator[np.ix_(index, index)],
            stationary[np.ix_(index, index)],
            projector, int(args.width), info)


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def _c5b_metrics(realization: dict[str, Any], observations: np.ndarray,
                 reference: np.ndarray, burn_in: int, lags: int,
                 horizons: list[int], exact_conditional: np.ndarray,
                 components: int, scale: float,
                 true_states: np.ndarray | None = None,
                 filter_unknown_state: bool = True,
                 oracle_history: int | None = None,
                 filter_warmup: int | None = None) -> dict[str, Any]:
    """Whiteness / calibration / multi-horizon prediction for one filter mode.

    ``filter_unknown_state=False`` uses the generator's internal state
    directly (mode 1: algebraic self-consistency); otherwise the state is
    recovered causally from observations only (``a_hat_{t+1} =
    (A - K C) a_hat_t + K Z_t``, mode 2/3).
    """
    a_matrix, c_matrix = realization["A"], realization["C"]
    gain, omega = realization["K"], realization["Omega"]
    trajectories, frames, _ = reference.shape
    if filter_unknown_state:
        filtered = filter_reference(realization, reference, burn_in)
        innovations = filtered["innovations"]
        states = filtered["states"]
        reference = reference[:, burn_in:]
        states_true = (true_states[:, burn_in:]
                       if true_states is not None else None)
    else:
        innovations = observations[:, burn_in:] - \
            true_states[:, burn_in:] @ c_matrix.T
        states = true_states[:, burn_in:]
        reference = reference[:, burn_in:]
        states_true = states
    frames_used = innovations.shape[1]
    assert reference.shape[1] == frames_used, "C5b alignment"

    def lagged_cross(left: np.ndarray, right: np.ndarray, k: int,
                     normalizer: float) -> float:
        a = left[:, k:].reshape(-1, left.shape[-1])
        b = right[:, :right.shape[1] - k].reshape(-1, right.shape[-1])
        return float(np.linalg.norm(a.T @ b)
                     / (a.shape[0] * max(normalizer, 1e-300)))

    innovation_scale = max(float(np.linalg.norm(omega)), 1e-300)
    whiteness_past = [lagged_cross(innovations, reference, k, scale)
                      for k in range(1, min(lags, 20) + 1)]
    innovation_correlation = [lagged_cross(innovations, innovations, k,
                                           innovation_scale)
                              for k in range(1, min(lags, 20) + 1)]
    out: dict[str, Any] = {
        "frames": int(frames_used),
        "innovation_vs_past_max": float(max(whiteness_past)),
        "innovation_autocorrelation_max": float(max(innovation_correlation)),
        "innovation_covariance_relative_error": relative_error(
            omega, np.cov(innovations.reshape(-1, innovations.shape[-1]).T)),
        "innovation_variance_trace": float(np.trace(
            np.cov(innovations.reshape(-1, innovations.shape[-1]).T))),
        "omega_trace": float(np.trace(omega)),
    }
    if states_true is not None:
        error = states - states_true
        initial = float(np.linalg.norm(error[:, 0], axis=1).mean())
        final = float(np.linalg.norm(error[:, -1], axis=1).mean())
        closed_loop = a_matrix - gain @ c_matrix
        out["state_error_initial"] = initial
        out["state_error_final"] = final
        out["state_error_decay_ratio"] = (final / initial
                                          if initial > 1e-12 else None)
        out["state_error_predicted_ratio"] = float(np.linalg.norm(
            np.linalg.matrix_power(closed_loop, error.shape[1] - 1)))
        out["rho_A_minus_KC"] = float(max(abs(np.linalg.eigvals(
            closed_loop))) if closed_loop.size else 0.0)
    prediction_ratios = {}
    for horizon in horizons:
        # Time-index contract (a_t = prediction state *before* Z_t):
        #   a_{t+1} = A a_t + K nu_t,  Z_t = C a_t + nu_t,
        #   Zhat_{t+h|t} = C A^{h-1} a_{t+1}
        #                = C A^h a_t + C A^{h-1} K nu_t,   h >= 1.
        # The innovation term therefore carries A^{h-1} (not A^h).
        predicted = states @ np.linalg.matrix_power(
            a_matrix, horizon).T @ c_matrix.T \
            + innovations @ gain.T @ np.linalg.matrix_power(
                a_matrix, horizon - 1).T @ c_matrix.T
        index = horizons.index(horizon)
        optimal = float(np.trace(exact_conditional[
            index * components:(index + 1) * components,
            index * components:(index + 1) * components]))
        if horizon < frames_used:
            error = predicted[:, :frames_used - horizon] \
                - reference[:, horizon:frames_used]
            mse = float(np.mean(np.sum(error ** 2, axis=2)))
        else:
            mse = float("nan")
        prediction_ratios[str(horizon)] = {
            "empirical_mse": mse,
            "target_optimal_mse": optimal,
            "ratio_to_optimal": (mse / optimal if optimal > 0
                                 else float("nan")),
        }
    out["prediction_vs_optimal"] = prediction_ratios
    out["prediction_information_set"] = {
        "oracle_history_frames": oracle_history,
        "filter_warmup_frames": filter_warmup,
        "model_information_set": "recursive filter state after warm-up, i.e. "
                                 "the whole observation history up to t "
                                 "(recursively weighted through F_c)",
        "oracle_information_set": (
            f"finite-past Gaussian oracle, {oracle_history} frames"
            if oracle_history else "finite-past Gaussian oracle"),
        "note": "ratio_to_optimal < 1 is only admissible if the model uses a "
                "strictly larger information set than the oracle; equal "
                "information sets would make 1 the theoretical floor",
    }
    return out


def _c5_block(best: int, name: str, operator: np.ndarray,
              stationary: np.ndarray, projector: np.ndarray, width: int,
              autocovariance: np.ndarray, exact_conditional: np.ndarray,
              horizons: list[int], lags: int, reference_past: int,
              args) -> dict[str, Any]:
    exact_conditional_post = exact_conditional
    """C5a + C5b (three filter modes) + canonical Riccati repair."""
    components = projector.shape[1]
    if args.state == "predictor":
        realization = predictor_state_realization(
            autocovariance, reference_past, int(args.cca_future), best)
    else:
        realization = cca_realization(
            autocovariance, reference_past, best, int(args.cca_future))
    _, model_rz = model_covariances(realization, lags)
    c5: dict[str, Any] = {
        "order": int(best),
        "rho_A": float(max(abs(np.linalg.eigvals(realization["A"])))
                       if realization["order"] else 0.0),
        "rho_A_minus_KC": float(max(abs(np.linalg.eigvals(
            realization["A"] - realization["K"] @ realization["C"])))
            if realization["order"] else 0.0),
    }

    simulated = simulate_model(
        realization, int(args.c5_trajectories), int(args.c5_frames),
        int(args.c5_burn_in), args.seed + 1)
    observations = simulated["observations"]
    true_states = simulated["states"]
    empirical = empirical_covariances(observations, lags)
    per_trajectory = empirical_covariances_per_trajectory(observations, lags)
    tolerance = sampling_tolerance(per_trajectory, model_rz[:lags + 1])
    state_covariance = simulated["stationary_state_covariance"]
    empirical_state = np.cov(
        simulated["states"].reshape(-1, simulated["states"].shape[-1]).T)
    c5["c5a_autonomous"] = {
        "trajectories": int(args.c5_trajectories),
        "frames": int(args.c5_frames),
        "burn_in": int(args.c5_burn_in),
        "e_model": relative_error(autocovariance[:lags + 1],
                                  model_rz[:lags + 1]),
        "e_sampling": relative_error(model_rz[:lags + 1],
                                     empirical[:lags + 1]),
        "sampling_tolerance": tolerance,
        "e_sampling_within_tolerance": bool(
            relative_error(model_rz[:lags + 1], empirical[:lags + 1])
            <= tolerance),
        "marginal_mean_max_abs": float(np.abs(
            observations.mean(axis=(0, 1))).max()),
        "marginal_variance_relative_error": float(np.abs(
            observations.var(axis=(0, 1)) - np.diag(autocovariance[0]))
            .max() / max(np.abs(np.diag(autocovariance[0])).max(), 1e-300)),
        "state_covariance_relative_error": relative_error(
            state_covariance, empirical_state),
    }
    if name == "white_ma":
        truncation = np.array([
            np.linalg.norm(empirical[k]) for k in range(width, lags + 1)])
        c5["c5a_autonomous"]["ma_truncation_max_norm"] = float(
            truncation.max() if truncation.size else 0.0)
        c5["c5a_autonomous"]["ma_truncation_tolerance"] = float(
            tolerance * float(np.linalg.norm(autocovariance[0])))

    past_scale = max(float(np.linalg.norm(autocovariance[0])), 1e-300)
    reference = simulate_target(
        operator, stationary, projector, width,
        int(args.c5_trajectories), int(args.c5_frames), args.seed + 2)
    # orientation contract: the held-out reference must match the analytic
    # R_Z(k) at every positive lag, not just at lag 0
    window = min(lags, 12)
    reference_covariance = empirical_covariances(reference, window)
    stacked_target = np.concatenate(
        [autocovariance[k].ravel() for k in range(1, window + 1)])
    stacked_reference = np.concatenate(
        [reference_covariance[k].ravel() for k in range(1, window + 1)])
    orientation = {
        # aggregate over positive lags: a reversed window maps R_Z(k) to
        # R_Z(k)^T, which this norm detects (D(k) ~ 2 for the identity env)
        "positive_lag_relative_error": relative_error(
            stacked_target.reshape(1, -1), stacked_reference.reshape(1, -1)),
        "lag0_relative_error": relative_error(autocovariance[0],
                                              reference_covariance[0]),
        "target_max_asymmetry": direction_asymmetry(
            autocovariance, window)["max_asymmetry"],
    }
    orientation["ok"] = bool(
        orientation["positive_lag_relative_error"] < 0.1)
    # bootstrap over independent trajectories (the statistical unit)
    stacked_by_trajectory = np.stack([
        np.concatenate([empirical_covariances_per_trajectory(
            reference, window)[i, k].ravel() for k in range(1, window + 1)])
        for i in range(reference.shape[0])])
    rng_boot = np.random.default_rng(args.seed + 7)
    draws = []
    for _ in range(400):
        index = rng_boot.integers(0, reference.shape[0],
                                  reference.shape[0])
        estimate = stacked_by_trajectory[index].mean(axis=0)
        draws.append(float(np.linalg.norm(estimate - stacked_target)
                           / max(np.linalg.norm(stacked_target), 1e-300)))
    orientation["positive_lag_error_ci95"] = [
        float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
    orientation["positive_lag_error_bootstrap_median"] = float(
        np.median(draws))
    c5["reference_orientation"] = orientation
    c5["b_target"] = {
        "positive_lag_relative_error": orientation[
            "positive_lag_relative_error"]}
    c5["c5b_mode1_known_state"] = _c5b_metrics(
        realization, observations, observations, int(args.c5_burn_in), lags,
        horizons, exact_conditional_post, components, past_scale,
        true_states=true_states, filter_unknown_state=False,
        oracle_history=reference_past, filter_warmup=0)
    c5["c5b_mode2_own_trajectories"] = _c5b_metrics(
        realization, observations, observations, int(args.c5_burn_in), lags,
        horizons, exact_conditional_post, components, past_scale,
        true_states=true_states, filter_unknown_state=True,
        oracle_history=reference_past, filter_warmup=int(args.c5_burn_in))
    c5["c5b_mode3_target_trajectories"] = _c5b_metrics(
        realization, observations, reference, int(args.c5_burn_in), lags,
        horizons, exact_conditional_post, components, past_scale,
        oracle_history=reference_past, filter_warmup=int(args.c5_burn_in))

    # mismatch sensitivity: reference from a perturbed process, filter
    # unchanged (no refitting).  F is perturbed with a rescale to keep the
    # spectral radius < 1, Q by a symmetrized PSD perturbation.
    mismatch: dict[str, Any] = {}
    for delta in [float(d) for d in args.c5_mismatch]:
        if delta <= 0.0:
            continue
        rng = np.random.default_rng(args.seed + 100 + int(round(delta * 1e6)))
        perturbation = rng.standard_normal(operator.shape)
        perturbed_operator = operator + delta * perturbation / max(
            np.abs(perturbation).max(), 1e-300) * max(
                abs(np.linalg.eigvals(operator)).max(), 1e-300)
        radius = max(abs(np.linalg.eigvals(perturbed_operator)))
        if radius >= 0.999:
            perturbed_operator *= 0.999 / radius
        noise = rng.standard_normal(stationary.shape)
        scale = max(float(np.abs(np.diag(stationary)).max()), 1e-300)
        stationary_mismatch = stationary + delta * (
            noise + noise.T) * 0.5 / max(np.abs(noise).max(), 1e-300) * scale
        eigenvalues = np.linalg.eigvalsh(
            (stationary_mismatch + stationary_mismatch.T) * 0.5)
        if eigenvalues.min() <= 1e-6:
            stationary_mismatch += (1e-6 - eigenvalues.min()) * np.eye(
                stationary.shape[0])
        stationary_mismatch = (stationary_mismatch
                               + stationary_mismatch.T) * 0.5
        mismatched_reference = simulate_target(
            perturbed_operator, stationary_mismatch, projector, width,
            int(args.c5_trajectories), int(args.c5_frames), args.seed + 3)
        metrics = _c5b_metrics(
            realization, observations, mismatched_reference,
            int(args.c5_burn_in), lags, horizons, exact_conditional,
            components, past_scale, oracle_history=reference_past,
            filter_warmup=int(args.c5_burn_in))
        mismatch[str(delta)] = {
            "nu_autocorrelation_max": metrics[
                "innovation_autocorrelation_max"],
            "nu_vs_past_max": metrics["innovation_vs_past_max"],
            "omega_relative_error": metrics[
                "innovation_covariance_relative_error"],
            "prediction_ratio_8": metrics["prediction_vs_optimal"]["8"][
                "ratio_to_optimal"],
        }
    if mismatch:
        c5["mismatch_sensitivity"] = mismatch

    # canonical (minimum-phase) repair via the stabilizing Riccati solution
    canonical = canonical_innovations(realization)
    c5["canonical_repair"] = {
        key: value for key, value in canonical.items()
        if key not in ("Pi", "realization")}
    if canonical.get("status") == "ok":
        repaired = canonical["realization"]
        _, repaired_rz = model_covariances(repaired, lags)
        c5["canonical_repair"]["output_covariance_preserved"] = relative_error(
            model_rz[:lags + 1], repaired_rz[:lags + 1])
        c5["canonical_repair"]["e_R_vs_target"] = relative_error(
            autocovariance[:lags + 1], repaired_rz[:lags + 1])
        c5["c5b_repaired_mode3"] = _c5b_metrics(
            repaired, observations, reference, int(args.c5_burn_in), lags,
            horizons, exact_conditional_post, components, past_scale,
            oracle_history=reference_past, filter_warmup=int(args.c5_burn_in))
        c5["c5b_repaired_mode2"] = _c5b_metrics(
            repaired, observations, observations, int(args.c5_burn_in), lags,
            horizons, exact_conditional_post, components, past_scale,
            true_states=true_states, filter_unknown_state=True)
    return c5


def analyse(name: str, operator: np.ndarray, stationary: np.ndarray,
            projector: np.ndarray, width: int, args) -> dict[str, Any]:
    components = projector.shape[1]
    lags = int(args.lags)
    horizons = [int(h) for h in args.horizons]
    total_lags = lags + max(int(p) for p in args.past_grid) \
        + max(horizons)
    autocovariance = projected_autocovariance(
        operator, stationary, projector, width, total_lags)
    report: dict[str, Any] = {
        "environment": name,
        "protocol": {
            "p_fit": int(max(int(p) for p in args.past_grid)),
            "f_fit": int(args.cca_future),
            "p_oracle": int(max(int(p) for p in args.past_grid)),
            "rank_tolerance": 1e-10,
            "rank_tolerance_sensitivity": [1e-6, 1e-8, 1e-10, 1e-12],
            "k_max": int(lags),
            "epsilon_R": float(args.e_R_threshold),
            "epsilon_pred": float(args.e_pred_threshold),
            "state_construction": args.state,
            "note": "p_fit (state construction / Hankel window) and p_oracle "
                    "(finite-past evaluation oracle) are separate quantities; "
                    "here they coincide because the same past grid is used, "
                    "and C5 reports them separately",
        },
        "state_dimension": int(operator.shape[0]),
        "components": int(components),
        "embed_width": int(width),
        "lags": lags,
        "horizons": horizons,
    }

    # ---- C1: finite-past oracle ------------------------------------------
    past_grid = [int(p) for p in args.past_grid]
    finite = {}
    for past in past_grid:
        # include tau = 0 (Z_t itself): its conditional covariance is the
        # one-step innovation covariance, and it aligns the joint block
        # matrix with the model's multi-horizon covariance
        finite[str(past)] = finite_past_oracle(
            autocovariance, past, [0] + horizons)
    reference_past = past_grid[-1]
    reference = finite[str(reference_past)]
    # the C5b predictor is post-observation (Zhat = C A^{h-1} a_{t+1}), so the
    # oracle it is scored against must condition on Z_{t..t-p+1}, not on
    # Z_{t-1..t-p}; mixing the two information sets is worth ~24% of the
    # 8-frame risk on the surrogate.
    exact_conditional_post = finite_past_oracle(
        autocovariance, reference_past, horizons,
        include_current=True)["conditional_covariance"]
    convergence = {}
    for past in past_grid:
        entry = finite[str(past)]
        convergence[str(past)] = {
            "innovation_trace": entry["innovation_trace"],
            "innovation_relative_to_converged": float(abs(
                entry["innovation_trace"] - reference["innovation_trace"])
                / max(abs(reference["innovation_trace"]), 1e-300)),
            "unexplained_trace": entry["unexplained_trace"],
        }
    report["c1_finite_past"] = convergence
    exact_innovation = reference["innovation_covariance"]
    exact_conditional = reference["conditional_covariance"]

    # ---- C2: Hankel spectrum ---------------------------------------------
    hankel = {}
    for past, future in ((4, 4), (8, 8), (16, 16), (32, 32)):
        values = hankel_singular_values(autocovariance, past, future)
        hankel[f"{past}x{future}"] = {
            "singular_values": values[:20].tolist(),
            "numerical_rank_1e-8": int(np.sum(
                values > 1e-8 * max(values[0], 1e-300))),
        }
    report["c2_hankel"] = hankel

    # ---- C3/C4: realization sweep ----------------------------------------
    state_dimension = int(operator.shape[0])
    order_grid = sorted(set(
        [1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64,
         80, 96, 112, 128,
         components, 2 * components]
        + [int(o) for o in args.order_grid]
        + [state_dimension, 2 * state_dimension,
           int(args.cca_future) * components]))
    orders: dict[str, Any] = {}
    for order in order_grid:
        if order < 1 or order > reference_past * components:
            continue
        if args.state == "predictor":
            realization = predictor_state_realization(
                autocovariance, reference_past, int(args.cca_future), order)
        else:
            realization = cca_realization(
                autocovariance, reference_past, order, int(args.cca_future))
        if realization["order"] < 1:
            orders[str(order)] = {
                "order_effective": 0,
                "status": "beyond_numerical_rank",
                "predictor_rank": realization.get("predictor_rank"),
            }
            continue
        spectral_radius_probe = float(max(abs(np.linalg.eigvals(
            realization["A"]))) if realization["order"] else 0.0)
        if not np.isfinite(spectral_radius_probe) \
                or spectral_radius_probe >= 1.0 - 1e-9:
            orders[str(order)] = {
                "order_effective": realization["order"],
                "status": "unstable_realization",
                "spectral_radius": spectral_radius_probe,
            }
            continue
        state_covariance, model_rz = model_covariances(realization, lags)
        residual = relative_error(
            autocovariance[:lags + 1], model_rz[:lags + 1])
        model_horizons = model_multi_horizon_covariance(
            realization, [0] + horizons)
        prediction_error = relative_error(exact_conditional, model_horizons)
        spectral_radius = float(max(abs(np.linalg.eigvals(
            realization["A"]))) if realization["order"] else 0.0)
        closed_loop_radius = float(max(abs(np.linalg.eigvals(
            realization["A"] - realization["K"] @ realization["C"])))
            if realization["order"] else 0.0)
        omega = realization["Omega"]
        calibration = relative_error(exact_innovation, omega)
        orders[str(order)] = {
            "order_effective": realization["order"],
            "predictor_rank": realization.get("predictor_rank"),
            "rank_report": realization.get("rank_report"),
            "canonical_tail": realization["canonical_tail"],
            "spectral_radius": spectral_radius,
            "closed_loop_radius_rho_A_minus_KC": closed_loop_radius,
            "causal_inverse_stable": bool(closed_loop_radius < 1.0),
            **{f"gain_{k}": v for k, v in causal_gain(realization).items()},
            "omega_psd_margin": _psd_margin(omega),
            "state_covariance_defect": realization["state_covariance_defect"],
            "e_R": residual,
            "e_pred": prediction_error,
            "e_innov_calibration": calibration,
            "innovation_whiteness": relative_error(
                autocovariance[1:lags + 1], model_rz[1:lags + 1]),
            "e_R_by_lag": [
                relative_error(autocovariance[k], model_rz[k])
                for k in range(min(lags, 12) + 1)],
        }
    report["c3_c4_orders"] = orders
    report["orientation_contract"] = direction_asymmetry(autocovariance, lags)
    report["thresholds"] = {
        "e_R": float(args.e_R_threshold),
        "e_pred": float(args.e_pred_threshold),
        "e_innov": float(args.e_innov_threshold),
    }
    acceptable = [
        int(order) for order, entry in orders.items()
        if "status" not in entry
        and entry["e_R"] <= args.e_R_threshold
        and entry["e_pred"] <= args.e_pred_threshold
        and entry["e_innov_calibration"] <= args.e_innov_threshold
        and entry["spectral_radius"] < 1.0
        and entry["closed_loop_radius_rho_A_minus_KC"] < 1.0
        and entry["omega_psd_margin"] > 0.0]
    report["minimal_acceptable_order"] = min(acceptable) if acceptable else None
    report["acceptable_orders"] = sorted(acceptable)

    # ---- C5: free-run and held-out causal filtering ----------------------
    if acceptable and args.c5_frames > 0:
        requested_orders = [int(o) for o in args.c5_orders if int(o) in
                            [int(k) for k in orders]]
        c5_orders = sorted(set(requested_orders)) or [min(acceptable)]
        report["c5"] = {}
        for best in c5_orders:
            report["c5"][str(best)] = _c5_block(
                best, name, operator, stationary, projector, width,
                autocovariance, exact_conditional_post, horizons, lags,
                reference_past, args)
        def _curve(entry):
            mode3 = entry["c5b_mode3_target_trajectories"]
            repaired = entry.get("c5b_repaired_mode3")
            return {
                "rho_A": entry["rho_A"],
                "rho_A_minus_KC": entry["rho_A_minus_KC"],
                "e_innov_whiteness_mode2": entry[
                    "c5b_mode2_own_trajectories"][
                        "innovation_autocorrelation_max"],
                "e_innov_whiteness_mode3": mode3[
                    "innovation_autocorrelation_max"],
                "e_innovation_calibration_mode3": mode3[
                    "innovation_covariance_relative_error"],
                "prediction_ratio_8_mode3": mode3[
                    "prediction_vs_optimal"].get("8", {}).get(
                        "ratio_to_optimal"),
                "state_error_decay_ratio_mode2": entry[
                    "c5b_mode2_own_trajectories"].get(
                        "state_error_decay_ratio"),
                "canonical_status": entry["canonical_repair"].get("status"),
                "rho_A_minus_KstarC": entry["canonical_repair"].get(
                    "rho_A_minus_KstarC"),
                "output_covariance_preserved": entry["canonical_repair"].get(
                    "output_covariance_preserved"),
                "repaired_whiteness_mode3": (repaired[
                    "innovation_autocorrelation_max"]
                    if repaired else None),
                "repaired_prediction_ratio_8": (
                    repaired["prediction_vs_optimal"].get("8", {}).get(
                        "ratio_to_optimal") if repaired else None),
                "e_sampling": entry["c5a_autonomous"]["e_sampling"],
                "e_model": entry["c5a_autonomous"]["e_model"],
            }

        report["c5_order_curve"] = {
            str(order): _curve(entry)
            for order, entry in report["c5"].items()}
        return report
    if False:
        best = min(acceptable)
        if args.state == "predictor":
            realization = predictor_state_realization(
                autocovariance, reference_past, int(args.cca_future), best)
        else:
            realization = cca_realization(
                autocovariance, reference_past, best, int(args.cca_future))
        _, model_rz = model_covariances(realization, lags)
        c5: dict[str, Any] = {"order": int(best)}

        # C5a: autonomous generation (model innovations only)
        simulated = simulate_model(
            realization, int(args.c5_trajectories), int(args.c5_frames),
            int(args.c5_burn_in), args.seed + 1)
        observations = simulated["observations"]
        empirical = empirical_covariances(observations, lags)
        per_trajectory = empirical_covariances_per_trajectory(
            observations, lags)
        tolerance = sampling_tolerance(per_trajectory,
                                       model_rz[:lags + 1])
        state_covariance = simulated["stationary_state_covariance"]
        empirical_state = np.cov(
            simulated["states"].reshape(-1, simulated["states"].shape[-1]).T)
        c5["c5a_autonomous"] = {
            "trajectories": int(args.c5_trajectories),
            "frames": int(args.c5_frames),
            "burn_in": int(args.c5_burn_in),
            "e_model": relative_error(autocovariance[:lags + 1],
                                      model_rz[:lags + 1]),
            "e_sampling": relative_error(model_rz[:lags + 1],
                                         empirical[:lags + 1]),
            "sampling_tolerance": tolerance,
            "e_sampling_within_tolerance": bool(
                relative_error(model_rz[:lags + 1], empirical[:lags + 1])
                <= tolerance),
            "marginal_mean_max_abs": float(np.abs(
                observations.mean(axis=(0, 1))).max()),
            "marginal_variance_relative_error": float(np.abs(
                observations.var(axis=(0, 1)) - np.diag(autocovariance[0]))
                .max() / max(np.abs(np.diag(autocovariance[0])).max(), 1e-300)),
            "state_covariance_relative_error": relative_error(
                state_covariance, empirical_state),
            "e_sampling_by_lag": [
                relative_error(model_rz[k], empirical[k])
                for k in range(min(lags, 12) + 1)],
        }
        if name == "white_ma":
            truncation = np.array([
                np.linalg.norm(empirical[k]) for k in range(width, lags + 1)])
            c5["c5a_autonomous"]["ma_truncation_max_norm"] = float(
                truncation.max() if truncation.size else 0.0)
            c5["c5a_autonomous"]["ma_truncation_tolerance"] = float(
                tolerance * float(np.linalg.norm(autocovariance[0])))

        # C5b: held-out causal innovation filtering
        reference = simulate_target(
            operator, stationary, projector, width,
            int(args.c5_trajectories), int(args.c5_frames),
            args.seed + 2)
        filtered = filter_reference(realization, reference,
                                    int(args.c5_burn_in))
        innovations = filtered["innovations"]
        states = filtered["states"]
        frames_used = innovations.shape[1]
        innovation_scale = max(float(np.linalg.norm(realization["Omega"])),
                               1e-300)
        def lagged_cross(left: np.ndarray, right: np.ndarray, k: int,
                         scale: float) -> float:
            a = left[:, k:].reshape(-1, left.shape[-1])
            b = right[:, :right.shape[1] - k].reshape(-1, right.shape[-1])
            return float(np.linalg.norm(a.T @ b)
                         / (a.shape[0] * max(scale, 1e-300)))

        past_scale = max(float(np.linalg.norm(autocovariance[0])), 1e-300)
        whiteness_past = [
            lagged_cross(innovations, reference[:, :frames_used], k,
                         past_scale) for k in range(1, min(lags, 20) + 1)]
        innovation_correlation = [
            lagged_cross(innovations, innovations, k, innovation_scale)
            for k in range(1, min(lags, 20) + 1)]
        a_matrix, c_matrix = realization["A"], realization["C"]
        gain = realization["K"]
        prediction_ratios = {}
        block = components
        for horizon in horizons:
            # after observing Z_t the state is (a_t, nu_t); the tau-step
            # prediction is C A^tau a_t + C A^{tau-1} K nu_t
            predicted = states @ np.linalg.matrix_power(
                a_matrix, horizon).T @ c_matrix.T \
                + innovations @ gain.T @ np.linalg.matrix_power(
                    a_matrix, horizon - 1).T @ c_matrix.T
            index = horizons.index(horizon) + 1
            optimal = float(np.trace(exact_conditional[
                index * block:(index + 1) * block,
                index * block:(index + 1) * block]))
            if horizon < frames_used:
                error = predicted[:, :frames_used - horizon] \
                    - reference[:, horizon:frames_used]
                # total (trace) MSE per frame, comparable with the
                # conditional-covariance trace of the oracle
                mse = float(np.mean(np.sum(error ** 2, axis=2)))
            else:
                mse = float("nan")
            prediction_ratios[str(horizon)] = {
                "empirical_mse": mse,
                "target_optimal_mse": optimal,
                "ratio_to_optimal": (mse / optimal if optimal > 0
                                     else float("nan")),
            }
        c5["c5b_causal_filter"] = {
            "reference_trajectories": int(args.c5_trajectories),
            "frames": int(args.c5_frames),
            "burn_in": int(args.c5_burn_in),
            "innovation_vs_past_max": float(max(whiteness_past)),
            "innovation_vs_past_tolerance": tolerance,
            "innovation_autocorrelation_max": float(
                max(innovation_correlation)),
            "innovation_covariance_relative_error": relative_error(
                realization["Omega"],
                np.cov(innovations.reshape(-1, innovations.shape[-1]).T)),
            "prediction_vs_optimal": prediction_ratios,
        }
        report["c5"] = c5
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--lags", type=int, default=40)
    parser.add_argument("--horizons", type=int, nargs="+", default=[8, 21, 41])
    parser.add_argument("--past-grid", type=int, nargs="+",
                        default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--order-grid", type=int, nargs="+", default=[])
    parser.add_argument("--state", choices=["predictor", "cca"],
                        default="predictor",
                        help="state construction for the realization")
    parser.add_argument("--cca-future", type=int, default=16,
                        help="future-window length (blocks) for the CCA state "
                             "(must be large enough to span the McMillan "
                             "degree: rank <= cca_future * components)")
    parser.add_argument("--e-R-threshold", type=float, default=1e-3)
    parser.add_argument("--e-pred-threshold", type=float, default=1e-2)
    parser.add_argument("--e-innov-threshold", type=float, default=1e-2)
    parser.add_argument("--c5-frames", type=int, default=8000)
    parser.add_argument("--c5-trajectories", type=int, default=8)
    parser.add_argument("--c5-burn-in", type=int, default=2000)
    parser.add_argument("--c5-mismatch", type=float, nargs="*", default=[],
                        help="relative perturbations of (F, Q) for the "
                             "held-out reference, filter unchanged")
    parser.add_argument("--c5-orders", type=int, nargs="*", default=[],
                        help="orders to run C5 for (default: minimal "
                             "acceptable)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    environments: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, int,
                             dict[str, Any]]] = []
    operator, stationary, projector, width = environment_identity(4)
    environments.append(("identity_markov", operator, stationary, projector,
                         width, {}))
    operator, stationary, projector, width = environment_white_ma(4, 12, 4)
    environments.append(("white_ma", operator, stationary, projector,
                         width, {}))
    operator, stationary, projector, width, info = environment_var1_delay(args)
    environments.append(("var1_delay", operator, stationary, projector,
                         width, info))

    output: dict[str, Any] = {
        "schema": "toyoshima_innovations_realization_v1",
        "notes": [
            "all quantities are analytic (no Monte Carlo): C1-C4 only",
            "a_t is the prediction state before observing Z_t; the state is "
            "normalized to identity covariance in the CCA basis",
            "E_R uses Rhat(0) = C P C^T + Omega and "
            "Rhat(k) = C A^{k-1} (A P C^T + K Omega), P from "
            "P = A P A^T + K Omega K^T",
            "the minimal acceptable order is the smallest n meeting all "
            "three thresholds with a legal (stable, PSD) realization",
            "var1_delay is a data-calibrated Gaussian surrogate, not "
            "empirical neural geometry",
        ],
        "environments": {},
    }
    for name, operator, stationary, projector, width, info in environments:
        report = analyse(name, operator, stationary, projector, width, args)
        report.update(info)
        output["environments"][name] = report

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, default=str)

    for name, report in output["environments"].items():
        print(f"\n=== {name} (state dim {report['state_dimension']}, "
              f"components {report['components']}, m = {report['embed_width']})")
        print("  C1 finite-past convergence (innovation trace, rel. to p=64):")
        for past, entry in report["c1_finite_past"].items():
            print(f"    p={past:>3s}  {entry['innovation_trace']:.6f}  "
                  f"{entry['innovation_relative_to_converged']:.2e}   "
                  f"unexplained {entry['unexplained_trace']:.6f}")
        print("  C2 Hankel spectrum (top 6):")
        for key, entry in report["c2_hankel"].items():
            print(f"    {key:>7s} rank(1e-8)={entry['numerical_rank_1e-8']:>3d} "
                  f"sv={[round(v, 4) for v in entry['singular_values'][:6]]}")
        print("  C3/C4 order sweep:")
        print("      n  tail    rho(A)  min eig Omega  E_R       E_pred    E_innov")
        for order, entry in report["c3_c4_orders"].items():
            if "status" in entry:
                print(f"    {order:>3s}  {entry['status']} "
                      f"(rho = {entry['spectral_radius']:.4f})")
                continue
            print(f"    {order:>3s}  {entry['canonical_tail']:.3f}   "
                  f"{entry['spectral_radius']:.3f}   "
                  f"{entry['omega_psd_margin']:>10.2e}    "
                  f"{entry['e_R']:.2e}  {entry['e_pred']:.2e}  "
                  f"{entry['e_innov_calibration']:.2e}")
        print(f"  minimal acceptable order: "
              f"{report['minimal_acceptable_order']} "
              f"(all: {report['acceptable_orders']})")
        c5_all = report.get("c5") or {}
        for order_key, c5 in c5_all.items():
            a = c5["c5a_autonomous"]
            print(f"  C5a autonomous (n={c5['order']}, "
                  f"{a['trajectories']}x{a['frames']} frames, "
                  f"burn-in {a['burn_in']}): E_model={a['e_model']:.2e}  "
                  f"E_sampling={a['e_sampling']:.2e} "
                  f"(tol {a['sampling_tolerance']:.2e}, "
                  f"within={a['e_sampling_within_tolerance']})")
            print(f"      rho(A)={c5['rho_A']:.4f}  "
                  f"rho(A-KC)={c5['rho_A_minus_KC']:.4f}")
            for mode in ("c5b_mode1_known_state", "c5b_mode2_own_trajectories",
                         "c5b_mode3_target_trajectories"):
                entry = c5.get(mode)
                if not entry:
                    continue
                print(f"      {mode:28s} nu vs past "
                      f"{entry['innovation_vs_past_max']:.2e}  nu autocorr "
                      f"{entry['innovation_autocorrelation_max']:.2e}  "
                      f"Omega rel.err "
                      f"{entry['innovation_covariance_relative_error']:.2e}  "
                      f"pred8 "
                      f"{entry['prediction_vs_optimal']['8']['ratio_to_optimal']:.3f}")
                if entry.get("state_error_decay_ratio") is not None:
                    print(f"          state error decay: empirical "
                          f"{entry['state_error_decay_ratio']:.2e} vs "
                          f"predicted {entry['state_error_predicted_ratio']:.2e}")
            repair = c5.get("canonical_repair", {})
            print(f"      canonical repair: {repair.get('status')}  "
                  f"rho(A-K*C)={repair.get('rho_A_minus_KstarC')}  "
                  f"output cov preserved={repair.get('output_covariance_preserved')}")
            if "c5b_repaired_mode3" in c5:
                repaired = c5["c5b_repaired_mode3"]
                print(f"          repaired mode3: nu autocorr "
                      f"{repaired['innovation_autocorrelation_max']:.2e}  "
                      f"pred8 "
                      f"{repaired['prediction_vs_optimal']['8']['ratio_to_optimal']:.3f}")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
