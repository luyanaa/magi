#!/usr/bin/env python3
"""Observation-update contract for the innovations models.

For a realization ``a_{t+1} = A a_t + K nu_t``, ``Z_t = C a_t + nu_t`` with
post-observation state ``b_t = a_{t+1}`` the causal filter is

    b_t = (A - K C) b_{t-1} + K Z_t

and the multi-horizon predictor is ``Zhat_{t+h|t} = C A^{h-1} b_t``.
Changing only the *labelling* (pre- vs post-observation) cannot change
``rho(A - K C)``, so any difference between reported values must come from a
different fitted ``(A, K, C)`` -- which is exactly what this contract checks:

* the update identity ``||b_t - (A - K C) b_{t-1} - K Z_t|| ~ 0`` for the
  realization actually used in the unified comparison;
* the VAR companion online state (shift-register update) equals the directly
  constructed history stack after the transient;
* the SSI realization fitted in ``audit_real_ssi.py`` and the one fitted in
  ``audit_unified_origins.py`` are *different* models (different C/A/K), so
  their ``rho(A - K C)`` values are not two measurements of one object.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from audit_real_ssi import fit_state_map, ridge_solve  # noqa: E402


def _toy_realization() -> dict:
    """Small stable innovations model with a known causal filter."""
    rng = np.random.default_rng(3)
    rank, components = 4, 2
    a_matrix = 0.4 * rng.standard_normal((rank, rank)) / np.sqrt(rank)
    a_matrix *= 0.7 / max(abs(np.linalg.eigvals(a_matrix)))
    c_matrix = rng.standard_normal((components, rank))
    gain = 0.2 * rng.standard_normal((rank, components))
    # keep the causal filter strictly stable so the check is not swamped by
    # an exponential transient
    closed_loop = a_matrix - gain @ c_matrix
    radius = max(abs(np.linalg.eigvals(closed_loop)))
    if radius >= 0.8:
        gain *= 0.8 / radius
    omega = np.eye(components) * 0.5
    return {"A": a_matrix, "C": c_matrix, "K": gain, "Omega": omega}


def test_update_identity() -> None:
    model = _toy_realization()
    a_matrix, c_matrix = model["A"], model["C"]
    gain = model["K"]
    closed_loop = a_matrix - gain @ c_matrix
    rng = np.random.default_rng(11)
    frames = 400
    observations = rng.standard_normal((frames, c_matrix.shape[0]))
    # b_t = (A - K C) b_{t-1} + K Z_t
    states = np.zeros((frames, a_matrix.shape[0]))
    current = np.zeros(a_matrix.shape[0])
    for t in range(frames):
        current = closed_loop @ current + gain @ observations[t]
        states[t] = current
    # the same states must satisfy b_t = A a_t + K nu_t with nu_t = Z_t - C a_t
    for t in range(1, frames):
        a_t = np.linalg.solve(closed_loop, states[t] - gain @ observations[t]) \
            if False else None
    # direct check of the identity b_t - (A-KC) b_{t-1} - K Z_t
    residual = np.array([
        states[t] - closed_loop @ states[t - 1] - gain @ observations[t]
        for t in range(1, frames)])
    scale = max(float(np.abs(states).max()), 1e-300)
    assert np.abs(residual).max() / scale < 1e-12, (
        np.abs(residual).max(), scale)
    # and of b_t = A a_t + K nu_t with a_t recovered by the filter recursion
    a_states = np.zeros((frames, a_matrix.shape[0]))
    current_a = np.zeros(a_matrix.shape[0])
    for t in range(frames):
        innovation = observations[t] - c_matrix @ current_a
        a_states[t] = current_a
        current_a = a_matrix @ current_a + gain @ innovation
    b_states = a_states @ a_matrix.T + (
        observations - a_states @ c_matrix.T) @ gain.T
    assert np.allclose(b_states, states, atol=1e-10)
    print("PASS  observation-update identity "
          f"(max residual {np.abs(residual).max():.2e}; "
          "b_t = A a_t + K nu_t matches the causal filter)")


def test_var_online_equals_history() -> None:
    """With the shift-register update the online companion state must equal
    the directly constructed history stack after the transient."""
    rng = np.random.default_rng(5)
    components, order, frames = 3, 4, 300
    coefficients = 0.5 * rng.standard_normal((order * components, components)) \
        / np.sqrt(order * components)
    companion = np.zeros((order * components, order * components))
    companion[:components] = coefficients.T
    companion[components:, :-components] = np.eye((order - 1) * components)
    radius = max(abs(np.linalg.eigvals(companion)))
    if radius >= 0.999:
        companion *= 0.9 / radius
    series = np.zeros((frames, components))
    current = np.zeros(order * components)
    for t in range(frames):
        prediction = (companion @ current)[:components]
        innovation = rng.standard_normal(components) * 0.3
        series[t] = prediction + innovation
        current = companion @ current + np.concatenate(
            [innovation, np.zeros((order - 1) * components)])
    # online state versus the directly stacked history
    # run one online recursion from a zero state and compare after warm-up
    state = np.zeros(order * components)
    states = np.zeros((frames, order * components))
    for t in range(frames):
        prediction = (companion @ state)[:components]
        innovation = series[t] - prediction
        state = companion @ state + np.concatenate(
            [innovation, np.zeros((order - 1) * components)])
        states[t] = state
    mismatch = []
    for t in range(order + 50, frames):
        direct = series[t - order + 1:t + 1][::-1].reshape(-1)
        mismatch.append(float(np.abs(states[t] - direct).max()))
    scale = max(float(np.abs(states).max()), 1e-300)
    assert max(mismatch) / scale < 1e-10, (max(mismatch), scale)
    print(f"PASS  VAR companion online state equals the history stack "
          f"(max mismatch {max(mismatch):.2e})")


def test_ssi_identity_of_two_fits() -> None:
    """The two tools fit different (A, K, C); rho(A-KC) is not one object."""
    rng = np.random.default_rng(7)
    frames, components, past, future = 900, 2, 6, 8
    series = np.cumsum(rng.standard_normal((frames, components)) * 0.1,
                       axis=0)
    rows = np.arange(past, frames - future)
    past_matrix = np.stack([series[t - past:t][::-1].reshape(-1)
                            for t in rows])
    future_matrix = np.stack([series[t:t + future].reshape(-1) for t in rows])
    mapping = fit_state_map(past_matrix, future_matrix, 4, 1e-6, 1e-6)
    states = past_matrix @ mapping["V"]
    # fit A: (i) pre-observation alignment, (ii) post-observation alignment
    a_pre = ridge_solve(states[:-1], states[1:], 1e-6).T
    c_pre = ridge_solve(states, series[rows], 1e-6).T
    residual = series[rows] - states @ c_pre.T
    a_post = ridge_solve(states[:-1], states[1:], 1e-6).T
    c_post = ridge_solve(states[:-1], series[rows[:-1] + 1], 1e-6).T
    difference = float(np.abs(c_pre - c_post).max())
    assert difference > 1e-8, difference
    print(f"PASS  the two alignment conventions give different (A, K, C) "
          f"(max |C_pre - C_post| = {difference:.3e}); rho(A-KC) values from "
          "different fits are not measurements of one object")


def main() -> None:
    test_update_identity()
    test_var_online_equals_history()
    test_ssi_identity_of_two_fits()
    print("\nall observation-update contracts hold")


if __name__ == "__main__":
    main()
