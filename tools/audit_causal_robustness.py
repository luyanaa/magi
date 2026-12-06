#!/usr/bin/env python3
"""R1/R2 causal robustness of the accepted surrogate realization.

R1 (frequency-response verification): with the model fixed, perturbing the
observations by ``Z^delta = Z + delta`` changes the recovered innovation by

    Delta nu_t = delta_t - sum_{j>=1} C F_c^{j-1} K delta_{t-j},
    F_c = A - K C,   H_nu(z) = I - C (zI - F_c)^{-1} K,

*exactly* (paired difference, same initial state, no refitting).  Four
equal-energy perturbations are compared against the analytic prediction:
peak-aligned (peak frequency, top right singular vector), peak-random
direction, off-peak (pre-selected frequency, its own optimal direction) and
broadband.

R2 (predictive robustness): with the future targets taken from the clean
trajectory, the induced prediction change is scored by

    D_h(delta) = E||Delta Zhat_{t+h|t}||^2 / E||Z_{t+h} - Zhat_{t+h|t}||^2

for h = 8, 21, 41, i.e. the perturbation-induced prediction change relative
to the original prediction error.

Contracts run first: the impulse-response orientation check
(``Delta nu_0 = v``, ``Delta nu_j = -C F_c^{j-1} K v``) and the
frequency/time consistency check for several frequencies.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from audit_innovations_realization import (  # noqa: E402
    environment_var1_delay, filter_reference, hinfinity_gain,
    predictor_state_realization, projected_autocovariance, simulate_target)


def transfer_matrix(realization: dict, frequency: float) -> np.ndarray:
    """H_nu(e^{iw}) = I - C (e^{iw} I - F_c)^{-1} K."""
    a_matrix, c_matrix = realization["A"], realization["C"]
    gain = realization["K"]
    closed_loop = a_matrix - gain @ c_matrix
    resolvent = np.linalg.solve(
        np.exp(1j * frequency) * np.eye(closed_loop.shape[0]) - closed_loop,
        gain)
    return np.eye(c_matrix.shape[0]) - c_matrix @ resolvent


def frequency_scan(realization: dict, points: int = 256,
                   refine: int = 3) -> dict:
    """sigma_max(H_nu) on an adaptively refined grid, with peak metadata."""
    grid = np.linspace(0.0, 2.0 * np.pi, points, endpoint=False)
    values = np.array([float(np.linalg.norm(
        transfer_matrix(realization, float(w)), ord=2)) for w in grid])
    best_index = int(np.argmax(values))
    best_frequency = float(grid[best_index])
    span = 2.0 * np.pi / points
    for _ in range(refine):
        local = np.linspace(best_frequency - span, best_frequency + span, 64)
        local_values = np.array([float(np.linalg.norm(
            transfer_matrix(realization, float(w)), ord=2)) for w in local])
        index = int(np.argmax(local_values))
        if local_values[index] > values[best_index]:
            best_frequency = float(local[index])
        span /= 2.0
    return {
        "frequencies": grid.tolist(),
        "gains": values.tolist(),
        "peak_frequency": best_frequency,
        "peak_gain": float(np.linalg.norm(
            transfer_matrix(realization, best_frequency), ord=2)),
        "peak_at_boundary": bool(best_index in (0, points - 1)),
        "grid_points": int(points),
        "refinement_rounds": int(refine),
    }


def top_direction(realization: dict, frequency: float) -> np.ndarray:
    """Top right singular vector of H_nu(e^{iw}) (complex, unit norm)."""
    matrix = transfer_matrix(realization, frequency)
    _, _, vh = np.linalg.svd(matrix)
    return vh[0].conj()


def narrowband(frequency: float, direction: np.ndarray, frames: int,
               trajectories: int, energy: float,
               rng: np.random.Generator) -> np.ndarray:
    """Real narrowband perturbation with random phase, RMS-normalized."""
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(trajectories, 1))
    time = np.arange(frames)[None, :]
    carrier = np.cos(frequency * time + phase)                 # (traj, frames)
    out = np.zeros((trajectories, frames, direction.shape[0]))
    real = direction.real[None, None, :]
    imag = direction.imag[None, None, :]
    out = carrier[:, :, None] * real - np.sin(
        frequency * time + phase)[:, :, None] * imag
    rms = np.sqrt(np.mean(np.sum(out ** 2, axis=2)))
    return out * (energy / max(rms, 1e-300))


def broadband(frames: int, trajectories: int, energy: float, components: int,
              rng: np.random.Generator) -> np.ndarray:
    out = rng.standard_normal((trajectories, frames, components))
    rms = np.sqrt(np.mean(np.sum(out ** 2, axis=2)))
    return out * (energy / max(rms, 1e-300))


def filter_with_delta(realization: dict, observations: np.ndarray,
                      burn_in: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (post-burn-in states, innovations) for a causal filter run."""
    filtered = filter_reference(realization, observations, burn_in)
    return filtered["states"], filtered["innovations"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--order", type=int, default=400)
    parser.add_argument("--past", type=int, default=256)
    parser.add_argument("--cca-future", type=int, default=64)
    parser.add_argument("--trajectories", type=int, default=8)
    parser.add_argument("--frames", type=int, default=4000)
    parser.add_argument("--burn-in", type=int, default=1000)
    parser.add_argument("--energy", type=float, default=0.1)
    parser.add_argument("--horizons", type=int, nargs="+", default=[8, 21, 41])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    operator, stationary, projector, width, info = environment_var1_delay(args)
    components = projector.shape[1]
    autocovariance = projected_autocovariance(
        operator, stationary, projector, width,
        args.past + args.cca_future + max(args.horizons) + 4)
    realization = predictor_state_realization(
        autocovariance, args.past, args.cca_future, args.order)
    a_matrix, c_matrix = realization["A"], realization["C"]
    gain, omega = realization["K"], realization["Omega"]
    closed_loop = a_matrix - gain @ c_matrix

    report: dict = {
        "schema": "causal_robustness_r1_r2_v1",
        "sample": info, "order": int(realization["order"]),
        "rho_A": float(max(abs(np.linalg.eigvals(a_matrix)))),
        "rho_A_minus_KC": float(max(abs(np.linalg.eigvals(closed_loop)))),
        "protocol": {"p_fit": args.past, "f_fit": args.cca_future,
                     "trajectories": args.trajectories, "frames": args.frames,
                     "burn_in": args.burn_in, "energy": args.energy},
    }

    # ---- contract 1: impulse response orientation ------------------------
    rng_contract = np.random.default_rng(args.seed + 1)
    direction = rng_contract.standard_normal(components)
    direction /= np.linalg.norm(direction)
    frames_contract = 60
    delta = np.zeros((1, frames_contract, components))
    delta[0, 5] = direction
    clean = np.zeros((1, frames_contract, components))
    _, innovations_delta = filter_with_delta(realization, delta, 0)
    impulse = np.zeros((frames_contract - 5, components))
    impulse[0] = direction
    power = np.eye(closed_loop.shape[0])
    for j in range(1, frames_contract - 5):
        impulse[j] = -c_matrix @ power @ gain @ direction
        power = power @ closed_loop
    # the impulse sits at t = 5, so the response starts at index 5
    response = innovations_delta[0, 5:5 + impulse.shape[0]]
    report["contract_impulse_response"] = {
        "max_absolute_error": float(np.abs(response - impulse).max()),
        "ok": bool(np.allclose(response, impulse, atol=1e-8)),
        "note": "Delta nu_0 = v, Delta nu_j = -C F_c^{j-1} K v",
    }

    # ---- frequency scan and directions -----------------------------------
    scan = frequency_scan(realization)
    peak = scan["peak_frequency"]
    peak_direction = top_direction(realization, peak)
    off_peak = float(peak + np.pi / 2.0)
    if off_peak > np.pi:
        off_peak -= np.pi
    off_direction = top_direction(realization, off_peak)
    report["frequency_scan"] = {
        key: value for key, value in scan.items() if key != "gains"}
    report["peak_right_singular_vector_abs"] = np.abs(
        peak_direction).tolist()
    whitening = np.linalg.cholesky(
        omega + 1e-12 * np.eye(components))
    report["gamma_nu_omega_whitened"] = float(max(
        np.linalg.norm(np.linalg.solve(
            whitening, transfer_matrix(realization, float(w))), ord=2)
        for w in np.linspace(0, 2 * np.pi, 128, endpoint=False)))
    report["off_peak_frequency"] = off_peak

    # ---- contract 2: frequency/time consistency --------------------------
    rng = np.random.default_rng(args.seed + 2)
    consistency = {}
    for label, frequency in (("peak", peak), ("off_peak", off_peak),
                             ("mid", 0.5 * peak)):
        unit = top_direction(realization, frequency)
        perturbation = narrowband(frequency, unit, args.frames,
                                  args.trajectories, args.energy, rng)
        _, nu_delta = filter_with_delta(realization, perturbation,
                                        args.burn_in)
        measured = float(np.sqrt(
            np.mean(np.sum(nu_delta ** 2, axis=2)))
            / max(np.sqrt(np.mean(np.sum(
                perturbation[:, args.burn_in:] ** 2, axis=2))), 1e-300))
        predicted = float(np.linalg.norm(
            transfer_matrix(realization, frequency), ord=2))
        consistency[label] = {
            "frequency": frequency, "predicted_gain": predicted,
            "measured_gain": measured,
            "relative_difference": abs(measured - predicted)
            / max(predicted, 1e-300),
        }
    report["contract_frequency_time_consistency"] = consistency

    # ---- R1/R2: four equal-energy perturbation groups --------------------
    rng = np.random.default_rng(args.seed + 3)
    reference = simulate_target(operator, stationary, projector, width,
                                args.trajectories, args.frames, args.seed + 4)
    states_clean, innovations_clean = filter_with_delta(
        realization, reference, args.burn_in)
    reference_clean = reference[:, args.burn_in:]
    predicted_clean = {
        horizon: (states_clean @ np.linalg.matrix_power(a_matrix, horizon).T
                  @ c_matrix.T
                  + innovations_clean @ gain.T @ np.linalg.matrix_power(
                      a_matrix, horizon - 1).T @ c_matrix.T)
        for horizon in args.horizons}
    baseline_risk = {
        horizon: float(np.mean(np.sum(
            (predicted_clean[horizon][:, :reference_clean.shape[1] - horizon]
             - reference_clean[:, horizon:]) ** 2, axis=2)))
        for horizon in args.horizons}

    random_direction = rng.standard_normal(components) \
        + 1j * rng.standard_normal(components)
    random_direction /= np.linalg.norm(random_direction)
    groups = {
        "peak_aligned": narrowband(peak, peak_direction, args.frames,
                                   args.trajectories, args.energy, rng),
        "peak_random_direction": narrowband(
            peak, random_direction, args.frames, args.trajectories,
            args.energy, rng),
        "off_peak": narrowband(off_peak, off_direction, args.frames,
                               args.trajectories, args.energy, rng),
        "broadband": broadband(args.frames, args.trajectories, args.energy,
                               components, rng),
    }
    results = {}
    for label, perturbation in groups.items():
        _, nu_delta = filter_with_delta(
            realization, reference + perturbation, args.burn_in)
        delta_nu = nu_delta - innovations_clean
        delta_energy = float(np.mean(np.sum(
            perturbation[:, args.burn_in:] ** 2, axis=2)))
        observed_gain = float(np.sqrt(
            np.mean(np.sum(delta_nu ** 2, axis=2)) / max(delta_energy, 1e-300)))
        states_delta, _ = filter_with_delta(
            realization, reference + perturbation, args.burn_in)
        entry = {
            "input_energy": delta_energy,
            "observed_gain": observed_gain,
            "omega_whitened_gain": float(np.sqrt(
                np.mean(np.sum((delta_nu @ np.linalg.inv(whitening).T) ** 2,
                               axis=2)) / max(delta_energy, 1e-300))),
            "prediction_damage": {},
        }
        for horizon in args.horizons:
            predicted_delta = (
                states_delta @ np.linalg.matrix_power(a_matrix, horizon).T
                @ c_matrix.T
                + nu_delta @ gain.T @ np.linalg.matrix_power(
                    a_matrix, horizon - 1).T @ c_matrix.T)
            change = predicted_delta - predicted_clean[horizon]
            entry["prediction_damage"][str(horizon)] = float(
                np.mean(np.sum(change ** 2, axis=2))
                / max(baseline_risk[horizon], 1e-300))
        results[label] = entry
    report["r1_r2_groups"] = results
    report["baseline_prediction_risk"] = baseline_risk

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"order {report['order']}, rho(A-KC) = "
          f"{report['rho_A_minus_KC']:.4f}")
    print(f"impulse contract ok: "
          f"{report['contract_impulse_response']['ok']} "
          f"(max err {report['contract_impulse_response']['max_absolute_error']:.2e})")
    print(f"peak frequency {peak:.4f} rad, gamma_nu = {scan['peak_gain']:.3f}, "
          f"Omega-whitened gamma_nu = {report['gamma_nu_omega_whitened']:.3f}")
    print("frequency/time consistency:")
    for label, entry in consistency.items():
        print(f"  {label:8s} omega={entry['frequency']:.4f} "
              f"predicted {entry['predicted_gain']:8.3f} "
              f"measured {entry['measured_gain']:8.3f} "
              f"rel.diff {entry['relative_difference']:.3f}")
    print(f"\n{'group':24s} {'gain':>8s} {'whitened':>9s} "
          f"{'D_8':>8s} {'D_21':>8s} {'D_41':>8s}")
    for label, entry in results.items():
        damage = entry["prediction_damage"]
        print(f"{label:24s} {entry['observed_gain']:8.3f} "
              f"{entry['omega_whitened_gain']:9.3f} "
              + " ".join(f"{damage[str(h)]:8.4f}" for h in args.horizons))
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
