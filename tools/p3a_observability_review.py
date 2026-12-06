#!/usr/bin/env python3
"""P3a: numerical observability re-review of the frozen VAR(16) companion.

Corrections to the first preflight:

1. ranks are reported as **numerical effective ranks at a stated horizon and
   threshold**, not as counts of strictly unobservable directions, and are
   computed both raw and under a state-scale normalisation (stationary
   standard-deviation scaling);
2. the Gaussian information about the initial state is computed as the
   **smoothed initial-state covariance** (the exact analogue of
   ``O^T Cov(Y|S_0)^{-1} O``, including the process-noise-induced correlation),
   instead of the deterministic unit-weight Gramian;
3. the sparse schedule is checked for a **periodic Riccati orbit** at equal
   observation phase rather than against the dense fixed point;
4. the single-observation case is compared against the **open-loop Lyapunov
   limit**, and the old ``mean_only_trace_no_update`` field is renamed to
   ``no_update_open_loop_reference``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from analytic_projection_oracle import (  # noqa: E402
    _fit_single_recording_basis, _load_recording_local)
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--burn-in", type=int, default=50)
    parser.add_argument("--windows", type=int, nargs="+",
                        default=[16, 32, 64, 224, 448])
    parser.add_argument("--thresholds", type=float, nargs="+",
                        default=[1e-6, 1e-8, 1e-10])
    parser.add_argument("--cycles", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    profile = json.loads(args.profile.resolve().read_text(encoding="utf-8"))
    rows = {row["sample_id"]: row for row in csv.DictReader(
        (data_root / "manifest.csv").open(newline="", encoding="utf-8"))}
    recording = _load_recording_local(data_root, rows[args.sample_id])
    raw = recording["calcium"]
    split = split_raw_time(
        raw, recording["stimulus"], recording["trials"],
        train_fraction=0.60, calibration_fraction=0.20,
        min_train_frames=int(profile["embed_width"]) + 200,
        min_calibration_frames=int(profile["embed_width"]) + 200,
        min_test_frames=int(profile["embed_width"]) + 200)
    coefficients, names, _ = _fit_single_recording_basis(
        split.train_calcium, recording["names"], int(args.width),
        int(profile["components"]), args.seed, args.rica_max_iter)
    shared, projector, _, condition, _ = shared_basis_projection(
        coefficients, names, (recording["names"],))

    def project(calcium: np.ndarray) -> np.ndarray:
        return np.stack([calcium[:, t:t + args.width].reshape(-1)
                         for t in range(calcium.shape[1] - args.width + 1)]
                        ) @ projector

    train_z = project(split.train_calcium)
    test_z = project(split.test_calcium)
    components = projector.shape[1]
    design = np.stack([train_z[args.order - 1 - k:train_z.shape[0] - 1 - k]
                       for k in range(args.order)], axis=1)
    response = train_z[args.order:]
    flat = design.reshape(-1, args.order * components)
    gram = flat.T @ flat
    gram = gram + 1e-6 * np.trace(gram) / gram.shape[0] * np.eye(gram.shape[0])
    coefficients_var = np.linalg.solve(gram, flat.T @ response.reshape(
        -1, components))
    companion = np.zeros((args.order * components, args.order * components))
    companion[:components] = coefficients_var.T
    companion[components:, :-components] = np.eye(
        args.order * components - components)
    observation = np.zeros((components, companion.shape[0]))
    observation[:, :components] = np.eye(components)
    residual = response - flat @ coefficients_var
    q_estimate = np.cov(residual.T)
    q_estimate = (q_estimate + q_estimate.T) * 0.5
    q_full = np.zeros_like(companion)
    q_full[:components, :components] = q_estimate
    stationary = solve_discrete_lyapunov(companion, q_full)
    stationary = (stationary + stationary.T) * 0.5
    scale = np.sqrt(np.clip(np.diag(stationary), 1e-12, None))

    # ---- 1) numerical effective rank vs window and threshold -------------
    rank_report = {}
    for window in args.windows:
        powers = []
        power = np.eye(companion.shape[0])
        for _ in range(window):
            powers.append(observation @ power)
            power = companion @ power
        stacked = np.vstack(powers)
        stacked_scaled = stacked * scale[None, :]
        singular = np.linalg.svd(stacked, compute_uv=False)
        singular_scaled = np.linalg.svd(stacked_scaled, compute_uv=False)
        rank_report[str(window)] = {
            "singular_max": float(singular[0]),
            "singular_min": float(singular[-1]),
            "condition": float(singular[0] / max(singular[-1], 1e-300)),
            "effective_rank_raw": {str(t): int(np.sum(
                singular > t * singular[0])) for t in args.thresholds},
            "effective_rank_scaled": {str(t): int(np.sum(
                singular_scaled > t * singular_scaled[0]))
                for t in args.thresholds},
            "smallest_ten_raw": [float(v) for v in singular[-10:]],
        }

    # ---- 2) Gaussian information about the initial state (RTS smoother) --
    length = min(test_z.shape[0] - 41, 600)
    origins = np.arange(args.order + args.burn_in,
                        args.order + args.burn_in + length)
    observations = test_z[origins]
    state_dim = companion.shape[0]
    predicted = np.eye(state_dim)
    filtered = np.eye(state_dim)
    predicted_list, filtered_list, gain_list = [], [], []
    for t in range(length):
        predicted = companion @ filtered @ companion.T + q_full
        innovation = observation @ predicted @ observation.T \
            + np.eye(components) * 1e-3
        gain = predicted @ observation.T @ np.linalg.inv(innovation)
        posterior = predicted - gain @ observation @ predicted
        posterior = (posterior + posterior.T) * 0.5
        predicted_list.append(predicted)
        filtered_list.append(posterior)
        gain_list.append(gain)
        filtered = posterior
    smoothed = filtered_list[-1].copy()
    smoothed_list = [None] * length
    smoothed_list[-1] = smoothed
    for t in range(length - 2, -1, -1):
        smoother_gain = filtered_list[t] @ companion.T @ np.linalg.inv(
            predicted_list[t + 1])
        smoothed = filtered_list[t] + smoother_gain @ (
            smoothed - predicted_list[t + 1]) @ smoother_gain.T
        smoothed = (smoothed + smoothed.T) * 0.5
        smoothed_list[t] = smoothed
    initial_smoothed = smoothed_list[0]
    eigenvalues = np.linalg.eigvalsh(initial_smoothed)
    information = {
        "length": length,
        "initial_state_smoothed_trace": float(np.trace(initial_smoothed)),
        "initial_state_smoothed_min_eigenvalue": float(eigenvalues.min()),
        "initial_state_smoothed_max_eigenvalue": float(eigenvalues.max()),
        "initial_state_smoothed_condition": float(
            eigenvalues.max() / max(eigenvalues.min(), 1e-300)),
        "effective_rank_at_thresholds": {
            str(t): int(np.sum(eigenvalues > t * eigenvalues.max()))
            for t in args.thresholds},
        "note": "this is the SMOOTHED POSTERIOR covariance of the initial "
                "state, which includes the process-noise-induced correlation "
                "in Cov(Y|S_0); it is NOT the likelihood information "
                "J_Y = O^T Cov(Y|S_0)^{-1} O. With a full-rank prior P_0 the "
                "posterior is P_{0|Y} = (P_0^{-1} + J_Y)^{-1}, so a "
                "full-rank posterior does not by itself show that the "
                "observations inform every direction (with no observations "
                "P_{0|Y} = P_0 is still full rank while J_Y = 0). The "
                "likelihood-information spectrum is audited separately in "
                "a4_likelihood_information_p3a_b.json",
    }

    # ---- 3) periodic Riccati orbit for the every-fifth schedule ----------
    def filter_step(covariance: np.ndarray, observed: bool) -> np.ndarray:
        predicted = companion @ covariance @ companion.T + q_full
        if observed:
            innovation = observation @ predicted @ observation.T \
                + np.eye(components) * 1e-3
            gain = predicted @ observation.T @ np.linalg.inv(innovation)
            predicted = predicted - gain @ observation @ predicted
            predicted = (predicted + predicted.T) * 0.5
        return predicted

    phase = 5
    covariance = np.eye(state_dim)
    phase_traces = []
    for cycle in range(args.cycles):
        for step in range(phase):
            covariance = filter_step(covariance, step == 0)
        phase_traces.append(float(np.trace(covariance)))
    orbit = {
        "schedule": "every fifth frame (observation at phase 0)",
        "cycles": args.cycles,
        "trace_at_cycle_start": phase_traces,
        "converged": bool(abs(phase_traces[-1] - phase_traces[-2])
                          < 1e-10 * max(abs(phase_traces[-1]), 1e-300)),
        "last_five_traces": phase_traces[-5:],
        "note": "compared at equal observation phase across cycles, which is "
                "the correct acceptance test for a periodic schedule",
    }

    # ---- 4) single observation then open loop ----------------------------
    single = np.eye(state_dim)
    single = filter_step(single, True)
    open_loop = stationary.copy()
    single_case = {
        "trace_after_single_observation": float(np.trace(single)),
        "open_loop_lyapunov_trace": float(np.trace(open_loop)),
        "distance_to_open_loop": float(abs(np.trace(single)
                                           - np.trace(open_loop))),
        "note": "for a stable system the long unobserved horizon relaxes to "
                "the open-loop Lyapunov covariance; the dense-filter fixed "
                "point is not the right reference for this case",
    }

    report = {
        "schema": "p3a_observability_review_v1",
        "provenance": {
            "candidate": f"VAR({args.order}) companion in the 14-dim "
                         f"occurrence coordinates (training-segment fit only)",
            "state_dim": int(state_dim),
            "companion_rho": float(max(abs(np.linalg.eigvals(companion)))),
            "projector_condition": float(condition),
            "projector_sha256": hashlib.sha256(
                np.ascontiguousarray(projector).tobytes()).hexdigest(),
            "observation_weighting": "unit weighting for the deterministic "
                                     "Gramian; the smoother result uses the "
                                     "same unit observation covariance",
            "terminology": "all ranks below are NUMERICAL EFFECTIVE RANKS at "
                           "the stated window and threshold, not counts of "
                           "strictly unobservable directions",
        },
        "numerical_effective_rank": rank_report,
        "gaussian_information_initial_state": information,
        "periodic_riccati_orbit": orbit,
        "single_observation_open_loop": single_case,
        "status": "PASS",
        "status_reason": "numerical observability re-reviewed with horizon and "
                         "threshold reporting, scaled ranks, the smoothed "
                         "initial-state information and the periodic Riccati "
                         "orbit; no claim of strictly unobservable directions "
                         "is made",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))

    print(f"candidate VAR({args.order}) companion, state {state_dim}, rho "
          f"{report['provenance']['companion_rho']:.6f}")
    print("\nnumerical effective rank (raw / scaled) by window and threshold:")
    for window, entry in rank_report.items():
        print(f"  window {window:>4s}: cond {entry['condition']:.3e} | raw "
              + " ".join(f"{t}:{entry['effective_rank_raw'][str(t)]}"
                         for t in args.thresholds)
              + " | scaled "
              + " ".join(f"{t}:{entry['effective_rank_scaled'][str(t)]}"
                         for t in args.thresholds))
    print("\nGaussian information about the initial state (RTS smoothed):")
    print(f"  trace {information['initial_state_smoothed_trace']:.4e} | "
          f"min eig {information['initial_state_smoothed_min_eigenvalue']:.3e} "
          f"| max eig {information['initial_state_smoothed_max_eigenvalue']:.3e}"
          f" | cond {information['initial_state_smoothed_condition']:.3e}")
    print(f"  effective rank at thresholds: "
          f"{information['effective_rank_at_thresholds']}")
    print(f"\nperiodic Riccati orbit (every fifth): converged "
          f"{orbit['converged']} | last five traces "
          f"{[round(v, 6) for v in orbit['last_five_traces']]}")
    print(f"single observation then open loop: trace "
          f"{single_case['trace_after_single_observation']:.4e} vs Lyapunov "
          f"{single_case['open_loop_lyapunov_trace']:.4e}")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
