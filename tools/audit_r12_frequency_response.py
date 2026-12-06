#!/usr/bin/env python3
"""R1/R2 continuous frequency response of the frozen order-400 realization.

Exports ``r12_frequency_response_400.json``: the steady-state linear
frequency response of the *frozen* causal-innovation filter used by the R1/R2
perturbation audit.

System definition (as implemented in ``audit_causal_robustness.py``)
-------------------------------------------------------------------
With ``A``, ``C``, ``K``, ``Omega`` the frozen realization and
``F_c = A - K C`` (the causal filter), the perturbation ``delta`` enters the
*observation* and the measured output is the change of the recovered
innovation:

    s_{t+1} = F_c s_t + K u_t,        u_t = delta_t   (injected before the update)
    y_t     = -C s_t + u_t,           y_t = Delta nu_hat_t

    H(e^{i w}) = D + C_h (e^{i w} I - A_h)^{-1} B_h
               = I - C (e^{i w} I - F_c)^{-1} K

i.e. ``A_h = F_c``, ``B_h = K``, ``C_h = -C``, ``D = I``.  This is the
transfer function that the R1/R2 equal-energy experiments measured
(narrowband inputs gave 79.034 against the predicted 79.020).

Normalization: ``G_inf(w) = sigma_max(H(e^{i w}))`` is a steady-state gain on
the Euclidean input/output norms; the R1/R2 numbers 79.03 / 18.07 / 2.67 /
6.23 are *finite-horizon equal-energy* measurements with the same RMS
normalization and are expected to agree with the curve, not to be identical
to it by construction.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from analytic_projection_oracle import (  # noqa: E402
    _fit_single_recording_basis, _load_recording_local)
from audit_innovations_realization import (  # noqa: E402
    predictor_state_realization, projected_autocovariance)
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def transfer(closed_loop: np.ndarray, c_matrix: np.ndarray,
             gain: np.ndarray, frequency: float) -> np.ndarray:
    resolvent = np.linalg.solve(
        np.exp(1j * frequency) * np.eye(closed_loop.shape[0]) - closed_loop,
        gain)
    return np.eye(c_matrix.shape[0]) - c_matrix @ resolvent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--order", type=int, default=400)
    parser.add_argument("--past", type=int, default=256)
    parser.add_argument("--cca-future", type=int, default=64)
    parser.add_argument("--grid", type=int, default=1024,
                        help="dense grid over [0, pi] rad/frame")
    parser.add_argument("--refine", type=int, default=4,
                        help="local refinement rounds around the peak")
    parser.add_argument("--refine-points", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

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
    shared, projector, rank_basis, condition, _ = shared_basis_projection(
        coefficients, names, (recording["names"],))
    channels = projector.shape[0] // args.width
    components = projector.shape[1]

    def project(calcium: np.ndarray) -> np.ndarray:
        frames = calcium.shape[1] - args.width + 1
        windows = np.stack([
            calcium[:, t:t + args.width].reshape(-1) for t in range(frames)])
        return windows @ projector

    # the R1/R2 audit model is the data-calibrated Gaussian surrogate: the
    # VAR(1) fitted to the training calcium, pushed through the frozen
    # train-only projector, with the *analytic* projected autocovariance.
    # Using the empirical occurrence covariance instead yields an unstable
    # realization (rho(A) = 1.6-2.4) and a degenerate response (H = I).
    from analytic_projection_oracle import _fit_var1
    from scipy.linalg import solve_discrete_lyapunov
    index = [recording["names"].index(name) for name in shared]
    operator, covariance = _fit_var1(split.train_calcium)
    operator_shared = operator[np.ix_(index, index)]
    covariance_shared = covariance[np.ix_(index, index)]
    stationary_shared = solve_discrete_lyapunov(operator_shared,
                                                covariance_shared)
    stationary_shared = (stationary_shared + stationary_shared.T) * 0.5
    lags = args.past + args.cca_future + 8
    autocovariance = projected_autocovariance(
        operator_shared, stationary_shared, projector, int(args.width), lags)
    realization = predictor_state_realization(
        autocovariance, args.past, args.cca_future, args.order)
    a_matrix, c_matrix = realization["A"], realization["C"]
    gain, omega = realization["K"], realization["Omega"]
    closed_loop = a_matrix - gain @ c_matrix
    dt_s = float(recording["dt_s"])

    def gain_at(frequency: float) -> float:
        return float(np.linalg.norm(
            transfer(closed_loop, c_matrix, gain, frequency), ord=2))

    grid = np.linspace(0.0, np.pi, args.grid)
    gains = np.array([gain_at(float(w)) for w in grid])
    peak_index = int(np.argmax(gains))
    peak_frequency = float(grid[peak_index])
    span = np.pi / (args.grid - 1)
    refinement = []
    for _ in range(args.refine):
        local = np.linspace(peak_frequency - span, peak_frequency + span,
                            args.refine_points)
        local = local[(local >= 0.0) & (local <= np.pi)]
        local_gains = np.array([gain_at(float(w)) for w in local])
        index = int(np.argmax(local_gains))
        if local_gains[index] > gains[peak_index]:
            peak_frequency = float(local[index])
        refinement.append({"span": float(span),
                           "best_gain": float(local_gains[index])})
        span /= 2.0
    peak_gain = gain_at(peak_frequency)
    _, singular, vh = np.linalg.svd(
        transfer(closed_loop, c_matrix, gain, peak_frequency))
    right_vector = vh[0].conj()

    # grid-resolution sensitivity
    sensitivity = {}
    for points in (256, 512, 1024, 2048):
        coarse = np.linspace(0.0, np.pi, points)
        coarse_gains = np.array([gain_at(float(w)) for w in coarse])
        sensitivity[str(points)] = {
            "peak_gain": float(coarse_gains.max()),
            "peak_frequency": float(coarse[int(np.argmax(coarse_gains))]),
        }

    report = {
        "schema": "r12_frequency_response_400_v1",
        "omega_rad_per_frame": grid.tolist(),
        "frequency_hz": (grid / (2.0 * np.pi * dt_s)).tolist(),
        "sigma_max": gains.tolist(),
        "peak": {
            "omega_rad_per_frame": peak_frequency,
            "frequency_hz": peak_frequency / (2.0 * np.pi * dt_s),
            "sigma_max": peak_gain,
            "right_singular_vector_complex": [
                [float(value.real), float(value.imag)] for value in right_vector],
            "top_singular_value_from_svd": float(singular[0]),
            "refinement_trace": refinement,
        },
        "system_definition": {
            "kind": "frozen causal-innovation filter of the order-400 "
                    "realization (R1/R2 audit model)",
            "state": "s_t, the causal filter state advanced by "
                     "s_{t+1} = F_c s_t + K u_t with F_c = A - K C",
            "injection": "perturbation u_t = delta_t enters the observation "
                         "before the state update",
            "readout": "y_t = Delta nu_hat_t = -C s_t + u_t",
            "H": "H(e^{iw}) = D + Ch (e^{iw} I - Ah)^{-1} Bh with Ah = F_c, "
                 "Bh = K, Ch = -C, D = I",
            "dimensions": {"state": int(a_matrix.shape[0]),
                           "components": int(components)},
            "rho_F_c": float(max(abs(np.linalg.eigvals(closed_loop)))),
        },
        "normalization": {
            "input": "Euclidean norm of delta_t; R1/R2 used RMS-normalized "
                     "inputs with equal time-averaged energy",
            "output": "Euclidean norm of Delta nu_hat_t",
            "definition": "G_inf(omega) = sigma_max(H(e^{i omega})) is a "
                          "steady-state gain; the R1/R2 numbers (79.03 / "
                          "18.07 / 2.67 / 6.23) are finite-horizon "
                          "equal-energy measurements and agree with, but are "
                          "not required to equal, the curve",
        },
        "provenance": {
            "frozen_configuration": {"order": args.order, "past": args.past,
                                     "cca_future": args.cca_future,
                                     "width": args.width, "seed": args.seed,
                                     "profile": str(args.profile)},
            "covariance_source": "analytic projected autocovariance of the "
                                 "data-calibrated Gaussian surrogate "
                                 "(VAR(1) fitted to the training calcium + "
                                 "the frozen train-only projector); this is "
                                 "the same source as audit_causal_robustness",
            "var1_spectral_radius_shared": float(max(abs(np.linalg.eigvals(
                operator_shared)))),
            "script": "tools/audit_r12_frequency_response.py",
            "script_sha256": hashlib.sha256(
                Path(__file__).read_bytes()).hexdigest(),
            "grid": {"dense_points": args.grid,
                     "refinement_rounds": args.refine,
                     "refinement_points": args.refine_points},
            "dt_s": dt_s,
            "grid_sensitivity": sensitivity,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"order {args.order}, state {a_matrix.shape[0]}, "
          f"rho(F_c) = {report['system_definition']['rho_F_c']:.4f}")
    print(f"peak: omega {peak_frequency:.6f} rad/frame "
          f"({report['peak']['frequency_hz']:.5f} Hz), sigma_max "
          f"{peak_gain:.4f}")
    print("grid sensitivity:")
    for points, entry in sensitivity.items():
        print(f"  {points:>5s} points: peak {entry['peak_gain']:.4f} at "
              f"{entry['peak_frequency']:.5f} rad/frame")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
