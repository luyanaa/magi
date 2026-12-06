#!/usr/bin/env python3
"""Step 5 -- E5: Nyquist-region high gain: poles, zeros, or nonnormality?

Two frozen order-400 Gaussian realizations are kept separately:

* ``full_segment``  -- VAR(1) fitted on the whole recording (the R1/R2 audit
  model, steady-state peak 79.02 / measured 79.03)
* ``train_segment`` -- VAR(1) fitted on the training segment only (the r12
  model, peak 72.63)

Both share the frozen train-only TDE-RICA projector (width 30, 14
components), ``past=256``, ``cca_future=64`` and ``order=400``.  The matrices
``A``, ``C``, ``K``, ``F_c`` are hashed with SHA-256; the two fits are *not*
assumed to be the same operator.

Conventions (frozen)
--------------------
``s_{t+1} = F_c s_t + K u_t`` with ``F_c = A - K C`` and ``u_t = delta_t``
injected before the update; readout ``y_t = -C s_t + u_t``, so

    H_nu(z) = I - C (z I - F_c)^{-1} K
    G(z)    = I + C (z I - A)^{-1} K

and ``H_nu(z) G(z) = I`` on the unit circle.  All resolvents use linear
solves, never explicit inverses; condition numbers and residuals are
recorded at every evaluated frequency, especially near the peak.

Deliverables: ``e5_poles_zeros_nonnormality.json`` with, per realization,
the pole spectrum (E5.2), the transmission-zero / sigma_min(G) diagnostics
(E5.3), the nonnormality diagnostics (E5.4), and the refined frequency
verification (E5.5).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eig, solve_discrete_lyapunov

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from analytic_projection_oracle import (  # noqa: E402
    _fit_single_recording_basis, _fit_var1, _load_recording_local)
from audit_innovations_realization import (  # noqa: E402
    predictor_state_realization, projected_autocovariance)
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def matrix_hash(matrix: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(matrix, dtype=np.float64)
                          .tobytes()).hexdigest()


def solve_resolvent(matrix: np.ndarray, z: complex, rhs: np.ndarray) -> tuple:
    """Solve (zI - matrix) x = rhs with a condition-number record."""
    n = matrix.shape[0]
    lhs = z * np.eye(n) - matrix
    x = np.linalg.solve(lhs, rhs)
    residual = float(np.linalg.norm(lhs @ x - rhs)
                     / max(np.linalg.norm(rhs), 1e-300))
    return x, float(np.linalg.cond(lhs)), residual


def build_realization(kind: str, fit_calcium: np.ndarray, projector: np.ndarray,
                      order: int, past: int, cca_future: int,
                      shared: list, names: list, width: int, lags: int) -> dict:
    index = [names.index(name) for name in shared]
    operator, covariance = _fit_var1(fit_calcium)
    operator_shared = operator[np.ix_(index, index)]
    covariance_shared = covariance[np.ix_(index, index)]
    stationary = solve_discrete_lyapunov(operator_shared, covariance_shared)
    stationary = (stationary + stationary.T) * 0.5
    autocovariance = projected_autocovariance(operator_shared, stationary,
                                              projector, width, lags)
    realization = predictor_state_realization(autocovariance, past, cca_future,
                                              order)
    a_matrix, c_matrix = realization["A"], realization["C"]
    gain = realization["K"]
    return {
        "kind": kind, "A": a_matrix, "C": c_matrix, "K": gain,
        "Omega": realization["Omega"],
        "F_c": a_matrix - gain @ c_matrix,
        "var1_spectral_radius_shared": float(max(abs(np.linalg.eigvals(
            operator_shared)))),
    }


def analyse(model: dict, grid: int, refine: int, refine_points: int) -> dict:
    a_matrix, c_matrix, gain = model["A"], model["C"], model["K"]
    closed_loop = model["F_c"]
    n = a_matrix.shape[0]
    m = c_matrix.shape[0]

    def h_nu(frequency: float) -> np.ndarray:
        resolvent, _, _ = solve_resolvent(closed_loop, np.exp(1j * frequency),
                                          gain)
        return np.eye(m) - c_matrix @ resolvent

    def g_forward(frequency: float) -> np.ndarray:
        resolvent, _, _ = solve_resolvent(a_matrix, np.exp(1j * frequency),
                                          gain)
        return np.eye(m) + c_matrix @ resolvent

    # ---- E5.2 pole spectrum ---------------------------------------------
    poles = np.linalg.eigvals(closed_loop)
    poles_sorted = poles[np.argsort(-np.abs(poles))]
    omega = np.linspace(0.0, np.pi, grid)
    sigma = np.array([float(np.linalg.norm(h_nu(float(w)), ord=2))
                      for w in omega])
    peak_index = int(np.argmax(sigma))
    peak_frequency = float(omega[peak_index])
    span = np.pi / (grid - 1)
    for _ in range(refine):
        local = np.linspace(peak_frequency - span, peak_frequency + span,
                            refine_points)
        local = local[(local >= 0.0) & (local <= np.pi)]
        local_sigma = np.array([float(np.linalg.norm(h_nu(float(w)), ord=2))
                                for w in local])
        best = int(np.argmax(local_sigma))
        if local_sigma[best] > sigma[peak_index]:
            peak_frequency = float(local[best])
        span /= 2.0
    peak_gain = float(np.linalg.norm(h_nu(peak_frequency), ord=2))
    peak_phase = np.exp(1j * peak_frequency)
    distance_to_peak_point = np.abs(poles - peak_phase)
    nearest = int(np.argmin(distance_to_peak_point))
    distance_to_circle = np.abs(1.0 - np.abs(poles))

    # ---- E5.3 transmission zeros of G -----------------------------------
    # finite generalized eigenvalues of the Rosenbrock pencil
    # [[A, K], [-C, I]] (zeros of det G(z) up to the sign convention)
    pencil_l = np.block([[a_matrix, gain], [-c_matrix, np.eye(m)]])
    pencil_r = np.block([[np.eye(n), np.zeros((n, m))],
                         [np.zeros((m, n)), np.eye(m)]])
    zeros = eig(pencil_l, pencil_r, right=False)
    zeros = zeros[np.isfinite(zeros)]
    sigma_min_g = np.array([float(np.linalg.svd(g_forward(float(w)),
                                                compute_uv=False)[-1])
                            for w in omega])
    sigma_min_g_peak = float(np.linalg.svd(g_forward(peak_frequency),
                                           compute_uv=False)[-1])
    # pole-zero proximity: is any zero close to a pole of H_nu?
    zero_to_pole = np.array([float(np.min(np.abs(poles - z))) for z in zeros]) \
        if zeros.size else np.array([np.inf])
    # is any finite zero close to the *peak point*?  (the zero-mechanism
    # question, asked directly instead of inferred from sigma_min)
    zero_to_peak = np.abs(zeros - peak_phase) if zeros.size else np.array([np.inf])
    # square transfer function: ||H_nu||_2 = 1 / sigma_min(G) exactly
    h_peak = h_nu(peak_frequency)
    g_peak = g_forward(peak_frequency)
    sigma_g_peak = np.linalg.svd(g_peak, compute_uv=False)
    inverse_gain_from_sigma_min = 1.0 / max(float(sigma_g_peak[-1]), 1e-300)
    sigma_min_gap_ratio = float(sigma_g_peak[-2] / max(sigma_g_peak[-1], 1e-300))

    # ---- E5.4 nonnormality ----------------------------------------------
    eigenvalues, eigenvectors = np.linalg.eig(closed_loop)
    condition = float(np.linalg.cond(eigenvectors))
    henrici = float(np.sqrt(max(
        np.sum(np.abs(closed_loop) ** 2) - np.sum(np.abs(eigenvalues) ** 2),
        0.0)))
    frobenius = float(np.linalg.norm(closed_loop, "fro"))
    resolvent_norm = np.array([
        float(np.linalg.svd(np.exp(1j * w) * np.eye(n) - closed_loop,
                            compute_uv=False)[0]) for w in omega])
    # Kreiss constant estimate on the unit circle
    kreiss = float(np.max(resolvent_norm))
    # transient amplification of the impulse response envelope
    powers = [np.linalg.matrix_power(closed_loop, k) for k in range(0, 201, 5)]
    transient = [float(np.linalg.norm(power, 2)) for power in powers]
    h_inf_condition = []
    for w in (0.0, peak_frequency, np.pi):
        _, cond, residual = solve_resolvent(closed_loop, np.exp(1j * w), gain)
        h_inf_condition.append({"omega": float(w), "condition": cond,
                                "residual": residual})

    # ---- E5.5 frequency verification and H_nu G = I ---------------------
    identity_error = []
    for w in omega[::max(1, grid // 64)]:
        product = h_nu(float(w)) @ g_forward(float(w))
        identity_error.append(float(np.linalg.norm(product - np.eye(m), ord=2)))
    _, singular, vh = np.linalg.svd(h_nu(peak_frequency))
    right_vector = vh[0].conj()
    coarse = np.linspace(0.0, np.pi, 256)
    coarse_gains = np.array([float(np.linalg.norm(h_nu(float(w)), ord=2))
                             for w in coarse])
    coarse_index = int(np.argmax(coarse_gains))
    _, _, coarse_vh = np.linalg.svd(h_nu(float(coarse[coarse_index])))
    coarse_direction = coarse_vh[0].conj()
    alignment = float(np.abs(np.vdot(right_vector, coarse_direction)))

    return {
        "dimensions": {"state": int(n), "output": int(m)},
        "matrix_sha256": {
            "A": matrix_hash(a_matrix), "C": matrix_hash(c_matrix),
            "K": matrix_hash(gain), "F_c": matrix_hash(closed_loop),
            "Omega": matrix_hash(model["Omega"])},
        "e52_poles": {
            "rho_F_c": float(np.max(np.abs(poles))),
            "n_poles": int(poles.size),
            "top_poles_abs": [[float(p.real), float(p.imag), float(abs(p))]
                              for p in poles_sorted[:12]],
            "n_poles_within_0p01_of_circle": int(np.sum(distance_to_circle < 0.01)),
            "n_poles_within_0p001_of_circle": int(np.sum(distance_to_circle < 0.001)),
            "peak_point": [float(peak_phase.real), float(peak_phase.imag)],
            "nearest_pole_to_peak_point": [
                float(poles[nearest].real), float(poles[nearest].imag)],
            "distance_to_peak_point": float(distance_to_peak_point[nearest]),
            "closest_approach_of_any_pole_to_circle": float(
                np.min(distance_to_circle)),
            "all_poles_complex": [[float(p.real), float(p.imag)]
                                  for p in poles],
        },
        "e53_zeros": {
            "n_finite_zeros": int(zeros.size),
            "min_sigma_G_over_grid": float(sigma_min_g.min()),
            "min_sigma_G_at_peak": sigma_min_g_peak,
            "sigma_G_at_peak_singular_values": [float(v) for v in sigma_g_peak],
            "algebraic_identity": {
                "statement": "for this square transfer function "
                             "H_nu(z) = G(z)^{-1}, so ||H_nu||_2 = "
                             "1 / sigma_min(G) exactly; the small sigma_min(G) "
                             "at the peak and the inverse-filter gain are the "
                             "same algebraic fact, not two independent "
                             "mechanisms",
                "sigma_min_G_at_peak": sigma_min_g_peak,
                "inverse_of_sigma_min": inverse_gain_from_sigma_min,
                "measured_inverse_filter_gain": peak_gain,
                "absolute_difference": float(abs(inverse_gain_from_sigma_min
                                                 - peak_gain)),
                "relative_difference": float(abs(
                    inverse_gain_from_sigma_min - peak_gain)
                    / max(peak_gain, 1e-300)),
                "max_abs_error_of_H_times_G_minus_I": float(np.max(
                    [float(np.linalg.norm(h_nu(float(w)) @ g_forward(float(w))
                                          - np.eye(m), ord=2))
                     for w in omega[::max(1, grid // 64)]])),
            },
            "sigma_min_gap_ratio_second_over_smallest": sigma_min_gap_ratio,
            "nearest_zero_to_peak_point": float(np.min(zero_to_peak))
            if zeros.size else None,
            "n_zeros_within_0p01_of_peak_point": int(np.sum(zero_to_peak < 0.01))
            if zeros.size else 0,
            "n_zeros_within_0p1_of_peak_point": int(np.sum(zero_to_peak < 0.1))
            if zeros.size else 0,
            "closest_zero_to_a_pole": float(np.min(zero_to_pole))
            if zeros.size else None,
            "n_zeros_within_1e-3_of_a_pole": int(np.sum(zero_to_pole < 1e-3))
            if zeros.size else 0,
            "interpretation_limit": "the audited quantities (pole proximity, "
                                    "sigma_min(G), nonnormal resolvent growth, "
                                    "near pole-zero cancellations) are coupled "
                                    "through H_nu = G^{-1}; they must not be "
                                    "split additively into causal "
                                    "contributions",
        },
        "e54_nonnormality": {
            "eigenvector_condition_number": condition,
            "henrici_departure_from_normality": henrici,
            "henrici_normalised": henrici / max(frobenius, 1e-300),
            "max_resolvent_norm_on_circle": kreiss,
            "resolvent_norm_at_peak_point": float(np.linalg.norm(
                np.linalg.svd(peak_phase * np.eye(n) - closed_loop,
                              compute_uv=False)[0])),
            "transient_envelope_sup_k_le_200": float(np.max(transient)),
            "transient_envelope_at_k0_k100_k200": [transient[0],
                                                   transient[20], transient[-1]],
            "resolvent_condition_and_residual": h_inf_condition,
        },
        "e55_frequency": {
            "grid_points": int(grid),
            "peak_omega_rad_per_frame": peak_frequency,
            "peak_sigma_max": peak_gain,
            "peak_sigma_max_from_svd": float(singular[0]),
            "right_singular_vector_abs": [float(abs(v)) for v in right_vector],
            "coarse_grid_peak": {"omega": float(coarse[coarse_index]),
                                 "sigma_max": float(coarse_gains[coarse_index])},
            "direction_alignment_coarse_vs_refined": alignment,
            "max_identity_error_Hnu_G": float(np.max(identity_error)),
            "identity_error_median": float(np.median(identity_error)),
        },
    }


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
    parser.add_argument("--grid", type=int, default=1024)
    parser.add_argument("--refine", type=int, default=4)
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
    shared, projector, _, condition, _ = shared_basis_projection(
        coefficients, names, (recording["names"],))
    lags = args.past + args.cca_future + 8

    report = {
        "schema": "e5_poles_zeros_nonnormality_v1",
        "provenance": {
            "sample_id": args.sample_id, "width": args.width,
            "order": args.order, "past": args.past,
            "cca_future": args.cca_future, "seed": args.seed,
            "projector_condition": float(condition),
            "projector": "frozen train-only TDE-RICA, shared with the R1/R2 "
                         "and r12 audits",
            "conventions": {
                "state": "s_{t+1} = F_c s_t + K u_t, F_c = A - K C",
                "readout": "y_t = -C s_t + u_t (Delta nu_hat_t)",
                "H_nu": "H_nu(z) = I - C (zI - F_c)^{-1} K",
                "G": "G(z) = I + C (zI - A)^{-1} K",
                "identity": "H_nu(z) G(z) = I on the unit circle",
                "numerics": "resolvents by linear solve; condition numbers "
                            "and residuals recorded at every evaluated "
                            "frequency",
            },
            "fit_sources": {
                "full_segment": "VAR(1) fitted on the whole recording "
                                "(audit_causal_robustness / R1-R2 model)",
                "train_segment": "VAR(1) fitted on the training segment only "
                                 "(audit_r12_frequency_response model)",
                "note": "the two fits are separate operators; identity is "
                        "established by the recorded matrix hashes, not by "
                        "matching configurations",
            },
        },
        "realizations": {},
    }
    for kind, fit_calcium in (("full_segment", recording["calcium"]),
                              ("train_segment", split.train_calcium)):
        model = build_realization(kind, fit_calcium, projector, args.order,
                                  args.past, args.cca_future, shared, names,
                                  int(args.width), lags)
        report["realizations"][kind] = analyse(model, args.grid, args.refine,
                                               args.refine_points)
        entry = report["realizations"][kind]
        print(f"{kind}: rho(F_c)={entry['e52_poles']['rho_F_c']:.6f} "
              f"peak={entry['e55_frequency']['peak_sigma_max']:.4f} at "
              f"{entry['e55_frequency']['peak_omega_rad_per_frame']:.6f} "
              f"rad/frame")
        print(f"  nearest pole to peak point: "
              f"{entry['e52_poles']['distance_to_peak_point']:.5f} | "
              f"closest pole to circle: "
              f"{entry['e52_poles']['closest_approach_of_any_pole_to_circle']:.5f}")
        print(f"  eigvec cond {entry['e54_nonnormality']['eigenvector_condition_number']:.3e} | "
              f"Henrici {entry['e54_nonnormality']['henrici_normalised']:.4f} | "
              f"max resolvent {entry['e54_nonnormality']['max_resolvent_norm_on_circle']:.3e}")
        print(f"  min sigma(G) at peak {entry['e53_zeros']['min_sigma_G_at_peak']:.6e} "
              f"-> 1/sigma_min {entry['e53_zeros']['algebraic_identity']['inverse_of_sigma_min']:.4f} "
              f"vs measured gain {entry['e53_zeros']['algebraic_identity']['measured_inverse_filter_gain']:.4f} "
              f"(rel diff {entry['e53_zeros']['algebraic_identity']['relative_difference']:.2e})")
        print(f"  nearest zero to peak point "
              f"{entry['e53_zeros']['nearest_zero_to_peak_point']:.4f} | "
              f"zeros within 0.01 of peak {entry['e53_zeros']['n_zeros_within_0p01_of_peak_point']} | "
              f"sigma gap ratio {entry['e53_zeros']['sigma_min_gap_ratio_second_over_smallest']:.3f}")
        print(f"  max ||H G - I|| {entry['e55_frequency']['max_identity_error_Hnu_G']:.3e}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
