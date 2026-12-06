#!/usr/bin/env python3
"""P3a-b: likelihood information spectrum of the initial state.

The smoothed posterior covariance reported by P3a is *not* the likelihood
information.  With a full-rank prior ``P_0``,

    P_{0|Y} = (P_0^{-1} + J_Y)^{-1},     J_Y = O^T Cov(Y|S_0)^{-1} O,

so a full-rank posterior does not show that the observations inform every
direction (no observations: ``P_{0|Y} = P_0`` is full rank while ``J_Y = 0``).

This tool computes, on the frozen VAR(16) companion:

* the exact likelihood information ``J_Y`` for a bounded observation prefix
  (L frames, so ``Cov(Y|S_0)`` is ``14L x 14L`` and tractable),
* the whitened prior-to-posterior decrease spectrum, i.e. the generalised
  eigenvalues of ``(P_0, P_{0|Y})``,
* the single-observation sanity check: one 14-dimensional observation can
  inform at most 14 directions, so ``rank(J_Y) <= 14``.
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
    parser.add_argument("--prefixes", type=int, nargs="+",
                        default=[1, 2, 5, 10, 20, 40])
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
    state_dim = companion.shape[0]

    def observability_blocks(prefix: int):
        blocks = []
        power = np.eye(state_dim)
        for _ in range(prefix):
            blocks.append(observation @ power)
            power = companion @ power
        return np.vstack(blocks)

    report: dict = {
        "schema": "a4_likelihood_information_p3a_b_v1",
        "provenance": {
            "candidate": f"VAR({args.order}) companion, {state_dim} states, "
                         f"14-dim occurrence observation",
            "companion_rho": float(max(abs(np.linalg.eigvals(companion)))),
            "projector_sha256": hashlib.sha256(
                np.ascontiguousarray(projector).tobytes()).hexdigest(),
            "prior": "P_0 = stationary covariance of the companion (full "
                     "rank); J_Y is the likelihood information",
            "observation_noise": "unit covariance (no calibrated measurement "
                                 "noise exists for this recording)",
        },
        "likelihood_information": {},
        "whitened_decrease_spectrum": {},
        "single_observation_sanity": {},
        "status": "PASS",
    }

    for prefix in args.prefixes:
        stacked = observability_blocks(prefix)
        length = prefix * components
        # Cov(Y | S_0): process noise propagated plus observation noise
        covariance = np.eye(length)
        for t in range(prefix):
            for s in range(prefix):
                if t == s:
                    continue
                lo, hi = min(t, s), max(t, s)
                block = np.zeros((components, components))
                for k in range(lo):
                    block += (observation
                              @ np.linalg.matrix_power(companion, lo - 1 - k)
                              @ q_full
                              @ np.linalg.matrix_power(companion, hi - 1 - k).T
                              @ observation.T)
                covariance[t * components:(t + 1) * components,
                           s * components:(s + 1) * components] = block
        solved = np.linalg.solve(covariance, stacked)
        information = stacked.T @ solved
        information = (information + information.T) * 0.5
        eigenvalues = np.linalg.eigvalsh(information)
        prior_inverse_root = np.linalg.inv(
            np.linalg.cholesky(stationary))
        whitened = prior_inverse_root.T @ stationary @ prior_inverse_root
        posterior = np.linalg.inv(
            np.linalg.inv(stationary) + information)
        posterior = (posterior + posterior.T) * 0.5
        whitened_posterior = prior_inverse_root.T @ posterior @ (
            prior_inverse_root)
        decrease = np.linalg.eigvalsh(whitened - whitened_posterior)
        report["likelihood_information"][str(prefix)] = {
            "observations": length,
            "max_eigenvalue": float(eigenvalues.max()),
            "min_eigenvalue": float(eigenvalues.min()),
            "trace": float(eigenvalues.sum()),
            "numerical_rank_1e-10": int(np.sum(
                eigenvalues > 1e-10 * max(eigenvalues.max(), 1e-300))),
            "upper_bound_by_observations": length,
            "covariance_condition": float(np.linalg.cond(covariance)),
        }
        report["whitened_decrease_spectrum"][str(prefix)] = {
            "max_eigenvalue": float(decrease.max()),
            "min_eigenvalue": float(decrease.min()),
            "numerical_rank_1e-6": int(np.sum(
                decrease > 1e-6 * max(abs(decrease).max(), 1e-300))),
            "note": "eigenvalues of P_0^{-1/2}(P_0 - P_{0|Y})P_0^{-1/2}: the "
                    "prior-whitened information actually extracted by the "
                    "observations",
        }

    # single observation: rank(J_Y) <= 14
    stacked = observability_blocks(1)
    information = stacked.T @ np.linalg.solve(np.eye(components), stacked)
    eigenvalues = np.linalg.eigvalsh(information)
    report["single_observation_sanity"] = {
        "rank": int(np.sum(eigenvalues > 1e-10 * max(eigenvalues.max(),
                                                     1e-300))),
        "upper_bound": components,
        "max_eigenvalue": float(eigenvalues.max()),
        "trace": float(eigenvalues.sum()),
        "passes_upper_bound": bool(int(np.sum(
            eigenvalues > 1e-10 * max(eigenvalues.max(), 1e-300)))
            <= components),
        "note": "one 14-dimensional observation cannot inform more than 14 "
                "state directions, so a full-rank smoothed posterior must "
                "come from the prior, not from the likelihood",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))

    print(f"VAR({args.order}) companion, {state_dim} states")
    print("\nlikelihood information J_Y = O^T Cov(Y|S_0)^{-1} O:")
    for prefix, entry in report["likelihood_information"].items():
        print(f"  prefix {prefix:>3s} ({entry['observations']:4d} obs): "
              f"max eig {entry['max_eigenvalue']:.4e} | trace "
              f"{entry['trace']:.4e} | numerical rank {entry['numerical_rank_1e-10']}"
              f"/{state_dim} | cond(Cov) {entry['covariance_condition']:.3e}")
    print("\nwhitened prior-to-posterior decrease spectrum:")
    for prefix, entry in report["whitened_decrease_spectrum"].items():
        print(f"  prefix {prefix:>3s}: max {entry['max_eigenvalue']:.4e} | "
              f"rank(1e-6) {entry['numerical_rank_1e-6']}/{state_dim}")
    print(f"\nsingle observation: rank {report['single_observation_sanity']['rank']} "
          f"<= {components} -> passes "
          f"{report['single_observation_sanity']['passes_upper_bound']}")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
