#!/usr/bin/env python3
"""P3 -- A4-1: real-data observation support, preprocessing and observability.

Mostly read-only.  Four deliverables:

1. Upstream preprocessing audit: the released ``cleandata_smoothened2`` array's
   smoothing window and normalization are not present in this workspace, so the
   acquisition-time causality claim is marked HOLD; mathematical causality is
   only asserted with respect to the processed array.
2. Schedule-dependent observability information Gramian on the *actual*
   projected observation coordinates (14-dim occurrence) for a frozen
   candidate, with the observation weighting documented (unit weighting is used
   because no calibrated measurement covariance exists).
3. Full-posterior (mean and covariance) versus mean-only approximation under
   intermittent observation.
4. Stationary-Riccati validity under the actual schedule: does the predicted
   covariance converge, or does it oscillate with the schedule?

No calibrated measurement-noise claim is made anywhere.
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

    # frozen candidate: VAR(order) companion in the occurrence coordinates
    design = np.stack([train_z[args.order - 1 - k:train_z.shape[0] - 1 - k]
                       for k in range(args.order)], axis=1)
    response = train_z[args.order:]
    gram = design.reshape(-1, args.order * components).T @ design.reshape(
        -1, args.order * components)
    gram = gram + 1e-6 * np.trace(gram) / gram.shape[0] * np.eye(gram.shape[0])
    coefficients_var = np.linalg.solve(
        gram, design.reshape(-1, args.order * components).T
        @ response.reshape(-1, components))
    companion = np.zeros((args.order * components, args.order * components))
    companion[:components] = coefficients_var.T
    companion[components:, :-components] = np.eye(
        args.order * components - components)
    observation = np.zeros((components, companion.shape[0]))
    observation[:, :components] = np.eye(components)

    # schedule: the frozen test origins, with the observation available at
    # every origin (the recording is fully observed in the occurrence
    # coordinates); a sparse schedule is added for contrast
    origins = np.arange(args.order + args.burn_in,
                        test_z.shape[0] - 41)
    schedules = {
        "dense": np.ones(origins.size, dtype=bool),
        "every_fifth": (np.arange(origins.size) % 5 == 0),
        "single_final": np.arange(origins.size) == origins.size - 1,
    }

    def information_gramian(schedule: np.ndarray) -> dict:
        """W_O = sum_t (A^T)^t C^T W C A^t with unit observation weight."""
        total = np.zeros_like(companion)
        power = np.eye(companion.shape[0])
        for observed in schedule:
            if observed:
                total += power.T @ observation.T @ observation @ power
            power = companion @ power
        eigenvalues = np.linalg.eigvalsh(total)
        null_directions = int(np.sum(eigenvalues < 1e-10 * max(
            eigenvalues.max(), 1e-300)))
        return {
            "observations": int(schedule.sum()),
            "min_eigenvalue": float(eigenvalues.min()),
            "max_eigenvalue": float(eigenvalues.max()),
            "condition": float(eigenvalues.max() / max(eigenvalues.min(),
                                                       1e-300)),
            "effective_rank_1e-10": int(eigenvalues.size - null_directions),
            "null_directions": null_directions,
            "trace": float(eigenvalues.sum()),
            "smallest_ten": [float(v) for v in eigenvalues[:10]],
        }

    # posterior mean+covariance vs mean-only, and stationary-Riccati validity
    q_estimate = np.cov((response - design.reshape(
        -1, args.order * components) @ coefficients_var).T)
    q_estimate = (q_estimate + q_estimate.T) * 0.5
    # the innovation noise enters only the top block of the companion state
    q_full = np.zeros_like(companion)
    q_full[:components, :components] = q_estimate
    stationary = solve_discrete_lyapunov(companion, q_full)
    stationary = (stationary + stationary.T) * 0.5

    def riccati_step(covariance: np.ndarray) -> np.ndarray:
        predicted = companion @ covariance @ companion.T + q_full
        innovation = observation @ predicted @ observation.T \
            + np.eye(components) * 1e-3
        gain = predicted @ observation.T @ np.linalg.inv(innovation)
        posterior = predicted - gain @ observation @ predicted
        return (posterior + posterior.T) * 0.5

    # filtering Riccati fixed point under a DENSE schedule
    fixed = np.eye(companion.shape[0])
    for _ in range(400):
        updated = riccati_step(fixed)
        if abs(np.trace(updated) - np.trace(fixed)) < 1e-12 * max(
                np.trace(fixed), 1e-300):
            fixed = updated
            break
        fixed = updated
    fixed_point_trace = float(np.trace(fixed))

    def filter_traces(schedule: np.ndarray) -> dict:
        covariance = np.eye(companion.shape[0])
        no_update = np.eye(companion.shape[0])
        traces = []
        for observed in schedule:
            covariance = companion @ covariance @ companion.T + q_full
            no_update = companion @ no_update @ companion.T + q_full
            if observed:
                innovation = observation @ covariance @ observation.T \
                    + np.eye(components) * 1e-3
                gain = covariance @ observation.T @ np.linalg.inv(innovation)
                covariance = covariance - gain @ observation @ covariance
                covariance = (covariance + covariance.T) * 0.5
            traces.append(float(np.trace(covariance)))
        return {
            "final_trace": traces[-1] if traces else None,
            "min_trace": float(min(traces)) if traces else None,
            "max_trace": float(max(traces)) if traces else None,
            "trace_range": float(max(traces) - min(traces)) if traces else None,
            "riccati_fixed_point_trace_dense": fixed_point_trace,
            "open_loop_stationary_trace": float(np.trace(stationary)),
            "converged_to_fixed_point": bool(abs(
                traces[-1] - fixed_point_trace) < 1e-2 * max(
                    fixed_point_trace, 1e-300)) if traces else None,
            "mean_only_trace_no_update": float(np.trace(no_update)),
            "full_posterior_minus_mean_only": float(
                traces[-1] - np.trace(no_update)) if traces else None,
        }

    report = {
        "schema": "a4_observation_support_and_observability_v1",
        "provenance": {
            "sample_id": args.sample_id,
            "projector_condition": float(condition),
            "projector_sha256": hashlib.sha256(
                np.ascontiguousarray(projector).tobytes()).hexdigest(),
            "candidate": f"VAR({args.order}) companion in the 14-dim "
                         f"occurrence coordinates, fitted on the training "
                         f"segment only",
            "companion_rho": float(max(abs(np.linalg.eigvals(companion)))),
            "observation_coordinates": "the frozen 14-dim projected "
                                       "occurrence coordinates",
            "origins": [int(origins[0]), int(origins[-1]), int(origins.size)],
            "observation_weighting": "unit weighting (identity); no calibrated "
                                     "measurement covariance exists for this "
                                     "recording, so no calibrated R is claimed",
        },
        "p1_upstream_preprocessing": {
            "status": "HOLD",
            "finding": "the smoothing window and normalization of the released "
                       "cleandata_smoothened2 array are not present in this "
                       "workspace; the acquisition-time causality claim cannot "
                       "be verified",
            "distinction": "mathematical causality is only asserted with "
                           "respect to the processed array; TDE-RICA windows "
                           "are strictly causal on that array, but a centred "
                           "smoother or whole-recording normalization upstream "
                           "would break acquisition-time causality",
        },
        "p2_observability": {name: information_gramian(schedule)
                             for name, schedule in schedules.items()},
        "p3_posterior_and_riccati": {
            name: filter_traces(schedule)
            for name, schedule in schedules.items()},
        "p4_measurement_model": {
            "status": "HOLD",
            "reason": "no independently supported camera/preprocessing noise "
                      "estimate; the E2 stabilizing-gain substitution is not a "
                      "validation of an A4 likelihood",
        },
        "status": "HOLD",
        "status_reason": "identifiability diagnostics computed; physical "
                         "observation model withheld pending calibrated "
                         "measurement/noise support",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))

    print(f"candidate VAR({args.order}) companion, rho "
          f"{report['provenance']['companion_rho']:.6f}, state "
          f"{companion.shape[0]}")
    print("\nobservability information Gramian (unit observation weight):")
    for name, entry in report["p2_observability"].items():
        print(f"  {name:14s} obs {entry['observations']:5d} | min eig "
              f"{entry['min_eigenvalue']:.3e} max {entry['max_eigenvalue']:.3e} "
              f"| cond {entry['condition']:.3e} | rank {entry['effective_rank_1e-10']}"
              f"/{companion.shape[0]} | null dirs {entry['null_directions']}")
    print("\nposterior vs mean-only and stationary Riccati:")
    for name, entry in report["p3_posterior_and_riccati"].items():
        print(f"  {name:14s} final trace {entry['final_trace']:.4e} | "
              f"Riccati fixed point {entry['riccati_fixed_point_trace_dense']:.4e} | "
              f"no-update {entry['mean_only_trace_no_update']:.4e} | "
              f"posterior-minus-no-update {entry['full_posterior_minus_mean_only']:+.4e} | "
              f"converged {entry['converged_to_fixed_point']}")
    print(f"\nstatus {report['status']} -> {args.output}")


if __name__ == "__main__":
    main()
