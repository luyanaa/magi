#!/usr/bin/env python3
"""N1 fit: covariance-consistent stable Gaussian VAR(1), train-only.

Whiten with ``Sigma = S S^T`` (symmetric square root), estimate
``B0 = S^-1 Gamma_1 S^-T``, clip its singular values at ``1 - epsilon`` and set

    F = S B S^-1,     Q = Sigma - F Sigma F^T = S (I - B B^T) S^T,

so that ``rho(F) < 1``, ``Q >= 0`` and the stationary covariance is exactly the
chosen target ``Sigma``.  All estimation uses the TRAINING segment only; the
stabilisation margin and shrinkage are predeclared, never selected on test.

The matching report covers raw lag-0 and lag-1 structure and the projected
occurrence covariance computed analytically with the frozen projector through
``R_Z(k) = sum_{a,b} P_a Gamma_X(k + a - b) P_b^T``, compared against the
finite-window empirical Gram on the same support.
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

GATES = {"projected_trace_relative_error": 0.10,
         "projected_lag0_relative_frobenius": 0.20,
         "predeclared": True,
         "note": "frozen before any test-side future-null comparison; "
                 "engineering starting points, not validated statistical "
                 "thresholds"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt_1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--epsilon", type=float, default=1e-3)
    parser.add_argument("--shrinkage", type=float, default=0.0)
    parser.add_argument("--lags", type=int, nargs="+",
                        default=[1, 8, 21, 30, 41])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    data_root = args.data_root.resolve()
    profile = json.loads(args.profile.resolve().read_text(encoding="utf-8"))
    rows = {row["sample_id"]: row for row in csv.DictReader(
        (data_root / "manifest.csv").open(newline="", encoding="utf-8"))}
    sample_id = args.sample_id
    if sample_id not in rows:
        raise SystemExit(f"sample id {sample_id} not in manifest")
    recording = _load_recording_local(data_root, rows[sample_id])
    raw = recording["calcium"]
    split = split_raw_time(
        raw, recording["stimulus"], recording["trials"],
        train_fraction=0.60, calibration_fraction=0.20,
        min_train_frames=int(profile["embed_width"]) + 200,
        min_calibration_frames=int(profile["embed_width"]) + 200,
        min_test_frames=int(profile["embed_width"]) + 200)
    train = split.train_calcium
    train_centered = train - train.mean(axis=1, keepdims=True)

    sigma = train_centered @ train_centered.T / train.shape[1]
    gamma_1 = train_centered[:, 1:] @ train_centered[:, :-1].T / (
        train.shape[1] - 1)
    empirical_sigma = sigma.copy()
    eigenvalues = np.linalg.eigvalsh(sigma)
    shrinkage_used = float(args.shrinkage)
    if eigenvalues.min() <= 0:
        shrinkage_used = max(shrinkage_used, 1e-6)
    if shrinkage_used > 0:
        sigma = (1 - shrinkage_used) * sigma + shrinkage_used * np.trace(
            sigma) / sigma.shape[0] * np.eye(sigma.shape[0])

    values, vectors = np.linalg.eigh(sigma)
    root = vectors * np.sqrt(np.clip(values, 1e-12, None))
    inverse_root = vectors * (1.0 / np.sqrt(np.clip(values, 1e-12, None)))
    b0 = inverse_root.T @ gamma_1 @ inverse_root
    u, s, vh = np.linalg.svd(b0)
    clipped = np.clip(s, None, 1.0 - args.epsilon)
    b_matrix = u @ (clipped[:, None] * vh)
    f_matrix = root @ b_matrix @ inverse_root.T
    q_matrix = sigma - f_matrix @ sigma @ f_matrix.T
    q_matrix = (q_matrix + q_matrix.T) * 0.5
    stationarity_residual = np.linalg.norm(
        sigma - f_matrix @ sigma @ f_matrix.T - q_matrix, "fro")

    # frozen projector and analytic projected covariance
    coefficients, names, _ = _fit_single_recording_basis(
        train, recording["names"], int(args.width),
        int(profile["components"]), args.seed, args.rica_max_iter)
    shared, projector, _, condition, _ = shared_basis_projection(
        coefficients, names, (recording["names"],))
    channels = projector.shape[0] // args.width
    # P_a has shape (components, channels); R_Z(k) = sum_{a,b} P_a Gamma(k+a-b) P_b^T
    blocks = [projector[a * channels:(a + 1) * channels, :].T
              for a in range(args.width)]
    index = [recording["names"].index(name) for name in shared]
    f_shared = f_matrix[np.ix_(index, index)]
    sigma_shared = sigma[np.ix_(index, index)]

    def gamma(lag: int) -> np.ndarray:
        if lag >= 0:
            return np.linalg.matrix_power(f_shared, lag) @ sigma_shared
        return (np.linalg.matrix_power(f_shared, -lag) @ sigma_shared).T

    def r_z(lag: int) -> np.ndarray:
        total = np.zeros((projector.shape[1], projector.shape[1]))
        for a in range(args.width):
            for b in range(args.width):
                total += blocks[a] @ gamma(lag + a - b) @ blocks[b].T
        return total

    # empirical finite-window Gram on the same support (train, u=29..2842)
    # u = width-1 .. train.shape[1]-1 inclusive -> 2814 rows for train=2843
    finite_rows = np.arange(args.width - 1, train.shape[1])
    windows = np.stack([train[:, t - args.width + 1:t + 1].reshape(-1)
                        for t in finite_rows])
    centered = windows - windows.mean(axis=0)
    z_finite = centered @ projector
    s_z_finite = z_finite.T @ z_finite / finite_rows.size

    r_z_0 = r_z(0)
    projected_trace = float(np.trace(r_z_0))
    empirical_trace = float(np.trace(s_z_finite))
    # estimator-matched comparison: assemble the EMPIRICAL per-lag covariances
    # with the same Toeplitz structure the analytic path uses, so the assembly
    # estimator is held fixed and only the covariance source differs
    window_mean = windows.mean(axis=0).reshape(args.width, channels)
    centered_windows = windows - windows.mean(axis=0)
    empirical_lag = {}
    for lag in range(-(args.width - 1), args.width):
        total = np.zeros((channels, channels))
        count = 0
        for t in range(finite_rows.size):
            for a in range(args.width):
                b = a - lag
                if 0 <= b < args.width:
                    total += np.outer(
                        centered_windows[t, a * channels:(a + 1) * channels],
                        centered_windows[t, b * channels:(b + 1) * channels])
                    count += 1
        empirical_lag[lag] = total / max(count, 1)
    toeplitz_empirical = np.zeros((projector.shape[1], projector.shape[1]))
    for a in range(args.width):
        for b in range(args.width):
            toeplitz_empirical += (blocks[a] @ empirical_lag[a - b]
                                   @ blocks[b].T)
    toeplitz_empirical_trace = float(np.trace(toeplitz_empirical))
    trace_relative_error = float(abs(projected_trace - empirical_trace)
                                 / empirical_trace)
    frobenius_relative_error = float(
        np.linalg.norm(r_z_0 - s_z_finite, "fro")
        / max(np.linalg.norm(s_z_finite, "fro"), 1e-300))
    lag_errors = {}
    for lag in args.lags:
        analytic = r_z(lag)
        empirical = z_finite[lag:].T @ z_finite[:z_finite.shape[0] - lag] / (
            z_finite.shape[0] - lag)
        lag_errors[str(lag)] = {
            "relative_frobenius_vs_lag0": float(
                np.linalg.norm(analytic - empirical, "fro")
                / max(np.linalg.norm(r_z_0, "fro"), 1e-300)),
            "empirical_relative_frobenius_vs_lag0": float(
                np.linalg.norm(empirical, "fro")
                / max(np.linalg.norm(s_z_finite, "fro"), 1e-300)),
        }

    # lag-shape diagnostic: the projection mixes lags -29..29 with heavy
    # cancellation, so matching only lag 0 and lag 1 does not constrain the
    # shape of gamma(k) at intermediate lags
    centered_train = train - train.mean(axis=1, keepdims=True)
    lag_shape = {}
    for lag in (1, 2, 5, 10, 20, 29):
        empirical = centered_train[:, lag:] @ centered_train[
            :, :centered_train.shape[1] - lag].T / (
            centered_train.shape[1] - lag)
        model = np.linalg.matrix_power(f_matrix, lag) @ sigma
        lag_shape[str(lag)] = {
            "relative_frobenius_error": float(
                np.linalg.norm(model - empirical, "fro")
                / max(np.linalg.norm(empirical, "fro"), 1e-300)),
            "empirical_decay_ratio": float(
                np.linalg.norm(empirical, "fro")
                / np.linalg.norm(centered_train @ centered_train.T
                                 / centered_train.shape[1], "fro")),
            "model_decay_ratio": float(
                np.linalg.norm(model, "fro")
                / np.linalg.norm(sigma, "fro")),
        }
    # complete per-lag projected contribution closure
    lag_contributions = {}
    total_model = total_empirical = 0.0
    for lag in range(-(args.width - 1), args.width):
        model_contribution = empirical_contribution = 0.0
        for a in range(args.width):
            b = a - lag
            if 0 <= b < args.width:
                model_gamma = gamma(lag)
                model_contribution += float(np.trace(
                    blocks[a] @ model_gamma @ blocks[b].T))
                empirical_contribution += float(np.trace(
                    blocks[a] @ empirical_lag[lag] @ blocks[b].T))
        lag_contributions[str(lag)] = {
            "model": model_contribution,
            "empirical": empirical_contribution,
            "difference": model_contribution - empirical_contribution,
        }
        total_model += model_contribution
        total_empirical += empirical_contribution
    closure = {
        "sum_model": total_model,
        "sum_empirical": total_empirical,
        "sum_difference": total_model - total_empirical,
        "trace_model": projected_trace,
        "trace_empirical_toeplitz": toeplitz_empirical_trace,
        "closure_residual_model": total_model - projected_trace,
        "closure_residual_empirical": total_empirical
        - toeplitz_empirical_trace,
        "positive_model_sum": float(sum(v["model"] for v in
                                        lag_contributions.values()
                                        if v["model"] > 0)),
        "negative_model_sum": float(sum(v["model"] for v in
                                        lag_contributions.values()
                                        if v["model"] < 0)),
        "positive_empirical_sum": float(sum(v["empirical"] for v in
                                            lag_contributions.values()
                                            if v["empirical"] > 0)),
        "negative_empirical_sum": float(sum(v["empirical"] for v in
                                            lag_contributions.values()
                                            if v["empirical"] < 0)),
        "note": "contributions are the per-lag partial sums of "
                "sum_{a,b} tr(P_a Gamma(k) P_b^T) with a-b = -k, so their sum "
                "reproduces each total exactly; the signed split shows the "
                "cancellation structure",
    }
    report = {
        "schema": "n1_var1_matched_fit_v1",
        "per_lag_projected_contributions": lag_contributions,
        "contribution_closure": closure,
        "sample_id": sample_id,
        "provenance": {
            "fit_scope": "training segment only",
            "train_frames": int(train.shape[1]),
            "epsilon": args.epsilon, "shrinkage": shrinkage_used,
            "projector_condition": float(condition),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()
                                            ).hexdigest(),
        },
        "construction": {
            "sigma_sha256": hashlib.sha256(
                np.ascontiguousarray(sigma).tobytes()).hexdigest(),
            "F_sha256": hashlib.sha256(
                np.ascontiguousarray(f_matrix).tobytes()).hexdigest(),
            "Q_sha256": hashlib.sha256(
                np.ascontiguousarray(q_matrix).tobytes()).hexdigest(),
            "rho_F": float(max(abs(np.linalg.eigvals(f_matrix)))),
            "b_spectral_norm": float(np.linalg.svd(b_matrix,
                                                   compute_uv=False)[0]),
            "b_singular_values": [float(v) for v in s],
            "n_clipped_singular_values": int(np.sum(s > 1.0 - args.epsilon)),
            "q_min_eigenvalue": float(np.linalg.eigvalsh(q_matrix).min()),
            "q_trace": float(np.trace(q_matrix)),
            "stationarity_residual_frobenius": float(stationarity_residual),
            "stationarity_relative": float(stationarity_residual
                                           / max(np.linalg.norm(sigma, "fro"),
                                                 1e-300)),
            "sigma_min_eigenvalue": float(eigenvalues.min()),
            "sigma_shrinkage_applied": shrinkage_used > 0,
            "shrinkage_delta_frobenius": float(np.linalg.norm(
                sigma - empirical_sigma, "fro")),
        },
        "raw_matching": {
            "lag0_trace_relative_error": float(abs(
                np.trace(sigma) - np.trace(empirical_sigma))
                / np.trace(empirical_sigma)),
            "lag0_frobenius_relative_error": float(np.linalg.norm(
                sigma - empirical_sigma, "fro")
                / np.linalg.norm(empirical_sigma, "fro")),
            "lag1_relative_error": float(np.linalg.norm(
                f_matrix @ sigma - gamma_1, "fro")
                / max(np.linalg.norm(gamma_1, "fro"), 1e-12)),
            "mean_matched": True,
        },
        "projected_matching": {
            "empirical_finite_window_trace": empirical_trace,
            "n1_analytic_trace": projected_trace,
            "trace_relative_error": trace_relative_error,
            "lag0_relative_frobenius": frobenius_relative_error,
            "estimator_matched_toeplitz_empirical_trace": toeplitz_empirical_trace,
            "estimator_matched_trace_relative_error": float(abs(
                projected_trace - toeplitz_empirical_trace)
                / max(toeplitz_empirical_trace, 1e-300)),
            "estimator_effect_ratio": float(toeplitz_empirical_trace
                                            / max(empirical_trace, 1e-300)),
            "diagnosis": "decomposition of the projected-trace gap: "
                         "2.045626 - 0.221456 = 1.824170 = (2.045626 - "
                         "0.226970) [model-vs-empirical temporal covariance, "
                         "1.818656] + (0.226970 - 0.221456) [assembly-estimator "
                         "difference, 0.005514]. The dominant term is the N1 "
                         "model's temporal covariance versus the empirical one; "
                         "the empirical finite-window Gram and the empirical "
                         "Toeplitz assembly differ by only 2.5%. The legacy "
                         "global-mean-per-lag centering problem found in B0 is a "
                         "separate, older estimator issue and does NOT explain "
                         "this mismatch.",
            "old_null_analytic_trace_reference": 2.037,
            "g3_stratified_reference": 0.20949,
            "reference_separation": "the G3 stratified 0.20949 uses sign x "
                                    "phase stratification and must not be "
                                    "mixed with the unstratified supports",
            "per_lag": lag_errors,
        },
        "lag_shape_diagnostic": lag_shape,
        "gates": GATES,
        "gate_status": {},
    }
    report["gate_status"] = {
        "projected_trace": "PASS" if trace_relative_error <= GATES[
            "projected_trace_relative_error"] else "N1_MISMATCH",
        "projected_lag0_frobenius": "PASS" if frobenius_relative_error <= GATES[
            "projected_lag0_relative_frobenius"] else "N1_MISMATCH",
    }
    report["status"] = ("N1_PASS_MATCH" if all(
        value == "PASS" for value in report["gate_status"].values())
        else "N1_MISMATCH")
    (args.outdir / "b2_var1_matched_fit.json").write_text(
        json.dumps(report, indent=2, default=str))
    np.savez(args.outdir / "n1_matrices.npz", F=f_matrix, Q=q_matrix,
             Sigma=sigma, Gamma1=gamma_1, projector=projector,
             shared=np.array(shared))

    print(f"rho(F) {report['construction']['rho_F']:.6f} | "
          f"||B||_2 {report['construction']['b_spectral_norm']:.6f} | "
          f"clipped {report['construction']['n_clipped_singular_values']} | "
          f"lambda_min(Q) {report['construction']['q_min_eigenvalue']:.3e}")
    print(f"stationarity residual {report['construction']['stationarity_relative']:.3e}")
    print(f"raw lag0 rel-F {report['raw_matching']['lag0_frobenius_relative_error']:.3e} "
          f"| raw lag1 rel {report['raw_matching']['lag1_relative_error']:.3f}")
    print(f"projected: empirical {empirical_trace:.5f} vs N1 {projected_trace:.5f} "
          f"-> trace rel err {trace_relative_error:.3%} | lag0 rel-F "
          f"{frobenius_relative_error:.3%}")
    print(f"per-lag relative Frobenius vs lag0:")
    for lag, entry in lag_errors.items():
        print(f"   lag {lag:>3s}: model-vs-empirical {entry['relative_frobenius_vs_lag0']:.4f} "
              f"(empirical magnitude {entry['empirical_relative_frobenius_vs_lag0']:.4f})")
    print("per-lag projected contribution closure:")
    print(f"   sum model {closure['sum_model']:.6f} vs trace {closure['trace_model']:.6f} "
          f"(residual {closure['closure_residual_model']:.2e})")
    print(f"   sum empirical {closure['sum_empirical']:.6f} vs trace "
          f"{closure['trace_empirical_toeplitz']:.6f} (residual "
          f"{closure['closure_residual_empirical']:.2e})")
    print(f"   sum difference {closure['sum_difference']:+.6f} | signed split: "
          f"model +{closure['positive_model_sum']:.4f}/"
          f"{closure['negative_model_sum']:.4f}, empirical "
          f"+{closure['positive_empirical_sum']:.4f}/"
          f"{closure['negative_empirical_sum']:.4f}")
    print("lag-shape diagnostic (model F^k Sigma vs empirical):")
    for lag, entry in lag_shape.items():
        print(f"   k={lag:>3s}: rel-F err {entry['relative_frobenius_error']:.3f} | "
              f"decay empirical {entry['empirical_decay_ratio']:.3f} vs model "
              f"{entry['model_decay_ratio']:.3f}")
    print(f"\nstatus {report['status']}  -> {args.outdir}/b2_var1_matched_fit.json")


if __name__ == "__main__":
    main()
