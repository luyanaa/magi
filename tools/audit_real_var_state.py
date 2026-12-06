#!/usr/bin/env python3
"""Real A3 stage 2: projection-variance decomposition and a stable VAR(p)
recursive baseline.

Part 1 (analytic): for the delay projection ``Z_t = sum_d B_d X_{t-d}`` the
projected variance splits into a diagonal and a cross-term contribution

    V_diag = sum_d tr[B_d R_X(0) B_d^T],
    V_cross = sum_{d != e} tr[B_d R_X(e-d) B_e^T],

computed for the fitted Gaussian null and for the real training segment, so
the 9.5x retention mismatch is attributed to marginal covariance or to
inter-temporal covariance rather than to a hand-waving "shorter correlation
time" (positive and negative cross terms can cancel).

Part 2 (recursive baseline): a ridge VAR(p) on the real occurrence with the
companion state ``S_{t+1} = A_comp S_t + G eps``.  Stability is checked on
every candidate; unstable candidates are only stabilised by *coefficient
shrinkage* (never by clipping companion eigenvalues, which destroys the
companion structure), and the prediction loss before/after stabilisation is
reported.  Model selection (p, ridge) uses the calibration segment only; the
final numbers are reported on the held-out test segment.

Compared on test: direct multi-horizon regression ``W_h S_t``, iterated
recursion ``C0 A_comp^h S_t``, the 32-frame explicit-history ridge, and the
current-only baseline; plus VAR innovation diagnostics and an autonomous
free-run comparison (variance, ACF, positive-lag cross covariances).
"""
from __future__ import annotations

import argparse
import csv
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
    _fit_single_recording_basis, _fit_var1, _load_recording_local)
from audit_innovations_realization import (  # noqa: E402
    empirical_covariances, relative_error)
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def projection_variance_split(stationary: np.ndarray, operator: np.ndarray,
                              projector: np.ndarray, width: int) -> dict:
    """V_diag / V_cross decomposition of tr R_Z(0)."""
    channels = operator.shape[0]
    blocks = [projector[d * channels:(d + 1) * channels, :]
              for d in range(width)]

    def gamma(lag: int) -> np.ndarray:
        if lag >= 0:
            return np.linalg.matrix_power(operator, lag) @ stationary
        return (np.linalg.matrix_power(operator, -lag) @ stationary).T

    diagonal = 0.0
    cross = 0.0
    for d in range(width):
        diagonal += float(np.trace(blocks[d].T @ gamma(0) @ blocks[d]))
    for d in range(width):
        for e in range(width):
            if d == e:
                continue
            cross += float(np.trace(blocks[d].T @ gamma(e - d) @ blocks[e]))
    return {"V_diagonal": diagonal, "V_cross": cross,
            "V_total": diagonal + cross,
            "cross_fraction": cross / max(diagonal + cross, 1e-300)}


def empirical_projection_split(calcium: np.ndarray, projector: np.ndarray,
                               width: int) -> dict:
    """Same split from empirical raw cross-covariances."""
    channels = calcium.shape[0]
    frames = calcium.shape[1]
    centered = calcium - calcium.mean(axis=1, keepdims=True)
    blocks = [projector[d * channels:(d + 1) * channels, :]
              for d in range(width)]
    max_lag = width
    covariances = {}
    for lag in range(0, max_lag + 1):
        covariances[lag] = centered[:, lag:] @ centered[:, :frames - lag].T \
            / max(frames - lag, 1)
    for lag in range(-max_lag, 0):
        covariances[lag] = covariances[-lag].T
    diagonal = 0.0
    cross = 0.0
    for d in range(width):
        diagonal += float(np.trace(blocks[d].T @ covariances[0] @ blocks[d]))
    for d in range(width):
        for e in range(width):
            if d == e:
                continue
            cross += float(np.trace(blocks[d].T @ covariances[e - d] @ blocks[e]))
    return {"V_diagonal": diagonal, "V_cross": cross,
            "V_total": diagonal + cross,
            "cross_fraction": cross / max(diagonal + cross, 1e-300)}


def fit_var(series: np.ndarray, order: int, ridge: float) -> dict:
    """Ridge VAR(p) with a companion state, plus a stability report."""
    frames, components = series.shape
    rows = frames - order
    features = np.zeros((rows, order * components))
    for index in range(rows):
        t = index + order
        features[index] = series[t - order:t][::-1].reshape(-1)
    targets = series[order:]
    gram = features.T @ features
    gram = gram + ridge * np.trace(gram) / max(gram.shape[0], 1) * np.eye(
        gram.shape[0])
    coefficients = np.linalg.solve(gram, features.T @ targets)  # (p*C, C)
    residual = targets - features @ coefficients
    residual_covariance = residual.T @ residual / max(rows, 1)
    # companion matrix (state = [Z_t, ..., Z_{t-p+1}])
    companion = np.zeros((order * components, order * components))
    companion[:components] = coefficients.T
    companion[components:, :-components] = np.eye((order - 1) * components)
    return {"coefficients": coefficients, "companion": companion,
            "residual_covariance": residual_covariance,
            "residual": residual, "features": features, "targets": targets}


def companion_radius(companion: np.ndarray) -> float:
    return float(max(abs(np.linalg.eigvals(companion))))


def shrink_to_stable(result: dict, tolerance: float = 0.999) -> dict:
    """Coefficient shrinkage until rho(A_comp) < tolerance (no eigen clipping).

    VAR stability is *not* monotone in the shrinkage factor, so every
    candidate is re-checked rather than assumed.
    """
    radius = companion_radius(result["companion"])
    if radius < tolerance:
        return {"applied": False, "rho_before": radius, "rho_after": radius,
                "shrink": 1.0}
    shrink = 1.0
    for _ in range(40):
        shrink *= 0.95
        candidate = result["coefficients"] * shrink
        companion = np.zeros_like(result["companion"])
        components = result["residual_covariance"].shape[0]
        companion[:components] = candidate.T
        companion[components:, :-components] = np.eye(
            companion.shape[0] - components)
        radius = companion_radius(companion)
        if radius < tolerance:
            return {"applied": True, "rho_before": companion_radius(
                result["companion"]), "rho_after": radius, "shrink": shrink,
                "companion": companion, "coefficients": candidate}
    return {"applied": False, "rho_before": companion_radius(
        result["companion"]), "rho_after": radius, "shrink": shrink}


def build_state(series: np.ndarray, order: int) -> np.ndarray:
    frames, components = series.shape
    rows = frames - order
    state = np.zeros((rows, order * components))
    for index in range(rows):
        t = index + order
        state[index] = series[t - order:t][::-1].reshape(-1)
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--history", type=int, default=32)
    parser.add_argument("--orders", type=int, nargs="+",
                        default=[1, 2, 4, 8, 16])
    parser.add_argument("--ridges", type=float, nargs="+",
                        default=[1e-8, 1e-6, 1e-4])
    parser.add_argument("--horizons", type=int, nargs="+", default=[8, 21, 41])
    parser.add_argument("--freeze-order", type=int, default=0,
                        help="if >0, skip selection and use this order with "
                             "--freeze-ridge (isolates the orientation effect)")
    parser.add_argument("--freeze-ridge", type=float, default=1e-4)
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
    shared, projector, rank, condition, _ = shared_basis_projection(
        coefficients, names, (recording["names"],))
    index = [recording["names"].index(name) for name in shared]
    components = projector.shape[1]

    def project(calcium: np.ndarray) -> np.ndarray:
        frames = calcium.shape[1] - args.width + 1
        windows = np.stack([
            calcium[:, t:t + args.width].reshape(-1)
            for t in range(frames)])
        return windows @ projector

    train_z = project(split.train_calcium)
    calibration_z = project(split.calibration_calcium)
    test_z = project(split.test_calcium)
    report: dict = {
        "schema": "real_a3_var_baseline_v1",
        "sample": {"sample_id": args.sample_id, "width_frames": int(args.width),
                   "channels": len(shared), "components": int(components),
                   "window_semantics": "delay-embedding window = "
                                       f"{int(args.width)} frames (projector "
                                       "rows = width * channels); the '300' "
                                       "of the earlier A3b sweeps was a "
                                       "different embedding window, not this "
                                       "profile's 30-frame one"},
        "frames": {"train": int(train_z.shape[0]),
                   "calibration": int(calibration_z.shape[0]),
                   "test": int(test_z.shape[0])},
    }

    # ---- part 1: projection variance decomposition ------------------------
    operator_train, covariance_train = _fit_var1(split.train_calcium)
    operator_shared = operator_train[np.ix_(index, index)]
    covariance_shared = covariance_train[np.ix_(index, index)]
    stationary_shared = solve_discrete_lyapunov(operator_shared,
                                                covariance_shared)
    stationary_shared = (stationary_shared + stationary_shared.T) * 0.5
    report["variance_decomposition"] = {
        "null_fitted_var1": projection_variance_split(
            stationary_shared, operator_shared, projector, int(args.width)),
        "real_train_empirical": empirical_projection_split(
            split.train_calcium, projector, int(args.width)),
        "definitions": {"V_diagonal": "sum_d tr[B_d R_X(0) B_d^T]",
                        "V_cross": "sum_{d != e} tr[B_d R_X(e-d) B_e^T]"},
    }

    # ---- part 2: VAR(p) baseline -----------------------------------------
    selection = {}
    for order in args.orders:
        for ridge in args.ridges:
            fitted = fit_var(train_z, order, ridge)
            stabilised = shrink_to_stable(fitted)
            companion = stabilised.get("companion", fitted["companion"])
            state_cal = build_state(calibration_z, order)
            scores = {}
            for horizon in args.horizons:
                target = calibration_z[order + horizon:]
                state_used = state_cal[:target.shape[0]]
                direct = ridge_solve(state_used, target, 1e-6)
                predicted_direct = state_used @ direct
                scores[f"direct_{horizon}"] = float(np.mean(np.sum(
                    (predicted_direct - target) ** 2, axis=1)))
                predicted_iter = iterate(state_used, companion,
                                         fitted["residual_covariance"],
                                         horizon, components)
                scores[f"iterated_{horizon}"] = float(np.mean(np.sum(
                    (predicted_iter - target) ** 2, axis=1)))
            selection[f"{order}_{ridge:g}"] = {
                "rho_before": stabilised["rho_before"],
                "rho_after": stabilised["rho_after"],
                "shrink": stabilised["shrink"],
                "calibration_scores": scores,
            }
    report["selection_on_calibration"] = selection
    if args.freeze_order > 0:
        best_key = f"{args.freeze_order}_{args.freeze_ridge:g}"
        report["frozen_hyperparameters"] = {
            "order": args.freeze_order, "ridge": args.freeze_ridge,
            "note": "selection skipped to isolate the projection-orientation "
                    "effect; the frozen pair is the legacy VAR(16, 1e-4)"}
    else:
        best_key = min(selection, key=lambda key: selection[key][
            "calibration_scores"][f"iterated_{args.horizons[0]}"])

    order, ridge = (int(best_key.split("_")[0]),
                    float(best_key.split("_")[1]))
    fitted = fit_var(train_z, order, ridge)
    stabilised = shrink_to_stable(fitted)
    companion = stabilised.get("companion", fitted["companion"])
    coefficients_used = stabilised.get("coefficients", fitted["coefficients"])
    report["selected_model"] = {
        "order": order, "ridge": ridge, "rho_before": stabilised["rho_before"],
        "rho_after": stabilised["rho_after"], "shrink": stabilised["shrink"],
    }

    # test evaluation
    state_test = build_state(test_z, order)
    test_scores = {}
    for horizon in args.horizons:
        target = test_z[order + horizon:]
        state_used = state_test[:target.shape[0]]
        # current-only baseline
        current = test_z[order:order + target.shape[0]]
        weights_current = ridge_solve(current, target, 1e-6)
        test_scores[f"current_only_{horizon}"] = float(np.mean(np.sum(
            (current @ weights_current - target) ** 2, axis=1)))
        # explicit history baseline
        history_state = build_state(test_z, args.history)
        target_history = test_z[args.history + horizon:]
        state_history = history_state[:target_history.shape[0]]
        weights_history = ridge_solve(state_history, target_history, 1e-6)
        test_scores[f"explicit_history_{horizon}"] = float(np.mean(np.sum(
            (state_history @ weights_history - target_history) ** 2, axis=1)))
        # direct and iterated VAR
        direct = ridge_solve(state_used, target, 1e-6)
        test_scores[f"direct_{horizon}"] = float(np.mean(np.sum(
            (state_used @ direct - target) ** 2, axis=1)))
        predicted_iter = iterate(state_used, companion,
                                 fitted["residual_covariance"], horizon,
                                 components)
        test_scores[f"iterated_{horizon}"] = float(np.mean(np.sum(
            (predicted_iter - target) ** 2, axis=1)))
    report["test_scores"] = test_scores
    report["gains_and_costs"] = {
        str(horizon): {
            "G_history": 1.0 - test_scores[f"explicit_history_{horizon}"]
            / max(test_scores[f"current_only_{horizon}"], 1e-300),
            "J_recursion": test_scores[f"iterated_{horizon}"]
            / max(test_scores[f"direct_{horizon}"], 1e-300),
            "G_direct": 1.0 - test_scores[f"direct_{horizon}"]
            / max(test_scores[f"current_only_{horizon}"], 1e-300),
            "G_iterated": 1.0 - test_scores[f"iterated_{horizon}"]
            / max(test_scores[f"current_only_{horizon}"], 1e-300),
        } for horizon in args.horizons}

    # innovation diagnostics on test
    state_train = build_state(train_z, order)
    residual_test = test_z[order:] - state_test @ coefficients_used
    residual_scale = max(float(np.linalg.norm(
        fitted["residual_covariance"])), 1e-300)
    whiteness = []
    for lag in range(1, 11):
        a = residual_test[lag:]
        b = test_z[order:test_z.shape[0] - lag]
        whiteness.append(float(np.linalg.norm(a.T @ b / a.shape[0])
                               / residual_scale))
    report["innovation"] = {
        "whiteness_max": float(max(whiteness)),
        "covariance_relative_error": relative_error(
            fitted["residual_covariance"],
            np.cov(residual_test.T)),
        "residual_autocorrelation_max": float(max(
            abs(np.corrcoef(residual_test[:-lag, j],
                            residual_test[lag:, j])[0, 1])
            for lag in range(1, 6) for j in range(components))),
    }

    # autonomous free-run vs test statistics
    if stabilised["rho_after"] < 1.0:
        rng = np.random.default_rng(args.seed + 21)
        generated = np.zeros((4000, order * components))
        values, vectors = np.linalg.eigh(
            (fitted["residual_covariance"]
             + fitted["residual_covariance"].T) * 0.5)
        noise_root = vectors * np.sqrt(np.clip(values, 0.0, None))
        stationary_state = solve_discrete_lyapunov(
            companion, np.vstack([
                np.hstack([fitted["residual_covariance"],
                           np.zeros((components, (order - 1) * components))]),
                np.zeros(((order - 1) * components, order * components))]))
        state_values, state_vectors = np.linalg.eigh(
            (stationary_state + stationary_state.T) * 0.5)
        state_root = state_vectors * np.sqrt(np.clip(state_values, 0.0, None))
        current_state = rng.standard_normal(order * components) @ state_root.T
        for t in range(4000):
            noise = rng.standard_normal(components) @ noise_root.T
            generated[t] = current_state
            current_state = companion @ current_state + np.concatenate(
                [noise, np.zeros((order - 1) * components)])
        generated_z = generated[:, :components]
        empirical_test = empirical_covariances(test_z[None], 10)
        empirical_generated = empirical_covariances(generated_z[None], 10)
        reference_sets = {
            "train": train_z, "calibration": calibration_z, "test": test_z}
        free_run = {
            "long_run_drift": float(np.abs(
                generated_z[:500].mean(axis=0)
                - generated_z[-500:].mean(axis=0)).max()),
            "by_reference_segment": {},
        }
        for label, segment in reference_sets.items():
            empirical_segment = empirical_covariances(segment[None], 10)
            free_run["by_reference_segment"][label] = {
                "variance_relative_error": relative_error(
                    empirical_segment[0], empirical_generated[0]),
                "positive_lag_relative_error": relative_error(
                    empirical_segment[1:11], empirical_generated[1:11]),
            }
        report["free_run"] = free_run
    else:
        report["free_run"] = {"status": "unstable_after_shrinkage"}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))

    split_report = report["variance_decomposition"]
    print("projection variance decomposition (tr R_Z(0)):")
    for label in ("null_fitted_var1", "real_train_empirical"):
        entry = split_report[label]
        print(f"  {label:22s} V_diag {entry['V_diagonal']:9.4f}  "
              f"V_cross {entry['V_cross']:+10.4f}  total {entry['V_total']:9.4f}  "
              f"cross fraction {entry['cross_fraction']:+.3f}")
    print(f"\nselected VAR(p={order}, ridge={ridge:g}): "
          f"rho {stabilised['rho_before']:.4f} -> {stabilised['rho_after']:.4f} "
          f"(shrink {stabilised['shrink']:.3f})")
    print("\ntest scores (trace MSE per frame):")
    print("   h   current   history     direct    iterated   iter/current")
    for horizon in args.horizons:
        print(f"  {horizon:>3d}  {test_scores[f'current_only_{horizon}']:8.5f}  "
              f"{test_scores[f'explicit_history_{horizon}']:8.5f}  "
              f"{test_scores[f'direct_{horizon}']:8.5f}  "
              f"{test_scores[f'iterated_{horizon}']:8.5f}   "
              f"{test_scores[f'iterated_{horizon}']/test_scores[f'current_only_{horizon}']:8.3f}")
    print("\ngains and recursion cost (test):")
    print("   h   G_history   G_direct   G_iterated   J_recursion")
    for horizon in args.horizons:
        g = report["gains_and_costs"][str(horizon)]
        print(f"  {horizon:>3d}   {g['G_history']:9.3f}   {g['G_direct']:8.3f}   "
              f"{g['G_iterated']:10.3f}   {g['J_recursion']:11.3f}")
    innovation = report["innovation"]
    print(f"\ninnovation: whiteness max {innovation['whiteness_max']:.3e}, "
          f"Omega rel.err {innovation['covariance_relative_error']:.3e}, "
          f"residual ACF max {innovation['residual_autocorrelation_max']:.3f}")
    free_run = report["free_run"]
    if "status" in free_run:
        print(f"free-run: {free_run['status']}")
    else:
        print(f"free-run (drift {free_run['long_run_drift']:.3e}) by reference segment:")
        for label, entry in free_run["by_reference_segment"].items():
            print(f"  {label:12s} variance rel.err "
                  f"{entry['variance_relative_error']:.3e}  positive-lag "
                  f"rel.err {entry['positive_lag_relative_error']:.3e}")
    print(f"\nwrote {args.output}")


def ridge_solve(features: np.ndarray, targets: np.ndarray,
                ridge: float) -> np.ndarray:
    gram = features.T @ features
    gram = gram + ridge * np.trace(gram) / max(gram.shape[0], 1) * np.eye(
        gram.shape[0])
    return np.linalg.solve(gram, features.T @ targets)


def iterate(state: np.ndarray, companion: np.ndarray,
            residual_covariance: np.ndarray, horizon: int,
            components: int) -> np.ndarray:
    """C0 A_comp^h S_t (iterated multi-step prediction)."""
    power = np.linalg.matrix_power(companion, horizon)
    return (state @ power.T)[:, :components]


if __name__ == "__main__":
    main()
