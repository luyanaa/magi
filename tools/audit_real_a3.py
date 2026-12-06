#!/usr/bin/env python3
"""Real A3: does real neural data admit a low-dimensional recursive
predictive state?

Strict protocol: the TDE-RICA basis and every model are fitted on the
*training prefix* only; all metrics are computed on the held-out
calibration/test frames.  Four model classes predict the same held-out
projected observations ``Z_{t+h}`` (h = 8 / 21 / 41 frames = 2 / 5 / 10 s):

1. ``current_only``   -- ridge regression on ``Z_t`` (no history);
2. ``explicit_history`` -- ridge regression on ``Z_{t-p+1..t}`` (p frames);
3. ``recursive_state`` -- innovations realization from the train
   autocovariance, driven causally by held-out observations;
4. ``projection_null`` -- the data-calibrated Gaussian null (VAR(1) on the
   raw calcium + the fitted projector), whose finite-past oracle gives the
   history gain a pure projection of a Markov process would produce.

Reported per model: held-out multi-horizon risk, one-step innovation
whiteness and calibration, and -- for the generative models -- an autonomous
free-run comparison of the output covariance with the held-out data.  The
scientific question is not which MSE is lowest but whether the recursive
state gives *both* fuller prediction and whiter innovations, and whether the
observed history gain is already explained by the projection null.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from analytic_projection_oracle import (  # noqa: E402
    _fit_single_recording_basis, _fit_var1, _load_recording_local)
from audit_innovations_realization import (  # noqa: E402
    empirical_covariances, filter_reference, finite_past_oracle,
    innovation_risk_identity, model_covariances, predictor_state_realization,
    projected_autocovariance, relative_error, simulate_model)
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def _ridge(features: np.ndarray, targets: np.ndarray,
           penalty: float) -> np.ndarray:
    gram = features.T @ features
    gram = gram + penalty * np.trace(gram) / max(gram.shape[0], 1) \
        * np.eye(gram.shape[0])
    return np.linalg.solve(gram, features.T @ targets)


def _lagged_windows(series: np.ndarray, past: int, horizon: int,
                    start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows ``(Z_{t-p+1..t})`` and targets ``Z_{t+h}`` for t in [start, stop)."""
    frames, components = series.shape
    rows = stop - start
    features = np.zeros((rows, past * components))
    targets = np.zeros((rows, components))
    for index, t in enumerate(range(start, stop)):
        features[index] = series[t - past + 1:t + 1][::-1].reshape(-1)
        targets[index] = series[t + horizon]
    return features, targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--past", type=int, default=32)
    parser.add_argument("--state-orders", type=int, nargs="+",
                        default=[4, 8, 16, 32, 64])
    parser.add_argument("--horizons", type=int, nargs="+", default=[8, 21, 41])
    parser.add_argument("--jitter-scale", type=float, default=1e-6,
                        help="relative ridge on the history covariance "
                             "(real data needs more than the synthetic 1e-12)")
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

    # ---- train-only basis and projection ---------------------------------
    coefficients, names, _ = _fit_single_recording_basis(
        split.train_calcium, recording["names"], int(args.width),
        int(profile["components"]), args.seed, args.rica_max_iter)
    shared, projector, rank, condition, _ = shared_basis_projection(
        coefficients, names, (recording["names"],))
    if rank < coefficients.shape[0]:
        raise SystemExit("rank-deficient shared basis")
    index = [recording["names"].index(name) for name in shared]

    def project(calcium: np.ndarray) -> np.ndarray:
        frames = calcium.shape[1] - args.width + 1
        windows = np.stack([
            calcium[:, t:t + args.width].reshape(-1)
            for t in range(frames)])
        return windows @ projector

    train_z = project(split.train_calcium)
    calibration_z = project(split.calibration_calcium)
    test_z = project(split.test_calcium)
    held_out = np.concatenate([calibration_z, test_z], axis=0)
    components = projector.shape[1]
    report: dict = {
        "schema": "real_a3_predictive_state_v1",
        "sample": {"sample_id": args.sample_id, "width": int(args.width),
                   "channels": len(shared), "components": int(components),
                   "condition": float(condition)},
        "frames": {"train": int(train_z.shape[0]),
                   "calibration": int(calibration_z.shape[0]),
                   "test": int(test_z.shape[0])},
        "protocol": {"basis": "train-only", "past_frames": int(args.past),
                     "horizons": [int(h) for h in args.horizons],
                     "state_orders": [int(o) for o in args.state_orders]},
    }

    # ---- train autocovariance (drives the recursive models) --------------
    centered_train = train_z - train_z.mean(axis=0, keepdims=True)
    lags = args.past + max(args.horizons) + 8
    train_covariance = np.zeros((lags + 1, components, components))
    for k in range(lags + 1):
        train_covariance[k] = (
            centered_train[k:].T @ centered_train[:train_z.shape[0] - k]
            / max(train_z.shape[0] - k, 1))

    # ---- held-out evaluation --------------------------------------------
    held_centered = held_out - train_z.mean(axis=0, keepdims=True)
    results: dict = {}
    start = args.past
    stop = held_out.shape[0] - max(args.horizons)
    horizon_risk: dict = {}
    for horizon in args.horizons:
        features, targets = _lagged_windows(
            held_centered, args.past, horizon, start, stop)
        entry = {}
        # 1) current only
        current = held_centered[start:stop]
        current = np.hstack([current, np.ones((current.shape[0], 1))])
        train_current, train_targets = _lagged_windows(
            centered_train, args.past, horizon, args.past,
            train_z.shape[0] - horizon)
        train_features_current = np.hstack([
            centered_train[args.past:train_z.shape[0] - horizon],
            np.ones((train_current.shape[0], 1))])
        weights = _ridge(train_features_current, train_targets,
                         1e-3 * train_features_current.shape[0])
        entry["current_only"] = float(np.mean(np.sum(
            (current @ weights - targets) ** 2, axis=1)))
        # 2) explicit history
        train_features, train_targets = _lagged_windows(
            centered_train, args.past, horizon, args.past,
            train_z.shape[0] - horizon)
        weights = _ridge(train_features, train_targets,
                         1e-3 * train_features.shape[0])
        entry["explicit_history"] = float(np.mean(np.sum(
            (features @ weights - targets) ** 2, axis=1)))
        # 3) recursive states at several orders
        for order in args.state_orders:
            realization = predictor_state_realization(
                train_covariance, args.past, args.past, order,
                jitter_scale=args.jitter_scale)
            filtered = filter_reference(realization, held_centered[None],
                                        args.past)
            states = filtered["states"][0]
            innovations = filtered["innovations"][0]
            a_matrix, c_matrix = realization["A"], realization["C"]
            gain = realization["K"]
            predicted = (
                states @ np.linalg.matrix_power(a_matrix, horizon).T
                @ c_matrix.T
                + innovations @ gain.T @ np.linalg.matrix_power(
                    a_matrix, horizon - 1).T @ c_matrix.T)
            # filter index i corresponds to held_centered[past + i], so the
            # horizon-h target of prediction i is held_centered[past+i+h]
            length = states.shape[0]
            target = held_centered[args.past + horizon:
                                   args.past + horizon + length - horizon]
            error = predicted[:length - horizon] - target
            risk = float(np.mean(np.sum(error ** 2, axis=1)))
            entry[f"recursive_state_{order}"] = (
                risk if np.isfinite(risk) and risk < 1e6 else None)
            reference = held_centered[args.past:]
            if horizon == args.horizons[0] and realization["order"] > 0:
                whiteness = []
                for k in range(1, 11):
                    a = innovations[k:].reshape(-1, components)
                    b = reference[:reference.shape[0] - k].reshape(
                        -1, components)
                    whiteness.append(float(np.linalg.norm(
                        a.T @ b / a.shape[0])
                        / max(float(np.linalg.norm(realization["Omega"])),
                              1e-300)))
                omega_scale = max(
                    float(np.linalg.norm(realization["Omega"])), 1e-300)
                residual_covariance = np.cov(
                    innovations.reshape(-1, components).T)
                horizon_risk.setdefault(f"recursive_state_{order}", {})[
                    "whiteness_max"] = float(max(whiteness))
                horizon_risk[f"recursive_state_{order}"][
                    "omega_relative_error"] = relative_error(
                        realization["Omega"], residual_covariance)
                horizon_risk[f"recursive_state_{order}"]["order"] = int(
                    realization["order"])
                horizon_risk[f"recursive_state_{order}"]["rho_A"] = float(
                    max(abs(np.linalg.eigvals(a_matrix))))
                horizon_risk[f"recursive_state_{order}"][
                    "rho_A_minus_KC"] = float(max(abs(np.linalg.eigvals(
                        a_matrix - gain @ c_matrix))))
                # autonomous free-run vs held-out covariance (only when the
                # realization is stable enough for the Lyapunov solve)
                radius = horizon_risk[f"recursive_state_{order}"]["rho_A"]
                if radius < 1.0 - 1e-9:
                    simulated = simulate_model(realization, 8, 2000, 500,
                                               args.seed + 5)
                    generated = simulated["observations"]
                    empirical_held = empirical_covariances(
                        held_centered[None], 10)
                    empirical_gen = empirical_covariances(generated, 10)
                    horizon_risk[f"recursive_state_{order}"][
                        "free_run_covariance_error"] = relative_error(
                            empirical_held[:11], empirical_gen[:11])
                else:
                    horizon_risk[f"recursive_state_{order}"][
                        "free_run_covariance_error"] = None
        # 4) projection null: VAR(1) on raw calcium + train projector.
        # Two distinct scorings: (a) the null's own analytic conditional risk
        # and (b) the null oracle *applied to the real held-out data*.  Only
        # (b) is comparable with the empirical risks on the same target.
        operator, covariance = _fit_var1(recording["calcium"])
        from scipy.linalg import solve_discrete_lyapunov
        stationary = solve_discrete_lyapunov(operator, covariance)
        operator_shared = operator[np.ix_(index, index)]
        stationary_shared = stationary[np.ix_(index, index)]
        stationary_shared = (stationary_shared
                             + stationary_shared.T) * 0.5
        null_covariance = projected_autocovariance(
            operator_shared, stationary_shared, projector, int(args.width),
            lags)
        oracle = finite_past_oracle(null_covariance, args.past,
                                    [horizon], include_current=True)
        entry["null_analytic_risk"] = float(np.trace(
            oracle["conditional_covariance"]))
        # (b) the same null regression applied to the real held-out data
        rows_past = [0] + [-1 - i for i in range(args.past - 1)]
        from audit_innovations_realization import _block_matrix
        sigma_pp = _block_matrix(rows_past, rows_past, null_covariance)
        sigma_fp = _block_matrix([horizon], rows_past, null_covariance)
        null_gain = np.linalg.solve(
            sigma_pp + 1e-10 * np.eye(sigma_pp.shape[0]), sigma_fp.T).T
        null_prediction = features @ null_gain.T
        entry["null_oracle_on_real"] = float(np.mean(np.sum(
            (null_prediction - targets) ** 2, axis=1)))
        # (a2) the null's own current-only risk, same regression recipe
        sigma_0f = _block_matrix([horizon], [0], null_covariance)
        entry["null_current_analytic"] = float(np.trace(
            null_covariance[0] - sigma_0f @ np.linalg.solve(
                null_covariance[0] + 1e-10 * np.eye(components),
                sigma_0f.T)))
        horizon_risk.setdefault("null_variants", {})[f"h{horizon}"] = {
            "analytic_risk_history": entry["null_analytic_risk"],
            "oracle_on_real": entry["null_oracle_on_real"],
            "analytic_risk_current": entry["null_current_analytic"],
            "real_history": entry["explicit_history"],
            "real_current": entry["current_only"],
            "trace_RZ0_null": float(np.trace(null_covariance[0])),
            "trace_RZ0_real_train": float(np.trace(train_covariance[0])),
            "trace_RZ0_real_heldout": float(np.trace(
                empirical_covariances(held_centered[None], 0)[0])),
        }
        results[str(horizon)] = entry
    report["held_out_risk"] = results
    report["history_gains"] = {
        h: {
            "G_real": 1.0 - results[h]["explicit_history"]
            / max(results[h]["current_only"], 1e-300),
            "G_null_analytic": 1.0 - results[h]["null_analytic_risk"]
            / max(results[h]["null_current_analytic"], 1e-300),
            "delta_G": (1.0 - results[h]["explicit_history"]
                        / max(results[h]["current_only"], 1e-300))
            - (1.0 - results[h]["null_analytic_risk"]
               / max(results[h]["null_current_analytic"], 1e-300)),
        } for h in [str(x) for x in args.horizons]}
    report["recursive_diagnostics"] = horizon_risk
    report["projection_null_train_covariance"] = {
        "note": "finite-past oracle of the data-calibrated Gaussian null "
                "under the same past length and post-observation "
                "conditioning set"}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"train {report['frames']['train']} frames, held-out "
          f"{report['frames']['calibration'] + report['frames']['test']} "
          f"frames, {len(shared)} channels, {components} components")
    print(f"\nheld-out risk (trace MSE per frame):")
    header = "  h  " + "  ".join(f"{k:>18s}" for k in
                                 ["current_only", "explicit_history",
                                  "null_on_real", "null_analytic"]
                                 + [f"recursive_{o}" for o in args.state_orders])
    print(header)
    for horizon in args.horizons:
        entry = results[str(horizon)]
        values = [entry["current_only"], entry["explicit_history"],
                  entry["null_oracle_on_real"], entry["null_analytic_risk"]] + [
            entry[f"recursive_state_{o}"] for o in args.state_orders]
        print(f"  {horizon:>3d} " + "  ".join(
            (f"{v:18.5f}" if isinstance(v, float) else f"{'unstable':>18s}")
            for v in values))
    print("\nnull comparability (same held-out target):")
    print("  h   real current  real history  null oracle on real  null analytic (own process)"
          "  G_real   G_null   dG")
    for horizon in args.horizons:
        e = results[str(horizon)]
        g = report["history_gains"][str(horizon)]
        print(f"  {horizon:>3d}  {e['current_only']:12.5f}  {e['explicit_history']:12.5f}"
              f"  {e['null_oracle_on_real']:19.5f}  {e['null_analytic_risk']:27.5f}"
              f"  {g['G_real']:7.3f}  {g['G_null_analytic']:7.3f}  {g['delta_G']:+7.3f}")
    print("\nrecursive-state diagnostics (h = %d):" % args.horizons[0])
    print("  order  whiteness_max  Omega rel.err  rho(A)  rho(A-KC)  free-run cov.err")
    for key, entry in horizon_risk.items():
        if not key.startswith("recursive"):
            continue
        free_run = entry.get("free_run_covariance_error")
        print(f"  {entry['order']:>5d}  {entry['whiteness_max']:12.3e}  "
              f"{entry['omega_relative_error']:12.3e}  "
              f"{entry['rho_A']:.4f}  {entry['rho_A_minus_KC']:.4f}   "
              + (f"{free_run:.3e}" if free_run is not None else "unstable"))
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
