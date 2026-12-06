#!/usr/bin/env python3
"""Real A3 SSI: structure-aware canonical-variate predictive state.

Question: can a *low-rank, causally updatable, stable* predictive state be
identified from the real occurrence's past/future statistics such that its
iterated prediction approaches the direct predictor built from the same
history, and its innovations and autonomous statistics improve?

Protocol (forward window, window-end timestamps, per-split projection):

1. strict causal Hankel -- ``P_t = [Z_{t-p}..Z_{t-1}]``,
   ``F_t = [Z_t..Z_{t+q-1}]``; the future window is used **only for training
   the map**, never to compute a state at test time;
2. regularised CVA --
   ``M = (S_FF + lF I)^-1/2 S_FP (S_PP + lP I)^-1/2``, SVD, ``s_t = V_r^T P_t``
   (whitening included in V_r);
3. state -> recursion -- ``C`` from regressing ``Z_t`` on ``s_t``,
   ``nu_t = Z_t - C s_t``, ``A`` from regressing ``s_{t+1}`` on ``s_t``,
   ``K = Cov(s_{t+1}, nu_t) Omega^-1``, ``Omega = Cov(nu)``;
4. the two states are compared explicitly: ``s_t^past`` (recomputed from the
   real history) versus ``s_t^recursive`` (only ``A``/``K`` updates), which is
   what "shift closure" of the summary really means.

Acceptance: direct and iterated MSE at 8/21/41 frames, ``J_recursion``,
state reconstruction error, ``rho(A)``/``rho(A-KC)``, innovation whiteness /
past orthogonality / Omega calibration, and free-run covariance against
train / calibration / test separately.  Rank and ridge are selected on
calibration only; test is reported separately, and the direct baseline is
reported at the *same* history length as the state.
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
    _fit_single_recording_basis, _load_recording_local)
from audit_innovations_realization import (  # noqa: E402
    empirical_covariances, relative_error)
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def build_past_future(series: np.ndarray, past: int, future: int,
                      start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows for t in [start, stop): P_t (Z_{t-p..t-1}) and F_t (Z_t..Z_{t+q-1})."""
    components = series.shape[1]
    rows = stop - start
    past_matrix = np.zeros((rows, past * components))
    future_matrix = np.zeros((rows, future * components))
    for index, t in enumerate(range(start, stop)):
        past_matrix[index] = series[t - past:t][::-1].reshape(-1)
        future_matrix[index] = series[t:t + future].reshape(-1)
    return past_matrix, future_matrix


def ridge_solve(features: np.ndarray, targets: np.ndarray,
                ridge: float) -> np.ndarray:
    gram = features.T @ features
    gram = gram + ridge * np.trace(gram) / max(gram.shape[0], 1) * np.eye(
        gram.shape[0])
    return np.linalg.solve(gram, features.T @ targets)


def fit_state_map(past_matrix: np.ndarray, future_matrix: np.ndarray,
                  rank: int, ridge_f: float,
                  ridge_p: float) -> dict:
    """Regularised CVA map V_r (whitening included)."""
    sigma_ff = future_matrix.T @ future_matrix / future_matrix.shape[0]
    sigma_pp = past_matrix.T @ past_matrix / past_matrix.shape[0]
    sigma_fp = future_matrix.T @ past_matrix / future_matrix.shape[0]
    values_f, vectors_f = np.linalg.eigh((sigma_ff + sigma_ff.T) * 0.5)
    values_p, vectors_p = np.linalg.eigh((sigma_pp + sigma_pp.T) * 0.5)
    scale_f = max(float(values_f.max()), 1e-300)
    scale_p = max(float(values_p.max()), 1e-300)
    root_f = (vectors_f / np.sqrt(
        np.maximum(values_f + ridge_f * scale_f, 1e-300))) @ vectors_f.T
    root_p = (vectors_p / np.sqrt(
        np.maximum(values_p + ridge_p * scale_p, 1e-300))) @ vectors_p.T
    matrix = root_f @ sigma_fp @ root_p
    u_full, singular, vh_full = np.linalg.svd(matrix, full_matrices=False)
    rank_effective = int(min(rank, len(singular)))
    return {
        "V": root_p @ vh_full[:rank_effective].T,
        "rank": rank_effective,
        "canonical_correlations": singular[:rank_effective].tolist(),
        "singular_tail": float(singular[rank_effective - 1])
        if rank_effective else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--pasts", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--futures", type=int, nargs="+", default=[16, 48])
    parser.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--ridges", type=float, nargs="+", default=[1e-6, 1e-4])
    parser.add_argument("--horizons", type=int, nargs="+", default=[8, 21, 41])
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

    def project(calcium: np.ndarray) -> np.ndarray:
        frames = calcium.shape[1] - args.width + 1
        windows = np.stack([
            calcium[:, t:t + args.width].reshape(-1) for t in range(frames)])
        return windows @ projector

    train_z = project(split.train_calcium)
    calibration_z = project(split.calibration_calcium)
    test_z = project(split.test_calcium)
    components = projector.shape[1]
    report: dict = {
        "schema": "real_a3_ssi_cva_v1",
        "sample": {"sample_id": args.sample_id, "width_frames": int(args.width),
                   "channels": len(shared), "components": int(components)},
        "frames": {"train": int(train_z.shape[0]),
                   "calibration": int(calibration_z.shape[0]),
                   "test": int(test_z.shape[0])},
        "protocol": {
            "causality": "F_t is used only to fit the CVA map; states at "
                         "evaluation time use Z_{<t} exclusively",
            "timestamps": "window-end (u = t + width - 1)",
            "selection": "rank and ridge chosen on calibration, test "
                         "reported separately",
            "past_windows": args.pasts, "future_windows": args.futures,
            "ranks": args.ranks, "ridges": args.ridges,
        },
    }

    max_past = max(args.pasts)
    max_future = max(args.futures)
    max_horizon = max(args.horizons)
    calibration_scores = {}
    for past in args.pasts:
        for future in args.futures:
            train_past, train_future = build_past_future(
                train_z, past, future, past, train_z.shape[0] - future + 1)
            for ridge in args.ridges:
                mapping = fit_state_map(train_past, train_future, max(
                    args.ranks), ridge, ridge)
                for rank in args.ranks:
                    if rank > mapping["rank"]:
                        continue
                    v_matrix = mapping["V"][:, :rank]
                    train_states = train_past @ v_matrix
                    # C, A, K, Omega from the train states
                    targets = train_z[
                        past:past + train_states.shape[0]]
                    # conventions: C (components x rank), A (rank x rank),
                    # K (rank x components); ridge_solve returns the transpose
                    c_matrix = ridge_solve(train_states, targets, 1e-6).T
                    residual = targets - train_states @ c_matrix.T
                    omega = residual.T @ residual / residual.shape[0]
                    a_matrix = ridge_solve(
                        train_states[:-1], train_states[1:], 1e-6).T
                    covariance_next = (
                        (train_states[1:] - train_states[:-1] @ a_matrix.T).T
                        @ residual[:-1] / residual.shape[0])
                    values, vectors = np.linalg.eigh(
                        (omega + omega.T) * 0.5)
                    inverse = (vectors / np.maximum(values, 1e-300)) \
                        @ vectors.T
                    gain = covariance_next @ inverse
                    closed_loop = a_matrix - gain @ c_matrix
                    # calibration scoring (selection only)
                    cal_past, _ = build_past_future(
                        calibration_z, past, future, past,
                        calibration_z.shape[0] - max(future, max_horizon))
                    cal_states = cal_past @ v_matrix
                    scores = {}
                    for horizon in args.horizons:
                        n_train_cal = min(
                            train_states.shape[0],
                            train_z.shape[0] - past - horizon)
                        rows_used = cal_states.shape[0] - horizon
                        target = calibration_z[
                            past + horizon:past + horizon + rows_used]
                        direct = ridge_solve(
                            train_states[:n_train_cal],
                            train_z[past + horizon:past + horizon
                                    + n_train_cal], 1e-6)
                        scores[f"direct_{horizon}"] = float(np.mean(np.sum(
                            (cal_states[:rows_used] @ direct
                             - target) ** 2, axis=1)))
                        iterated = (
                            cal_states[:rows_used]
                            @ np.linalg.matrix_power(a_matrix, horizon).T
                            @ c_matrix.T)
                        scores[f"iterated_{horizon}"] = float(np.mean(
                            np.sum((iterated - target) ** 2, axis=1)))
                    calibration_scores[f"p{past}_q{future}_r{rank}_{ridge:g}"] = {
                        "rho_A": float(max(abs(np.linalg.eigvals(a_matrix)))),
                        "rho_A_minus_KC": float(max(abs(np.linalg.eigvals(
                            closed_loop)))),
                        "calibration": scores,
                    }
    for key, value in calibration_scores.items():
        value["calibration_joint"] = sum(
            value["calibration"][f"iterated_{h}"] for h in args.horizons)
    report["calibration_grid"] = calibration_scores
    valid = {key: value for key, value in calibration_scores.items()
             if value["rho_A"] < 1.0 and value["rho_A_minus_KC"] < 1.0}
    report["stable_candidates"] = len(valid)
    best_key = min(valid, key=lambda key: valid[key]["calibration"][
        f"iterated_{args.horizons[0]}"]) if valid else None
    best_joint = min(valid, key=lambda key: valid[key]["calibration_joint"]) \
        if valid else None
    report["selected"] = best_key
    report["selected_joint"] = best_joint
    if best_key is None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, default=str))
        print("no stable candidate in the grid")
        return

    past, future, rank, ridge = (
        int(best_key.split("_")[0][1:]), int(best_key.split("_")[1][1:]),
        int(best_key.split("_")[2][1:]), float(best_key.split("_")[3]))
    train_past, train_future = build_past_future(
        train_z, past, future, past, train_z.shape[0] - future + 1)
    mapping = fit_state_map(train_past, train_future, rank, ridge, ridge)
    v_matrix = mapping["V"]
    train_states = train_past @ v_matrix
    targets_train = train_z[past:past + train_states.shape[0]]
    c_matrix = ridge_solve(train_states, targets_train, 1e-6).T
    residual = targets_train - train_states @ c_matrix.T
    omega = residual.T @ residual / residual.shape[0]
    a_matrix = ridge_solve(train_states[:-1], train_states[1:], 1e-6).T
    covariance_next = (
        (train_states[1:] - train_states[:-1] @ a_matrix.T).T
        @ residual[:-1] / residual.shape[0])
    values, vectors = np.linalg.eigh((omega + omega.T) * 0.5)
    gain = covariance_next @ ((vectors / np.maximum(values, 1e-300))
                              @ vectors.T)
    closed_loop = a_matrix - gain @ c_matrix
    report["selected_model"] = {
        "past": past, "future": future, "rank": rank, "ridge": ridge,
        "rho_A": float(max(abs(np.linalg.eigvals(a_matrix)))),
        "rho_A_minus_KC": float(max(abs(np.linalg.eigvals(closed_loop)))),
        "canonical_correlations": mapping["canonical_correlations"],
    }

    # ---- evaluation on calibration and test, reported separately ---------
    for label, series in (("calibration", calibration_z), ("test", test_z)):
        past_matrix, _ = build_past_future(
            series, past, future, past,
            series.shape[0] - max(future, max_horizon))
        states = past_matrix @ v_matrix
        entry = {"valid_rows": int(states.shape[0]),
                 "first_timestamp": int(past),
                 "last_timestamp": int(past + states.shape[0] - 1)}
        # continuously updated state (A, K only) for the online variant
        recursive = np.zeros_like(states)
        current = np.zeros(states.shape[1])
        innovations = np.zeros((states.shape[0], components))
        for index in range(states.shape[0]):
            innovation = series[past + index] - current @ c_matrix.T
            innovations[index] = innovation
            recursive[index] = current
            current = current @ a_matrix.T + innovation @ gain.T
        # direct and iterated at matched information (same past-derived state)
        for horizon in args.horizons:
            # alignment: state at t predicts Z_{t+horizon}
            n_train = min(train_states.shape[0],
                          train_z.shape[0] - past - horizon)
            direct = ridge_solve(
                train_states[:n_train],
                train_z[past + horizon:past + horizon + n_train], 1e-6)
            baseline = ridge_solve(
                train_past[:n_train],
                train_z[past + horizon:past + horizon + n_train], 1e-6)
            rows_used = states.shape[0] - horizon
            target = series[past + horizon:past + horizon + rows_used]
            entry[f"direct_{horizon}"] = float(np.mean(np.sum(
                (states[:rows_used] @ direct - target) ** 2, axis=1)))
            iterated = states[:rows_used] @ np.linalg.matrix_power(
                a_matrix, horizon).T @ c_matrix.T
            entry[f"iterated_{horizon}"] = float(np.mean(np.sum(
                (iterated - target) ** 2, axis=1)))
            # same recursion but driven by the *continuously updated* state
            iterated_online = recursive[:rows_used] @ np.linalg.matrix_power(
                a_matrix, horizon).T @ c_matrix.T
            entry[f"iterated_online_{horizon}"] = float(np.mean(np.sum(
                (iterated_online - target) ** 2, axis=1)))
            entry[f"direct_full_past_{horizon}"] = float(np.mean(np.sum(
                (past_matrix[:rows_used] @ baseline - target) ** 2, axis=1)))
        entry["state_reconstruction_relative_error"] = relative_error(
            states, recursive)
        entry["innovation_whiteness_max"] = float(max(
            np.linalg.norm(innovations[k:].T @ series[
                past:past + innovations.shape[0] - k] / (innovations.shape[0] - k))
            / max(float(np.linalg.norm(omega)), 1e-300)
            for k in range(1, 11)))
        entry["innovation_covariance_relative_error"] = relative_error(
            omega, np.cov(innovations.T))
        entry["J_recursion"] = {
            str(horizon): entry[f"iterated_{horizon}"]
            / max(entry[f"direct_{horizon}"], 1e-300)
            for horizon in args.horizons}
        entry["J_recursion_online"] = {
            str(horizon): entry[f"iterated_online_{horizon}"]
            / max(entry[f"direct_{horizon}"], 1e-300)
            for horizon in args.horizons}
        entry["D_recursion"] = {
            str(horizon): entry[f"iterated_{horizon}"]
            - entry[f"direct_{horizon}"] for horizon in args.horizons}
        entry["D_recursion_online"] = {
            str(horizon): entry[f"iterated_online_{horizon}"]
            - entry[f"direct_{horizon}"] for horizon in args.horizons}
        report[label] = entry

    # ---- free-run by reference segment -----------------------------------
    if max(abs(np.linalg.eigvals(a_matrix))) < 1.0:
        rng = np.random.default_rng(args.seed + 31)
        noise_values, noise_vectors = np.linalg.eigh(
            (omega + omega.T) * 0.5)
        noise_root = noise_vectors * np.sqrt(
            np.clip(noise_values, 0.0, None))
        state_covariance = solve_discrete_lyapunov(
            a_matrix, gain @ omega @ gain.T)
        state_values, state_vectors = np.linalg.eigh(
            (state_covariance + state_covariance.T) * 0.5)
        state_root = state_vectors * np.sqrt(
            np.clip(state_values, 0.0, None))
        current = rng.standard_normal(rank) @ state_root.T
        generated = np.zeros((4000, components))
        for t in range(4000):
            noise = rng.standard_normal(components) @ noise_root.T
            generated[t] = current @ c_matrix.T + noise
            current = current @ a_matrix.T + noise @ gain.T
        generated_empirical = empirical_covariances(generated[None], 10)
        free_run = {}
        for label, series in (("train", train_z),
                              ("calibration", calibration_z),
                              ("test", test_z)):
            empirical = empirical_covariances(series[None], 10)
            free_run[label] = {
                "variance_relative_error": relative_error(
                    empirical[0], generated_empirical[0]),
                "positive_lag_relative_error": relative_error(
                    empirical[1:11], generated_empirical[1:11]),
            }
        report["free_run"] = free_run
    else:
        report["free_run"] = {"status": "unstable"}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"grid: {len(calibration_scores)} candidates, "
          f"{report['stable_candidates']} stable")
    print(f"selected: {best_key}  rho(A) "
          f"{report['selected_model']['rho_A']:.4f}  rho(A-KC) "
          f"{report['selected_model']['rho_A_minus_KC']:.4f}")
    print("\n  segment  h   direct   iterated  J_rec   full-past direct")
    for label in ("calibration", "test"):
        entry = report[label]
        for horizon in args.horizons:
            print(f"  {label:11s} {horizon:>3d}  "
                  f"{entry[f'direct_{horizon}']:8.5f} "
                  f"{entry[f'iterated_{horizon}']:9.5f} "
                  f"{entry['J_recursion'][str(horizon)]:6.3f}  "
                  f"{entry[f'direct_full_past_{horizon}']:8.5f}")
        print(f"  {label:11s} state recon rel.err "
              f"{entry['state_reconstruction_relative_error']:.3e}  "
              f"whiteness {entry['innovation_whiteness_max']:.3e}  "
              f"Omega rel.err {entry['innovation_covariance_relative_error']:.3e}")
    free_run = report["free_run"]
    if "status" not in free_run:
        print("\nfree-run by reference segment:")
        for label, entry in free_run.items():
            print(f"  {label:12s} variance {entry['variance_relative_error']:.3e}  "
                  f"positive-lag {entry['positive_lag_relative_error']:.3e}")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
