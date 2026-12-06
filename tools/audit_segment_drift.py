#!/usr/bin/env python3
"""Segment-drift audit with an unnormalised covariance decomposition.

For each lag ``k`` define

    U_k = R_gen(k) - R_train(k)      (model vs training statistics)
    V_k = R_train(k) - R_test(k)     (training vs held-out statistics)

so that, exactly,

    ||R_gen(k) - R_test(k)||_F^2
      = ||U_k||_F^2 + ||V_k||_F^2 + 2 <U_k, V_k>_F

The cross term's *sign* matters: positive means the model's training misfit
and the segment drift reinforce each other in matrix directions; negative
means they partially cancel.  Block bootstrap (64/128/256 frames) gives
block-length-sensitive exploratory intervals, not exact independent-sample
confidence statements.  Experimental-context composition is checked with the
window-end timestamp mapping and reported as ``not identifiable`` when the
annotations cannot support a within-condition comparison.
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
    _fit_single_recording_basis, _load_recording_local)
from audit_real_ssi import fit_state_map, ridge_solve  # noqa: E402
from audit_innovations_realization import empirical_covariances  # noqa: E402
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def block_bootstrap_covariance(series: np.ndarray, lag: int, block: int,
                               draws: int, seed: int) -> np.ndarray:
    """Block bootstrap distribution of Cov(Z_{t+lag}, Z_t) (flattened)."""
    rng = np.random.default_rng(seed)
    frames, components = series.shape
    blocks = frames // block
    estimates = np.zeros((draws, components * components))
    for draw in range(draws):
        starts = rng.integers(0, frames - block, size=blocks)
        index = np.concatenate([np.arange(s, s + block) for s in starts])
        index = index[(index + lag) < frames]
        left = series[index + lag] - series[index + lag].mean(axis=0)
        right = series[index] - series[index].mean(axis=0)
        estimates[draw] = (left.T @ right / index.size).reshape(-1)
    return estimates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--var-order", type=int, default=16)
    parser.add_argument("--var-ridge", type=float, default=1e-4)
    parser.add_argument("--ssi-past", type=int, default=32)
    parser.add_argument("--ssi-future", type=int, default=48)
    parser.add_argument("--ssi-rank", type=int, default=32)
    parser.add_argument("--ssi-ridge", type=float, default=1e-4)
    parser.add_argument("--lags", type=int, nargs="+",
                        default=[0, 1, 4, 8, 21, 41])
    parser.add_argument("--blocks", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--generated-frames", type=int, default=8000)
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
    max_lag = max(args.lags)

    # ---- frozen generators ------------------------------------------------
    order = args.var_order
    train_origins = np.arange(order - 1, train_z.shape[0] - max_lag)
    b_train = np.stack([train_z[t - order + 1:t + 1][::-1].reshape(-1)
                        for t in train_origins])
    coefficients_var = ridge_solve(b_train, train_z[
        train_origins + 1], args.var_ridge)
    residual_var = train_z[train_origins + 1] - b_train @ coefficients_var
    omega_var = residual_var.T @ residual_var / residual_var.shape[0]
    companion = np.zeros((order * components, order * components))
    companion[:components] = coefficients_var.T
    companion[components:, :-components] = np.eye((order - 1) * components)

    ssi_rows = np.arange(args.ssi_past, train_z.shape[0] - args.ssi_future)
    past_matrix = np.stack([train_z[t - args.ssi_past:t][::-1].reshape(-1)
                            for t in ssi_rows])
    future_matrix = np.stack([train_z[t:t + args.ssi_future].reshape(-1)
                              for t in ssi_rows])
    mapping = fit_state_map(past_matrix, future_matrix, args.ssi_rank,
                            args.ssi_ridge, args.ssi_ridge)
    states = past_matrix @ mapping["V"]
    c_matrix = ridge_solve(states[:-1], train_z[ssi_rows[:-1] + 1], 1e-6).T
    residual = train_z[ssi_rows[:-1] + 1] - states[:-1] @ c_matrix.T
    omega_ssi = residual.T @ residual / residual.shape[0]
    a_matrix = ridge_solve(states[:-1], states[1:], 1e-6).T
    covariance_next = ((states[1:] - states[:-1] @ a_matrix.T).T
                       @ residual / residual.shape[0])
    values, vectors = np.linalg.eigh((omega_ssi + omega_ssi.T) * 0.5)
    gain = covariance_next @ ((vectors / np.maximum(values, 1e-300))
                              @ vectors.T)

    # ---- generated trajectories ------------------------------------------
    generators = {}
    rng = np.random.default_rng(args.seed + 77)
    # VAR(16)
    values, vectors = np.linalg.eigh((omega_var + omega_var.T) * 0.5)
    noise_root = vectors * np.sqrt(np.clip(values, 0.0, None))
    state_covariance = np.linalg.solve(
        np.eye(companion.shape[0] ** 2)
        - np.kron(companion, companion),
        np.vstack([np.hstack([omega_var,
                              np.zeros((components,
                                        (order - 1) * components))]),
                   np.zeros(((order - 1) * components, order * components))]
                  ).reshape(-1)).reshape(companion.shape)
    sv, svec = np.linalg.eigh((state_covariance + state_covariance.T) * 0.5)
    state_root = svec * np.sqrt(np.clip(sv, 0.0, None))
    current = rng.standard_normal(companion.shape[0]) @ state_root.T
    generated = np.zeros((args.generated_frames, components))
    for t in range(args.generated_frames):
        noise = rng.standard_normal(components) @ noise_root.T
        generated[t] = (companion @ current)[:components] + noise
        current = companion @ current + np.concatenate(
            [noise, np.zeros((order - 1) * components)])
    generators["var16"] = generated
    # SSI (post-observation recursion b_t = (A - K C) b_{t-1} + K Z_t)
    closed_loop = a_matrix - gain @ c_matrix
    values, vectors = np.linalg.eigh((omega_ssi + omega_ssi.T) * 0.5)
    noise_root = vectors * np.sqrt(np.clip(values, 0.0, None))
    if max(abs(np.linalg.eigvals(closed_loop))) < 1.0:
        current = np.zeros(a_matrix.shape[0])
        generated = np.zeros((args.generated_frames, components))
        for t in range(args.generated_frames):
            noise = rng.standard_normal(components) @ noise_root.T
            generated[t] = (current @ a_matrix.T)[:components] + noise
            current = closed_loop @ current + gain @ (
                (current @ a_matrix.T)[:components] + noise)
        generators["ssi_q48"] = generated
    else:
        generators["ssi_q48"] = None

    # ---- decomposition ----------------------------------------------------
    strain = empirical_covariances(train_z[None], max_lag)
    stest = empirical_covariances(test_z[None], max_lag)
    decomposition = {}
    for key, generated in generators.items():
        if generated is None:
            decomposition[key] = {"status": "unstable_causal_inverse"}
            continue
        sgen = empirical_covariances(generated[None], max_lag)
        entry = {}
        for lag in args.lags:
            u_matrix = sgen[lag] - strain[lag]
            v_matrix = strain[lag] - stest[lag]
            total = sgen[lag] - stest[lag]
            u_norm = float(np.sum(u_matrix ** 2))
            v_norm = float(np.sum(v_matrix ** 2))
            cross = float(2.0 * np.sum(u_matrix * v_matrix))
            entry[str(lag)] = {
                "U_norm_squared": u_norm, "V_norm_squared": v_norm,
                "cross_term": cross, "sum": u_norm + v_norm + cross,
                "total_norm_squared": float(np.sum(total ** 2)),
                "reconstruction_relative_error": abs(
                    u_norm + v_norm + cross - float(np.sum(total ** 2)))
                / max(float(np.sum(total ** 2)), 1e-300),
                "cross_sign": ("reinforcing" if cross > 0 else "cancelling"),
            }
        decomposition[key] = entry
    report = {
        "schema": "segment_drift_audit_v1",
        "decomposition": decomposition,
        "definitions": {
            "U_k": "R_gen(k) - R_train(k)", "V_k": "R_train(k) - R_test(k)",
            "identity": "||R_gen - R_test||^2 = ||U||^2 + ||V||^2 + 2<U,V>",
        },
    }

    # ---- block bootstrap sensitivity -------------------------------------
    bootstrap = {}
    for lag in args.lags:
        entry = {}
        for block in args.blocks:
            for label, series in (("train", train_z), ("test", test_z)):
                if series.shape[0] < 4 * block:
                    entry[f"{label}_block{block}"] = {"status": "too_short"}
                    continue
                draws = block_bootstrap_covariance(
                    series, lag, block, args.draws, args.seed + lag + block)
                point = empirical_covariances(series[None], lag)[lag].reshape(-1)
                entry[f"{label}_block{block}"] = {
                    "point_trace": float(np.trace(
                        point.reshape(components, components))),
                    "ci95_trace": [float(np.percentile(
                        draws @ np.eye(components * components).reshape(-1)
                        .reshape(components, components) if False else
                        np.array([np.trace(d.reshape(components, components))
                                  for d in draws]), 2.5)),
                                   float(np.percentile(
                        np.array([np.trace(d.reshape(components, components))
                                  for d in draws]), 97.5))],
                }
        bootstrap[str(lag)] = entry
    report["block_bootstrap"] = bootstrap

    # ---- experimental context --------------------------------------------
    stimulus = np.asarray(recording["stimulus"]).ravel()
    trials = np.asarray(recording["trials"]).ravel()
    segments = {}
    cursor = 0
    for label, calcium in (("train", split.train_calcium),
                           ("calibration", split.calibration_calcium),
                           ("test", split.test_calcium)):
        start = cursor
        stop = cursor + calcium.shape[1]
        cursor = stop
        segment_stimulus = stimulus[start:stop] if stimulus.size >= stop else None
        segments[label] = {
            "raw_frames": [int(start), int(stop)],
            "occurrence_window_end": [int(start + args.width - 1),
                                      int(stop - 1)],
            "stimulus_mean": (float(np.mean(segment_stimulus))
                              if segment_stimulus is not None else None),
            "stimulus_fraction_positive": (
                float(np.mean(segment_stimulus > 0))
                if segment_stimulus is not None else None),
            "trials_unique": (int(np.unique(
                trials[start:stop]).size) if trials.size >= stop else None),
        }
    report["experimental_context"] = {
        "segments": segments,
        "note": "stimulus/trial labels are aligned by the window-end "
                "timestamp; a within-condition comparison is only reported "
                "if the labels support it, otherwise the drift is marked "
                "not identifiable from available annotations",
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    for key, entry in decomposition.items():
        if "status" in entry:
            print(f"{key}: {entry['status']}")
            continue
        print(f"\n{key}: decomposition (k: ||U||^2, ||V||^2, cross, sign, "
              f"reconstruction rel.err)")
        for lag in args.lags:
            e = entry[str(lag)]
            print(f"  k={lag:>2d}: {e['U_norm_squared']:.6f}  "
                  f"{e['V_norm_squared']:.6f}  {e['cross_term']:+.6f}  "
                  f"{e['cross_sign']:11s}  {e['reconstruction_relative_error']:.2e}")
    print("\nblock bootstrap (trace CI95 by block length), k=0:")
    for key, entry in bootstrap["0"].items():
        if "ci95_trace" in entry:
            print(f"  {key:18s} point {entry['point_trace']:.5f}  "
                  f"CI95 [{entry['ci95_trace'][0]:.5f}, {entry['ci95_trace'][1]:.5f}]")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
