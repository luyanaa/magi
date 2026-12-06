#!/usr/bin/env python3
"""Unified-origin VAR vs SSI comparison with the post-observation convention.

Frozen models only; one loss (trace MSE per frame); identical origins,
targets, information cut-offs and burn-in for every model.

Time-index contract
-------------------
``a_t`` is the pre-observation state and ``b_t = a_{t+1}`` the
post-observation state, so with ``b_t`` known at time ``t`` (using ``Z_{<=t}``
only)

    Y_{t,h}          = Z_{t+h}
    Yhat_direct_{t,h} = W_h b_t
    Yhat_iter_{t,h}   = C A^{h-1} b_t

and ``W_h`` is fitted on the *training* segment with the same post-observation
state and the matching ``Z_{t+h}``.  ``J = R_iter / R_direct < 1`` is a
legitimate generalisation outcome and is never asserted against.

Scoring sets are reported explicitly: ``origins``, ``targets``,
``past_support`` and the horizon-specific valid rows.  A scale calibration
``alpha_h`` (secondary diagnostic only) is fitted on **calibration** data and
applied once to test; the raw, uncalibrated numbers remain the primary
result.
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
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def var_post_states(series: np.ndarray, order: int, origins: np.ndarray
                    ) -> np.ndarray:
    """b_t = [Z_t, Z_{t-1}, ..., Z_{t-order+1}] for each origin t."""
    components = series.shape[1]
    out = np.zeros((origins.size, order * components))
    for index, t in enumerate(origins):
        out[index] = series[t - order + 1:t + 1][::-1].reshape(-1)
    return out


def ssi_past_states(series: np.ndarray, past: int, origins: np.ndarray
                    ) -> np.ndarray:
    """P_t = [Z_{t-1}, ..., Z_{t-past}] for each origin t."""
    components = series.shape[1]
    out = np.zeros((origins.size, past * components))
    for index, t in enumerate(origins):
        out[index] = series[t - past:t][::-1].reshape(-1)
    return out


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
    parser.add_argument("--ssi-rank", type=int, default=32)
    parser.add_argument("--ssi-ridge", type=float, default=1e-4)
    parser.add_argument("--ssi-futures", type=int, nargs="+", default=[16, 48])
    parser.add_argument("--horizons", type=int, nargs="+", default=[8, 21, 41])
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
    horizons = list(args.horizons)
    max_horizon = max(horizons)
    order = args.var_order
    past = args.ssi_past

    # ---- frozen models ----------------------------------------------------
    # VAR(16): b_t = [Z_t, ..., Z_{t-p+1}], companion maps b_t -> b_{t+1}
    train_origins = np.arange(order - 1, train_z.shape[0] - max_horizon)
    train_b = var_post_states(train_z, order, train_origins)
    targets_train = {h: train_z[train_origins + h] for h in horizons}
    coefficients_var = ridge_solve(train_b, train_z[
        train_origins + 1], args.var_ridge)          # b_t -> Z_{t+1}
    residual_var = train_z[train_origins + 1] - train_b @ coefficients_var
    companion = np.zeros((order * components, order * components))
    companion[:components] = coefficients_var.T
    companion[components:, :-components] = np.eye((order - 1) * components)
    var_direct = {h: ridge_solve(train_b, targets_train[h], 1e-6)
                  for h in horizons}

    ssi_models = {}
    for future in args.ssi_futures:
        train_past_rows = np.arange(past, train_z.shape[0] - future)
        past_matrix = ssi_past_states(train_z, past, train_past_rows)
        future_matrix = np.stack([
            train_z[t:t + future].reshape(-1) for t in train_past_rows])
        mapping = fit_state_map(past_matrix, future_matrix, args.ssi_rank,
                                args.ssi_ridge, args.ssi_ridge)
        v_matrix = mapping["V"]
        states = past_matrix @ v_matrix                     # pre-observation
        next_states = states[1:]
        c_matrix = ridge_solve(states[:-1], train_z[
            train_past_rows[:-1] + 1], 1e-6).T               # Z_t = C s_t + nu
        residual = train_z[train_past_rows[:-1] + 1] \
            - states[:-1] @ c_matrix.T
        omega = residual.T @ residual / residual.shape[0]
        a_matrix = ridge_solve(states[:-1], next_states, 1e-6).T
        covariance_next = ((next_states - states[:-1] @ a_matrix.T).T
                           @ residual / residual.shape[0])
        values, vectors = np.linalg.eigh((omega + omega.T) * 0.5)
        gain = covariance_next @ ((vectors / np.maximum(values, 1e-300))
                                  @ vectors.T)
        # post-observation state b_t = A s_t + K nu_t
        b_train = states[:-1] @ a_matrix.T + residual @ gain.T
        origins_train = train_past_rows[:-1]
        ssi_direct = {}
        for h in horizons:
            keep = origins_train + h < train_z.shape[0]
            ssi_direct[h] = ridge_solve(
                b_train[keep], train_z[origins_train[keep] + h], 1e-6)
        ssi_models[f"ssi_q{future}_r{args.ssi_rank}_{args.ssi_ridge:g}"] = {
            "future": future, "V": v_matrix, "C": c_matrix, "A": a_matrix,
            "K": gain, "Omega": omega, "direct": ssi_direct,
            "rho_A": float(max(abs(np.linalg.eigvals(a_matrix)))),
            "rho_A_minus_KC": float(max(abs(np.linalg.eigvals(
                a_matrix - gain @ c_matrix)))),
        }

    # ---- common origins ---------------------------------------------------
    # every model needs ``need`` frames of support before the origin and
    # ``max_horizon`` frames after it
    need = max(order - 1, past)
    first_origin = need + args.burn_in
    last_origin = test_z.shape[0] - 1 - max_horizon
    origins = np.arange(first_origin, last_origin + 1)
    targets = {h: test_z[origins + h] for h in horizons}
    report: dict = {
        "schema": "unified_origin_comparison_v2",
        "scoring_sets": {
            "origins_first": int(origins[0]), "origins_last": int(origins[-1]),
            "origins_count": int(origins.size),
            "targets_per_horizon": {str(h): [int(origins[0] + h),
                                             int(origins[-1] + h)]
                                    for h in horizons},
            "past_support": {str(h): [int(origins[0] - need),
                                      int(origins[-1] - 1)] for h in horizons},
            "test_frames": int(test_z.shape[0]),
            "burn_in": int(args.burn_in),
            "note": "origins are prediction start times t; targets are t+h; "
                    "the same origins are used for every model and horizon",
        },
        "models": {},
    }
    for h in horizons:
        assert np.all(origins + h < test_z.shape[0])
    assert np.all(origins - need >= 0)

    # ---- VAR evaluation ---------------------------------------------------
    b_test = var_post_states(test_z, order, origins)
    online_states = np.zeros_like(b_test)
    current = var_post_states(test_z, order,
                              np.array([origins[0] - 1]))[0]
    for index, t in enumerate(origins):
        prediction = (companion @ current)[:components]
        innovation = test_z[t] - prediction
        online_states[index] = current
        current = companion @ current + np.concatenate(
            [innovation, np.zeros((order - 1) * components)])
    entry = report["models"].setdefault("var16", {})
    for h in horizons:
        direct_prediction = b_test @ var_direct[h]
        iterated_prediction = (
            b_test @ np.linalg.matrix_power(companion, h - 1).T)[:, :components]
        online_prediction = (
            online_states @ np.linalg.matrix_power(companion, h - 1).T
        )[:, :components]
        assert np.array_equal(targets[h], test_z[origins + h])
        assert np.isfinite(direct_prediction).all()
        assert np.isfinite(iterated_prediction).all()
        entry[f"direct_{h}"] = float(np.mean(np.sum(
            (direct_prediction - targets[h]) ** 2, axis=1)))
        entry[f"iterated_{h}"] = float(np.mean(np.sum(
            (iterated_prediction - targets[h]) ** 2, axis=1)))
        entry[f"online_{h}"] = float(np.mean(np.sum(
            (online_prediction - targets[h]) ** 2, axis=1)))
        entry[f"prediction_mean_ratio_{h}"] = float(
            np.mean(iterated_prediction) / max(np.mean(direct_prediction), 1e-12))
    entry["rho_A"] = float(max(abs(np.linalg.eigvals(companion))))

    # ---- SSI evaluation ---------------------------------------------------
    for key, model in ssi_models.items():
        entry = report["models"].setdefault(key, {})
        past_rows = ssi_past_states(test_z, past, origins)
        pre_states = past_rows @ model["V"]
        online_pre = np.zeros_like(pre_states)
        current = np.zeros(pre_states.shape[1])
        for index, t in enumerate(origins):
            innovation = test_z[t] - current @ model["C"].T
            online_pre[index] = current
            current = current @ model["A"].T + innovation @ model["K"].T
        # post-observation states: b_t = A s_t + K nu_t
        b_states = pre_states @ model["A"].T \
            + (test_z[origins] - pre_states @ model["C"].T) @ model["K"].T
        b_online = online_pre @ model["A"].T \
            + (test_z[origins] - online_pre @ model["C"].T) @ model["K"].T
        for h in horizons:
            direct_prediction = b_states @ model["direct"][h]
            iterated_prediction = (
                b_states @ np.linalg.matrix_power(model["A"], h - 1).T
                @ model["C"].T)
            online_prediction = (
                b_online @ np.linalg.matrix_power(model["A"], h - 1).T
                @ model["C"].T)
            assert np.array_equal(targets[h], test_z[origins + h])
            assert np.isfinite(direct_prediction).all()
            assert np.isfinite(iterated_prediction).all()
            entry[f"direct_{h}"] = float(np.mean(np.sum(
                (direct_prediction - targets[h]) ** 2, axis=1)))
            entry[f"iterated_{h}"] = float(np.mean(np.sum(
                (iterated_prediction - targets[h]) ** 2, axis=1)))
            entry[f"online_{h}"] = float(np.mean(np.sum(
                (online_prediction - targets[h]) ** 2, axis=1)))
            entry[f"prediction_mean_ratio_{h}"] = float(
                np.mean(iterated_prediction)
                / max(np.mean(direct_prediction), 1e-12))
        entry["rho_A"] = model["rho_A"]
        entry["rho_A_minus_KC"] = model["rho_A_minus_KC"]

    # ---- identities and the calibration-only scale diagnostic -------------
    for key, entry in report["models"].items():
        entry["D_iteration"] = {str(h): entry[f"iterated_{h}"]
                                - entry[f"direct_{h}"] for h in horizons}
        entry["D_online_total"] = {str(h): entry[f"online_{h}"]
                                   - entry[f"direct_{h}"] for h in horizons}
        entry["D_online_extra"] = {str(h): entry[f"online_{h}"]
                                   - entry[f"iterated_{h}"] for h in horizons}
        entry["J"] = {str(h): entry[f"iterated_{h}"]
                      / max(entry[f"direct_{h}"], 1e-300) for h in horizons}

    # scale calibration fitted on calibration only (secondary)
    calibration_origins = np.arange(need, calibration_z.shape[0] - max_horizon)
    var_b_cal = var_post_states(calibration_z, order, calibration_origins)
    for h in horizons:
        target_cal = calibration_z[calibration_origins + h]
        prediction_cal = (
            var_b_cal @ np.linalg.matrix_power(companion, h - 1).T
        )[:, :components]
        alpha = float(np.sum(prediction_cal * target_cal)
                      / max(np.sum(prediction_cal ** 2), 1e-300))
        report["models"]["var16"][f"alpha_calibration_{h}"] = alpha
        report["models"]["var16"][f"calibrated_test_{h}"] = float(
            np.mean(np.sum((alpha * (
                var_post_states(test_z, order, origins)
                @ np.linalg.matrix_power(companion, h - 1).T)[:, :components]
                - targets[h]) ** 2, axis=1)))
    for key, model in ssi_models.items():
        cal_rows = ssi_past_states(calibration_z, past, calibration_origins)
        cal_pre = cal_rows @ model["V"]
        cal_b = cal_pre @ model["A"].T \
            + (calibration_z[calibration_origins] - cal_pre @ model["C"].T) \
            @ model["K"].T
        test_rows = ssi_past_states(test_z, past, origins)
        test_pre = test_rows @ model["V"]
        test_b = test_pre @ model["A"].T \
            + (test_z[origins] - test_pre @ model["C"].T) @ model["K"].T
        for h in horizons:
            target_cal = calibration_z[calibration_origins + h]
            prediction_cal = (
                cal_b @ np.linalg.matrix_power(model["A"], h - 1).T
                @ model["C"].T)
            alpha = float(np.sum(prediction_cal * target_cal)
                          / max(np.sum(prediction_cal ** 2), 1e-300))
            report["models"][key][f"alpha_calibration_{h}"] = alpha
            report["models"][key][f"calibrated_test_{h}"] = float(
                np.mean(np.sum((alpha * (
                    test_b @ np.linalg.matrix_power(model["A"], h - 1).T
                    @ model["C"].T) - targets[h]) ** 2, axis=1)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    sets = report["scoring_sets"]
    print(f"origins [{sets['origins_first']}, {sets['origins_last']}] "
          f"({sets['origins_count']} rows), targets up to "
          f"{sets['targets_per_horizon'][str(max_horizon)]}")
    print(f"\n{'model':20s} {'h':>3s} {'direct':>9s} {'iterated':>9s} "
          f"{'online':>9s} {'D_iter':>9s} {'J':>6s} {'alpha_cal':>9s} "
          f"{'calib_test':>10s}")
    for key, entry in report["models"].items():
        for h in horizons:
            print(f"{key:20s} {h:>3d} {entry[f'direct_{h}']:9.5f} "
                  f"{entry[f'iterated_{h}']:9.5f} {entry[f'online_{h}']:9.5f} "
                  f"{entry['D_iteration'][str(h)]:9.5f} "
                  f"{entry['J'][str(h)]:6.3f} "
                  f"{entry[f'alpha_calibration_{h}']:9.4f} "
                  f"{entry[f'calibrated_test_{h}']:10.5f}")
        print(f"{'':20s}   rho(A) {entry['rho_A']:.4f}"
              + (f"  rho(A-KC) {entry['rho_A_minus_KC']:.4f}"
                 if "rho_A_minus_KC" in entry else ""))
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
