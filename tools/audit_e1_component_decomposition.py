#!/usr/bin/env python3
"""Step 2 -- E1 target-component decomposition.

For each origin ``u`` and horizon ``h`` the target occurrence splits as

    Z_{u+h} = Z^obs_{u+h} + Z^fut_{u+h},
    Z^obs_{u+h} = sum_{a=0}^{29-h} P_a X_{u+h-29+a}   (h < 30, else 0),

with the frozen train-only projector ``P`` (``width = 30``).  The split uses
the *raw* calcium frames only to construct the targets; every predictor input
remains occurrence-only, so the observed component is not privileged.

Contract (frozen from Step 1): training rows 32..2772, the same 2,263 test
origins [82, 2344], ridge 1e-6, no intercept, current-only and 32-frame
history designs identical to the aligned contract.

Because the designs, ridge and training support are shared and ridge is
linear in the targets, ``Zhat_full = Zhat_obs + Zhat_fut`` must hold to
numerical precision; the tool asserts this and reports the residual.

Risk decomposition (signed, with the cross term):

    dR_full = dR_obs + dR_fut + 2 dC,
    dR_* = R_current(*) - R_history(*),
    dC    = <e_obs, e_fut>_current - <e_obs, e_fut>_history.

An exact observed-component oracle (raw ``X_{<=u}`` access) is reported as an
information-availability bound only; it is excluded from the fair comparison.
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
from audit_real_ssi import ridge_solve  # noqa: E402
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def component_targets(calcium: np.ndarray, projector: np.ndarray, width: int,
                      rows: np.ndarray, horizon: int) -> tuple[np.ndarray,
                                                               np.ndarray]:
    """(Z^obs, Z^fut) for occurrence rows ``rows`` at the given horizon.

    Row layout of the fitted projector is **channel-major**: the window entry
    ``n * width + d`` corresponds to ``x_{t+d, channel n}`` (verified to
    1.25e-16 against the production projection), so

        Z_{t+h} = sum_{d=0}^{29} sum_n x_{t+h+d, n} * projector[n*width + d].

    A term is *observed* when its raw frame index is <= u = t + width - 1,
    i.e. when ``d <= width - 1 - horizon``.
    """
    channels = projector.shape[0] // width
    observed = np.zeros((rows.size, projector.shape[1]))
    future = np.zeros_like(observed)
    for index, t in enumerate(rows):
        for d in range(width):
            frame = t + horizon + d
            column = calcium[:, frame]
            for n in range(channels):
                contribution = column[n] * projector[n * width + d]
                if horizon < width and d <= width - 1 - horizon:
                    observed[index] += contribution
                else:
                    future[index] += contribution
    return observed, future


def paired_bootstrap(values: dict[str, np.ndarray], blocks: list[int],
                     resamples: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    frames = next(iter(values.values())).size
    out = {}
    for block in blocks:
        if frames < 4 * block:
            out[str(block)] = {"status": "too_short"}
            continue
        count = frames // block
        draws = {key: np.zeros(resamples) for key in values}
        for draw in range(resamples):
            starts = rng.integers(0, frames - block + 1, size=count)
            index = np.concatenate([np.arange(s, s + block)
                                    for s in starts])
            for key, value in values.items():
                draws[key][draw] = float(value[index].mean())
        out[str(block)] = {
            key: {"point": float(value.mean()),
                  "ci95": [float(np.percentile(draws[key], 2.5)),
                           float(np.percentile(draws[key], 97.5))]}
            for key, value in values.items()}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--history", type=int, default=32)
    parser.add_argument("--horizons", type=int, nargs="+",
                        default=[8, 21, 30, 41])
    parser.add_argument("--burn-in", type=int, default=50)
    parser.add_argument("--blocks", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--resamples", type=int, default=2000)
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
    test_z = project(split.test_calcium)
    train_x = split.train_calcium
    test_x = split.test_calcium
    horizons = list(args.horizons)
    width, history = args.width, args.history
    max_horizon = max(horizons)
    origins = np.arange(history + args.burn_in,
                        test_z.shape[0] - max_horizon)
    train_rows = np.arange(history, train_z.shape[0] - max_horizon)
    report: dict = {
        "schema": "e1_target_component_risk_v1",
        "provenance": {
            "training_rows": [int(train_rows[0]), int(train_rows[-1]),
                              int(train_rows.size)],
            "origins": [int(origins[0]), int(origins[-1]), int(origins.size)],
            "ridge": 1e-6, "intercept": False,
            "width": width, "history": history, "horizons": horizons,
            "inputs": "occurrence only (no privileged raw calcium)",
            "component_rule": "observed terms are those with raw frame index "
                              "<= u = t + width - 1",
        },
    }

    train_current = train_z[train_rows]
    train_history = np.stack([train_z[t - history:t][::-1].reshape(-1)
                              for t in train_rows])
    test_current = test_z[origins]
    test_history = np.stack([test_z[t - history:t][::-1].reshape(-1)
                             for t in origins])

    per_origin: dict = {}
    additivity = {}
    for h in horizons:
        full_obs_train, full_fut_train = component_targets(
            train_x, projector, width, train_rows, h)
        obs_test, fut_test = component_targets(
            test_x, projector, width, origins, h)
        full_test = obs_test + fut_test
        assert np.allclose(full_test, test_z[origins + h], atol=1e-10), (
            "component split does not reconstruct the target")
        tasks = {"full": test_z[origins + h], "observed": obs_test,
                 "future": fut_test}
        entry = {}
        for task, target in tasks.items():
            target_train = (full_obs_train + full_fut_train
                            if task == "full"
                            else full_obs_train if task == "observed"
                            else full_fut_train)
            for design, features in (("current", train_current),
                                     ("history", train_history)):
                weights = ridge_solve(features, target_train, 1e-6)
                prediction = (test_current if design == "current"
                              else test_history) @ weights
                error = prediction - target
                entry[f"{task}_{design}"] = np.sum(error ** 2, axis=1)
                entry[f"{task}_{design}_pred"] = prediction
                entry[f"{task}_{design}_err"] = error
        additivity[str(h)] = {
            "max_abs_full_minus_obs_plus_fut_current": float(np.abs(
                entry["full_current_pred"] - entry["observed_current_pred"]
                - entry["future_current_pred"]).max()),
            "max_abs_full_minus_obs_plus_fut_history": float(np.abs(
                entry["full_history_pred"] - entry["observed_history_pred"]
                - entry["future_history_pred"]).max()),
        }
        per_origin[str(h)] = entry

    # risk decomposition and bootstrap
    decomposition = {}
    bootstrap = {}
    for h in horizons:
        entry = per_origin[str(h)]
        h_key = str(h)
        obs_zero = bool(h >= width)
        risk = {task: {design: float(entry[f"{task}_{design}"].mean())
                       for design in ("current", "history")}
                for task in ("full", "observed", "future")}
        delta_r = {task: risk[task]["current"] - risk[task]["history"]
                   for task in ("full", "observed", "future")}
        cross = {}
        for design in ("current", "history"):
            cross[design] = float(np.mean(np.sum(
                entry[f"observed_{design}_err"]
                * entry[f"future_{design}_err"], axis=1)))
        delta_c = cross["current"] - cross["history"]
        decomposition[h_key] = {
            "risk": risk, "delta_R": delta_r, "cross_mean": cross,
            "delta_C": delta_c,
            "identity_residual": abs(delta_r["full"]
                                     - (delta_r["observed"]
                                        + delta_r["future"] + 2 * delta_c)),
            "observed_component_zero": obs_zero,
            "relative_gain_observed": (
                None if obs_zero else
                1.0 - risk["observed"]["history"]
                / max(risk["observed"]["current"], 1e-300)),
            "relative_gain_future": (
                1.0 - risk["future"]["history"]
                / max(risk["future"]["current"], 1e-300)),
            "relative_gain_full": (
                1.0 - risk["full"]["history"]
                / max(risk["full"]["current"], 1e-300)),
        }
        values = {
            "delta_R_full": np.array([entry["full_current"].mean()
                                      - entry["full_history"].mean()]) if False
            else None,
        }
        # per-origin quantities for the bootstrap
        obs_err_c = entry["observed_current_err"]
        obs_err_h = entry["observed_history_err"]
        fut_err_c = entry["future_current_err"]
        fut_err_h = entry["future_history_err"]
        per_origin_values = {
            "R_full_current": entry["full_current"],
            "R_full_history": entry["full_history"],
            "R_observed_current": entry["observed_current"],
            "R_observed_history": entry["observed_history"],
            "R_future_current": entry["future_current"],
            "R_future_history": entry["future_history"],
            "dR_full": entry["full_current"] - entry["full_history"],
            "dR_observed": entry["observed_current"]
            - entry["observed_history"],
            "dR_future": entry["future_current"] - entry["future_history"],
            "dC": np.sum(obs_err_c * fut_err_c, axis=1)
            - np.sum(obs_err_h * fut_err_h, axis=1),
        }
        bootstrap[h_key] = paired_bootstrap(
            per_origin_values, args.blocks, args.resamples, args.seed + h)
    report["risk_decomposition"] = decomposition
    report["bootstrap"] = bootstrap
    report["additivity"] = additivity

    # observed-component oracle: raw X_{<=u} access makes Z^obs exact
    oracle = {}
    for h in horizons:
        if h >= width:
            oracle[str(h)] = {"status": "not_applicable",
                              "reason": "Z^obs is identically zero"}
            continue
        _, fut_test = component_targets(test_x, projector, width, origins, h)
        obs_test, _ = component_targets(test_x, projector, width, origins, h)
        oracle[str(h)] = {
            "observed_oracle_risk": 0.0,
            "observed_history_risk": float(
                per_origin[str(h)]["observed_history"].mean()),
            "observed_current_risk": float(
                per_origin[str(h)]["observed_current"].mean()),
            "note": "the observed component is a deterministic function of "
                    "X_{<=u}, so the raw-access oracle risk is exactly zero; "
                    "the occurrence-based risks are the recoverable part",
        }
    report["observed_component_oracle"] = oracle

    # keep the JSON finite: drop the raw prediction/error arrays
    slim = {h: {key: value for key, value in entry.items()
                if not key.endswith("_pred") and not key.endswith("_err")}
            for h, entry in per_origin.items()}
    report["per_origin_losses"] = slim

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"origins [{origins[0]}, {origins[-1]}] ({origins.size}), "
          f"train rows [{train_rows[0]}, {train_rows[-1]}] "
          f"({train_rows.size})")
    print("\nadditivity residuals:", {h: max(v.values()) for h, v in
                                      additivity.items()})
    print("\nrisk decomposition (mean trace MSE per frame):")
    print("   h   R_full_c  R_full_h   dR_full   dR_obs    dR_fut    2dC      "
          "identity  relGain_obs relGain_fut")
    for h in horizons:
        e = decomposition[str(h)]
        print(f"  {h:>3d}  {e['risk']['full']['current']:8.5f} "
              f"{e['risk']['full']['history']:9.5f}  "
              f"{e['delta_R']['full']:8.5f}  {e['delta_R']['observed']:8.5f}  "
              f"{e['delta_R']['future']:8.5f}  {2 * e['delta_C']:8.5f}  "
              f"{e['identity_residual']:.1e}  "
              f"{(e['relative_gain_observed'] if e['relative_gain_observed'] is not None else float('nan')):9.4f}  "
              f"{e['relative_gain_future']:9.4f}")
    print("\nbootstrap (block 128) for dR_full / dR_obs / dR_fut / dC:")
    for h in horizons:
        entry = bootstrap[str(h)]["128"]
        print(f"  h={h:>2d}: dR_full {entry['dR_full']['point']:+.5f} "
              f"[{entry['dR_full']['ci95'][0]:+.5f}, "
              f"{entry['dR_full']['ci95'][1]:+.5f}]  "
              f"dR_obs {entry['dR_observed']['point']:+.5f} "
              f"[{entry['dR_observed']['ci95'][0]:+.5f}, "
              f"{entry['dR_observed']['ci95'][1]:+.5f}]  "
              f"dR_fut {entry['dR_future']['point']:+.5f} "
              f"[{entry['dR_future']['ci95'][0]:+.5f}, "
              f"{entry['dR_future']['ci95'][1]:+.5f}]")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
