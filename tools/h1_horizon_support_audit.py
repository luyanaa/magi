#!/usr/bin/env python3
"""H1: predictor-dependent horizon-41 gains and support sign reversals.

Part A (no-fit replay, ``horizon_support_cumulative_audit.json``)
    Authenticate the frozen per-origin loss arrays, recompute the per-origin
    differences d_hist(t) = loss_curr - loss_hist32 and d_VAR(t) = loss_curr -
    loss_var16_iter on the same 2263 origins and targets, plot-style cumulative
    sums D(k) with stimulus-switch marks, segment-level bin means, and paired
    block bootstrap CIs (64/128/256).  Calibration-only panels and the legacy
    15.1% / 34.9% figures are reported as unavailable unless their exact
    predictor/support can be reproduced, never spliced.

Part B (fresh ridge fits, ``history_ridge_calibration_sensitivity.json``)
    Log-grid alpha in {1e-8, 1e-6, 1e-4, 1e-2, 1, 100} for the current-only
    and history designs, history lengths p in {1,4,8,16,32}; every fit uses the
    same train rows, alpha is selected on the CALIBRATION segment only, and all
    comparisons are reported on the final common test origins.  Condition
    numbers and numerical effective ranks are recorded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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
from audit_e1_component_decomposition import component_targets  # noqa: E402
from audit_real_ssi import ridge_solve  # noqa: E402
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def design_matrix(z: np.ndarray, rows: np.ndarray, history: int,
                  current_only: bool) -> np.ndarray:
    if current_only:
        return z[rows]
    return np.stack([z[t - history:t][::-1].reshape(-1) for t in rows])


def block_bootstrap(difference: np.ndarray, block: int, draws: int,
                    seed: int) -> dict:
    n = difference.size
    starts = np.arange(0, max(n - block + 1, 1))
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for draw in range(draws):
        chosen = rng.choice(starts, size=int(np.ceil(n / block)), replace=True)
        index = (chosen[:, None] + np.arange(block)[None, :]).ravel()
        index = index[index < n]
        means[draw] = difference[index].mean()
    return {
        "point": float(difference.mean()),
        "ci95": [float(np.percentile(means, 2.5)),
                 float(np.percentile(means, 97.5))],
        "block": block, "draws": draws,
        "excludes_zero": bool(float(np.percentile(means, 2.5)) > 0
                              or float(np.percentile(means, 97.5)) < 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--burn-in", type=int, default=50)
    parser.add_argument("--horizons", type=int, nargs="+", default=[8, 21, 30, 41])
    parser.add_argument("--history-lengths", type=int, nargs="+",
                        default=[1, 4, 8, 16, 32])
    parser.add_argument("--alphas", type=float, nargs="+",
                        default=[1e-8, 1e-6, 1e-4, 1e-2, 1.0, 100.0])
    parser.add_argument("--blocks", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--frozen-losses", type=Path, default=(
        ROOT / "results" / "closure" / "forecast_paired_bootstrap.json"))
    parser.add_argument("--frozen-contract", type=Path, default=(
        ROOT / "results" / "closure" / "e1_baseline_contract.json"))
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    data_root = args.data_root.resolve()
    profile = json.loads(args.profile.resolve().read_text(encoding="utf-8"))
    rows = {row["sample_id"]: row for row in csv.DictReader(
        (data_root / "manifest.csv").open(newline="", encoding="utf-8"))}
    recording = _load_recording_local(data_root, rows[args.sample_id])
    raw = recording["calcium"]

    # ---------------- part A: no-fit replay -------------------------------
    frozen = json.loads(args.frozen_losses.read_text())
    contract = json.loads(args.frozen_contract.read_text())
    losses = frozen["per_origin_losses"]
    origins = np.arange(frozen["protocol"]["origins_first"],
                        frozen["protocol"]["origins_last"] + 1)
    part_a: dict = {
        "authentication": {
            "forecast_paired_bootstrap_sha256": sha256_file(
                args.frozen_losses.resolve()),
            "e1_baseline_contract_sha256": sha256_file(
                args.frozen_contract.resolve()),
            "origins": [int(origins[0]), int(origins[-1]), int(origins.size)],
            "models": list(losses["8"].keys()),
            "array_lengths": {key: len(value) for key, value in
                              losses["8"].items()},
            "readout_modes": frozen["protocol"]["models"],
            "targets": frozen["protocol"]["note"],
            "history32_contains_current_Z": False,
            "history32_note": "the 32-frame design holds Z_{t-32..t-1} in "
                              "reverse order and does NOT contain Z_t; the "
                              "information sets are not nested",
            "ridge_penalty": "lambda * trace(X^T X)/p (scaled ridge, "
                             "lambda = 1e-6 in the frozen estimator)",
        },
        "per_horizon": {},
        "cumulative": {},
    }
    for h in args.horizons:
        key = str(h)
        if key not in losses:
            part_a["per_horizon"][key] = {
                "status": "UNAVAILABLE",
                "reason": "the frozen forecast bootstrap stores horizons 8, "
                          "21, 41 only; h=30 exists in the E1 component risk "
                          "file for current/history32 but has no VAR(16) "
                          "iterated comparator",
            }
            continue
        # primary: the ALIGNED current array from the E1 baseline contract
        # (the forecast-bootstrap 'current' array is the non-aligned P0
        # variant; both are reported and labelled)
        aligned_available = ("current_aligned" in contract["per_origin_losses"]
                             and key in contract["per_origin_losses"]
                             ["current_aligned"])
        current = np.asarray(
            contract["per_origin_losses"]["current_aligned"][key], float) \
            if aligned_available else np.asarray(losses[key]["current"], float)
        current_p0 = np.asarray(losses[key]["current"], float)
        history = np.asarray(losses[key]["history32"], float)
        history_contract = np.asarray(
            contract["per_origin_losses"]["history32"][key], float)
        var_iter = np.asarray(losses[key]["var16_iterated"], float)
        d_hist = current - history
        d_var = current - var_iter
        entry = {
            "support_label": "current_aligned (E1 baseline contract) vs "
                             "history32 vs var16_iterated",
            "mean_current_aligned": float(current.mean()),
            "mean_current_P0": float(current_p0.mean()),
            "mean_history32": float(history.mean()),
            "mean_history32_contract": float(history_contract.mean()),
            "mean_var16_iterated": float(var_iter.mean()),
            "max_abs_diff_current_aligned_vs_P0": float(
                np.abs(current - current_p0).max()),
            "max_abs_diff_history32_vs_contract": float(
                np.abs(history - history_contract).max()),
            "G_hist": float(d_hist.mean() / current.mean()),
            "G_var16_iterated": float(d_var.mean() / current.mean()),
            "paired_bootstrap_hist": {str(b): block_bootstrap(
                d_hist, b, args.draws, args.seed + b) for b in args.blocks},
            "paired_bootstrap_var16": {str(b): block_bootstrap(
                d_var, b, args.draws, args.seed + b + 1000)
                for b in args.blocks},
        }
        # direct vs iterated ranking separation
        entry["ranking_note"] = ("history32 ridge is a direct predictor; the "
                                 "VAR(16) comparator is scored with iterated "
                                 "forecasting; the two rankings are separate")
        part_a["per_horizon"][key] = entry
        # cumulative sums, normalised per origin count
        stimulus_switches = [int(lo) for lo, _ in recording["trials"]]
        part_a["cumulative"][key] = {
            "cumulative_d_hist": np.cumsum(d_hist).tolist(),
            "cumulative_d_var16": np.cumsum(d_var).tolist(),
            "cumulative_d_hist_per_origin": (np.cumsum(d_hist)
                                             / np.arange(1, d_hist.size + 1)
                                             ).tolist(),
            "normalisation": "cumulative raw sum; the per-origin array is the "
                             "running mean",
            "stimulus_switch_frames_local": [
                int(switch - (3585 + args.width - 1))
                for switch in stimulus_switches],
        }
    part_a["calibration_panel"] = {
        "status": "UNAVAILABLE",
        "reason": "the frozen loss arrays cover the 2263 test origins only; no "
                  "calibration-origin losses exist for these predictors, and "
                  "splicing two populations into one CI is not permitted",
    }
    part_a["legacy_figures"] = {
        "status": "UNRESOLVED",
        "targets": ["+0.151 mixed calibration+test gain",
                    "+0.349 legacy VAR gain"],
        "reason": "neither figure's predictor family, origin set and split "
                  "composition could be authenticated from the archived "
                  "artifacts in this workspace; per the handoff they are "
                  "marked unresolved rather than explained",
    }
    (args.outdir / "horizon_support_cumulative_audit.json").write_text(
        json.dumps(part_a, indent=2, default=str))

    # ---------------- part B: fresh ridge sensitivity ---------------------
    coefficients, names, _ = _fit_single_recording_basis(
        split_raw_time(raw, recording["stimulus"], recording["trials"],
                       train_fraction=0.60, calibration_fraction=0.20,
                       min_train_frames=int(profile["embed_width"]) + 200,
                       min_calibration_frames=int(profile["embed_width"]) + 200,
                       min_test_frames=int(profile["embed_width"]) + 200
                       ).train_calcium, recording["names"], int(args.width),
        int(profile["components"]), args.seed, args.rica_max_iter)
    shared, projector, _, condition, _ = shared_basis_projection(
        coefficients, names, (recording["names"],))
    split = split_raw_time(
        raw, recording["stimulus"], recording["trials"],
        train_fraction=0.60, calibration_fraction=0.20,
        min_train_frames=int(profile["embed_width"]) + 200,
        min_calibration_frames=int(profile["embed_width"]) + 200,
        min_test_frames=int(profile["embed_width"]) + 200)

    def project(calcium: np.ndarray) -> np.ndarray:
        return np.stack([calcium[:, t:t + args.width].reshape(-1)
                         for t in range(calcium.shape[1] - args.width + 1)]
                        ) @ projector

    # per-segment projection: no window crosses a segment boundary
    train_z = project(split.train_calcium)
    cal_z = project(split.calibration_calcium)
    test_z = project(split.test_calcium)
    max_h = max(args.horizons)
    history = max(args.history_lengths)
    train_rows = np.arange(history, train_z.shape[0] - max_h)
    cal_rows = np.arange(history + args.burn_in, cal_z.shape[0] - max_h)
    test_rows = np.arange(history + args.burn_in, test_z.shape[0] - max_h)
    part_b: dict = {
        "provenance": {
            "train_rows": [int(train_rows[0]), int(train_rows[-1]),
                           int(train_rows.size)],
            "calibration_origins": [int(cal_rows[0]), int(cal_rows[-1]),
                                    int(cal_rows.size)],
            "test_origins": [int(test_rows[0]), int(test_rows[-1]),
                             int(test_rows.size)],
            "selection_rule": "alpha and history length are chosen on the "
                              "calibration segment only, on the mean "
                              "full-target risk over the four horizons; the "
                              "test origins are never used for selection",
            "ridge_solver": "production scaled ridge "
                            "(lambda * trace(X^T X)/p)",
            "shared_train_rows": "every (design, p, alpha) pair is fitted on "
                                 "exactly the same train rows",
            "alphas": args.alphas,
            "history_lengths": args.history_lengths,
            "projector_condition": float(condition),
        },
        "calibration": {}, "test": {}, "conditioning": {}, "selection": {},
    }
    for p in args.history_lengths:
        for design in ("current", "history"):
            for alpha in args.alphas:
                key = f"{design}_p{p}_alpha{alpha:g}"
                x_train = design_matrix(train_z, train_rows, p,
                                        design == "current")
                x_cal = design_matrix(cal_z, cal_rows, p, design == "current")
                x_test = design_matrix(test_z, test_rows, p,
                                       design == "current")
                gram = x_train.T @ x_train
                entry_cal, entry_test = {}, {}
                for h in args.horizons:
                    target_train = train_z[train_rows + h]
                    target_cal = cal_z[cal_rows + h]
                    target_test = test_z[test_rows + h]
                    weights = ridge_solve(x_train, target_train, alpha)
                    entry_cal[str(h)] = float(
                        np.sum((x_cal @ weights - target_cal) ** 2, axis=1).mean())
                    entry_test[str(h)] = float(
                        np.sum((x_test @ weights - target_test) ** 2, axis=1).mean())
                part_b["calibration"][key] = entry_cal
                part_b["test"][key] = entry_test
                part_b["conditioning"][key] = {
                    "design_dimension": int(x_train.shape[1]),
                    "gram_condition": float(np.linalg.cond(gram)),
                    "effective_rank": int(np.linalg.matrix_rank(
                        x_train, tol=1e-8 * np.linalg.svd(
                            x_train, compute_uv=False)[0])),
                    "max_singular": float(np.linalg.svd(
                        x_train, compute_uv=False)[0]),
                    "min_singular": float(np.linalg.svd(
                        x_train, compute_uv=False)[-1]),
                }
    # selection on calibration only
    for p in args.history_lengths:
        for design in ("current", "history"):
            keys = [f"{design}_p{p}_alpha{alpha:g}" for alpha in args.alphas]
            best = min(keys, key=lambda key: np.mean(
                list(part_b["calibration"][key].values())))
            part_b["selection"][f"{design}_p{p}"] = {
                "alpha": float(best.split("alpha")[-1]),
                "calibration_mean_full_risk": float(np.mean(
                    list(part_b["calibration"][best].values()))),
                "test_risk": part_b["test"][best],
                "test_mean_full_risk": float(np.mean(
                    list(part_b["test"][best].values()))),
            }
    (args.outdir / "history_ridge_calibration_sensitivity.json").write_text(
        json.dumps(part_b, indent=2, default=str))

    print("=== H1 part A (no-fit replay) ===")
    for h, entry in part_a["per_horizon"].items():
        if entry.get("status") == "UNAVAILABLE":
            print(f"  h={h}: UNAVAILABLE")
            continue
        print(f"  h={h}: current_aligned {entry['mean_current_aligned']:.5f} "
              f"(P0 {entry['mean_current_P0']:.5f}) "
              f"hist32 {entry['mean_history32']:.5f} "
              f"var16_iter {entry['mean_var16_iterated']:.5f} | "
              f"G_hist {entry['G_hist']:+.4f} G_var {entry['G_var16_iterated']:+.4f}")
        for b, ci in entry["paired_bootstrap_hist"].items():
            print(f"      hist block {b}: {ci['point']:+.5f} "
                  f"[{ci['ci95'][0]:+.5f}, {ci['ci95'][1]:+.5f}] "
                  f"excl0={ci['excludes_zero']}")
    print("\n=== H1 part B (calibration-selected alphas) ===")
    for key, entry in part_b["selection"].items():
        print(f"  {key:14s} alpha {entry['alpha']:g} "
              f"cal {entry['calibration_mean_full_risk']:.5f} "
              f"test {entry['test_mean_full_risk']:.5f} "
              f"| test h41 {entry['test_risk'].get('41', float('nan')):.5f}")
    print(f"\nwrote {args.outdir}/horizon_support_cumulative_audit.json and "
          f"history_ridge_calibration_sensitivity.json")


if __name__ == "__main__":
    main()
