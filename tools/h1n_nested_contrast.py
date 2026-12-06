#!/usr/bin/env python3
"""E1-N: the truly nested information-set contrast.

The frozen E1 contrast compares ``Z_t`` against the *past-only* design
``(Z_{t-32}, ..., Z_{t-1})``; the two information sets are not nested, so the
contrast is a replacement comparison, not an incremental-history comparison.
This tool adds the genuinely nested design

    H_t = (Z_t, Z_{t-1}, ..., Z_{t-32})      (462 columns)

and reports, on the same train rows and the same 2263 test origins,

* per-origin losses for the full / observed / future target components,
* the signed risk decomposition for nested-vs-current and past-vs-current,
* paired block bootstrap intervals (64/128/256) on each signed term,
* the observed-component oracle reference (raw X_{<=u} access, risk zero).

No parameter is selected on test data; the projector, ridge (scaled, 1e-6) and
supports are the frozen ones.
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
from audit_e1_component_decomposition import component_targets  # noqa: E402
from audit_real_ssi import ridge_solve  # noqa: E402
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def block_bootstrap(values: np.ndarray, block: int, draws: int,
                    seed: int) -> dict:
    n = values.size
    starts = np.arange(0, max(n - block + 1, 1))
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for draw in range(draws):
        chosen = rng.choice(starts, size=int(np.ceil(n / block)), replace=True)
        index = (chosen[:, None] + np.arange(block)[None, :]).ravel()
        index = index[index < n]
        means[draw] = values[index].mean()
    return {"point": float(values.mean()),
            "ci95": [float(np.percentile(means, 2.5)),
                     float(np.percentile(means, 97.5))],
            "block": block, "draws": draws,
            "excludes_zero": bool(float(np.percentile(means, 2.5)) > 0
                                  or float(np.percentile(means, 97.5)) < 0)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--history", type=int, default=32)
    parser.add_argument("--burn-in", type=int, default=50)
    parser.add_argument("--horizons", type=int, nargs="+", default=[8, 21, 30, 41])
    parser.add_argument("--blocks", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--frozen-oracle", type=Path, default=(
        ROOT / "results" / "closure" / "e1_target_component_risk.json"))
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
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
    max_h = max(args.horizons)
    train_rows = np.arange(args.history, train_z.shape[0] - max_h)
    origins = np.arange(args.history + args.burn_in,
                        test_z.shape[0] - max_h)

    designs = {
        "current": (train_z[train_rows], test_z[origins]),
        "past32": (np.stack([train_z[t - args.history:t][::-1].reshape(-1)
                             for t in train_rows]),
                   np.stack([test_z[t - args.history:t][::-1].reshape(-1)
                             for t in origins])),
        "nested32": (
            np.stack([np.concatenate([
                train_z[t],
                train_z[t - 1 - np.arange(args.history)].reshape(-1)])
                for t in train_rows]),
            np.stack([np.concatenate([
                test_z[t],
                test_z[t - 1 - np.arange(args.history)].reshape(-1)])
                for t in origins])),
    }

    report: dict = {
        "schema": "e1_nested_contrast_v1",
        "provenance": {
            "sample_id": args.sample_id,
            "train_rows": [int(train_rows[0]), int(train_rows[-1]),
                           int(train_rows.size)],
            "origins": [int(origins[0]), int(origins[-1]), int(origins.size)],
            "designs": {
                "current": "Z_t (14 columns)",
                "past32": "(Z_{t-32},...,Z_{t-1}) (448 columns) - the frozen "
                          "E1 history design, NOT nested with current",
                "nested32": "(Z_t, Z_{t-1},...,Z_{t-32}) (462 columns) - the "
                            "genuinely nested design",
            },
            "ridge": "production scaled ridge, lambda = 1e-6, no intercept",
            "projector_condition": float(condition),
            "projector_sha256_note": "identical frozen projector for all three "
                                     "designs",
            "design_conditions": {
                key: {"dimension": int(value[0].shape[1]),
                      "gram_condition": float(np.linalg.cond(
                          value[0].T @ value[0]))}
                for key, value in designs.items()},
        },
        "per_horizon": {}, "oracle_reference": {},
    }

    frozen_oracle = json.loads(args.frozen_oracle.read_text())
    for h in args.horizons:
        obs_train, fut_train = component_targets(
            split.train_calcium, projector, args.width, train_rows, h)
        obs_test, fut_test = component_targets(
            split.test_calcium, projector, args.width, origins, h)
        assert np.allclose(obs_test + fut_test, test_z[origins + h],
                           atol=1e-10)
        targets = {"full": test_z[origins + h], "observed": obs_test,
                   "future": fut_test}
        train_targets = {"full": obs_train + fut_train, "observed": obs_train,
                         "future": fut_train}
        losses: dict = {}
        for design, (x_train, x_test) in designs.items():
            for task in targets:
                weights = ridge_solve(x_train, train_targets[task], 1e-6)
                error = x_test @ weights - targets[task]
                losses[f"{task}_{design}"] = np.sum(error ** 2, axis=1)
        entry: dict = {"mean_losses": {}, "contrasts": {}}
        for design in designs:
            entry["mean_losses"][design] = {
                task: float(losses[f"{task}_{design}"].mean())
                for task in targets}
        for design in ("past32", "nested32"):
            for task in targets:
                difference = (losses[f"{task}_current"]
                              - losses[f"{task}_{design}"])
                entry["contrasts"][f"{design}_vs_current_{task}"] = {
                    "mean_difference": float(difference.mean()),
                    "relative_gain": float(difference.mean()
                                           / losses[f"{task}_current"].mean()),
                    "bootstrap": {str(b): block_bootstrap(
                        difference, b, args.draws, args.seed + b + hash(
                            f"{design}{task}") % 1000) for b in args.blocks},
                }
            # signed identity: full = observed + future + 2C
            full = losses[f"full_current"] - losses[f"full_{design}"]
            observed = losses[f"observed_current"] - losses[f"observed_{design}"]
            future = losses[f"future_current"] - losses[f"future_{design}"]
            cross = full - observed - future
            entry["contrasts"][f"{design}_vs_current_signed_identity"] = {
                "delta_full": float(full.mean()),
                "delta_observed": float(observed.mean()),
                "delta_future": float(future.mean()),
                "two_delta_cross": float(cross.mean()),
                "residual": float(abs(full.mean() - observed.mean()
                                      - future.mean() - cross.mean())),
                "observed_share_of_full": float(observed.mean()
                                                / max(full.mean(), 1e-300)),
            }
        report["per_horizon"][str(h)] = entry
        report["oracle_reference"][str(h)] = frozen_oracle.get(
            "observed_component_oracle", {}).get(str(h), "not_applicable")

    (args.outdir / "e1_nested_contrast.json").write_text(
        json.dumps(report, indent=2, default=str))
    print("=== E1-N nested contrast (same rows, same origins) ===")
    for h, entry in report["per_horizon"].items():
        print(f"h={h}:")
        for design in ("past32", "nested32"):
            key = f"{design}_vs_current_full"
            c = entry["contrasts"][key]
            ident = entry["contrasts"][f"{design}_vs_current_signed_identity"]
            print(f"  {design:8s} full {c['mean_difference']:+.5f} "
                  f"({c['relative_gain']:+.2%}) "
                  f"[{c['bootstrap']['128']['ci95'][0]:+.5f}, "
                  f"{c['bootstrap']['128']['ci95'][1]:+.5f}] | obs "
                  f"{ident['delta_observed']:+.5f} fut "
                  f"{ident['delta_future']:+.5f} 2C "
                  f"{ident['two_delta_cross']:+.5f} | obs share "
                  f"{ident['observed_share_of_full']:.3f} | resid "
                  f"{ident['residual']:.1e}")
    print(f"\nwrote {args.outdir}/e1_nested_contrast.json")


if __name__ == "__main__":
    main()
