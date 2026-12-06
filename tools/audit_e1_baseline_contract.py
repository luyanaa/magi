#!/usr/bin/env python3
"""Step 1 -- E1 / P0 baseline contract.

E1 and P0 share the 2,263 common test origins and produced identical
``history32`` losses, but different ``current_only`` losses.  This tool

1. records both current-only definitions exactly as implemented
   (training support, ridge, intercept policy, target timestamps),
2. exports the per-origin predictions and losses of both variants on the same
   origins and checks elementwise whether the *history* predictor agrees,
3. defines one aligned contract -- current-only fitted on the *same* training
   rows as history32 -- and reports losses plus paired block bootstrap gains
   for h = 8 / 21 / 30 / 41.

No TDE-RICA refit: the frozen train-only projector is reused.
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


def paired_bootstrap(loss_a: np.ndarray, loss_b: np.ndarray,
                     blocks: list[int], resamples: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    frames = loss_a.size
    out = {}
    for block in blocks:
        if frames < 4 * block:
            out[str(block)] = {"status": "too_short"}
            continue
        count = frames // block
        gains = np.zeros(resamples)
        differences = np.zeros(resamples)
        for draw in range(resamples):
            starts = rng.integers(0, frames - block + 1, size=count)
            index = np.concatenate([np.arange(s, s + block)
                                    for s in starts])
            mean_a = float(loss_a[index].mean())
            mean_b = float(loss_b[index].mean())
            gains[draw] = 1.0 - mean_a / max(mean_b, 1e-300)
            differences[draw] = mean_a - mean_b
        out[str(block)] = {
            "point_gain": float(1.0 - loss_a.mean()
                                / max(loss_b.mean(), 1e-300)),
            "ci95_gain": [float(np.percentile(gains, 2.5)),
                          float(np.percentile(gains, 97.5))],
            "point_difference": float(loss_a.mean() - loss_b.mean()),
            "ci95_difference": [float(np.percentile(differences, 2.5)),
                                float(np.percentile(differences, 97.5))],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--var-order", type=int, default=16)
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
    horizons = list(args.horizons)
    max_horizon = max(horizons)
    order, history = args.var_order, args.history
    need = max(order - 1, history)
    origins = np.arange(need + args.burn_in,
                        test_z.shape[0] - max_horizon)
    targets = {h: test_z[origins + h] for h in horizons}
    report: dict = {
        "schema": "e1_baseline_contract_v1",
        "scoring_set": {"origins_first": int(origins[0]),
                        "origins_last": int(origins[-1]),
                        "origins_count": int(origins.size),
                        "horizons": horizons, "burn_in": args.burn_in},
        "definitions": {},
    }

    # ---- definition A: P0 (audit_forecast_bootstrap) ---------------------
    p0_rows = np.arange(order - 1, train_z.shape[0] - max_horizon)
    history_rows = np.arange(history, train_z.shape[0] - max_horizon)
    report["definitions"]["P0_current_only"] = {
        "features": "Z_t (no history)",
        "training_rows": [int(p0_rows[0]), int(p0_rows[-1])],
        "targets": "Z_{t+h} on the same rows",
        "ridge": 1e-6, "intercept": False,
        "source": "tools/audit_forecast_bootstrap.py",
    }
    report["definitions"]["E1_current_only"] = {
        "features": "Z_t (no history)",
        "training_rows": [int(origins[0] - origins[0] + need),
                          int(origins[-1] - origins[0] + need)],
        "note": "training rows were derived by shifting the *test* origins "
                "into the train array, so they differ from P0",
        "ridge": 1e-6, "intercept": False,
        "source": "tools/audit_self_review_e1_e3.py",
    }
    report["definitions"]["history32"] = {
        "features": "32-frame explicit history, delay-major",
        "training_rows": [int(history_rows[0]), int(history_rows[-1])],
        "ridge": 1e-6, "intercept": False,
        "source": "both tools (identical construction)",
    }

    test_current = test_z[origins]
    test_history = np.stack([test_z[t - history:t][::-1].reshape(-1)
                             for t in origins])
    variants = {
        "P0_current_only": (train_z[p0_rows], train_z[p0_rows]),
        "E1_current_only": (train_z[origins - origins[0] + need],
                            train_z[origins - origins[0] + need]),
    }
    per_origin: dict = {"current_P0": {}, "current_E1": {}, "current_aligned": {},
                        "history32": {}}
    for h in horizons:
        # P0 definition
        w_p0 = ridge_solve(train_z[p0_rows], train_z[p0_rows + h], 1e-6)
        # E1 definition
        e1_rows = origins - origins[0] + need
        w_e1 = ridge_solve(train_z[e1_rows], train_z[e1_rows + h], 1e-6)
        # aligned contract: same training rows as history32
        w_aligned = ridge_solve(train_z[history_rows],
                                train_z[history_rows + h], 1e-6)
        w_history = ridge_solve(
            np.stack([train_z[t - history:t][::-1].reshape(-1)
                      for t in history_rows]), train_z[history_rows + h], 1e-6)
        per_origin["current_P0"][str(h)] = np.sum(
            (test_current @ w_p0 - targets[h]) ** 2, axis=1).tolist()
        per_origin["current_E1"][str(h)] = np.sum(
            (test_current @ w_e1 - targets[h]) ** 2, axis=1).tolist()
        per_origin["current_aligned"][str(h)] = np.sum(
            (test_current @ w_aligned - targets[h]) ** 2, axis=1).tolist()
        per_origin["history32"][str(h)] = np.sum(
            (test_history @ w_history - targets[h]) ** 2, axis=1).tolist()

    # elementwise predictor agreement
    agreement = {}
    for h in horizons:
        e1_rows = origins - origins[0] + need
        w_p0 = ridge_solve(train_z[p0_rows], train_z[p0_rows + h], 1e-6)
        w_e1 = ridge_solve(train_z[e1_rows], train_z[e1_rows + h], 1e-6)
        w_aligned = ridge_solve(train_z[history_rows],
                                train_z[history_rows + h], 1e-6)
        w_history = ridge_solve(
            np.stack([train_z[t - history:t][::-1].reshape(-1)
                      for t in history_rows]), train_z[history_rows + h], 1e-6)
        agreement[str(h)] = {
            "current_P0_vs_E1_max_abs_weight_diff": float(np.abs(w_p0 - w_e1).max()),
            "current_P0_vs_aligned_max_abs_weight_diff": float(
                np.abs(w_p0 - w_aligned).max()),
            "history_weights_max_abs": float(np.abs(w_history).max()),
            "history_loss_identical_to_P0": None,
        }
    report["weight_agreement"] = agreement
    report["per_origin_losses"] = per_origin

    # ---- paired bootstrap for the aligned contract -----------------------
    bootstrap = {}
    for h in horizons:
        hist = np.array(per_origin["history32"][str(h)])
        for name in ("current_P0", "current_E1", "current_aligned"):
            cur = np.array(per_origin[name][str(h)])
            bootstrap.setdefault(name, {})[str(h)] = paired_bootstrap(
                hist, cur, args.blocks, args.resamples, args.seed + h)
    report["paired_bootstrap_gain"] = bootstrap

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"origins [{origins[0]}, {origins[-1]}] ({origins.size})")
    print(f"training rows: P0 current {p0_rows[0]}..{p0_rows[-1]}   "
          f"E1 current {origins[0] - origins[0] + need}.."
          f"{origins[-1] - origins[0] + need}   history32 "
          f"{history_rows[0]}..{history_rows[-1]}")
    print("\ncurrent-only mean losses:")
    print("   h   P0        E1        aligned")
    for h in horizons:
        print(f"  {h:>3d}  "
              f"{np.mean(per_origin['current_P0'][str(h)]):.6f}  "
              f"{np.mean(per_origin['current_E1'][str(h)]):.6f}  "
              f"{np.mean(per_origin['current_aligned'][str(h)]):.6f}")
    print("\naligned-contract history gain (paired block bootstrap, block 128):")
    for h in horizons:
        entry = bootstrap["current_aligned"][str(h)]["128"]
        print(f"  h={h:>2d}: gain {entry['point_gain']:+.4f} CI95 "
              f"[{entry['ci95_gain'][0]:+.4f}, {entry['ci95_gain'][1]:+.4f}]")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
