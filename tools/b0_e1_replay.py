#!/usr/bin/env python3
"""B0 E1 replay: reproduce the frozen per-origin losses in process and compare.

The archived JSONs store per-origin arrays as truncated numpy reprs, so a
file-to-file comparison cannot establish the replay.  This script rebuilds the
frozen E1 contract from raw + projector (training rows 32..2772, test origins
82..2344, per-segment projection, scaled ridge 1e-6, no intercept), computes the
per-origin squared losses for the current-only and 32-frame history designs on
the full target, and compares them elementwise against
``e1_baseline_contract.json`` (``current_aligned`` and ``history32``).

Writes ``e1_replay_comparison.json`` with the maximum absolute per-origin
difference, the tolerance verdict and the SHA-256 of the contract file.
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
from audit_real_ssi import ridge_solve  # noqa: E402
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    parser.add_argument("--tolerance", type=float, default=5e-9)
    parser.add_argument("--contract", type=Path, default=(
        ROOT / "results" / "closure" / "e1_baseline_contract.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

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
    origins = np.arange(args.history + args.burn_in, test_z.shape[0] - max_h)
    train_current = train_z[train_rows]
    train_history = np.stack([train_z[t - args.history:t][::-1].reshape(-1)
                              for t in train_rows])
    test_current = test_z[origins]
    test_history = np.stack([test_z[t - args.history:t][::-1].reshape(-1)
                             for t in origins])

    contract = json.loads(args.contract.read_text())
    report: dict = {
        "schema": "e1_replay_comparison_v1",
        "contract_path": str(args.contract.resolve()),
        "contract_sha256": sha256_file(args.contract.resolve()),
        "tolerance": args.tolerance,
        "supports": {"train_rows": [int(train_rows[0]), int(train_rows[-1]),
                                    int(train_rows.size)],
                     "origins": [int(origins[0]), int(origins[-1]),
                                 int(origins.size)]},
        "projector_sha256": hashlib.sha256(
            np.ascontiguousarray(projector).tobytes()).hexdigest(),
        "projector_condition": float(condition),
        "per_horizon": {},
    }
    worst = 0.0
    for h in args.horizons:
        target_train = train_z[train_rows + h]
        target_test = test_z[origins + h]
        arrays = {}
        for design, x_train, x_test in (
                ("current", train_current, test_current),
                ("history", train_history, test_history)):
            weights = ridge_solve(x_train, target_train, 1e-6)
            losses = np.sum((x_test @ weights - target_test) ** 2, axis=1)
            reference_key = "current_aligned" if design == "current" else \
                "history32"
            reference = np.asarray(
                contract["per_origin_losses"][reference_key][str(h)], float)
            arrays[design] = {
                "reference_key": reference_key,
                "replayed_mean": float(losses.mean()),
                "reference_mean": float(reference.mean()),
                "max_abs_per_origin_difference": float(
                    np.abs(losses - reference).max()),
                "size": int(losses.size),
                "reference_size": int(reference.size),
            }
            worst = max(worst, arrays[design]["max_abs_per_origin_difference"])
        report["per_horizon"][str(h)] = arrays
    report["max_abs_difference_overall"] = worst
    report["status"] = "PASS" if worst <= args.tolerance else "FAIL"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"E1 replay (in-process): max per-origin difference {worst:.3e} "
          f"(tolerance {args.tolerance:.1e}) -> {report['status']}")
    for h, entry in report["per_horizon"].items():
        for design, values in entry.items():
            print(f"  h={h:>2s} {design:8s} replay {values['replayed_mean']:.6f} "
                  f"vs {values['reference_key']} {values['reference_mean']:.6f} "
                  f"| max per-origin diff "
                  f"{values['max_abs_per_origin_difference']:.3e} "
                  f"({values['size']} origins)")


if __name__ == "__main__":
    main()
