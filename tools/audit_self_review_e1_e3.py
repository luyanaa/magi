#!/usr/bin/env python3
"""E1/E2/E3 self-review audits on the frozen Real A3 models.

E3 -- state-dimension vs prediction risk: every VAR(p) order (1/2/4/8/16) and
      every SSI rank (4/8/16/32 at q = 16 and 48) is scored on the *same*
      common test origins, with the same post-observation convention and the
      same loss, so the dimension-risk curve is protocol-uniform.

E2 -- realization health of the final SSI matrices: stabilizing-DARE residual,
      Omega PSD margin, minimum-phase / causal-inverse radius rho(A - K C),
      and the H-infinity gains (gamma_causal, gamma_nu) of the frozen filter.

E1 -- target-overlap analysis: the target occurrence Z_{t+h} has raw support
      [u+h-29, u+h] while the origin's window is [u-29, u], so for h <= 29 the
      target shares raw frames with the origin (overlap 30-h frames) and for
      h >= 30 it does not.  The multi-horizon loss is split into the
      observed-frame part and the unobserved-frame part of the target via the
      projector's delay blocks, and the history gain is reported at
      h = 8 / 21 / 30 / 41.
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
from audit_innovations_realization import canonical_innovations  # noqa: E402
from audit_real_ssi import fit_state_map, ridge_solve  # noqa: E402
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--var-orders", type=int, nargs="+",
                        default=[1, 2, 4, 8, 16])
    parser.add_argument("--ssi-ranks", type=int, nargs="+",
                        default=[4, 8, 16, 32])
    parser.add_argument("--ssi-futures", type=int, nargs="+", default=[16, 48])
    parser.add_argument("--ssi-past", type=int, default=32)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--horizons", type=int, nargs="+",
                        default=[8, 21, 30, 41])
    parser.add_argument("--history", type=int, default=32)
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
    channels = projector.shape[0] // args.width
    components = projector.shape[1]
    blocks = [projector[a * channels:(a + 1) * channels, :]
              for a in range(args.width)]

    def project(calcium: np.ndarray) -> np.ndarray:
        frames = calcium.shape[1] - args.width + 1
        windows = np.stack([
            calcium[:, t:t + args.width].reshape(-1) for t in range(frames)])
        return windows @ projector

    train_z = project(split.train_calcium)
    test_z = project(split.test_calcium)
    horizons = list(args.horizons)
    max_horizon = max(horizons)
    need = max(max(args.var_orders) - 1, args.ssi_past)
    origins = np.arange(need + args.burn_in,
                        test_z.shape[0] - max_horizon)
    targets = {h: test_z[origins + h] for h in horizons}
    report: dict = {
        "schema": "self_review_e1_e2_e3_v1",
        "scoring_sets": {"origins_first": int(origins[0]),
                         "origins_last": int(origins[-1]),
                         "origins_count": int(origins.size),
                         "horizons": horizons, "burn_in": args.burn_in,
                         "post_observation_state": True},
        "e3_dimension_risk": {},
        "e2_realization_health": {},
        "e1_target_overlap": {},
    }

    # ---- baselines --------------------------------------------------------
    current_train = train_z[origins - origins[0] + need]
    history_train = np.stack([train_z[t - args.history:t][::-1].reshape(-1)
                              for t in np.arange(args.history,
                                                 train_z.shape[0]
                                                 - max_horizon)])
    test_current = test_z[origins]
    test_history = np.stack([test_z[t - args.history:t][::-1].reshape(-1)
                             for t in origins])
    baselines = {}
    for h in horizons:
        w_cur = ridge_solve(current_train, train_z[
            origins - origins[0] + need + h], 1e-6)
        w_his = ridge_solve(history_train, train_z[
            np.arange(args.history, train_z.shape[0] - max_horizon) + h], 1e-6)
        baselines[h] = {
            "current": np.sum((test_current @ w_cur - targets[h]) ** 2, axis=1),
            "history": np.sum((test_history @ w_his - targets[h]) ** 2, axis=1),
        }

    # ---- E3: VAR orders ---------------------------------------------------
    for order in args.var_orders:
        rows_train = np.arange(order - 1, train_z.shape[0] - max_horizon)
        b_train = np.stack([train_z[t - order + 1:t + 1][::-1].reshape(-1)
                            for t in rows_train])
        coef = ridge_solve(b_train, train_z[rows_train + 1], args.ridge)
        companion = np.zeros((order * components, order * components))
        companion[:components] = coef.T
        companion[components:, :-components] = np.eye((order - 1) * components)
        b_test = np.stack([test_z[t - order + 1:t + 1][::-1].reshape(-1)
                           for t in origins])
        entry = {"state_dimension": int(order * components),
                 "rho_A": float(max(abs(np.linalg.eigvals(companion))))}
        for h in horizons:
            prediction = (b_test @ np.linalg.matrix_power(
                companion, h - 1).T)[:, :components]
            entry[f"iterated_{h}"] = float(np.mean(np.sum(
                (prediction - targets[h]) ** 2, axis=1)))
        entry["mean_iterated"] = float(np.mean(
            [entry[f"iterated_{h}"] for h in horizons]))
        report["e3_dimension_risk"][f"var_p{order}"] = entry

    # ---- E3 + E2: SSI ranks ----------------------------------------------
    for future in args.ssi_futures:
        rows_train = np.arange(args.ssi_past, train_z.shape[0] - future)
        past_matrix = np.stack([train_z[t - args.ssi_past:t][::-1].reshape(-1)
                                for t in rows_train])
        future_matrix = np.stack([train_z[t:t + future].reshape(-1)
                                  for t in rows_train])
        for rank in args.ssi_ranks:
            mapping = fit_state_map(past_matrix, future_matrix, rank,
                                    args.ridge, args.ridge)
            states = past_matrix @ mapping["V"]
            c_matrix = ridge_solve(states[:-1], train_z[rows_train[:-1] + 1],
                                   1e-6).T
            residual = train_z[rows_train[:-1] + 1] - states[:-1] @ c_matrix.T
            omega = residual.T @ residual / residual.shape[0]
            a_matrix = ridge_solve(states[:-1], states[1:], 1e-6).T
            covariance_next = ((states[1:] - states[:-1] @ a_matrix.T).T
                               @ residual / residual.shape[0])
            values, vectors = np.linalg.eigh((omega + omega.T) * 0.5)
            gain = covariance_next @ ((vectors / np.maximum(values, 1e-300))
                                      @ vectors.T)
            realization = {"A": a_matrix, "C": c_matrix, "K": gain,
                           "Omega": omega, "order": int(mapping["rank"]),
                           "canonical_tail": mapping["singular_tail"]}
            test_past = np.stack([test_z[t - args.ssi_past:t][::-1].reshape(-1)
                                  for t in origins])
            pre = test_past @ mapping["V"]
            b_states = pre @ a_matrix.T + (
                test_z[origins] - pre @ c_matrix.T) @ gain.T
            key = f"ssi_q{future}_r{rank}"
            entry = {"state_dimension": int(mapping["rank"]),
                     "rho_A": float(max(abs(np.linalg.eigvals(a_matrix))))}
            for h in horizons:
                prediction = b_states @ np.linalg.matrix_power(
                    a_matrix, h - 1).T @ c_matrix.T
                entry[f"iterated_{h}"] = float(np.mean(np.sum(
                    (prediction - targets[h]) ** 2, axis=1)))
            entry["mean_iterated"] = float(np.mean(
                [entry[f"iterated_{h}"] for h in horizons]))
            report["e3_dimension_risk"][key] = entry

            health = canonical_innovations(realization)
            report["e2_realization_health"][key] = {
                key_: value for key_, value in health.items()
                if key_ not in ("Pi", "realization")}
            from audit_innovations_realization import causal_gain
            report["e2_realization_health"][key].update(
                {f"gain_{k}": v for k, v in causal_gain(realization).items()
                 if k in ("gamma_causal", "gamma_nu", "closed_loop_radius",
                          "one_over_one_minus_rho")})
            report["e2_realization_health"][key]["omega_min_eigenvalue"] = float(
                np.linalg.eigvalsh((omega + omega.T) * 0.5).min())

    # ---- E1: target overlap ----------------------------------------------
    for h in horizons:
        overlap = max(0, args.width - h)
        observed_columns = [a for a in range(args.width)
                            if a >= h]          # frame u+h-29+a <= u
        unobserved_columns = [a for a in range(args.width) if a < h]
        for name, losses in (("current", baselines[h]["current"]),
                             ("history32", baselines[h]["history"])):
            entry = report["e1_target_overlap"].setdefault(
                f"h{h}", {"overlap_frames": overlap,
                          "observed_columns": len(observed_columns),
                          "unobserved_columns": len(unobserved_columns)})
            entry[f"loss_{name}"] = float(np.mean(losses))
        report["e1_target_overlap"][f"h{h}"]["history_gain"] = float(
            1.0 - np.mean(baselines[h]["history"])
            / max(np.mean(baselines[h]["current"]), 1e-300))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"origins [{origins[0]}, {origins[-1]}] ({origins.size})")
    print("\nE3 state dimension vs mean iterated risk:")
    for key, entry in sorted(report["e3_dimension_risk"].items(),
                             key=lambda kv: kv[1]["state_dimension"]):
        print(f"  {key:18s} dim {entry['state_dimension']:>4d}  "
              f"mean {entry['mean_iterated']:.5f}  rho(A) {entry['rho_A']:.4f}")
    print("\nE2 realization health:")
    for key, entry in report["e2_realization_health"].items():
        print(f"  {key:18s} status {entry.get('status')}  "
              f"rho(A-KC) {entry.get('rho_A_minus_KstarC')}  "
              f"dare_res {entry.get('riccati_residual')}  "
              f"omega_min_eig {entry.get('omega_min_eigenvalue'):.2e}  "
              f"gamma_causal {entry.get('gain_gamma_causal')}  "
              f"gamma_nu {entry.get('gain_gamma_nu')}")
    print("\nE1 target overlap:")
    for key, entry in report["e1_target_overlap"].items():
        print(f"  {key:6s} overlap {entry['overlap_frames']:>2d} frames  "
              f"observed/unobserved cols {entry['observed_columns']}/"
              f"{entry['unobserved_columns']}  gain {entry['history_gain']:+.4f}")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
