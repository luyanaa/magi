#!/usr/bin/env python3
"""P0 deliverables: per-origin forecast losses with paired block bootstrap,
and the VAR online/iterated readout contract.

Outputs
-------
``--forecast-output``: ``forecast_paired_bootstrap.json`` with the per-origin
losses of every predictor on the common test origins and the paired block
bootstrap (block lengths 64/128/256, 2000 resamples) for the history gain
and the VAR-vs-SSI risk differences.

``--readout-output``: ``var_online_readout_contract.json`` with the
element-wise maximum difference between the online and iterated VAR
predictions, the exact update/readout definitions used for each, and the
verdict.  The contract also re-runs the online state *after* the observation
update (``b_t = (A - K C) b_{t-1} + K Z_t``) so the two readouts can be
compared apples-to-apples.

All models are frozen; nothing is retrained.  The same post-observation
convention ``b_t`` and the same origins as ``audit_unified_origins.py`` are
used.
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


def paired_block_bootstrap(loss_a: np.ndarray, loss_b: np.ndarray,
                           blocks: list[int], resamples: int,
                           seed: int) -> dict:
    """Paired block bootstrap of mean(loss_a) - mean(loss_b) and of the gain.

    Blocks are contiguous runs of origins (the origins are consecutive), so a
    block of length L covers L consecutive prediction start times; the
    resampled index sets are shared between the two loss arrays (paired).
    """
    rng = np.random.default_rng(seed)
    frames = loss_a.size
    out = {}
    for block in blocks:
        if frames < 4 * block:
            out[str(block)] = {"status": "too_short"}
            continue
        count = frames // block
        differences = np.zeros(resamples)
        gains = np.zeros(resamples)
        for draw in range(resamples):
            starts = rng.integers(0, frames - block + 1, size=count)
            index = np.concatenate([np.arange(s, s + block)
                                    for s in starts])
            mean_a = float(loss_a[index].mean())
            mean_b = float(loss_b[index].mean())
            differences[draw] = mean_a - mean_b
            gains[draw] = 1.0 - mean_a / max(mean_b, 1e-300)
        out[str(block)] = {
            "point_difference": float(loss_a.mean() - loss_b.mean()),
            "ci95_difference": [float(np.percentile(differences, 2.5)),
                                float(np.percentile(differences, 97.5))],
            "point_gain": float(1.0 - loss_a.mean()
                                / max(loss_b.mean(), 1e-300)),
            "ci95_gain": [float(np.percentile(gains, 2.5)),
                          float(np.percentile(gains, 97.5))],
            "blocks_per_draw": int(count),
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
    parser.add_argument("--var-ridge", type=float, default=1e-4)
    parser.add_argument("--ssi-past", type=int, default=32)
    parser.add_argument("--ssi-rank", type=int, default=32)
    parser.add_argument("--ssi-ridge", type=float, default=1e-4)
    parser.add_argument("--ssi-futures", type=int, nargs="+", default=[16, 48])
    parser.add_argument("--history", type=int, default=32)
    parser.add_argument("--horizons", type=int, nargs="+", default=[8, 21, 41])
    parser.add_argument("--burn-in", type=int, default=50)
    parser.add_argument("--blocks", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--forecast-output", type=Path, required=True)
    parser.add_argument("--readout-output", type=Path, required=True)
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
    components = projector.shape[1]
    horizons = list(args.horizons)
    max_horizon = max(horizons)
    order, past = args.var_order, args.ssi_past

    # ---- frozen models ----------------------------------------------------
    train_origins = np.arange(order - 1, train_z.shape[0] - max_horizon)
    b_train = np.stack([train_z[t - order + 1:t + 1][::-1].reshape(-1)
                        for t in train_origins])
    coefficients_var = ridge_solve(b_train, train_z[
        train_origins + 1], args.var_ridge)
    companion = np.zeros((order * components, order * components))
    companion[:components] = coefficients_var.T
    companion[components:, :-components] = np.eye((order - 1) * components)
    var_direct = {h: ridge_solve(b_train, train_z[train_origins + h], 1e-6)
                  for h in horizons}

    ssi_models = {}
    for future in args.ssi_futures:
        rows_train = np.arange(past, train_z.shape[0] - future)
        past_matrix = np.stack([train_z[t - past:t][::-1].reshape(-1)
                                for t in rows_train])
        future_matrix = np.stack([train_z[t:t + future].reshape(-1)
                                  for t in rows_train])
        mapping = fit_state_map(past_matrix, future_matrix, args.ssi_rank,
                                args.ssi_ridge, args.ssi_ridge)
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
        b_states = states[:-1] @ a_matrix.T + residual @ gain.T
        ssi_models[f"ssi_q{future}"] = {
            "V": mapping["V"], "C": c_matrix, "A": a_matrix, "K": gain,
            "closed_loop": a_matrix - gain @ c_matrix,
            "rho_A": float(max(abs(np.linalg.eigvals(a_matrix)))),
            "rho_A_minus_KC": float(max(abs(np.linalg.eigvals(
                a_matrix - gain @ c_matrix)))),
            "direct": {h: ridge_solve(
                b_states[rows_train[:-1] + h < train_z.shape[0]],
                train_z[rows_train[:-1][
                    rows_train[:-1] + h < train_z.shape[0]] + h], 1e-6)
                for h in horizons},
        }

    # ---- common origins ---------------------------------------------------
    need = max(order - 1, past)
    first_origin = need + args.burn_in
    last_origin = test_z.shape[0] - 1 - max_horizon
    origins = np.arange(first_origin, last_origin + 1)
    targets = {h: test_z[origins + h] for h in horizons}

    # ---- predictors -------------------------------------------------------
    losses: dict[str, dict[str, np.ndarray]] = {
        key: {} for key in ("current", "history32", "var16_iterated",
                            "ssi_q16_iterated", "ssi_q48_iterated")}
    # current-only and 32-frame history ridge baselines
    current_train = train_z[np.arange(order - 1, train_z.shape[0]
                                      - max_horizon)]
    history_train = np.stack([
        train_z[t - args.history:t][::-1].reshape(-1)
        for t in np.arange(args.history, train_z.shape[0] - max_horizon)])
    test_current = test_z[origins]
    test_history = np.stack([test_z[t - args.history:t][::-1].reshape(-1)
                             for t in origins])
    for h in horizons:
        w_current = ridge_solve(current_train, train_z[
            np.arange(order - 1, train_z.shape[0] - max_horizon) + h], 1e-6)
        losses["current"][str(h)] = np.sum(
            (test_current @ w_current - targets[h]) ** 2, axis=1)
        w_history = ridge_solve(history_train, train_z[
            np.arange(args.history, train_z.shape[0] - max_horizon) + h], 1e-6)
        losses["history32"][str(h)] = np.sum(
            (test_history @ w_history - targets[h]) ** 2, axis=1)

    # VAR iterated (post-observation state) and the readout contract
    b_test = np.stack([test_z[t - order + 1:t + 1][::-1].reshape(-1)
                       for t in origins])
    online_pre = np.zeros_like(b_test)
    online_post = np.zeros_like(b_test)
    current = np.stack([test_z[t - order + 1:t + 1][::-1].reshape(-1)
                        for t in [origins[0] - 1]])[0]
    for index, t in enumerate(origins):
        prediction = (companion @ current)[:components]
        innovation = test_z[t] - prediction
        online_pre[index] = current
        current = companion @ current + np.concatenate(
            [innovation, np.zeros((order - 1) * components)])
        online_post[index] = current
    readout = {}
    for h in horizons:
        iterated = (b_test @ np.linalg.matrix_power(companion, h - 1).T
                    )[:, :components]
        online_pre_pred = (online_pre @ np.linalg.matrix_power(
            companion, h - 1).T)[:, :components]
        online_post_pred = (online_post @ np.linalg.matrix_power(
            companion, h - 1).T)[:, :components]
        losses["var16_iterated"][str(h)] = np.sum(
            (iterated - targets[h]) ** 2, axis=1)
        readout[str(h)] = {
            "max_abs_online_pre_minus_iterated": float(np.abs(
                online_pre_pred - iterated).max()),
            "max_abs_online_post_minus_iterated": float(np.abs(
                online_post_pred - iterated).max()),
            "max_abs_online_post_minus_direct_state": float(np.abs(
                online_post - b_test).max()),
        }
    # SSI iterated
    for key, model in ssi_models.items():
        label = f"{key}_iterated"
        if label not in losses:
            continue
        test_past = np.stack([test_z[t - past:t][::-1].reshape(-1)
                              for t in origins])
        pre = test_past @ model["V"]
        b_states = pre @ model["A"].T + (
            test_z[origins] - pre @ model["C"].T) @ model["K"].T
        for h in horizons:
            prediction = b_states @ np.linalg.matrix_power(
                model["A"], h - 1).T @ model["C"].T
            losses[label][str(h)] = np.sum(
                (prediction - targets[h]) ** 2, axis=1)

    # ---- bootstrap --------------------------------------------------------
    comparisons = {
        "history32_vs_current": ("history32", "current"),
        "var16_vs_ssi_q16": ("ssi_q16_iterated", "var16_iterated"),
        "var16_vs_ssi_q48": ("ssi_q48_iterated", "var16_iterated"),
    }
    bootstrap = {}
    for name, (a_key, b_key) in comparisons.items():
        bootstrap[name] = {}
        for h in horizons:
            loss_a = losses[a_key][str(h)]
            loss_b = losses[b_key][str(h)]
            bootstrap[name][str(h)] = paired_block_bootstrap(
                loss_a, loss_b, args.blocks, args.resamples, args.seed + h)
    forecast = {
        "schema": "forecast_paired_bootstrap_v1",
        "protocol": {
            "origins_first": int(origins[0]),
            "origins_last": int(origins[-1]),
            "origins_count": int(origins.size),
            "horizons": horizons,
            "burn_in": int(args.burn_in),
            "models": {
                "current": "ridge on Z_t (train-fitted)",
                "history32": "ridge on the 32-frame explicit history",
                "var16_iterated": "C0 A^(h-1) b_t, b_t the VAR(16) "
                                  "post-observation companion state",
                "ssi_q16_iterated": "C A^(h-1) b_t, b_t = A s_t + K nu_t",
                "ssi_q48_iterated": "same with the q=48 CVA map",
            },
            "note": "paired block bootstrap over consecutive origins; the "
                    "same resampled origin sets are used for both loss "
                    "arrays of a comparison",
        },
        "per_origin_losses": {
            h: {key: losses[key][h].tolist() for key in losses}
            for h in [str(x) for x in horizons]},
        "bootstrap": {
            "block_lengths": args.blocks,
            "resamples": args.resamples,
            "seed": args.seed,
            "comparisons": bootstrap,
        },
    }
    args.forecast_output.parent.mkdir(parents=True, exist_ok=True)
    args.forecast_output.write_text(json.dumps(forecast, indent=2,
                                               default=str))

    readout_report = {
        "schema": "var_online_readout_contract_v1",
        "definitions": {
            "iterated": "b_t = [Z_t, ..., Z_{t-order+1}] (post-observation, "
                        "built directly from the history); prediction = "
                        "C0 A^(h-1) b_t",
            "online_pre": "state stored *before* processing Z_t (the "
                          "pre-observation state s_t); prediction = "
                          "C0 A^(h-1) s_t -- this is the variant reported "
                          "earlier as 'online'",
            "online_post": "state stored *after* the observation update, "
                           "b_t = (A - K C) b_{t-1} + K Z_t; prediction = "
                           "C0 A^(h-1) b_t -- the variant comparable with "
                           "'iterated'",
        },
        "per_horizon": readout,
        "verdict": None,
    }
    worst_pre = max(entry["max_abs_online_pre_minus_iterated"]
                    for entry in readout.values())
    worst_post = max(entry["max_abs_online_post_minus_iterated"]
                     for entry in readout.values())
    readout_report["verdict"] = (
        "the earlier 'online' readout used the pre-observation state, so it "
        "was not the same prediction as 'iterated'; with the post-observation "
        "update the two agree to numerical precision"
        if worst_post < 1e-8 else
        "the post-observation online readout does not match 'iterated'; the "
        "update/readout definitions must be revised")
    readout_report["worst_pre_vs_iterated"] = worst_pre
    readout_report["worst_post_vs_iterated"] = worst_post
    args.readout_output.parent.mkdir(parents=True, exist_ok=True)
    args.readout_output.write_text(json.dumps(readout_report, indent=2,
                                              default=str))

    print(f"origins [{origins[0]}, {origins[-1]}] ({origins.size} rows)")
    print("\nhistory gain (history32 vs current), paired block bootstrap:")
    for h in horizons:
        entry = bootstrap["history32_vs_current"][str(h)]
        for block in args.blocks:
            e = entry[str(block)]
            if "ci95_gain" in e:
                print(f"  h={h:>2d} block {block:>3d}: gain "
                      f"{e['point_gain']:.4f} CI95 "
                      f"[{e['ci95_gain'][0]:.4f}, {e['ci95_gain'][1]:.4f}]")
    print("\nVAR vs SSI risk difference (SSI - VAR), paired block bootstrap:")
    for name in ("var16_vs_ssi_q16", "var16_vs_ssi_q48"):
        for h in horizons:
            entry = bootstrap[name][str(h)]
            e = entry[str(args.blocks[0])]
            if "ci95_difference" in e:
                print(f"  {name:18s} h={h:>2d}: diff "
                      f"{e['point_difference']:+.5f} CI95 "
                      f"[{e['ci95_difference'][0]:+.5f}, "
                      f"{e['ci95_difference'][1]:+.5f}]")
    print(f"\nreadout contract: pre-vs-iterated {worst_pre:.3e}, "
          f"post-vs-iterated {worst_post:.3e}")
    print(f"wrote {args.forecast_output}")
    print(f"wrote {args.readout_output}")


if __name__ == "__main__":
    main()
