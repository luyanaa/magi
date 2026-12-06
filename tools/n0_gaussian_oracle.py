#!/usr/bin/env python3
"""N0: white-Gaussian null (no temporal memory) with both E1 contrasts.

Generator (train-estimated only):  X_t = mu_X + eps_t,  eps_t iid N(0, Sigma_X)

Analytic oracle.  With Gamma_X(k) = 0 for k != 0 the projected covariance is

    R_Z(k) = sum_{a,b} P_a Gamma_X(k + a - b) P_b^T,

which is non-zero only for the pairs that share a physical frame, so the joint
covariance of (predictor block, target component) is available in closed form
and the Gaussian Schur risk

    R*(Y | H) = tr(Sigma_YY - Sigma_YH Sigma_HH^-1 Sigma_HY)

gives the population-optimal linear risks.  For a white raw source every future
target component is independent of every past occurrence, so
Delta R_fut*(h) = 0 exactly for all three information sets, while the
observed-component gain can be strictly positive through window overlap.

Finite-sample part.  Each simulated trajectory is re-segmented with the frozen
contract, projected through the same frozen projector, and scored with ridge
designs refitted on that trajectory's own training rows (current-only,
past-only 32, nested current+32), for the full / observed / future targets.

Both comparisons (past-only vs current, nested vs current) are reported.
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
    parser.add_argument("--replicates", type=int, default=50)
    parser.add_argument("--master-seed", type=int, default=20261010)
    parser.add_argument("--seed", type=int, default=42,
                        help="projector-fit seed (frozen production value)")
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--oracle-only", action="store_true")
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
    channels = projector.shape[0] // args.width
    components = projector.shape[1]
    blocks = [projector[a * channels:(a + 1) * channels, :].T
              for a in range(args.width)]

    mu_x = raw[:, :2843].mean(axis=1)
    sigma_x = np.cov(raw[:, :2843], bias=False)
    report: dict = {
        "schema": "n0_white_gaussian_null_v1",
        "provenance": {
            "sample_id": args.sample_id,
            "generator": "X_t = mu_X + eps_t, eps_t iid N(0, Sigma_X)",
            "estimator_scope": "train segment only (frames 0..2842)",
            "mu_sha256_note": "mu_X and Sigma_X hashed below",
            "projector_condition": float(condition),
            "replicates": args.replicates,
            "master_seed": args.master_seed,
            "designs": ["current (Z_u)", "past32 (Z_{u-32..u-1})",
                        "nested32 (Z_u, Z_{u-1},...,Z_{u-32})"],
            "oracle_note": "analytic covariance of the white source; the "
                           "finite-sample ridge path is a separate estimator",
        },
        "oracle": {}, "monte_carlo": {},
    }
    import hashlib
    report["provenance"]["mu_sha256"] = hashlib.sha256(
        np.ascontiguousarray(mu_x).tobytes()).hexdigest()
    report["provenance"]["sigma_sha256"] = hashlib.sha256(
        np.ascontiguousarray(sigma_x).tobytes()).hexdigest()

    # ---------------- analytic oracle -------------------------------------
    def gamma(lag: int) -> np.ndarray:
        return sigma_x if lag == 0 else np.zeros_like(sigma_x)

    def r_z(lag: int) -> np.ndarray:
        total = np.zeros((components, components))
        for a in range(args.width):
            for b in range(args.width):
                total += blocks[a] @ gamma(lag + a - b) @ blocks[b].T
        return total

    # predictor blocks: current = Z_u; past = Z_{u-32..u-1}; nested = both
    def cov_of_predictor_and_target(predictor_lags, target_kind: str,
                                    h: int) -> tuple:
        """Return (Sigma_HH, Sigma_HY) with Y the target component vector."""
        n_pred = len(predictor_lags)
        sigma_hh = np.zeros((n_pred * components, n_pred * components))
        for i, lag_i in enumerate(predictor_lags):
            for j, lag_j in enumerate(predictor_lags):
                sigma_hh[i * components:(i + 1) * components,
                         j * components:(j + 1) * components] = r_z(lag_i - lag_j)
        # target terms: physical frame index v = u + h - 29 + a
        known = lambda a: (h - args.width + 1 + a) <= 0
        sigma_hy = np.zeros((n_pred * components, components))
        for i, lag_i in enumerate(predictor_lags):
            for a in range(args.width):
                if target_kind == "observed" and not known(a):
                    continue
                if target_kind == "future" and known(a):
                    continue
                # Z_{u+lag_i} pairs with target term a when the physical frames
                # coincide: u + lag_i - 29 + b = u + h - 29 + a with b the
                # predictor's delay -> b = h - lag_i + a
                b = h - lag_i + a
                if 0 <= b < args.width:
                    sigma_hy[i * components:(i + 1) * components] += (
                        blocks[b] @ sigma_x @ blocks[a].T)
        return sigma_hh, sigma_hy

    def schur_risk(sigma_hh: np.ndarray, sigma_hy: np.ndarray,
                   sigma_yy: np.ndarray) -> float:
        solve = np.linalg.solve(sigma_hh, sigma_hy)
        return float(np.trace(sigma_yy - sigma_hy.T @ solve))

    oracle: dict = {}
    current_lags = [0]
    past_lags = [-k for k in range(1, args.history + 1)]
    nested_lags = [0] + past_lags
    for h in args.horizons:
        # target covariance for the components
        obs_sigma = np.zeros((components, components))
        fut_sigma = np.zeros((components, components))
        for a in range(args.width):
            for b in range(args.width):
                if h - args.width + 1 + a == h - args.width + 1 + b:
                    pass
                # only terms whose physical frames coincide contribute
                if a == b:
                    contribution = blocks[a] @ sigma_x @ blocks[b].T
                    if (h - args.width + 1 + a) <= 0:
                        obs_sigma += contribution
                    else:
                        fut_sigma += contribution
        entry = {"designs": {}}
        for name, lags in (("current", current_lags), ("past32", past_lags),
                           ("nested32", nested_lags)):
            risks = {}
            for kind in ("full", "observed", "future"):
                sigma_hh, sigma_hy = cov_of_predictor_and_target(lags, kind, h)
                sigma_yy = obs_sigma + fut_sigma if kind == "full" else (
                    obs_sigma if kind == "observed" else fut_sigma)
                risks[kind] = schur_risk(sigma_hh, sigma_hy, sigma_yy)
            entry["designs"][name] = risks
        for name in ("past32", "nested32"):
            base = entry["designs"]["current"]
            top = entry["designs"][name]
            entry[f"{name}_delta"] = {
                kind: base[kind] - top[kind]
                for kind in ("full", "observed", "future")}
            entry[f"{name}_delta"]["two_cross"] = (
                entry[f"{name}_delta"]["full"]
                - entry[f"{name}_delta"]["observed"]
                - entry[f"{name}_delta"]["future"])
        oracle[str(h)] = entry
    report["oracle"] = oracle
    report["oracle_checks"] = {
        str(h): {
            "future_gain_zero_current_to_past": abs(
                oracle[str(h)]["past32_delta"]["future"]),
            "future_gain_zero_current_to_nested": abs(
                oracle[str(h)]["nested32_delta"]["future"]),
            "observed_gain_nonnegative_past": oracle[str(h)][
                "past32_delta"]["observed"],
            "observed_gain_nonnegative_nested": oracle[str(h)][
                "nested32_delta"]["observed"],
        } for h in args.horizons}

    # ---------------- finite-sample Monte Carlo ---------------------------
    if not args.oracle_only:
        def project(calcium: np.ndarray) -> np.ndarray:
            return np.stack([calcium[:, t:t + args.width].reshape(-1)
                             for t in range(calcium.shape[1] - args.width + 1)]
                            ) @ projector

        def designs_of(z: np.ndarray, rows_: np.ndarray) -> dict:
            return {
                "current": z[rows_],
                "past32": np.stack([z[t - args.history:t][::-1].reshape(-1)
                                    for t in rows_]),
                "nested32": np.stack([np.concatenate([
                    z[t], z[t - 1 - np.arange(args.history)].reshape(-1)])
                    for t in rows_]),
            }

        rng_seeds = np.random.SeedSequence(args.master_seed).spawn(
            args.replicates)
        records = []
        for replicate, seed_sequence in enumerate(rng_seeds):
            rng = np.random.default_rng(seed_sequence)
            simulated = mu_x[:, None] + (
                rng.standard_normal((6000, channels))
                @ np.linalg.cholesky(sigma_x + 1e-12 * np.eye(channels)).T
            ).T
            train_z = project(simulated[:, :2843])
            test_z = project(simulated[:, 3585:])
            train_rows = np.arange(args.history,
                                   train_z.shape[0] - max(args.horizons))
            origins = np.arange(args.history + args.burn_in,
                                test_z.shape[0] - max(args.horizons))
            record: dict = {"replicate": replicate}
            for h in args.horizons:
                obs_train, fut_train = component_targets(
                    simulated[:, :2843], projector, args.width, train_rows, h)
                obs_test, fut_test = component_targets(
                    simulated[:, 3585:], projector, args.width, origins, h)
                targets = {"full": test_z[origins + h], "observed": obs_test,
                           "future": fut_test}
                train_targets = {"full": obs_train + fut_train,
                                 "observed": obs_train, "future": fut_train}
                loss: dict = {}
                train_designs = designs_of(train_z, train_rows)
                test_designs = designs_of(test_z, origins)
                for name, x_train in train_designs.items():
                    x_test = test_designs[name]
                    # the design Gram is task-independent: build it once
                    gram = x_train.T @ x_train
                    gram = gram + 1e-6 * np.trace(gram) / max(
                        gram.shape[0], 1) * np.eye(gram.shape[0])
                    for task in targets:
                        weights = np.linalg.solve(
                            gram, x_train.T @ train_targets[task])
                        error = x_test @ weights - targets[task]
                        loss[f"{task}_{name}"] = np.sum(error ** 2, axis=1)
                for name in ("past32", "nested32"):
                    full = loss[f"full_current"] - loss[f"full_{name}"]
                    observed = loss[f"observed_current"] - loss[
                        f"observed_{name}"]
                    future = loss[f"future_current"] - loss[f"future_{name}"]
                    record[f"{name}_h{h}"] = {
                        "delta_full": float(full.mean()),
                        "delta_observed": float(observed.mean()),
                        "delta_future": float(future.mean()),
                        "two_cross": float((full - observed - future).mean()),
                        "G_future": float(future.mean()
                                          / loss["future_current"].mean()),
                        "identity_residual": float(abs(
                            full.mean() - observed.mean() - future.mean()
                            - (full - observed - future).mean())),
                    }
            records.append(record)
            if (replicate + 1) % 10 == 0:
                print(f"  replicate {replicate + 1}/{args.replicates}")
        summary = {}
        for h in args.horizons:
            for name in ("past32", "nested32"):
                key = f"{name}_h{h}"
                for field in ("delta_full", "delta_observed", "delta_future",
                              "two_cross", "G_future"):
                    values = np.array([r[key][field] for r in records])
                    summary.setdefault(key, {})[field] = {
                        "mean": float(values.mean()),
                        "ci95": [float(np.percentile(values, 2.5)),
                                 float(np.percentile(values, 97.5))],
                        "quantiles": {q: float(np.percentile(values, q))
                                      for q in (5, 25, 50, 75, 95)},
                    }
                summary[key]["identity_residual_max"] = float(np.max(
                    [r[key]["identity_residual"] for r in records]))
        report["monte_carlo"] = {"replicates": args.replicates,
                                 "summary": summary,
                                 "per_replicate": records}

    (args.outdir / "b1_white_gaussian_null.json").write_text(
        json.dumps(report, indent=2, default=str))
    print("=== N0 analytic oracle ===")
    for h in args.horizons:
        entry = oracle[str(h)]
        print(f"h={h}: current full {entry['designs']['current']['full']:.6f} "
              f"future {entry['designs']['current']['future']:.6f}")
        for name in ("past32", "nested32"):
            d = entry[f"{name}_delta"]
            print(f"   {name:8s} delta_full {d['full']:+.6f} obs {d['observed']:+.6f} "
                  f"fut {d['future']:+.2e} 2C {d['two_cross']:+.2e}")
    print("\noracle checks (future gain must be zero):")
    for h, entry in report["oracle_checks"].items():
        print(f"   h={h}: |fut past| {entry['future_gain_zero_current_to_past']:.2e} "
              f"|fut nested| {entry['future_gain_zero_current_to_nested']:.2e} "
              f"| obs past {entry['observed_gain_nonnegative_past']:+.6f} "
              f"obs nested {entry['observed_gain_nonnegative_nested']:+.6f}")
    print(f"\nwrote {args.outdir}/b1_white_gaussian_null.json")


if __name__ == "__main__":
    main()
