#!/usr/bin/env python3
"""Projection-induced memory null for the finite-lag closure ladder.

Question: can the delay compression itself manufacture the history gain that
the ladder measures on real C. elegans data?  The control generates a
known-Markov process -- a VAR(1) fitted to the recording's raw calcium, so it
inherits the recording's autocorrelation and covariance structure -- and runs
it through the *same* TDE-RICA pipeline and the *same* Q0/QH/QS/QHS protocol:

    X_{t+1} = A X_t + eps            (Markov by construction, X = raw channels)
    Z_t = Phi_TDE(X_{t-299:t})       (the recording's projection pipeline)

At each requested delay width m the TDE-RICA basis is refit on the real
recording's *training prefix only* and reused for both the real segments and
the synthetic draws, so the real-vs-null comparison at a given m is
basis-matched; the frozen all-cohort basis is additionally evaluated at
m = 300 for continuity with the earlier runs.

A positive null history gain means the projection is not a sufficient Markov
state even when the source process is Markov: the measured gain then does not
require additional biological memory.  The width sweep probes whether the
window length / compression drives the effect.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from audit_closure_model_ladder import (  # noqa: E402
    _segment_batches,
    _strip_transition_arrays,
)
from audit_toyoshima_transfer import (  # noqa: E402
    _load_recording,
    _manifest_rows,
    _sha256_file,
)
from closure_model_ladder import LadderConfig, run_model_ladder  # noqa: E402
from tderica_free_run import _load_fixed_basis  # noqa: E402
from toyoshima_transfer import (  # noqa: E402
    nearest_native_lag,
    project_delay_windows,
    shared_basis_projection,
    split_raw_time,
)

KEY_CONTRASTS = (
    "delta_history",
    "delta_history_affine",
    "delta_history_given_modes",
    "delta_modes",
)


def _parse_args() -> argparse.Namespace:
    profile_default = ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--profile", type=Path, default=profile_default)
    parser.add_argument("--widths", type=int, nargs="+",
                        default=[30, 60, 120, 300])
    parser.add_argument("--null-seeds", type=int, default=2,
                        help="synthetic VAR(1) draws per width")
    parser.add_argument("--lags-s", type=float, nargs="+",
                        default=[2.0, 5.0, 10.0])
    parser.add_argument("--train-fraction", type=float, default=0.60)
    parser.add_argument("--calibration-fraction", type=float, default=0.20)
    parser.add_argument("--history-count", type=int, default=3)
    parser.add_argument("--control-knots", type=int, default=5)
    parser.add_argument("--rff-features", type=int, default=64)
    parser.add_argument("--n-modes", type=int, default=4)
    parser.add_argument("--gmm-clusters", type=int, default=6)
    parser.add_argument("--em-iterations", type=int, default=12)
    parser.add_argument("--n-restarts", type=int, default=4)
    parser.add_argument("--bootstrap-draws", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _fit_var1(calcium: np.ndarray, ridge: float = 1e-6) -> dict[str, Any]:
    """Yule-Walker VAR(1) of the raw calcium (channels x frames)."""
    x0 = calcium[:, :-1]
    x1 = calcium[:, 1:]
    c0 = x0 @ x0.T / x0.shape[1]
    c1 = x1 @ x0.T / x0.shape[1]
    penalty = ridge * float(np.trace(c0)) / c0.shape[0] * np.eye(c0.shape[0])
    operator = c1 @ np.linalg.solve(c0 + penalty, np.eye(c0.shape[0]))
    residual = x1 - operator @ x0
    covariance = residual @ residual.T / residual.shape[1]
    covariance = (covariance + covariance.T) * 0.5
    eigenvalues = np.abs(np.linalg.eigvals(operator))
    spectral_radius = float(eigenvalues.max())
    if spectral_radius >= 1.0:
        operator = operator * (0.999 / spectral_radius)
        spectral_radius = 0.999
    return {
        "operator": operator,
        "covariance": covariance,
        "spectral_radius": spectral_radius,
    }


def _generate_var1(
    operator: np.ndarray, covariance: np.ndarray, frames: int,
    rng: np.random.Generator, burn_in: int = 500,
) -> np.ndarray:
    channels = operator.shape[0]
    cholesky = np.linalg.cholesky(
        covariance + np.eye(channels) * 1e-12 * float(np.trace(covariance)))
    state = rng.standard_normal(channels)
    samples = np.empty((channels, frames + burn_in))
    for step in range(frames + burn_in):
        state = operator @ state + cholesky @ rng.standard_normal(channels)
        samples[:, step] = state
    return samples[:, burn_in:]


def _lag1_autocorrelation(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=1, keepdims=True)
    denominator = (centered * centered).sum(axis=1)
    return (centered[:, 1:] * centered[:, :-1]).sum(axis=1) / np.maximum(
        denominator, 1e-12)


def _fit_single_recording_basis(
    calcium_train: np.ndarray, channel_names: tuple[str, ...],
    embed_width: int, components: int, seed: int, max_iter: int,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    tderica_root = ROOT.parent / "TDE-RICA"
    if not tderica_root.is_dir():
        raise FileNotFoundError(f"TDE-RICA source is missing: {tderica_root}")
    if str(tderica_root) not in sys.path:
        sys.path.insert(0, str(tderica_root))
    from tderica import decompose

    data = np.ascontiguousarray(calcium_train.T[:, :, None])
    if not np.isfinite(data).all():
        raise ValueError("train-prefix calcium must be finite for RICA")
    _, coefficients, _ = decompose(
        data,
        dim_embed=embed_width,
        n_components=components,
        subsample=1,
        cache_dir=None,
        lambda_=0.001,
        max_iter=max_iter,
        tol=1e-6,
        whiten=False,
        random_state=seed,
    )
    coefficients = np.asarray(coefficients, dtype=np.float64)
    metadata = {
        "mode": "train_prefix_single_recording_tderica",
        "fit_frames": int(calcium_train.shape[1]),
        "embed_width_frames": int(embed_width),
        "components": int(coefficients.shape[0]),
        "channels": int(coefficients.shape[2]),
        "fit": {
            "implementation": "TDE-RICA decompose",
            "lambda": 0.001,
            "max_iter": int(max_iter),
            "random_state": int(seed),
        },
    }
    return coefficients, list(channel_names), metadata


def _run_source(
    occurrences: dict[str, np.ndarray],
    split,
    recording,
    *,
    lag_frames: int,
    embed_width: int,
    config: LadderConfig,
    history_count: int,
    control_knots: int,
    seed_offset: int,
) -> dict[str, Any]:
    lag_batches = _segment_batches(
        occurrences, split,
        dt_s=recording.dt_s,
        lag_frames=lag_frames,
        embed_width=embed_width,
        history_count=history_count,
        control_knots=control_knots,
    )
    filter_batches = _segment_batches(
        occurrences, split,
        dt_s=recording.dt_s,
        lag_frames=1,
        embed_width=embed_width,
        history_count=history_count,
        control_knots=control_knots,
    )
    result = run_model_ladder(
        lag_batches["train"], lag_batches["calibration"], lag_batches["test"],
        filter_batches["train"], filter_batches["calibration"],
        filter_batches["test"],
        config,
        seed_offset=seed_offset,
    )
    return _strip_transition_arrays(result)


def _contrast_cell(result: dict[str, Any], key: str) -> str:
    contrast = result["contrasts"].get(key)
    if contrast is None:
        return "     --    "
    nll = contrast["nll"]["mean_nats_per_transition"]
    mse = contrast["mean_error"]["mean_nats_per_transition"]
    return f"{nll:+7.2f}/{mse:+.5f}"


def main() -> None:
    args = _parse_args()
    data_root = args.data_root.resolve()
    profile_path = args.profile.resolve()
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    rows = _manifest_rows(data_root)
    if args.sample_id not in rows:
        raise SystemExit(f"{args.sample_id} is absent from {data_root}/manifest.csv")
    recording = _load_recording(data_root, rows[args.sample_id])
    frames = int(recording.calcium.shape[1])

    var1 = _fit_var1(recording.calcium)
    split = split_raw_time(
        recording.calcium, recording.stimulus, recording.trial_intervals,
        train_fraction=args.train_fraction,
        calibration_fraction=args.calibration_fraction,
        min_train_frames=int(profile["embed_width"]) + 200,
        min_calibration_frames=int(profile["embed_width"]) + 200,
        min_test_frames=int(profile["embed_width"]) + 200,
    )
    requested_lags = sorted(float(tau) for tau in args.lags_s)
    frame_lags = {
        tau: nearest_native_lag(recording.dt_s, tau)[0] for tau in requested_lags
    }
    config = LadderConfig(
        rff_features=args.rff_features,
        seed=args.seed,
        n_modes=args.n_modes,
        gmm_clusters=args.gmm_clusters,
        bootstrap_draws=args.bootstrap_draws,
        joint_rff_sensitivity=False,
        switching_em_iterations=args.em_iterations,
        switching_restarts=args.n_restarts,
    )

    real_acf = _lag1_autocorrelation(recording.calcium)
    null_draws = []
    for draw in range(args.null_seeds):
        rng = np.random.default_rng(args.seed + 7919 * (draw + 1))
        synthetic = _generate_var1(
            var1["operator"], var1["covariance"], frames, rng)
        null_draws.append(synthetic)

    output: dict[str, Any] = {
        "schema": "toyoshima_projection_memory_null_v1",
        "sample": {
            "sample_id": recording.sample_id,
            "subject": recording.subject,
            "dt_s": recording.dt_s,
            "frames": frames,
            "calcium_channels": int(recording.calcium.shape[0]),
        },
        "var1_null": {
            "definition": (
                "X_{t+1} = A X_t + eps fitted by Yule-Walker on the full raw "
                "calcium trace; Markov in X by construction"),
            "spectral_radius": var1["spectral_radius"],
            "real_lag1_autocorrelation_mean": float(real_acf.mean()),
            "null_lag1_autocorrelation_mean": [
                float(_lag1_autocorrelation(draw).mean())
                for draw in null_draws],
            "calibrated_on": "full recording (generator calibration, not inference)",
        },
        "config": {
            "widths": [int(w) for w in args.widths],
            "null_seeds": int(args.null_seeds),
            "lags_s": requested_lags,
            "rff_features": args.rff_features,
            "seed": args.seed,
            "bootstrap_draws": args.bootstrap_draws,
            "joint_rff_sensitivity": False,
        },
        "widths": {},
    }
    print(f"VAR(1) null: spectral radius {var1['spectral_radius']:.4f}; "
          f"real ACF@1 mean {real_acf.mean():.4f}; null draws "
          f"{[round(float(_lag1_autocorrelation(d).mean()), 4) for d in null_draws]}")

    for width in args.widths:
        width_key = str(int(width))
        entry: dict[str, Any] = {"basis_variants": {}}
        basis_variants: list[tuple[str, np.ndarray, list[str], dict[str, Any]]] = []
        coefficients, basis_names, basis_record = _fit_single_recording_basis(
            split.train_calcium, recording.channel_names,
            int(width), int(profile["components"]), args.seed,
            args.rica_max_iter)
        basis_variants.append(("refit_train_prefix", coefficients,
                               basis_names, basis_record))
        if int(width) == int(profile["embed_width"]):
            basis_path = (ROOT / profile["basis_mat"]).resolve()
            frozen_coefficients, frozen_names = _load_fixed_basis(basis_path)
            basis_variants.append((
                "frozen_reference", frozen_coefficients, frozen_names,
                {
                    "mode": "all_cohort_frozen_reference",
                    "path": str(basis_path),
                    "sha256": _sha256_file(basis_path),
                    "components": int(frozen_coefficients.shape[0]),
                    "embed_width_frames": int(frozen_coefficients.shape[1]),
                    "channels": int(frozen_coefficients.shape[2]),
                }))

        for variant_name, coefficients, basis_names, basis_record in basis_variants:
            shared_names, projection, projection_rank, condition, spectrum = (
                shared_basis_projection(
                    coefficients, basis_names, (recording.channel_names,)))
            variant_record = dict(basis_record)
            variant_record.update({
                "shared_channel_count": len(shared_names),
                "projection_rank": int(projection_rank),
                "projection_condition_number": (
                    float(condition) if np.isfinite(condition) else None),
            })
            if projection_rank < coefficients.shape[0]:
                entry["basis_variants"][variant_name] = {
                    "basis": variant_record,
                    "status": "projection_rank_deficient",
                }
                print(f"\n== width {width} [{variant_name}]: projection rank "
                      f"deficient; skipped")
                continue

            def project(calcium_segment: np.ndarray) -> np.ndarray:
                return project_delay_windows(
                    calcium_segment, recording.channel_names, shared_names,
                    projection, embed_width=int(width))

            sources = {
                "real": {
                    "train": project(split.train_calcium),
                    "calibration": project(split.calibration_calcium),
                    "test": project(split.test_calcium),
                },
            }
            for draw, synthetic in enumerate(null_draws):
                sources[f"null{draw}"] = {
                    "train": project(
                        synthetic[:, :split.calibration_boundary_frame]),
                    "calibration": project(synthetic[
                        :, split.calibration_boundary_frame:split.boundary_frame]),
                    "test": project(synthetic[:, split.boundary_frame:]),
                }

            print(f"\n== width {width} [{variant_name}]: "
                  f"shared channels {len(shared_names)}, rank {projection_rank}")
            variant_entry: dict[str, Any] = {
                "basis": variant_record,
                "sources": {},
            }
            for source_name, occurrences in sources.items():
                variant_entry["sources"][source_name] = {}
                for tau in requested_lags:
                    lag_frames, actual_tau = nearest_native_lag(
                        recording.dt_s, tau)
                    result = _run_source(
                        occurrences, split, recording,
                        lag_frames=lag_frames,
                        embed_width=int(width),
                        config=config,
                        history_count=args.history_count,
                        control_knots=args.control_knots,
                        seed_offset=int(round(tau * 100)),
                    )
                    result["requested_tau_s"] = float(tau)
                    result["lag_frames"] = int(lag_frames)
                    result["actual_tau_s"] = float(actual_tau)
                    variant_entry["sources"][source_name][f"{tau:g}"] = result
                    cells = "  ".join(
                        f"{key}={_contrast_cell(result, key)}"
                        for key in KEY_CONTRASTS)
                    print(f"   {source_name:6s} tau={tau:g}s  {cells}")
            entry["basis_variants"][variant_name] = variant_entry
        output["widths"][width_key] = entry

    output["note"] = (
        "Real vs null share the basis, split, stimulus control path and "
        "scoring protocol at each width; a positive null history gain means "
        "the delay compression alone can produce history dependence, so the "
        "real gain does not by itself require extra biological memory."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, default=str)
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
