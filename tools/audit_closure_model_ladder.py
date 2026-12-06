#!/usr/bin/env python3
"""Run the conditional-transition model ladder on one Toyoshima recording.

Within a single manifest recording, raw frames are split at stimulus-trial
edges into train / calibration / test segments *before* any 300-frame delay
window is built.  All models (M0-M4 ladder and the Q0/QH/QS/QHS factorial)
are scored with teacher-forced conditional NLL of the same held-out tau-step
transitions; the causal mode filter of the switching model is fitted on
one-step train transitions and never reads future observations.

Analysis-only: nothing here touches MAGI training, checkpoints, or SDE paths.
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

from audit_toyoshima_transfer import (  # noqa: E402
    _fit_train_only_basis,
    _load_recording,
    _manifest_rows,
    _sha256_file,
    _source_file_provenance,
)
from closure_model_ladder import (  # noqa: E402
    LadderConfig,
    run_model_ladder,
    salt_phase_features,
)
from tderica_free_run import _load_fixed_basis  # noqa: E402
from toyoshima_transfer import (  # noqa: E402
    make_transition_batch,
    nearest_native_lag,
    project_delay_windows,
    shared_basis_projection,
    split_raw_time,
)

MODEL_ORDER = (
    "M0_affine_ar",
    "M0H_affine_history",
    "M1_state_dependent_diffusion",
    "M2_history_conditional_gmm",
    "M3_causal_rslds",
    "M4_switching_state_dependent_diffusion",
    "Q0_state",
    "QH_state_history",
    "QS_state_modes",
    "QHS_state_modes_history",
    "QP_state_phase",
    "QPH_state_phase_history",
    "QP_state_phase_time",
    "QPH_state_phase_time_history",
)
CONTRAST_ORDER = (
    "delta_history",
    "delta_history_affine",
    "delta_modes",
    "delta_history_given_modes",
    "delta_modes_given_history",
    "delta_phase",
    "delta_history_given_phase",
    "delta_phase_given_history",
    "delta_phase_time",
    "delta_history_given_phase_time",
    "delta_phase_time_given_history",
    "delta_switching_vs_affine",
    "delta_diffusion",
    "delta_switching_diffusion",
)


def _parse_args() -> argparse.Namespace:
    profile_default = ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="ladder directory containing manifest.csv")
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--profile", type=Path, default=profile_default)
    parser.add_argument("--basis", type=Path, default=None,
                        help="override the profile basis MAT/NPZ path")
    parser.add_argument("--lags-s", type=float, nargs="+",
                        default=[2.0, 5.0, 10.0])
    parser.add_argument("--train-fraction", type=float, default=0.60)
    parser.add_argument("--calibration-fraction", type=float, default=0.20)
    parser.add_argument("--history-count", type=int, default=3)
    parser.add_argument("--control-knots", type=int, default=5)
    parser.add_argument("--rff-features", type=int, default=64)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--shrinkage", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-modes", type=int, default=4)
    parser.add_argument("--gmm-clusters", type=int, default=6)
    parser.add_argument("--stickiness", type=float, default=20.0)
    parser.add_argument("--em-iterations", type=int, default=12)
    parser.add_argument("--n-restarts", type=int, default=4)
    parser.add_argument("--bootstrap-draws", type=int, default=250)
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="RFF/EM seeds; the first seed carries full "
                             "per-transition detail, the rest are summaries")
    parser.add_argument("--basis-mode",
                        choices=("reference", "train-only-non-target"),
                        default="reference",
                        help="reference: frozen all-cohort basis; "
                             "train-only-non-target: TDE-RICA fitted on the "
                             "other recordings' training prefixes")
    parser.add_argument("--no-phase-control", action="store_true",
                        help="skip the salt-phase/elapsed-time conditioner")
    parser.add_argument("--no-joint-sensitivity", action="store_true",
                        help="skip the bandwidth-confounded joint-RFF check")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _segment_batches(
    occurrences: dict[str, np.ndarray],
    split,
    *,
    dt_s: float,
    lag_frames: int,
    embed_width: int,
    history_count: int,
    control_knots: int,
):
    batches = {}
    for name, stimulus, trials, offset in (
        ("train", split.train_stimulus, split.train_trials, 0),
        ("calibration", split.calibration_stimulus, split.calibration_trials,
         split.calibration_boundary_frame),
        ("test", split.test_stimulus, split.test_trials, split.boundary_frame),
    ):
        batches[name] = make_transition_batch(
            occurrences[name],
            stimulus,
            trials,
            dt_s=dt_s,
            lag_frames=lag_frames,
            embed_width=embed_width,
            history_count=history_count,
            control_knots=control_knots,
            raw_frame_offset=offset,
            recording_id=0,
        )
    return batches


def _summary_row(summary: dict[str, Any]) -> str:
    mean = summary["mean_nats_per_transition"]
    per_dim = summary["mean_nats_per_projected_dimension"]
    return f"{mean:+9.4f}  {per_dim:+8.4f}"


def main() -> None:
    args = _parse_args()
    seeds = [int(seed) for seed in (args.seeds or [args.seed])]
    data_root = args.data_root.resolve()
    profile_path = args.profile.resolve()
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    rows = _manifest_rows(data_root)
    if args.sample_id not in rows:
        raise SystemExit(f"{args.sample_id} is absent from {data_root}/manifest.csv")
    recording = _load_recording(data_root, rows[args.sample_id])

    embed_width = int(profile["embed_width"])
    requested_lags = sorted(float(tau) for tau in args.lags_s)
    frame_lags = {
        tau: nearest_native_lag(recording.dt_s, tau)[0] for tau in requested_lags
    }
    minimum_frames = int(
        embed_width + max(args.rff_features, args.gmm_clusters) * 2
        + 4 * max(frame_lags.values()))

    if args.basis_mode == "reference":
        basis_path = (
            args.basis.resolve() if args.basis
            else (ROOT / profile["basis_mat"]).resolve()
        )
        coefficients, basis_names = _load_fixed_basis(basis_path)
        basis_record = {
            "mode": "all_cohort_frozen_reference",
            "path": str(basis_path),
            "sha256": _sha256_file(basis_path),
            "components": int(coefficients.shape[0]),
            "embed_width_frames": embed_width,
            "basis_channels": int(coefficients.shape[2]),
            "descriptive_only": True,
            "note": (
                "The frozen Toyoshima basis was fitted on the all-24 cohort, "
                "including this recording; projections are descriptive, not "
                "leakage-free representation generalization."
            ),
        }
    else:
        basis_spec = _fit_train_only_basis(
            data_root, rows, profile,
            excluded_subjects={recording.subject},
            train_fraction=args.train_fraction,
            calibration_fraction=args.calibration_fraction,
            minimum_frames=minimum_frames,
            seed=seeds[0],
        )
        coefficients = np.asarray(basis_spec["coefficients"], dtype=np.float64)
        basis_names = list(basis_spec["names"])
        basis_record = dict(basis_spec["metadata"])
        basis_record["descriptive_only"] = False
    if coefficients.shape[:2] != (
            int(profile["components"]), int(profile["embed_width"])):
        raise SystemExit("loaded basis shape differs from the Toyoshima profile")
    if coefficients.shape[2] != len(basis_names):
        raise SystemExit("basis coefficient channels differ from channel names")

    shared_names, projection, projection_rank, condition, spectrum = (
        shared_basis_projection(
            coefficients, basis_names, (recording.channel_names,)))
    projection_record = {
        "shared_channel_names": list(shared_names),
        "shared_channel_count": len(shared_names),
        "rank": int(projection_rank),
        "condition_number": float(condition) if np.isfinite(condition) else None,
        "spectrum": spectrum,
    }

    split = split_raw_time(
        recording.calcium,
        recording.stimulus,
        recording.trial_intervals,
        train_fraction=args.train_fraction,
        calibration_fraction=args.calibration_fraction,
        min_train_frames=minimum_frames,
        min_calibration_frames=minimum_frames,
        min_test_frames=minimum_frames,
    )

    conditioners = None
    if not args.no_phase_control:
        total_frames = float(recording.calcium.shape[1])

        def phase_only(batch):
            return salt_phase_features(
                recording.row, batch.start_frame_indices, total_frames)[0]

        def phase_time(batch):
            return salt_phase_features(
                recording.row, batch.start_frame_indices, total_frames)[1]

        conditioners = {"phase": phase_only, "phase_time": phase_time}

    output: dict[str, Any] = {
        "schema": "toyoshima_closure_model_ladder_v2",
        "sample": {
            "sample_id": recording.sample_id,
            "subject": recording.subject,
            "dt_s": recording.dt_s,
            "frames": int(recording.calcium.shape[1]),
            "calcium_channels": int(recording.calcium.shape[0]),
            "source_files": _source_file_provenance(
                recording.row, data_root),
        },
        "basis": basis_record,
        "projection": projection_record,
        "normalization_mode": "frozen_preprocessed",
        "seeds": seeds,
        "phase_control": {
            "enabled": conditioners is not None,
            "variants": (
                None if conditioners is None else sorted(conditioners)),
            "features": (
                "phase: sin/cos of the salt-stimulus phase (periodic, "
                "extrapolable); phase_time: the same plus the elapsed-frame "
                "fraction (known at prediction time but trend-shaped, so it "
                "does not extrapolate across a chronological split); phase "
                "from the manifest stimulus_first_frame/period"
                if conditioners is not None else None),
        },
        "limits": [
            "Teacher-forced finite-lag conditional NLL, not free runs.",
            "Multi-step switching predictions use a GPB1 moment-matched "
            "collapse (deterministic approximation of the switching mixture).",
            "Q-family gains use a nested design: a fixed RFF state basis with "
            "history/mode/phase conditioners entering linearly (mode "
            "interactions included); the joint-RFF block is a "
            "bandwidth-confounded check.",
            "The phase/time conditioner absorbs slow non-stationarity; a "
            "history gain that survives it is not a stimulus-phase artifact.",
        ],
    }
    if projection_rank < coefficients.shape[0]:
        output["status"] = "projection_rank_deficient"
        output["lags"] = {}
        _write(output, args.output)
        print("projection rank deficient; nothing scored", file=sys.stderr)
        return

    occurrences = {
        "train": project_delay_windows(
            split.train_calcium, recording.channel_names, shared_names,
            projection, embed_width=embed_width),
        "calibration": project_delay_windows(
            split.calibration_calcium, recording.channel_names, shared_names,
            projection, embed_width=embed_width),
        "test": project_delay_windows(
            split.test_calcium, recording.channel_names, shared_names,
            projection, embed_width=embed_width),
    }
    output["split"] = {
        "train_frames": int(split.train_calcium.shape[1]),
        "calibration_frames": int(split.calibration_calcium.shape[1]),
        "test_frames": int(split.test_calcium.shape[1]),
        "calibration_boundary_frame": int(split.calibration_boundary_frame),
        "test_boundary_frame": int(split.boundary_frame),
        "requested_train_fraction": float(args.train_fraction),
        "requested_calibration_fraction": float(args.calibration_fraction),
        "realized_fraction": float(split.realized_fraction),
        "train_trials": len(split.train_trials),
        "calibration_trials": len(split.calibration_trials),
        "test_trials": len(split.test_trials),
    }

    lag_results: dict[str, Any] = {}
    for tau in requested_lags:
        lag_frames, actual_tau = nearest_native_lag(recording.dt_s, tau)
        lag_batches = _segment_batches(
            occurrences, split,
            dt_s=recording.dt_s,
            lag_frames=lag_frames,
            embed_width=embed_width,
            history_count=args.history_count,
            control_knots=args.control_knots,
        )
        filter_batches = _segment_batches(
            occurrences, split,
            dt_s=recording.dt_s,
            lag_frames=1,
            embed_width=embed_width,
            history_count=args.history_count,
            control_knots=args.control_knots,
        )
        primary: dict[str, Any] | None = None
        seed_runs: dict[str, Any] = {}
        for index, seed in enumerate(seeds):
            config = LadderConfig(
                rff_features=args.rff_features,
                ridge=args.ridge,
                shrinkage=args.shrinkage,
                seed=seed,
                n_modes=args.n_modes,
                gmm_clusters=args.gmm_clusters,
                stickiness=args.stickiness,
                bootstrap_draws=args.bootstrap_draws,
                joint_rff_sensitivity=not args.no_joint_sensitivity,
                switching_em_iterations=args.em_iterations,
                switching_restarts=args.n_restarts,
            )
            result = run_model_ladder(
                lag_batches["train"],
                lag_batches["calibration"],
                lag_batches["test"],
                filter_batches["train"],
                filter_batches["calibration"],
                filter_batches["test"],
                config,
                seed_offset=int(round(tau * 100)),
                extra_conditioner=conditioners,
            )
            result["requested_tau_s"] = float(tau)
            result["lag_frames"] = int(lag_frames)
            result["actual_tau_s"] = float(actual_tau)
            result["segment_occurrence_counts"] = {
                name: int(len(values)) for name, values in occurrences.items()
            }
            seed_runs[str(seed)] = _strip_transition_arrays(result)
            if index == 0:
                primary = result
        assert primary is not None
        if len(seeds) > 1:
            primary["seed_runs"] = seed_runs
        lag_results[f"{tau:g}"] = primary

        print(f"\n== tau = {tau:g}s (lag {lag_frames} frames, "
              f"actual {actual_tau:.4f}s); test transitions "
              f"{primary['test_transition_count']} ==")
        print(f"{'model':40s} {'NLL/tr':>9s}  {'per-dim':>8s}  {'MSE':>9s}")
        available_models = set(primary["models"])
        ordered_models = [name for name in MODEL_ORDER if name in available_models]
        ordered_models += sorted(available_models - set(MODEL_ORDER))
        for name in ordered_models:
            entry = primary["models"][name]["summary"]
            mse = entry.get("mean_squared_error", {}).get(
                "mean_nats_per_transition")
            mse_text = "   --   " if mse is None else f"{mse:9.5f}"
            print(f"{name:40s} {_summary_row(entry)}  {mse_text}")
        print("gains (positive = right model better):")
        available_contrasts = set(primary["contrasts"])
        ordered_contrasts = [name for name in CONTRAST_ORDER
                             if name in available_contrasts]
        ordered_contrasts += sorted(available_contrasts - set(CONTRAST_ORDER))
        for name in ordered_contrasts:
            contrast = primary["contrasts"][name]
            nll = contrast["nll"]
            interval = nll[
                "trial_block_bootstrap_95pct_ci_nats_per_transition"]
            formatted = (
                "" if interval is None
                else f"  95% CI [{interval[0]:+.4f}, {interval[1]:+.4f}]")
            mean_error = contrast.get("mean_error")
            mse_text = (
                "" if mean_error is None
                else f"  MSE {mean_error['mean_nats_per_transition']:+.5f}")
            print(f"{name:40s} "
                  f"{nll['mean_nats_per_transition']:+9.4f}{formatted}{mse_text}")
        if len(seeds) > 1:
            print("seed sensitivity (NLL gain per seed):")
            header = f"{'contrast':40s}" + "".join(
                f" {str(seed):>10s}" for seed in seeds)
            print(header)
            for name in ordered_contrasts:
                cells = "".join(
                    f" {seed_runs[str(seed)]['contrasts'][name]['nll']['mean_nats_per_transition']:+10.4f}"
                    for seed in seeds)
                print(f"{name:40s}{cells}")

    output["lags"] = lag_results
    _write(output, args.output)


def _strip_transition_arrays(result: dict[str, Any]) -> dict[str, Any]:
    """Drop per-transition arrays for secondary seed runs (size control)."""
    stripped = {key: value for key, value in result.items() if key != "models"}
    stripped["models"] = {
        name: {"summary": entry["summary"]}
        for name, entry in result["models"].items()
    }
    return stripped


def _write(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, default=str)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
