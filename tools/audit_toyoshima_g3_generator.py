#!/usr/bin/env python3
"""Audit frozen Toyoshima G3 M2 generator fields on train/calibration only."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from brain_moe_pinn.diagnostics.toyoshima_g3_generator import (
    fit_train_support,
    mahalanobis_distance,
    select_matched_starts,
    simulate_original_stochastic_free_run,
    simulate_refinement_level,
    teacher_forced_diagnostics,
)
from brain_moe_pinn.diagnostics.toyoshima_spectral_kda import (
    batch_from_segment,
    load_npz,
    sha256_file,
    verify_protocol,
    write_json,
    _noise_at_level,
)
from brain_moe_pinn.tools.eval_toyoshima_spectral_kda import _load_frozen_model

MODEL = "M2_nonlinear_kda"
REFINEMENT_LEVELS = (1, 2, 4, 8, 16, 32)
REFERENCE_STEPS = 32
PATH_COUNT = 4
REQUESTED_ROLLOUT_STEPS = 10
RUN_SEED_OFFSET = 30011


def _load_segment(path: Path, expected_hash: str, split: str) -> dict[str, np.ndarray]:
    if not path.is_file() or sha256_file(path) != expected_hash:
        raise ValueError(f"{split} projected-data hash mismatch: {path}")
    segment = load_npz(path)
    required = {
        "z", "stimulus", "trial_intervals", "dt_s", "embed_width_frames",
        "raw_start_frame", "raw_end_frame",
    }
    if set(segment) != required:
        raise ValueError(f"{split} NPZ has unexpected content")
    z = np.asarray(segment["z"], dtype=np.float64)
    stimulus = np.asarray(segment["stimulus"], dtype=np.float64)
    intervals = np.asarray(segment["trial_intervals"], dtype=np.int64)
    if (z.ndim != 2 or z.shape[1] != 14 or not np.isfinite(z).all()
            or stimulus.ndim != 1 or not np.isfinite(stimulus).all()
            or intervals.ndim != 2 or intervals.shape[1] != 2):
        raise ValueError(f"{split} NPZ has invalid projected occurrence arrays")
    return segment


def _support_json(support: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "state_space": "14D projected TDE-RICA current state",
        "threshold_method": "in-sample training Mahalanobis q99",
        "quantile": float(support["quantile"]),
        "threshold": float(support["threshold"]),
        "center": np.asarray(support["center"]).tolist(),
        "regularized_covariance": np.asarray(support["covariance"]).tolist(),
        "regularizer": float(support["regularizer"]),
        "sample_count_by_horizon": dict(support["sample_count_by_horizon"]),
        "training_distance_summary_by_horizon": dict(
            support["distance_summary_by_horizon"]),
    }



def _support_exit_fraction(states: np.ndarray, support: Mapping[str, Any]) -> float:
    distances = mahalanobis_distance(
        states, support["center"], support["inverse_covariance"])
    return float(np.mean(distances > float(support["threshold"])))

def _per_macro_step_summary(per_step: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[Mapping[str, Any]]] = {}
    for row in per_step:
        grouped.setdefault(int(row["macro_step"]), []).append(row)
    metric_names = (
        "state_norm",
        "generator_drift_norm",
        "train_support_mahalanobis",
        "predicted_diffusion_trace",
        "predicted_diffusion_max_eigenvalue",
        "used_diffusion_trace",
        "used_diffusion_max_eigenvalue",
    )
    result = []
    for macro_step, rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "macro_step": macro_step,
            "elapsed_time_s": float(rows[-1]["elapsed_time_s"]),
            "substep_count": len(rows),
            "substep_range": [
                int(min(row["substep"] for row in rows)),
                int(max(row["substep"] for row in rows)),
            ],
        }
        for metric in metric_names:
            values = [row[metric] for row in rows]
            means = [value["mean"] for value in values if value["mean"] is not None]
            p95s = [value["p95"] for value in values if value["p95"] is not None]
            maxima = [value["max"] for value in values if value["max"] is not None]
            summary[metric] = {
                "mean_over_internal_steps": (
                    float(np.mean(means)) if means else None),
                "max_internal_step_p95": float(np.max(p95s)) if p95s else None,
                "max": float(np.max(maxima)) if maxima else None,
                "nonfinite_count": int(sum(
                    int(value["nonfinite_count"]) for value in values)),
            }
        summary["max_support_exit_count"] = max(
            int(row["support_exit_count"]) for row in rows)
        summary["max_support_exit_fraction"] = max(
            float(row["support_exit_fraction"]) for row in rows)
        summary["cumulative_first_support_exit_fraction"] = float(
            rows[-1]["first_support_exit_fraction_by_this_step"])
        result.append(summary)
    return result


def _run_split(
    *,
    model: Any,
    segment: Mapping[str, np.ndarray],
    batch: Any,
    horizon_s: float,
    support: Mapping[str, Any],
    fixed_diffusion_rate: np.ndarray,
    split: str,
    seed: int,
) -> dict[str, Any]:
    selected = select_matched_starts(
        segment, batch, requested_rollout_steps=REQUESTED_ROLLOUT_STEPS)
    result: dict[str, Any] = {
        "status": selected["status"],
        "horizon_s": float(horizon_s),
        "lag_frames": int(batch.lag_frames),
        "teacher_forced": teacher_forced_diagnostics(model, batch, support),
        "teacher_forced_support_exceedance_fraction": _support_exit_fraction(
            batch.current, support),
        "matched_start_selection": {
            key: value for key, value in selected.items() if key != "control_paths"
        },
    }
    if selected["status"] != "scored":
        return result

    start_records = selected["start_records"]
    controls = np.asarray(selected["control_paths"], dtype=np.float64)
    initial = np.asarray(segment["z"], dtype=np.float64)[
        [int(record["start_occurrence_index"]) for record in start_records]]
    rollout_steps = int(selected["rollout_steps"])
    run_seed = int(seed) + RUN_SEED_OFFSET + (0 if split == "train" else 100000)
    base_noise = np.random.default_rng(run_seed).standard_normal((
        rollout_steps, len(initial), PATH_COUNT, REFERENCE_STEPS, model.dimension))
    noise_by_macro = [
        _noise_at_level(base_noise[step], 1, horizon_s, kda=True).reshape(
            len(initial) * PATH_COUNT, model.dimension)
        for step in range(rollout_steps)
    ]
    original, original_terminal = simulate_original_stochastic_free_run(
        model, initial, controls, horizon_s, PATH_COUNT, support,
        noise_by_macro, start_records)

    refinements: dict[str, dict[str, Any]] = {
        "deterministic": {},
        "state_dependent_diffusion": {},
        "state_dependent_diffusion_uncalibrated": {},
        "fixed_train_diffusion": {},
    }
    terminal_by_mode: dict[str, dict[str, np.ndarray]] = {
        mode: {} for mode in refinements
    }
    m1_match: dict[str, Any] | None = None
    for level in REFINEMENT_LEVELS:
        for mode in refinements:
            level_key = str(level)
            refinement_report, terminal = simulate_refinement_level(
                model, initial, controls, horizon_s, PATH_COUNT, support,
                fixed_diffusion_rate, base_noise, level, mode, start_records)
            refinement_report["per_macro_step_summary"] = _per_macro_step_summary(
                refinement_report.pop("per_step"))
            refinements[mode][level_key] = refinement_report
            terminal_by_mode[mode][level_key] = terminal
            if mode == "state_dependent_diffusion" and level == 1:
                max_abs_error = float(np.max(np.abs(terminal - original_terminal)))
                scale = max(1.0, float(np.max(np.abs(original_terminal))))
                tolerance = 1e-10 * scale
                m1_match = {
                    "max_abs_error": max_abs_error,
                    "absolute_tolerance": tolerance,
                    "passed": bool(max_abs_error <= tolerance),
                }
    if m1_match is None or not m1_match["passed"]:
        raise AssertionError("existing model.draw and refined M=1 KDA paths diverged")
    for mode in refinements:
        reference = terminal_by_mode[mode]["32"]
        for level in REFINEMENT_LEVELS:
            difference = terminal_by_mode[mode][str(level)] - reference
            path_l2 = np.linalg.norm(difference, axis=-1).reshape(-1)
            refinements[mode][str(level)]["endpoint_error_vs_M32"] = {
                "rms_state_error": float(np.sqrt(np.mean(difference ** 2))),
                "mean_path_l2": float(np.mean(path_l2)),
                "p95_path_l2": float(np.quantile(path_l2, 0.95)),
                "max_path_l2": float(np.max(path_l2)),
                "reference_role": "finest tested step; not a ground-truth generator",
            }

    result.update({
        "status": "scored",
        "free_run": {
            "path_count_per_start": PATH_COUNT,
            "random_seed": run_seed,
            "matched_start_occurrence_indices": [
                int(record["start_occurrence_index"]) for record in start_records],
            "matched_control_paths_shared_by_all_variants": True,
            "original_stochastic_free_run": original,
            "integration_refinement": {
                "levels": list(REFINEMENT_LEVELS),
                "common_random_numbers_reference_steps": REFERENCE_STEPS,
                "generator_horizon_context_held_at_native_macro_horizon": True,
                "refinement_step_reporting": (
                    "per-substep generator fields are aggregated within each native "
                    "macro step; first support-exit indices remain integration substeps"),
                "finite_h_interpretation": (
                    "refinement changes integration step only; the finite-h model's "
                    "effective generator remains conditioned on its native macro horizon"),
                "fixed_train_diffusion_definition": (
                    "uncalibrated equal-horizon-weighted mean of model diffusion "
                    "rates over training transitions only; calibration data do not set D"),
                "uncalibrated_state_dependent_definition": (
                    "same fitted diffusion field with apply_calibration=False; separates "
                    "the frozen global calibration scale from state dependence"),
                "endpoint_convergence_reference": (
                    "M=32 terminal paths; numerical reference only, not a ground-truth "
                    "generator or proof of model adequacy"),
                "original_model_draw_matches_state_dependent_M1": m1_match,
                "modes": refinements,
            },
        },
    })
    return result


def run_audit(protocol_path: Path, output_path: Path, *, overwrite: bool = False) -> dict[str, Any]:
    protocol_path = Path(protocol_path).resolve()
    run_dir = protocol_path.parent
    output_path = Path(output_path).resolve()
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"audit output exists: {output_path}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol_sha = verify_protocol(protocol)
    if protocol.get("gate_status") != "passed":
        raise ValueError("G3 protocol gate is not passed")
    manifest_path = run_dir / "models" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("protocol_sha256") != protocol_sha:
        raise ValueError("model manifest protocol hash differs from frozen protocol")
    if manifest.get("training_uses_test_data") is not False:
        raise ValueError("model manifest does not attest train/calibration-only fitting")
    if len(manifest.get("models", [])) != int(manifest.get("checkpoint_count", -1)):
        raise ValueError("model manifest checkpoint count differs from its entries")

    sample_ids = [str(value) for value in protocol["cohort"]["sample_ids"]]
    horizons = [float(value) for value in protocol["horizons_s"]]
    seeds = [int(value) for value in protocol["seeds"]]
    finite_entries: dict[tuple[str, int, float], Mapping[str, Any]] = {}
    shared_entries: dict[tuple[str, int], Mapping[str, Any]] = {}
    m2_entries = [entry for entry in manifest["models"]
                  if entry.get("model") == MODEL]
    for entry in m2_entries:
        if entry.get("benchmark") == "finite_h" and entry.get("fit_mode") == "finite_h":
            finite_entries[(str(entry["sample_id"]), int(entry["seed"]),
                            float(entry["requested_horizon_s"]))] = entry
        elif (entry.get("benchmark") == "shared_generator"
              and entry.get("fit_mode") == "shared_generator"):
            shared_entries[(str(entry["sample_id"]), int(entry["seed"]))] = entry
    expected_finite = {
        (sample, seed, horizon) for sample in sample_ids for seed in seeds
        for horizon in horizons
    }
    expected_shared = {(sample, seed) for sample in sample_ids for seed in seeds}
    if (set(finite_entries) != expected_finite
            or set(shared_entries) != expected_shared
            or len(m2_entries) != len(expected_finite) + len(expected_shared)):
        raise ValueError("M2 finite-h/shared-generator checkpoint grids are incomplete")

    data: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for sample_id in sample_ids:
        data[sample_id] = {}
        for split in ("train", "calibration"):
            path = run_dir / protocol["data"][f"{split}_files"][sample_id]
            expected_hash = protocol["data"]["sha256"][split][sample_id]
            data[sample_id][split] = _load_segment(path, expected_hash, split)

    history_count = int(protocol["split"]["history_count"])
    control_knots = int(protocol["split"]["control_knots"])
    report: dict[str, Any] = {
        "schema": "toyoshima_g3_generator_pathology_audit_v1",
        "protocol_sha256": protocol_sha,
        "scope": {
            "checkpoint_fitting": False,
            "test_arrays_loaded": False,
            "raw_calcium_or_basis_loaded": False,
            "loaded_splits": ["train", "calibration"],
            "models": [MODEL],
            "benchmarks": ["finite_h", "shared_generator"],
            "random_feature_seed_grid_preserved": seeds,
            "refinement_levels": list(REFINEMENT_LEVELS),
            "path_count_per_start": PATH_COUNT,
            "requested_max_rollout_steps": REQUESTED_ROLLOUT_STEPS,
        },
        "subjects": {},
    }

    for sample_id in sample_ids:
        train_batches: dict[str, Any] = {}
        calibration_batches: dict[str, Any] = {}
        train_segment = data[sample_id]["train"]
        calibration_segment = data[sample_id]["calibration"]
        for requested_horizon in horizons:
            lag = int(protocol["native_lags"][sample_id][str(requested_horizon)][
                "native_lag_frames"])
            key = str(requested_horizon)
            train_batches[key] = batch_from_segment(
                train_segment, lag_frames=lag, history_count=history_count,
                control_knots=control_knots)
            calibration_batches[key] = batch_from_segment(
                calibration_segment, lag_frames=lag, history_count=history_count,
                control_knots=control_knots)

        subject_report: dict[str, Any] = {
            "train_data_sha256": protocol["data"]["sha256"]["train"][sample_id],
            "calibration_data_sha256": protocol["data"]["sha256"]["calibration"][sample_id],
            "fit_modes": {"finite_h": [], "shared_generator": []},
        }
        report["subjects"][sample_id] = subject_report
        for seed in seeds:
            for benchmark in ("finite_h", "shared_generator"):
                if benchmark == "finite_h":
                    configurations = [
                        (horizon, finite_entries[(sample_id, seed, horizon)])
                        for horizon in horizons
                    ]
                else:
                    entry = shared_entries[(sample_id, seed)]
                    configurations = [(horizon, entry) for horizon in horizons]
                for requested_horizon, entry in configurations:
                    model, metadata = _load_frozen_model(
                        run_dir, entry, protocol_sha, benchmark=benchmark,
                        fit_mode=benchmark)
                    participating_horizons = (
                        [str(horizon) for horizon in horizons]
                        if benchmark == "shared_generator"
                        else [str(requested_horizon)]
                    )
                    support = fit_train_support({
                        key: train_batches[key].current for key in participating_horizons
                    })
                    train_rate_means = [
                        np.mean(model.predict(
                            train_batches[key], apply_calibration=False)[
                                "diffusion_rate"], axis=0)
                        for key in participating_horizons
                    ]
                    fixed_diffusion_rate = np.mean(train_rate_means, axis=0)
                    run_report: dict[str, Any] = {
                        "benchmark": benchmark,
                        "fit_mode": benchmark,
                        "requested_horizon_s": float(requested_horizon),
                        "seed": seed,
                        "checkpoint": str(entry["checkpoint"]),
                        "checkpoint_sha256": str(entry["checkpoint_sha256"]),
                        "metadata_sha256": str(entry["metadata_sha256"]),
                        "calibration_metadata": metadata.get("calibration", {}),
                        "frozen_model_calibration_scale": float(model.calibration_scale),
                        "fixed_diffusion_calibration_applied": False,
                        "fixed_train_diffusion_rate": fixed_diffusion_rate.tolist(),
                        "fixed_diffusion_source": (
                            "uncalibrated train-transition predictions only; equal "
                            "horizon weights; calibration data do not set fixed D"),
                        "fixed_diffusion_source_horizons_s": [
                            float(key) for key in participating_horizons
                        ],
                        "train_support": _support_json(support),
                        "splits": {},
                    }
                    subject_report["fit_modes"][benchmark].append(run_report)
                    for split, segment, batches in (
                        ("train", train_segment, train_batches),
                        ("calibration", calibration_segment, calibration_batches),
                    ):
                        batch = batches[str(requested_horizon)]
                        horizon_s = float(np.mean(batch.tau_s))
                        run_report["splits"][split] = _run_split(
                            model=model,
                            segment=segment,
                            batch=batch,
                            horizon_s=horizon_s,
                            support=support,
                            fixed_diffusion_rate=fixed_diffusion_rate,
                            split=split,
                            seed=seed,
                        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report["output"] = str(output_path)
    write_json(output_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol", type=Path,
        default=ROOT / "results/blocker_b/g3/protocol.json")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results/blocker_b/g3_d/generator_pathology_audit.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    report = run_audit(args.protocol, args.output, overwrite=args.overwrite)
    print(json.dumps({
        "status": "audited",
        "output": report["output"],
        "subject_count": len(report["subjects"]),
        "fit_mode_runs": sum(
            len(values) for subject in report["subjects"].values()
            for values in subject["fit_modes"].values()),
        "test_arrays_loaded": report["scope"]["test_arrays_loaded"],
    }, indent=2))


if __name__ == "__main__":
    main()
