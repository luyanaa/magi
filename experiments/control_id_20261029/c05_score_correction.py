"""C05 round3: correct secondary normalization without new data or fitting.

Round2 is immutable. Reconstruct predictions from its saved coefficient estimates,
reproduce its actual noisy-reference normalization, and report the originally
promised clean conditional-mean normalization. This is a technical erratum, not
an independent scientific replication or real cross-animal dynamics result.
"""
from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from experiment_io import BASE, load_registration, read_experiment, save_experiment, sha256_file

_MODES = ("common_map", "naive_local_pooling", "given_map_alignment")
_OLD_NAMES = (
    "common_permutation",
    "independent_permutations_naive_pooling",
    "independent_permutations_given_map_alignment",
)


def _check_sources(registration: dict[str, Any]) -> dict[str, str]:
    expected = registration["settings"]["source_sha256"]
    actual = {name: sha256_file(BASE / name) for name in expected}
    if actual != expected:
        raise ValueError("frozen C05 round2 source or evidence changed")
    return actual


def _capture_evidence(registration: dict[str, Any]) -> dict[str, np.ndarray]:
    _check_sources(registration)
    report, original = read_experiment("C05", 2)
    metrics = report["metrics"]["synthetic_identity_transfer"]
    settings = registration["settings"]
    start = int(settings["train_subjects"])
    stop = start + int(settings["test_subjects"])
    # Copy only heldout evidence so the new record does not duplicate training data.
    arrays = {
        "seeds": original["seeds"].copy(),
        "local_actions": original["local_action_indices"][:, :, start:stop].copy(),
        "clean_means": original["conditional_mean_local_outputs"][:, :, start:stop].copy(),
        "observations": original["observed_local_outputs"][:, :, start:stop].copy(),
        "input_maps": original["input_maps"][:, :, start:stop].copy(),
        "output_maps": original["output_maps"][:, :, start:stop].copy(),
        "provided_input_maps": original["provided_input_maps_missing_condition"][:, start:stop].copy(),
        "provided_output_maps": original["provided_output_maps_missing_condition"][:, start:stop].copy(),
        "frozen_pooled_coefficients": np.asarray(
            metrics["pooled_operator_estimates_input_by_output_by_seed_condition"], dtype=np.float64
        ),
        "frozen_aligned_coefficients": np.asarray(
            metrics["aligned_physical_operator_estimates_input_by_output_by_seed"], dtype=np.float64
        ),
        "original_primary_scores": np.stack([
            np.asarray(metrics["held_out_noiseless_mean_nrmse_by_seed_and_condition"][name])
            for name in _OLD_NAMES
        ], axis=1),
        "legacy_secondary_scores": np.stack([
            np.asarray(metrics["held_out_noisy_observed_nrmse_by_seed_and_condition"][name])
            for name in _OLD_NAMES
        ], axis=1),
        "legacy_missing_secondary_scores": np.asarray(
            metrics["missing_map_condition"]["scored_subject_noisy_observed_nrmse_by_seed"],
            dtype=np.float64,
        ),
    }
    return arrays


def _score(prediction: np.ndarray, clean: np.ndarray, observed: np.ndarray) -> dict[str, float]:
    clean_scale = float(np.sqrt(np.mean((clean - clean.mean(axis=0)) ** 2)))
    noisy_scale = float(np.sqrt(np.mean((observed - observed.mean(axis=0)) ** 2)))
    if not np.isfinite(clean_scale) or not np.isfinite(noisy_scale) or min(clean_scale, noisy_scale) <= 0:
        raise ValueError("invalid clean or noisy reference normalization")
    clean_rmse = float(np.sqrt(np.mean((prediction - clean) ** 2)))
    observed_rmse = float(np.sqrt(np.mean((prediction - observed) ** 2)))
    return {
        "clean_centered_rms": clean_scale,
        "noisy_centered_rms": noisy_scale,
        "primary_noiseless_mean_nrmse": clean_rmse / clean_scale,
        "legacy_secondary_noisy_rms_nrmse": observed_rmse / noisy_scale,
        "corrected_secondary_clean_rms_nrmse": observed_rmse / clean_scale,
    }


def _summary(values: np.ndarray) -> dict[str, Any]:
    return {"per_seed": values.tolist(), "mean": float(values.mean()),
            "min": float(values.min()), "max": float(values.max())}


def _analyze(registration: dict[str, Any], arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    _check_sources(registration)
    settings = registration["settings"]
    seeds = np.asarray(arrays["seeds"], dtype=np.int64)
    if not np.array_equal(seeds, np.asarray(settings["seeds"], dtype=np.int64)):
        raise ValueError("frozen fitted-seed panel differs from registration")
    subjects, features = int(settings["test_subjects"]), int(settings["targets"])
    identity = np.eye(features)
    scores = np.empty((seeds.size, len(_MODES), subjects, 3))
    rows: list[dict[str, Any]] = []
    for seed_index, seed in enumerate(seeds):
        for mode_index, mode in enumerate(_MODES):
            condition = 0 if mode_index == 0 else 1
            for subject in range(subjects):
                local_x = identity[arrays["local_actions"][seed_index, condition, subject]]
                if mode_index == 2:
                    input_map = arrays["input_maps"][seed_index, condition, subject]
                    output_map = arrays["output_maps"][seed_index, condition, subject]
                    prediction = (
                        local_x[:, np.argsort(input_map)] @ arrays["frozen_aligned_coefficients"][seed_index]
                    )[:, output_map]
                else:
                    prediction = local_x @ arrays["frozen_pooled_coefficients"][seed_index, condition]
                values = _score(
                    prediction, arrays["clean_means"][seed_index, condition, subject],
                    arrays["observations"][seed_index, condition, subject],
                )
                scores[seed_index, mode_index, subject] = [
                    values["primary_noiseless_mean_nrmse"],
                    values["legacy_secondary_noisy_rms_nrmse"],
                    values["corrected_secondary_clean_rms_nrmse"],
                ]
                rows.append({"seed": int(seed), "mode": mode,
                             "test_subject_index": subject, **values})
    if not np.isfinite(scores).all():
        raise ValueError("invalid reconstructed C05 score")
    primary_difference = float(np.max(np.abs(scores[..., 0] - arrays["original_primary_scores"])))
    legacy_difference = float(np.max(np.abs(scores[..., 1] - arrays["legacy_secondary_scores"])))

    missing_rows: list[dict[str, Any]] = []
    coverage: list[float] = []
    corrected_missing = np.empty(seeds.size)
    for seed_index, seed in enumerate(seeds):
        available_scores: list[float] = []
        for subject in range(subjects):
            input_map = arrays["provided_input_maps"][seed_index, subject]
            output_map = arrays["provided_output_maps"][seed_index, subject]
            if np.any(input_map < 0) or np.any(output_map < 0):
                if subject != int(settings["missing_map_test_subject_index"]):
                    raise ValueError("unregistered missing-map subject")
                missing_rows.append({"seed": int(seed), "test_subject_index": subject,
                                     "prediction_created": False, "scored": False,
                                     "corrected_secondary_clean_rms_nrmse": None})
                continue
            # In this branch unavailable maps cause refusal before input/output access.
            local_x = identity[arrays["local_actions"][seed_index, 1, subject]]
            prediction = (
                local_x[:, np.argsort(input_map)] @ arrays["frozen_aligned_coefficients"][seed_index]
            )[:, output_map]
            values = _score(prediction, arrays["clean_means"][seed_index, 1, subject],
                            arrays["observations"][seed_index, 1, subject])
            legacy_difference = max(legacy_difference, abs(
                values["legacy_secondary_noisy_rms_nrmse"]
                - float(arrays["legacy_missing_secondary_scores"][seed_index, subject])
            ))
            available_scores.append(values["corrected_secondary_clean_rms_nrmse"])
            missing_rows.append({"seed": int(seed), "test_subject_index": subject,
                                 "prediction_created": True, "scored": True, **values})
        coverage.append(len(available_scores) / subjects)
        if not available_scores:
            raise ValueError("no scored subjects in the registered missing-map branch")
        corrected_missing[seed_index] = float(np.mean(available_scores))
    thresholds = registration["support_criteria"]
    criteria = {
        "legacy_secondary_reproduced": legacy_difference < thresholds["legacy_secondary_reproduction_max_abs_error_lt"],
        "primary_scores_preserved": primary_difference < thresholds["primary_reproduction_max_abs_error_lt"],
        "missing_map_coverage_preserved": all(value == thresholds["missing_map_coverage"] for value in coverage),
        "missing_map_predictions_refused": all(
            not row["prediction_created"] and not row["scored"]
            for row in missing_rows if row["test_subject_index"] == int(settings["missing_map_test_subject_index"])
        ),
    }
    return {
        "normalization_erratum": "Round2 secondary metadata promised clean conditional-mean RMS, but code used centered noisy-output RMS. Round2 remains unmodified; this record corrects the secondary definition only.",
        "corrected_secondary_definition": "RMSE(prediction, noisy observed outputs) / RMS(clean conditional mean - its time mean per output channel)",
        "legacy_secondary_definition": "RMSE(prediction, noisy observed outputs) / RMS(noisy observed outputs - their time mean per output channel)",
        "new_random_draws": False, "new_fits": False,
        "primary_reproduction_max_absolute_difference": primary_difference,
        "legacy_secondary_reproduction_max_absolute_difference": legacy_difference,
        "all_subject_scores": rows,
        "secondary_summary_by_mode": {
            mode: {
                "legacy_noisy_scale": _summary(scores[:, index, :, 1].mean(axis=1)),
                "corrected_clean_scale": _summary(scores[:, index, :, 2].mean(axis=1)),
            } for index, mode in enumerate(_MODES)
        },
        "missing_map_subject_scores": missing_rows,
        "missing_map_coverage_by_seed": coverage,
        "missing_map_corrected_secondary_summary": _summary(corrected_missing),
        "criteria": criteria,
        "technical_correction_status": "corrected_and_frozen_results_reproduced" if all(criteria.values()) else "unresolved",
        "scientific_scope": "No new scientific support or independent replication; original primary synthetic static-operator claims and paused real identity/dynamics evidence are unchanged.",
    }


def _compare(saved: Any, actual: Any) -> None:
    if isinstance(saved, dict):
        if not isinstance(actual, dict) or saved.keys() != actual.keys():
            raise ValueError("recomputed correction structure differs")
        for key in saved:
            _compare(saved[key], actual[key])
    elif isinstance(saved, list):
        if not isinstance(actual, list) or len(saved) != len(actual):
            raise ValueError("recomputed correction list differs")
        for left, right in zip(saved, actual, strict=True):
            _compare(left, right)
    elif isinstance(saved, (float, int)) and not isinstance(saved, bool):
        if not np.isclose(saved, actual, rtol=1e-10, atol=1e-12):
            raise ValueError("recomputed correction number differs")
    elif saved != actual:
        raise ValueError("recomputed correction value differs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True, choices=(3,))
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    registration = load_registration("C05", args.round)
    if args.recompute:
        report, arrays = read_experiment("C05", 3)
        metrics = _analyze(registration, arrays)
        _compare(report["metrics"], metrics)
        print(json.dumps({"card_id": "C05", "round": 3, "matches_saved_metrics": True,
                          "recomputed_metrics": metrics}, indent=2, sort_keys=True, allow_nan=False))
        return
    arrays = _capture_evidence(registration)
    metrics = _analyze(registration, arrays)
    save_experiment("C05", 3, {"metrics": metrics,
                              "verdict": {"secondary_score_contract": metrics["technical_correction_status"],
                                          "new_scientific_support": False},
                              "frozen_round2_sources": registration["settings"]["source_sha256"]},
                    arrays, source=__file__)


if __name__ == "__main__":
    main()
