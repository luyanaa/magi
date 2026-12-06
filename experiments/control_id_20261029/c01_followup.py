"""C01 round2: bounded resident metadata and a separate synthetic pulse test.

The real-source component is limited to the full known manifest and the
predeclared sample112 whitelist. It is not a full raw audit or physical
calibration. The deterministic fixtures are synthetic and do not establish
that delivered pulse durations varied in the source recordings.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from typing import Any

import numpy as np

from experiment_io import load_registration, read_experiment, save_experiment
from resident_metadata import capture_resident_metadata, validate_snapshot

_NOTEBOOK_TEMPLATE_LEVELS = np.asarray([3.0, 1.5, 0.75], dtype=np.float64)
_NOTEBOOK_TEMPLATE_REPEATS = np.asarray([10, 10, 10], dtype=np.int64)


def _template_values() -> np.ndarray:
    return np.repeat(_NOTEBOOK_TEMPLATE_LEVELS, _NOTEBOOK_TEMPLATE_REPEATS)


def _pulse_command(length: int, onset: int, width: int, amplitude: float) -> np.ndarray:
    command = np.zeros(length, dtype=np.float64)
    start = int(onset)
    stop = min(length, start + int(width))
    if start < 0 or start >= length or width <= 0:
        raise ValueError("pulse onset and width must define a nonempty in-range pulse")
    command[start:stop] = float(amplitude)
    return command


def _template_command(length: int, onset: int, amplitude: float = 1.0) -> np.ndarray:
    command = np.zeros(length, dtype=np.float64)
    start = int(onset)
    if start < 0 or start >= length:
        raise ValueError("template onset must be in range")
    template = _template_values() * float(amplitude)
    stop = min(length, start + template.size)
    command[start:stop] = template[:stop - start]
    return command


def _response(command: np.ndarray, a: float, b: float) -> np.ndarray:
    """Return x[0..T] from x[0]=0 and x[t+1]=a*x[t]+b*u[t]."""
    state = np.zeros(command.size + 1, dtype=np.float64)
    for time_index, value in enumerate(command):
        state[time_index + 1] = a * state[time_index] + b * float(value)
    return state


def _make_evidence(registration: dict[str, Any]) -> dict[str, np.ndarray]:
    settings = registration["settings"]
    a = float(settings["plant_a"])
    b = float(settings["plant_b"])
    dt_s = float(settings["dt_s"])
    fixture_length = int(settings["horizon"])
    fixture_widths = np.asarray(settings["actual_width_frames"], dtype=np.int64)

    fixture_actual = np.stack([
        _pulse_command(fixture_length, 0, int(width), float(settings["amplitude"]))
        for width in fixture_widths
    ])
    template = _template_values()
    fixture_encoded = np.zeros_like(fixture_actual)
    fixture_encoded[:, :min(fixture_length, template.size)] = template[:fixture_length]
    fixture_true_states = np.stack([_response(command, a, b) for command in fixture_actual])
    fixture_encoded_states = np.stack([_response(command, a, b) for command in fixture_encoded])

    train_length = int(settings["train_length"])
    train_onsets = [int(value) for value in settings["train_pulse_onsets"]]
    train_width = int(settings["train_width_frames"])
    train_amplitude = float(settings["amplitude"])
    train_actual = np.zeros(train_length, dtype=np.float64)
    train_template = np.zeros(train_length, dtype=np.float64)
    for onset in train_onsets:
        train_actual += _pulse_command(train_length, onset, train_width, train_amplitude)
        train_template += _template_command(train_length, onset, train_amplitude)
    train_states = _response(train_actual, a, b)

    test_length = int(settings["test_length"])
    test_onset = int(settings["test_onset"])
    test_widths = np.asarray(settings["test_width_frames"], dtype=np.int64)
    test_actual = np.stack([
        _pulse_command(test_length, test_onset, int(width), train_amplitude)
        for width in test_widths
    ])
    test_template = np.stack([
        _template_command(test_length, test_onset, train_amplitude)
        for _ in test_widths
    ])
    test_true_states = np.stack([_response(command, a, b) for command in test_actual])

    return {
        "plant_parameters": np.asarray([a, b], dtype=np.float64),
        "dt_s": np.asarray(dt_s, dtype=np.float64),
        "fixture_width_frames": fixture_widths,
        "fixture_response_time_s": (np.arange(fixture_length, dtype=np.float64) + 1.0) * dt_s,
        "fixture_actual_commands": fixture_actual,
        "fixture_onset_template_commands": fixture_encoded,
        "fixture_true_states": fixture_true_states,
        "fixture_template_states": fixture_encoded_states,
        "fixture_equal_mixture_prediction": np.mean(fixture_true_states, axis=0),
        "notebook_template_values": template,
        "training_onsets": np.asarray(train_onsets, dtype=np.int64),
        "training_width_frames": np.asarray(train_width, dtype=np.int64),
        "training_amplitude": np.asarray(train_amplitude, dtype=np.float64),
        "training_actual_command": train_actual,
        "training_onset_template_command": train_template,
        "training_true_state": train_states,
        "test_width_frames": test_widths,
        "test_onset": np.asarray(test_onset, dtype=np.int64),
        "test_actual_commands": test_actual,
        "test_onset_template_commands": test_template,
        "test_true_states": test_true_states,
        "test_initial_states": np.zeros(test_widths.size, dtype=np.float64),
    }


def _fit_arx(training_state: np.ndarray, command: np.ndarray) -> tuple[np.ndarray | None, str]:
    if training_state.ndim != 1 or command.ndim != 1 or training_state.size != command.size + 1:
        return None, "invalid_training_shapes"
    design = np.column_stack((training_state[:-1], command))
    if not np.all(np.isfinite(design)) or not np.all(np.isfinite(training_state[1:])):
        return None, "nonfinite_training_evidence"
    if np.linalg.matrix_rank(design) < 2:
        return None, "rank_deficient_training_design"
    coefficients, _, _, _ = np.linalg.lstsq(design, training_state[1:], rcond=None)
    if coefficients.shape != (2,) or not np.all(np.isfinite(coefficients)):
        return None, "invalid_fit_parameters"
    return coefficients.astype(np.float64, copy=False), "valid"


def _fit_and_predict_metrics(arrays: dict[str, np.ndarray], registration: dict[str, Any]) -> dict[str, Any]:
    settings = registration["settings"]
    criteria = registration["support_criteria"]
    training_state = np.asarray(arrays["training_true_state"], dtype=np.float64)
    fit_actual, actual_fit_status = _fit_arx(
        training_state, np.asarray(arrays["training_actual_command"], dtype=np.float64)
    )
    fit_template, template_fit_status = _fit_arx(
        training_state, np.asarray(arrays["training_onset_template_command"], dtype=np.float64)
    )
    test_commands = np.asarray(arrays["test_actual_commands"], dtype=np.float64)
    test_blind_commands = np.asarray(arrays["test_onset_template_commands"], dtype=np.float64)
    true_states = np.asarray(arrays["test_true_states"], dtype=np.float64)
    widths = np.asarray(arrays["test_width_frames"], dtype=np.int64)
    if test_commands.shape != test_blind_commands.shape or true_states.shape != (
        widths.size, test_commands.shape[1] + 1
    ):
        raise ValueError("saved C01 held-out evidence has inconsistent shapes")

    rows: list[dict[str, Any]] = []
    for index, width in enumerate(widths):
        truth = true_states[index, 1:]
        target_rms = float(np.sqrt(np.mean(np.square(truth))))
        row: dict[str, Any] = {"width_frames": int(width), "target_rms": target_rms}
        for method, fit, command in (
            ("duration_preserving", fit_actual, test_commands[index]),
            ("duration_blind", fit_template, test_blind_commands[index]),
        ):
            key = f"{method}_nrmse"
            if fit is None:
                row[key] = None
                row[f"{method}_rmse"] = None
                row[f"{method}_status"] = f"invalid_fit:{actual_fit_status if method == 'duration_preserving' else template_fit_status}"
                continue
            predicted = _response(command, float(fit[0]), float(fit[1]))[1:]
            rmse = float(np.sqrt(np.mean(np.square(predicted - truth))))
            if target_rms <= 0.0 or not math.isfinite(target_rms):
                row[key] = None
                row[f"{method}_rmse"] = rmse if math.isfinite(rmse) else None
                row[f"{method}_status"] = "invalid_zero_or_nonfinite_target_rms"
            elif math.isfinite(rmse):
                row[key] = rmse / target_rms
                row[f"{method}_rmse"] = rmse
                row[f"{method}_status"] = "valid"
            else:
                row[key] = None
                row[f"{method}_rmse"] = None
                row[f"{method}_status"] = "nonfinite_prediction_error"
        rows.append(row)

    preservation_cutoff = float(criteria["duration_preserving_nrmse_lt_every_width"])
    blind_cutoff = float(criteria["duration_blind_nrmse_gt_widths_3_5"])
    preserve_values = [row["duration_preserving_nrmse"] for row in rows]
    blind_by_width = {row["width_frames"]: row["duration_blind_nrmse"] for row in rows}
    preserve_valid = all(value is not None and math.isfinite(value) for value in preserve_values)
    blind_required = [blind_by_width.get(width) for width in (3, 5)]
    blind_valid = all(value is not None and math.isfinite(value) for value in blind_required)
    preservation_pass = (
        all(value < preservation_cutoff for value in preserve_values)
        if preserve_valid else None
    )
    blind_pass = (
        all(value > blind_cutoff for value in blind_required)
        if blind_valid else None
    )
    if preservation_pass is True and blind_pass is True:
        status = "supported_in_fixture"
    elif preservation_pass is False and blind_pass is False:
        status = "refuted_in_fixture"
    else:
        status = "unresolved"
    return {
        "training_length": int(settings["train_length"]),
        "training_onsets": [int(value) for value in arrays["training_onsets"]],
        "training_width_frames": int(arrays["training_width_frames"]),
        "heldout_length": int(settings["test_length"]),
        "heldout_onset": int(arrays["test_onset"]),
        "heldout_width_frames": [int(value) for value in widths],
        "initial_state_each_recording": 0.0,
        "fit_method": "no-intercept least squares for x[t+1]=a*x[t]+b*u[t] on training rows only",
        "test_scoring": "recursive from the registered zero initial state; no teacher forcing or held-out fit",
        "duration_preserving_fit": {
            "status": actual_fit_status,
            "a_hat": None if fit_actual is None else float(fit_actual[0]),
            "b_hat": None if fit_actual is None else float(fit_actual[1]),
        },
        "duration_blind_fit": {
            "status": template_fit_status,
            "a_hat": None if fit_template is None else float(fit_template[0]),
            "b_hat": None if fit_template is None else float(fit_template[1]),
        },
        "per_width_recursive_errors": rows,
        "criteria": {
            "duration_preserving_nrmse_lt_every_width": {
                "cutoff": preservation_cutoff,
                "passed": preservation_pass,
                "status": "valid" if preserve_valid else "invalid_evidence",
            },
            "duration_blind_nrmse_gt_widths_3_5": {
                "cutoff": blind_cutoff,
                "required_widths": [3, 5],
                "passed": blind_pass,
                "status": "valid" if blind_valid else "invalid_evidence",
            },
        },
        "repair_status": status,
        "scope": "Synthetic deterministic pulse-width representation test only; no inference about real pulse variation or neural gains.",
    }


def _fixture_metrics(arrays: dict[str, np.ndarray], registration: dict[str, Any]) -> dict[str, Any]:
    settings = registration["settings"]
    criteria = registration["support_criteria"]
    widths = np.asarray(arrays["fixture_width_frames"], dtype=np.int64)
    actual = np.asarray(arrays["fixture_actual_commands"], dtype=np.float64)
    encoded = np.asarray(arrays["fixture_onset_template_commands"], dtype=np.float64)
    true_states = np.asarray(arrays["fixture_true_states"], dtype=np.float64)
    template_states = np.asarray(arrays["fixture_template_states"], dtype=np.float64)
    if actual.shape != encoded.shape or true_states.shape != template_states.shape or (
        actual.shape[0] != widths.size or true_states.shape != (widths.size, actual.shape[1] + 1)
    ):
        raise ValueError("saved C01 information-loss fixture has inconsistent shapes")
    a, b = (float(value) for value in arrays["plant_parameters"])
    expected_true = np.stack([_response(command, a, b) for command in actual])
    expected_template = np.stack([_response(command, a, b) for command in encoded])
    encoded_difference = float(np.max(np.abs(encoded[0] - encoded[1])))
    response_difference = true_states[0, 1:] - true_states[1, 1:]
    separation = float(np.sqrt(np.mean(np.square(response_difference))))
    equal_mixture = np.mean(true_states, axis=0)
    mixture_mse = float(np.sum(np.square(true_states[0] - true_states[1])) / (4.0 * (true_states.shape[1] - 1)))
    consistency_error = max(
        float(np.max(np.abs(expected_true - true_states))),
        float(np.max(np.abs(expected_template - template_states))),
        float(np.max(np.abs(np.mean(true_states, axis=0) - arrays["fixture_equal_mixture_prediction"]))),
    )
    encoded_match = encoded_difference < float(criteria["encoded_max_difference_lt"])
    response_separated = separation > float(criteria["true_response_rms_separation_gt"])
    if encoded_match and response_separated:
        status = "supported_in_fixture"
    elif not encoded_match and not response_separated:
        status = "refuted_in_fixture"
    else:
        status = "unresolved"
    return {
        "fixture": "original deterministic width1-versus-width3 information-loss fixture",
        "status": status,
        "explicitly_synthetic": True,
        "plant_a": a,
        "plant_b": b,
        "dt_s": float(arrays["dt_s"]),
        "width_frames": [int(value) for value in widths],
        "width_seconds": [float(value) * float(settings["dt_s"]) for value in widths],
        "same_onset_frame": 0,
        "encoded_max_difference": encoded_difference,
        "true_response_rms_separation": separation,
        "minimum_equal_mixture_mse": mixture_mse,
        "equal_mixture_array_max_abs_difference": float(
            np.max(np.abs(equal_mixture - arrays["fixture_equal_mixture_prediction"]))
        ),
        "saved_response_reconstruction_max_abs_difference": consistency_error,
        "registered_criteria": {
            "encoded_max_difference_lt": {
                "cutoff": float(criteria["encoded_max_difference_lt"]),
                "passed": bool(encoded_match),
            },
            "true_response_rms_separation_gt": {
                "cutoff": float(criteria["true_response_rms_separation_gt"]),
                "passed": bool(response_separated),
            },
        },
        "scope": "A deterministic encoding counterexample only; it does not establish real delivered-duration variation or neural-gain recovery.",
    }


def _metadata_metrics(snapshot: dict[str, Any]) -> dict[str, Any]:
    by_name = {record["logical_name"]: record for record in snapshot["sources"]}
    manifest_record = by_name.get("manifest")
    manifest_summary: dict[str, Any]
    if manifest_record is None or manifest_record.get("text") is None:
        manifest_summary = {
            "status": "paused_manifest_unavailable",
            "row_count": None,
            "sample112_row_count": None,
            "manifest_field_names": None,
            "distinct_constructed_width_strings": None,
            "distinct_constructed_duration_strings": None,
        }
    else:
        try:
            reader = csv.DictReader(io.StringIO(manifest_record["text"]))
            fields = list(reader.fieldnames or [])
            rows = list(reader)
            manifest_summary = {
                "status": "read_resident_manifest",
                "row_count": len(rows),
                "sample112_row_count": sum(row.get("sample_id") == "112" for row in rows),
                "manifest_field_names": fields,
                "distinct_constructed_width_strings": sorted({
                    row["pulse_widths_frames"] for row in rows
                    if row.get("pulse_widths_frames") not in (None, "")
                }),
                "distinct_constructed_duration_strings": sorted({
                    row["pulse_duration_s"] for row in rows
                    if row.get("pulse_duration_s") not in (None, "")
                }),
                "counters_are_derived_from_manifest_not_independent_raw_validation": True,
            }
        except (csv.Error, UnicodeError, TypeError, KeyError) as error:
            manifest_summary = {
                "status": f"paused_manifest_parse_error:{type(error).__name__}",
                "row_count": None,
                "sample112_row_count": None,
                "manifest_field_names": None,
                "distinct_constructed_width_strings": None,
                "distinct_constructed_duration_strings": None,
            }

    event_record = by_name.get("generated_event_112")
    if event_record is None or event_record.get("text") is None:
        event_summary: dict[str, Any] = {
            "status": "paused_sample112_event_unavailable",
            "event_count": None,
            "event_field_names": None,
            "event_fields_are_importer_metadata_not_physical_measurements": True,
        }
    else:
        try:
            payload = json.loads(event_record["text"])
            events = payload.get("events") if isinstance(payload, dict) else None
            if not isinstance(events, list) or any(not isinstance(event, dict) for event in events):
                raise ValueError("expected an events list of objects")
            event_fields = sorted({key for event in events for key in event})
            event_summary = {
                "status": "read_resident_sample112_generated_event_metadata",
                "event_count": len(events),
                "top_level_field_names": sorted(payload),
                "event_field_names": event_fields,
                "events_with_start_frame": sum("start_frame" in event for event in events),
                "events_with_end_frame": sum("end_frame" in event for event in events),
                "events_with_duration_frames": sum("duration_frames" in event for event in events),
                "event_fields_are_importer_metadata_not_physical_measurements": True,
            }
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            event_summary = {
                "status": f"paused_sample112_event_parse_error:{type(error).__name__}",
                "event_count": None,
                "event_field_names": None,
                "event_fields_are_importer_metadata_not_physical_measurements": True,
            }

    records = []
    for logical_name in (
        "manifest", "generated_event_112", "source_labels_112",
        "raw_targets_112", "raw_onsets_112",
    ):
        record = by_name.get(logical_name)
        if record is None:
            records.append({"logical_name": logical_name, "status": "missing_from_snapshot"})
            continue
        records.append({
            key: record.get(key) for key in (
                "logical_name", "path", "status", "bytes", "allocated_blocks",
                "raw_flags", "sha256", "error_type", "errno",
            ) if key in record
        })
    return {
        "capture_policy": "full known resident manifest plus only the declared sample112 whitelist; metadata-first residency checks and 128KiB cap",
        "full_manifest_capture_status": (
            manifest_record.get("status") if manifest_record is not None else "missing_from_snapshot"
        ),
        "manifest_derived_counters": manifest_summary,
        "sample112_generated_event_metadata": event_summary,
        "whitelisted_file_metadata": records,
        "top_level_export_entry_names_only": snapshot.get("top_level_export_entry_names", []),
        "filename_candidates_are_not_physical_evidence": True,
        "full_raw_audit_status": "paused",
        "physical_equivalence_status": "paused_missing_independent_duration_or_dose_evidence",
        "is_full_corpus_payload_audit": False,
        "scope": "Availability-selected resident metadata only; no recursive raw walk, hydration, biological representativeness, or physical-calibration claim.",
    }


def _calculate_metrics(
    arrays: dict[str, np.ndarray], snapshot: dict[str, Any], registration: dict[str, Any]
) -> dict[str, Any]:
    validate_snapshot(snapshot)
    return {
        "resident_metadata": _metadata_metrics(snapshot),
        "synthetic_information_loss_fixture": _fixture_metrics(arrays, registration),
        "duration_preserving_training_and_recursive_heldout_test": _fit_and_predict_metrics(arrays, registration),
    }


def _same_value(saved: Any, recomputed: Any, path: str = "metrics") -> bool:
    if isinstance(saved, dict) and isinstance(recomputed, dict):
        return saved.keys() == recomputed.keys() and all(
            _same_value(saved[key], recomputed[key], f"{path}.{key}") for key in saved
        )
    if isinstance(saved, list) and isinstance(recomputed, list):
        return len(saved) == len(recomputed) and all(
            _same_value(left, right, f"{path}[{index}]")
            for index, (left, right) in enumerate(zip(saved, recomputed))
        )
    if isinstance(saved, bool) or isinstance(recomputed, bool):
        return saved is recomputed
    if isinstance(saved, (int, float)) and isinstance(recomputed, (int, float)):
        return math.isclose(float(saved), float(recomputed), rel_tol=1e-10, abs_tol=1e-12)
    return saved == recomputed


def _run(registration: dict[str, Any]) -> None:
    snapshot = capture_resident_metadata(registration)
    validate_snapshot(snapshot)
    arrays = _make_evidence(registration)
    metrics = _calculate_metrics(arrays, snapshot, registration)
    report = {
        "card_id": "C01",
        "round": 2,
        "scope": "Bounded resident metadata capture plus separate deterministic synthetic fixtures.",
        "metrics": metrics,
        "resident_metadata_snapshot": snapshot,
        "verdict": {
            "synthetic_information_loss_fixture": metrics["synthetic_information_loss_fixture"]["status"],
            "duration_preserving_representation_test": metrics["duration_preserving_training_and_recursive_heldout_test"]["repair_status"],
            "physical_equivalence": metrics["resident_metadata"]["physical_equivalence_status"],
            "full_raw_audit": "paused",
        },
        "scientific_limits": [
            "Manifest counters are derived from the manifest and are not independent raw-label validation.",
            "The sample112 subset is availability-selected and does not establish biological representativeness.",
            "Generated event end/duration fields and top-level filename candidates are not delivered-light measurements.",
            "The synthetic pulse-width fixtures do not infer real pulse variation, physical equivalence, or neural gains.",
        ],
    }
    save_experiment("C01", 2, report, arrays, source=__file__)


def _recompute(registration: dict[str, Any]) -> None:
    report, arrays = read_experiment("C01", 2)
    snapshot = report["resident_metadata_snapshot"]
    metrics = _calculate_metrics(arrays, snapshot, registration)
    agrees = _same_value(report["metrics"], metrics)
    print(json.dumps({
        "card_id": "C01",
        "round": 2,
        "recomputed_metrics": metrics,
        "matches_saved_metrics": agrees,
        "comparison_tolerance": {"rtol": 1e-10, "atol": 1e-12},
    }, indent=2, sort_keys=True, allow_nan=False))
    if not agrees:
        raise AssertionError("recomputed C01 metrics differ from saved result")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, choices=(2,), required=True)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    registration = load_registration("C01", args.round)
    if args.recompute:
        _recompute(registration)
    else:
        _run(registration)


if __name__ == "__main__":
    main()
