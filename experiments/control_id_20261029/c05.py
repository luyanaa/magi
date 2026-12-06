"""C05: local label/provenance audit plus synthetic subject-pooling control."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from experiment_io import ROOT, load_registration, read_experiment, save_experiment


# Small nonzero response noise isolates coordinate aliasing from observation
# noise. Its value and the operator below are fixed before first execution.
SYNTHETIC_NOISE_SIGMA = 0.01
# Fixed nontrivial synthetic ground truth chosen before execution; rows are
# physical outputs and columns are physical inputs.
SYNTHETIC_OPERATOR = np.asarray(
    [
        [0.82, 0.13, -0.21, 0.08],
        [-0.17, 0.71, 0.19, -0.11],
        [0.24, -0.16, 0.76, 0.12],
        [-0.09, 0.22, -0.14, 0.68],
    ],
    dtype=np.float64,
)
_CONDITION_NAMES = ("common_permutation", "independent_permutations")


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read_source_file(path: Path) -> tuple[str, str, str | None]:
    try:
        raw = path.read_bytes()
    except OSError as error:
        return "", "", f"source read failed: {error}"
    digest = _sha256(raw)
    try:
        return raw.decode("utf-8"), digest, None
    except UnicodeDecodeError as error:
        return "", digest, f"UTF-8 decode failed: {error}"


def _read_real_sources(registration: dict[str, Any]) -> dict[str, np.ndarray]:
    relative_manifest = Path(registration["settings"]["real_manifest"])
    manifest_path = (ROOT / relative_manifest).resolve()
    source_root = manifest_path.parent
    issues: list[str] = []

    if manifest_path.is_file():
        manifest_text, manifest_digest, decode_error = _read_source_file(manifest_path)
        if decode_error:
            issues.append(f"{relative_manifest.as_posix()}: {decode_error}")
    else:
        manifest_text, manifest_digest = "", ""
        issues.append(f"missing manifest: {relative_manifest.as_posix()}")

    label_directory = source_root / "randi_labels"
    event_directory = source_root / "opto_events"
    if not label_directory.is_dir():
        issues.append(f"missing label directory: {(relative_manifest.parent / 'randi_labels').as_posix()}")
    if not event_directory.is_dir():
        issues.append(f"missing event directory: {(relative_manifest.parent / 'opto_events').as_posix()}")

    label_names: list[str] = []
    label_texts: list[str] = []
    label_hashes: list[str] = []
    label_errors: list[str] = []
    if label_directory.is_dir():
        for path in sorted((p for p in label_directory.glob("*.txt") if p.is_file()),
                           key=lambda item: item.name):
            text, digest, error = _read_source_file(path)
            label_names.append(f"randi_labels/{path.name}")
            label_texts.append(text)
            label_hashes.append(digest)
            label_errors.append(error or "")
            if error:
                issues.append(f"randi_labels/{path.name}: {error}")

    event_names: list[str] = []
    event_texts: list[str] = []
    event_hashes: list[str] = []
    event_errors: list[str] = []
    if event_directory.is_dir():
        for path in sorted((p for p in event_directory.glob("*.json") if p.is_file()),
                           key=lambda item: item.name):
            text, digest, error = _read_source_file(path)
            event_names.append(f"opto_events/{path.name}")
            event_texts.append(text)
            event_hashes.append(digest)
            event_errors.append(error or "")
            if error:
                issues.append(f"opto_events/{path.name}: {error}")

    return {
        "real_source_root_relative": np.asarray(relative_manifest.parent.as_posix()),
        "real_manifest_path_relative": np.asarray(relative_manifest.as_posix()),
        "real_manifest_text": np.asarray(manifest_text),
        "real_manifest_sha256": np.asarray(manifest_digest),
        "real_label_filenames": np.asarray(label_names, dtype=str),
        "real_label_texts": np.asarray(label_texts, dtype=str),
        "real_label_sha256": np.asarray(label_hashes, dtype=str),
        "real_label_read_errors": np.asarray(label_errors, dtype=str),
        "real_event_filenames": np.asarray(event_names, dtype=str),
        "real_event_texts": np.asarray(event_texts, dtype=str),
        "real_event_sha256": np.asarray(event_hashes, dtype=str),
        "real_event_read_errors": np.asarray(event_errors, dtype=str),
        "real_source_issues": np.asarray(issues, dtype=str),
    }


def _scalar_string(arrays: dict[str, np.ndarray], name: str) -> str:
    value = np.asarray(arrays[name]).item()
    return str(value)


def _file_records(arrays: dict[str, np.ndarray], prefix: str) -> list[dict[str, Any]]:
    names = np.asarray(arrays[f"real_{prefix}_filenames"]).tolist()
    hashes = np.asarray(arrays[f"real_{prefix}_sha256"]).tolist()
    errors = np.asarray(arrays[f"real_{prefix}_read_errors"]).tolist()
    if not (len(names) == len(hashes) == len(errors)):
        raise ValueError(f"inconsistent saved {prefix} source arrays")
    texts = np.asarray(arrays[f"real_{prefix}_texts"]).tolist()
    if len(texts) != len(names):
        raise ValueError(f"inconsistent saved {prefix} text arrays")
    records = []
    for name, text, expected_hash, error in zip(names, texts, hashes, errors):
        hash_matches = (
            _sha256(str(text).encode("utf-8")) == str(expected_hash)
            if not error else None
        )
        records.append({
            "filename": str(name),
            "sha256": str(expected_hash),
            "text_sha256_matches_saved_hash": hash_matches,
            "read_error": str(error),
        })
    return records


def _integer_field(row: dict[str, str], field: str) -> int | None:
    value = row.get(field, "")
    if value is None or value.strip() == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _same_if_present(left: Any, right: Any) -> bool | None:
    if left is None or right is None:
        return None
    return bool(left == right)


def _event_summary(filename: str, text: str, read_error: str) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "filename": filename,
        "parse_status": "unavailable" if read_error else "invalid",
        "parse_error": read_error or "",
    }
    if read_error:
        return summary
    try:
        metadata = json.loads(text.lstrip("\ufeff"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        summary["parse_error"] = str(error)
        return summary
    if not isinstance(metadata, dict):
        summary["parse_error"] = "event metadata top level is not an object"
        return summary

    events = metadata.get("events")
    if not isinstance(events, list):
        summary["parse_error"] = "event metadata 'events' field is not a list"
        return summary
    event_records = [event for event in events if isinstance(event, dict)]
    validity = [event.get("valid") for event in event_records]
    target_values = [event.get("target_index") for event in event_records]
    invalid_targets = sorted({
        int(value) for event, value in zip(event_records, target_values)
        if event.get("valid") is False and isinstance(value, int) and not isinstance(value, bool)
    })
    negative_invalid_targets = [value for value in invalid_targets if value < 0]
    target_vocab = metadata.get("target_vocab")
    summary.update({
        "parse_status": "parsed",
        "parse_error": "",
        "sample_id": str(metadata.get("sample_id", "")),
        "target_index_base": metadata.get("target_index_base"),
        "frame_index_base": metadata.get("frame_index_base"),
        "target_vocab_count": len(target_vocab) if isinstance(target_vocab, list) else None,
        "top_level_fields": sorted(metadata.keys()),
        "event_fields": sorted({key for event in event_records for key in event}),
        "event_count": len(events),
        "non_object_event_count": len(events) - len(event_records),
        "valid_event_count": sum(value is True for value in validity),
        "invalid_event_count": sum(value is False for value in validity),
        "event_rows_missing_valid_flag": sum("valid" not in event for event in event_records),
        "event_rows_missing_target_index": sum("target_index" not in event for event in event_records),
        "invalid_target_index_values": invalid_targets,
        "negative_invalid_target_index_values": negative_invalid_targets,
    })
    return summary


def _real_audit(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    manifest_text = _scalar_string(arrays, "real_manifest_text")
    manifest_digest = _scalar_string(arrays, "real_manifest_sha256")
    issues = [str(value) for value in np.asarray(arrays["real_source_issues"]).tolist()]
    try:
        manifest_stream = io.StringIO(manifest_text.lstrip("\ufeff"), newline="")
        reader = csv.DictReader(manifest_stream)
        manifest_fields = list(reader.fieldnames or [])
        manifest_rows = [dict(row) for row in reader]
        manifest_parse_error = ""
    except (csv.Error, UnicodeError) as error:
        manifest_fields, manifest_rows = [], []
        manifest_parse_error = str(error)
    if manifest_parse_error:
        issues.append(f"manifest CSV parse error: {manifest_parse_error}")

    manifest_hash_matches = bool(manifest_text) and (
        _sha256(manifest_text.encode("utf-8")) == manifest_digest
    )
    if not manifest_hash_matches:
        issues.append("manifest saved text does not reproduce its source SHA-256")

    label_names = [str(value) for value in np.asarray(arrays["real_label_filenames"]).tolist()]
    label_texts = [str(value) for value in np.asarray(arrays["real_label_texts"]).tolist()]
    label_errors = [str(value) for value in np.asarray(arrays["real_label_read_errors"]).tolist()]
    event_names = [str(value) for value in np.asarray(arrays["real_event_filenames"]).tolist()]
    event_texts = [str(value) for value in np.asarray(arrays["real_event_texts"]).tolist()]
    event_errors = [str(value) for value in np.asarray(arrays["real_event_read_errors"]).tolist()]
    if not (len(label_names) == len(label_texts) == len(label_errors)):
        raise ValueError("inconsistent saved label source arrays")
    if not (len(event_names) == len(event_texts) == len(event_errors)):
        raise ValueError("inconsistent saved event source arrays")

    label_by_stem: dict[str, list[tuple[str, list[str], str]]] = defaultdict(list)
    label_file_summaries: list[dict[str, Any]] = []
    by_local_index: dict[int, set[str]] = defaultdict(set)
    labels_by_index_recordings: dict[int, int] = defaultdict(int)
    recordings_with_line_by_index: dict[int, int] = defaultdict(int)
    nonempty_total = 0
    blank_total = 0
    duplicate_occurrences_total = 0
    recordings_with_duplicates = 0
    for filename, text, read_error in zip(label_names, label_texts, label_errors):
        stem = Path(filename).stem
        lines = text.splitlines() if not read_error else []
        label_by_stem[stem].append((filename, lines, read_error))
        nonempty = [line for line in lines if line.strip()]
        blank_count = len(lines) - len(nonempty)
        counts = Counter(nonempty)
        duplicates = {label: count for label, count in counts.items() if count > 1}
        duplicate_occurrences = sum(count - 1 for count in duplicates.values())
        nonempty_total += len(nonempty)
        blank_total += blank_count
        duplicate_occurrences_total += duplicate_occurrences
        recordings_with_duplicates += bool(duplicates)
        for index, label in enumerate(lines):
            by_local_index[index]
            recordings_with_line_by_index[index] += 1
            if label.strip():
                by_local_index[index].add(label)
                labels_by_index_recordings[index] += 1
        label_file_summaries.append({
            "filename": filename,
            "read_error": read_error,
            "line_count": len(lines),
            "nonempty_label_count": len(nonempty),
            "blank_or_whitespace_label_count": blank_count,
            "duplicate_label_occurrences": duplicate_occurrences,
            "duplicate_source_label_strings": [
                {"source_label_string": label, "count": int(count)}
                for label, count in sorted(duplicates.items())
            ],
        })

    label_variation_by_index = [
        {
            "local_index": index,
            "recordings_with_nonempty_label": labels_by_index_recordings[index],
            "recordings_with_any_label_line": recordings_with_line_by_index[index],
            "different_source_label_string_count": len(labels),
            "source_label_strings": sorted(labels),
        }
        for index, labels in sorted(by_local_index.items())
    ]

    event_by_stem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    event_summaries = [
        _event_summary(filename, text, error)
        for filename, text, error in zip(event_names, event_texts, event_errors)
    ]
    for summary in event_summaries:
        event_by_stem[Path(summary["filename"]).stem].append(summary)
    parseable_events = [summary for summary in event_summaries
                        if summary["parse_status"] == "parsed"]

    manifest_consistency: list[dict[str, Any]] = []
    for row in manifest_rows:
        sample_id = str(row.get("sample_id", "")).strip()
        label_matches = label_by_stem.get(sample_id, [])
        event_matches = event_by_stem.get(sample_id, [])
        row_audit: dict[str, Any] = {
            "sample_id": sample_id,
            "source_recording_id": str(row.get("source_recording_id", "")),
            "label_file_status": "missing" if not label_matches else (
                "unique" if len(label_matches) == 1 else "multiple"
            ),
            "event_file_status": "missing" if not event_matches else (
                "unique" if len(event_matches) == 1 else "multiple"
            ),
        }
        if len(label_matches) == 1:
            filename, lines, read_error = label_matches[0]
            nonempty = [line for line in lines if line.strip()]
            duplicate_count = sum(
                count - 1 for count in Counter(nonempty).values() if count > 1
            )
            normalized_nonempty = [line.strip() for line in lines if line.strip()]
            manifest_duplicate_count = sum(
                count - 1 for count in Counter(normalized_nonempty).values() if count > 1
            )
            channels = _integer_field(row, "channel_count")
            signed_length_delta = len(lines) - channels if channels is not None else None
            row_audit["label_file"] = filename
            row_audit["label_content_counts"] = {
                "line_count": len(lines),
                "nonempty_label_count": len(nonempty),
                "blank_or_whitespace_label_count": len(lines) - len(nonempty),
                "duplicate_source_string_occurrences": duplicate_count,
                "manifest_compatible_duplicate_occurrences_after_strip": manifest_duplicate_count,
                "channel_count_from_manifest": channels,
                "line_count_minus_channel_count_recomputed": signed_length_delta,
            }
            recorded = {
                "label_line_count": _integer_field(row, "label_line_count"),
                "label_channel_count": _integer_field(row, "label_channel_count"),
                "label_nonempty_count": _integer_field(row, "label_nonempty_count"),
                "label_duplicate_count": _integer_field(row, "label_duplicate_count"),
                "label_length_delta": _integer_field(row, "label_length_delta"),
            }
            row_audit["manifest_recorded_label_counters"] = recorded
            row_audit["manifest_counter_checks"] = {
                "label_line_count_matches_file_lines": _same_if_present(
                    recorded["label_line_count"], len(lines)
                ),
                "label_nonempty_count_matches_source_strings": _same_if_present(
                    recorded["label_nonempty_count"], len(nonempty)
                ),
                "label_duplicate_count_matches_importer_strip_semantics": _same_if_present(
                    recorded["label_duplicate_count"], manifest_duplicate_count
                ),
                "label_channel_count_matches_manifest_channel_count": _same_if_present(
                    recorded["label_channel_count"], channels
                ),
                "label_length_delta_matches_signed_line_minus_channel_count": _same_if_present(
                    recorded["label_length_delta"], signed_length_delta
                ),
                "source_file_readable": not bool(read_error),
            }
        elif len(label_matches) > 1:
            row_audit["label_files"] = [match[0] for match in label_matches]
        if len(event_matches) == 1:
            event = event_matches[0]
            row_audit["event_file"] = event["filename"]
            row_audit["event_metadata_summary"] = event
            if event.get("parse_status") == "parsed":
                recorded_counts = {
                    "stim_event_count": _integer_field(row, "stim_event_count"),
                    "stim_valid_event_count": _integer_field(row, "stim_valid_event_count"),
                    "stim_invalid_event_count": _integer_field(row, "stim_invalid_event_count"),
                }
                observed_counts = {
                    "stim_event_count": event["event_count"],
                    "stim_valid_event_count": event["valid_event_count"],
                    "stim_invalid_event_count": event["invalid_event_count"],
                }
                row_audit["manifest_recorded_event_counters"] = recorded_counts
                row_audit["manifest_event_counter_checks"] = {
                    field: _same_if_present(recorded_counts[field], observed_counts[field])
                    for field in recorded_counts
                }
                row_audit["event_metadata_sample_id_matches_manifest"] = (
                    event["sample_id"] == sample_id
                )
                row_audit["event_metadata_sample_id_matches_filename"] = (
                    event["sample_id"] == Path(event["filename"]).stem
                )
                row_audit["event_index_bases_match_manifest"] = {
                    "target_index_base": _same_if_present(
                        event["target_index_base"], _integer_field(row, "target_index_base")
                    ),
                    "frame_index_base": _same_if_present(
                        event["frame_index_base"], _integer_field(row, "frame_index_base")
                    ),
                }
                vocabulary_count = event["target_vocab_count"]
                recorded_vocabulary_count = _integer_field(row, "target_vocab_size")
                recorded_invalid_targets = row.get("stim_invalid_target_values", "").strip()
                try:
                    parsed_invalid_targets = sorted({
                        int(value.strip()) for value in recorded_invalid_targets.split("|")
                        if value.strip()
                    })
                except ValueError:
                    parsed_invalid_targets = None
                row_audit["event_vocabulary_and_target_checks"] = {
                    "target_vocab_count_matches_manifest": _same_if_present(
                        vocabulary_count, recorded_vocabulary_count
                    ),
                    "opto_feature_count_matches_vocab_plus_baseline": _same_if_present(
                        _integer_field(row, "opto_feature_count"),
                        vocabulary_count + 1 if vocabulary_count is not None else None,
                    ),
                    "negative_invalid_event_targets_match_manifest": (
                        _same_if_present(
                            event["negative_invalid_target_index_values"],
                            parsed_invalid_targets,
                        )
                        if "stim_invalid_target_values" in row else None
                    ),
                }
        manifest_consistency.append(row_audit)

    all_event_rows = sum(summary.get("event_count", 0) for summary in parseable_events)
    all_event_valid = sum(summary.get("valid_event_count", 0) for summary in parseable_events)
    all_event_invalid = sum(summary.get("invalid_event_count", 0) for summary in parseable_events)
    event_schema = sorted({
        field for summary in parseable_events for field in summary.get("event_fields", [])
    })
    label_provenance = _file_records(arrays, "label")
    event_provenance = _file_records(arrays, "event")
    issues.extend(
        f"{summary['filename']}: {summary['parse_error']}"
        for summary in event_summaries if summary["parse_status"] == "invalid"
    )
    for provenance in (label_provenance, event_provenance):
        issues.extend(
            f"{entry['filename']}: saved text SHA-256 does not reproduce source hash"
            for entry in provenance if entry["text_sha256_matches_saved_hash"] is False
        )

    manifest_ids = {str(row.get("sample_id", "")).strip() for row in manifest_rows}
    label_stems = set(label_by_stem)
    event_stems = set(event_by_stem)
    missing_labels = sorted(manifest_ids - label_stems)
    missing_events = sorted(manifest_ids - event_stems)
    return {
        "source_root_relative": _scalar_string(arrays, "real_source_root_relative"),
        "manifest_path_relative": _scalar_string(arrays, "real_manifest_path_relative"),
        "manifest_available": bool(manifest_text) and not manifest_parse_error,
        "manifest_sha256": manifest_digest,
        "manifest_sha256_matches_saved_text": manifest_hash_matches,
        "manifest_fields": manifest_fields,
        "manifest_row_count": len(manifest_rows),
        "metadata_file_provenance": {
            "manifest": {"filename": _scalar_string(arrays, "real_manifest_path_relative"),
                         "sha256": manifest_digest,
                         "text_sha256_matches_saved_hash": manifest_hash_matches},
            "label_files": label_provenance,
            "event_files": event_provenance,
        },
        "label_metadata": {
            "file_count": len(label_names),
            "total_label_lines": sum(record["line_count"] for record in label_file_summaries),
            "nonempty_source_label_count": nonempty_total,
            "blank_or_whitespace_source_label_count": blank_total,
            "duplicate_label_occurrences_within_recordings": duplicate_occurrences_total,
            "recordings_with_duplicate_source_label_strings": recordings_with_duplicates,
            "recording_file_summaries": label_file_summaries,
            "local_index_source_label_variation": label_variation_by_index,
            "comparison_semantics": "Exact source line strings are retained; whitespace-only lines are classified blank. No label is treated as a verified canonical identity.",
        },
        "event_metadata": {
            "file_count": len(event_names),
            "parseable_file_count": len(parseable_events),
            "event_row_count": all_event_rows,
            "valid_event_row_count": all_event_valid,
            "invalid_event_row_count": all_event_invalid,
            "event_field_schema_union": event_schema,
            "recording_file_summaries": event_summaries,
        },
        "manifest_to_file_consistency": manifest_consistency,
        "manifest_sample_ids_missing_label_files": missing_labels,
        "manifest_sample_ids_missing_event_files": missing_events,
        "label_file_sample_ids_absent_from_manifest": sorted(label_stems - manifest_ids),
        "event_file_sample_ids_absent_from_manifest": sorted(event_stems - manifest_ids),
        "source_issues": sorted(set(issues)),
        "canonical_identity_mapping": "paused: no independently verified canonical mapping is supplied; local label strings remain unverified source strings",
    }


def _simulate_synthetic(registration: dict[str, Any]) -> dict[str, np.ndarray]:
    settings = registration["settings"]
    seeds = np.asarray(settings["seeds"], dtype=np.int64)
    target_count = int(settings["targets"])
    subject_count = int(settings["train_subjects"]) + int(settings["test_subjects"])
    length = int(settings["length_per_subject"])
    actions = np.empty((seeds.size, subject_count, length), dtype=np.int8)
    noise = np.empty((seeds.size, subject_count, length, int(settings["outputs"])), dtype=np.float64)
    input_permutations = np.empty(
        (seeds.size, 2, subject_count, target_count), dtype=np.int64
    )
    output_permutations = np.empty(
        (seeds.size, 2, subject_count, int(settings["outputs"])), dtype=np.int64
    )

    for seed_index, seed in enumerate(seeds):
        rng = np.random.default_rng(int(seed))
        actions[seed_index] = rng.integers(0, target_count, size=(subject_count, length))
        noise[seed_index] = rng.normal(
            loc=0.0,
            scale=SYNTHETIC_NOISE_SIGMA,
            size=(subject_count, length, int(settings["outputs"])),
        )
        common_map = rng.permutation(target_count)
        input_permutations[seed_index, 0] = common_map
        output_permutations[seed_index, 0] = common_map
        for subject_index in range(subject_count):
            # Input target j and observed cell j remain aligned within each
            # recording; only the cross-recording identity is scrambled.
            local_map = rng.permutation(target_count)
            input_permutations[seed_index, 1, subject_index] = local_map
            output_permutations[seed_index, 1, subject_index] = local_map

    return {
        "seeds": seeds,
        "physical_action_indices": actions,
        "physical_output_noise": noise,
        "input_permutations": input_permutations,
        "output_permutations": output_permutations,
        "physical_operator": SYNTHETIC_OPERATOR.copy(),
        "synthetic_noise_sigma": np.asarray(SYNTHETIC_NOISE_SIGMA, dtype=np.float64),
    }


def _synthetic_metrics(arrays: dict[str, np.ndarray], registration: dict[str, Any]) -> dict[str, Any]:
    settings = registration["settings"]
    criteria = registration["support_criteria"]
    seeds = np.asarray(arrays["seeds"], dtype=np.int64)
    action_indices = np.asarray(arrays["physical_action_indices"], dtype=np.int64)
    output_noise = np.asarray(arrays["physical_output_noise"], dtype=np.float64)
    input_permutations = np.asarray(arrays["input_permutations"], dtype=np.int64)
    output_permutations = np.asarray(arrays["output_permutations"], dtype=np.int64)
    operator = np.asarray(arrays["physical_operator"], dtype=np.float64)
    noise_sigma = float(np.asarray(arrays["synthetic_noise_sigma"]).item())
    targets = int(settings["targets"])
    outputs = int(settings["outputs"])
    train_subjects = int(settings["train_subjects"])
    test_subjects = int(settings["test_subjects"])
    subject_count = train_subjects + test_subjects
    eye = np.eye(targets, dtype=np.float64)
    subject_nrmse = np.empty((seeds.size, 2, test_subjects), dtype=np.float64)
    observed_subject_nrmse = np.empty_like(subject_nrmse)
    pooled_operators = np.empty((seeds.size, 2, targets, outputs), dtype=np.float64)

    for seed_index in range(seeds.size):
        for condition_index in range(2):
            local_inputs: list[np.ndarray] = []
            noisy_outputs: list[np.ndarray] = []
            clean_outputs: list[np.ndarray] = []
            for subject_index in range(subject_count):
                input_map = input_permutations[seed_index, condition_index, subject_index]
                output_map = output_permutations[seed_index, condition_index, subject_index]
                local_action_indices = np.argsort(input_map)[action_indices[seed_index, subject_index]]
                x_local = eye[local_action_indices]
                y_clean_physical = eye[action_indices[seed_index, subject_index]] @ operator.T
                y_noisy_physical = y_clean_physical + output_noise[seed_index, subject_index]
                local_inputs.append(x_local)
                clean_outputs.append(y_clean_physical[:, output_map])
                noisy_outputs.append(y_noisy_physical[:, output_map])

            x_fit = np.concatenate(local_inputs[:train_subjects], axis=0)
            y_fit = np.concatenate(noisy_outputs[:train_subjects], axis=0)
            coefficients, _, _, _ = np.linalg.lstsq(x_fit, y_fit, rcond=None)
            pooled_operators[seed_index, condition_index] = coefficients
            for test_offset in range(test_subjects):
                subject_index = train_subjects + test_offset
                prediction = local_inputs[subject_index] @ coefficients
                reference = clean_outputs[subject_index]
                denominator = np.sqrt(np.mean((reference - reference.mean(axis=0)) ** 2))
                if not np.isfinite(denominator) or denominator <= 0:
                    raise ValueError("synthetic held-out signal has no finite output variation")
                residual = prediction - reference
                subject_nrmse[seed_index, condition_index, test_offset] = (
                    np.sqrt(np.mean(residual ** 2)) / denominator
                )
                observed_subject_nrmse[seed_index, condition_index, test_offset] = (
                    np.sqrt(np.mean((prediction - noisy_outputs[subject_index]) ** 2))
                    / denominator
                )

    common_by_seed = subject_nrmse[:, 0].mean(axis=1)
    permuted_by_seed = subject_nrmse[:, 1].mean(axis=1)
    common_limit = float(criteria["common_permutation_nrmse_lt"])
    permuted_limit = float(criteria["permuted_naive_nrmse_gt"])
    return {
        "seed_values": seeds.tolist(),
        "condition_order": list(_CONDITION_NAMES),
        "physical_operator": operator.tolist(),
        "synthetic_noise_sigma": noise_sigma,
        "noise_choice": "fixed in source before first execution; iid additive output noise, sigma=0.01",
        "maps_are_synthetic_privileged_information": True,
        "permutation_convention": "Each map gives physical identity at a local coordinate. Input targets and output cells use the SAME map within a subject; independent-permutation subjects have independent maps. The common-control map is shared across subjects.",
        "pooled_operator_coefficient_orientation": "input-coordinate by output-coordinate",
        "fit_uses_training_subjects_only": True,
        "test_outcomes_used_for_fit_or_calibration": False,
        "prediction_nrmse_definition": "per held-out subject: RMSE(prediction, noiseless conditional mean) divided by RMS of that subject's centered noiseless output; then average the four subject-level NRMSE values within seed. Noisy observed-output errors are secondary.",
        "held_out_subject_nrmse_by_seed_and_condition": subject_nrmse.tolist(),
        "observed_output_nrmse_by_seed_and_condition": observed_subject_nrmse.tolist(),
        "common_permutation_nrmse_by_seed": common_by_seed.tolist(),
        "independent_permutation_nrmse_by_seed": permuted_by_seed.tolist(),
        "common_permutation_nrmse_mean_and_range": {
            "mean": float(common_by_seed.mean()),
            "min": float(common_by_seed.min()),
            "max": float(common_by_seed.max()),
        },
        "independent_permutation_nrmse_mean_and_range": {
            "mean": float(permuted_by_seed.mean()),
            "min": float(permuted_by_seed.min()),
            "max": float(permuted_by_seed.max()),
        },
        "pooled_operator_estimates_input_by_output_by_seed_condition": pooled_operators.tolist(),
        "criteria": {
            "common_permutation_below_registered_limit_for_every_seed": bool(
                np.all(common_by_seed < common_limit)
            ),
            "independent_permutation_above_registered_limit_for_every_seed": bool(
                np.all(permuted_by_seed > permuted_limit)
            ),
        },
    }


def _metrics(arrays: dict[str, np.ndarray], registration: dict[str, Any]) -> dict[str, Any]:
    return {
        "real_data_audit": _real_audit(arrays),
        "synthetic_subject_pooling": _synthetic_metrics(arrays, registration),
    }


def _assert_close(saved: Any, recomputed: Any, path: str = "metrics") -> None:
    if isinstance(recomputed, dict):
        if not isinstance(saved, dict) or saved.keys() != recomputed.keys():
            raise ValueError(f"saved {path} structure does not match recomputed metrics")
        for key, value in recomputed.items():
            _assert_close(saved[key], value, f"{path}.{key}")
    elif isinstance(recomputed, list):
        if not isinstance(saved, list) or len(saved) != len(recomputed):
            raise ValueError(f"saved {path} list does not match recomputed metrics")
        for index, (saved_value, value) in enumerate(zip(saved, recomputed)):
            _assert_close(saved_value, value, f"{path}[{index}]")
    elif isinstance(recomputed, bool) or isinstance(recomputed, str) or recomputed is None:
        if saved != recomputed:
            raise ValueError(f"saved {path} differs from recomputed value")
    elif isinstance(recomputed, (int, float)):
        if not np.isclose(float(saved), float(recomputed), rtol=1e-12, atol=1e-14):
            raise ValueError(f"saved {path} differs from recomputed value")
    else:
        raise TypeError(f"unsupported metric value at {path}: {type(recomputed).__name__}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, choices=(1,), required=True)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    registration = load_registration("C05", args.round)

    if args.recompute:
        report, arrays = read_experiment("C05", args.round)
        metrics = _metrics(arrays, registration)
        _assert_close(report["metrics"], metrics)
        print(json.dumps({"card_id": "C05", "round": args.round,
                          "recomputed_metrics": metrics,
                          "saved_metrics_match": True}, indent=2, sort_keys=True,
                         allow_nan=False))
        return

    arrays = _read_real_sources(registration)
    arrays.update(_simulate_synthetic(registration))
    metrics = _metrics(arrays, registration)
    synthetic = metrics["synthetic_subject_pooling"]
    common_ok = synthetic["criteria"][
        "common_permutation_below_registered_limit_for_every_seed"
    ]
    permuted_ok = synthetic["criteria"][
        "independent_permutation_above_registered_limit_for_every_seed"
    ]
    independent_by_seed = synthetic["independent_permutation_nrmse_by_seed"]
    independent_limit = registration["support_criteria"]["permuted_naive_nrmse_gt"]
    if common_ok and permuted_ok:
        pooling_verdict = "supported_in_fixture"
    elif common_ok and all(value <= independent_limit for value in independent_by_seed):
        pooling_verdict = "refuted_in_fixture"
    else:
        pooling_verdict = "unresolved"
    report = {
        "hypothesis": registration["hypothesis"],
        "criteria": registration["support_criteria"],
        "metrics": metrics,
        "verdict": {
            "real_identity_transfer_claim": "paused_missing_evidence",
            "real_identity_transfer_pause_reason": "No independently verified cross-recording identity map is supplied; local labels remain source strings.",
            "synthetic_pooling_mechanism": pooling_verdict,
            "scope": "Real labels are audited source strings, not verified identities. Synthetic maps are privileged ground truth for a mechanism counterexample only.",
        },
    }
    save_experiment("C05", args.round, report, arrays, source=__file__)


if __name__ == "__main__":
    main()
