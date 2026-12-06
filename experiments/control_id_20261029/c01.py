"""C01: local Randi provenance audit and a separate synthetic counterexample.

The local audit is read-only.  In particular, event end_frame and
 duration_frames are importer-derived from the configured 15 s template, not
measurements of a delivered laser offset.  The synthetic fixture is not a
claim about physical stimulus variation in the source experiment.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from experiment_io import ROOT, load_registration, read_experiment, save_experiment, sha256_file

_TEXT_SUFFIXES = {".csv", ".json", ".txt", ".yaml", ".yml", ".xml"}
_PHYSICAL_NAME_TERMS = (
    "duration", "pulse_width", "offset", "dose", "power", "laser",
    "calibrat", "delivered", "light_command", "stimulus_end", "pulse_end",
)
_PHYSICAL_TEXT_RE = re.compile(
    r"duration|dose|power|laser|calibrat|offset|pulse[ _-]*width|"
    r"deliver(?:ed|y)|light[ _-]*command|stimulus[ _-]*end|pulse[ _-]*end",
    re.IGNORECASE,
)


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.parent.resolve()))
    except ValueError:
        return str(path)


def _root_inventory(root: Path, *, inspect_text: bool) -> dict[str, Any]:
    """Inventory a named local export root without opening large data arrays."""
    if not root.is_dir():
        return {
            "root": str(root),
            "present": False,
            "file_count": 0,
            "suffix_counts": {},
            "total_bytes": 0,
            "files": [],
            "metadata_sha256": [],
            "candidate_files": [],
            "content_hits": [],
        }

    files: list[dict[str, Any]] = []
    hashes: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    content_hits: list[dict[str, Any]] = []
    suffix_counts: Counter[str] = Counter()
    total_bytes = 0
    root_resolved = root.resolve()

    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        resolved = path.resolve()
        if not resolved.is_relative_to(root_resolved):
            continue
        size = path.stat().st_size
        suffix = path.suffix.lower() or "(none)"
        relative = str(path.relative_to(root))
        suffix_counts[suffix] += 1
        total_bytes += size
        files.append({"path": relative, "bytes": int(size), "suffix": suffix})

        name_hits = [term for term in _PHYSICAL_NAME_TERMS if term in path.name.lower()]
        if name_hits:
            candidates.append({
                "path": relative,
                "bytes": int(size),
                "evidence": "filename_candidate",
                "matched_terms": name_hits,
            })

        # Exported fluorescence matrices and generated array stores are large;
        # inventory them, but never read/hash their payloads for this metadata audit.
        is_gcamp = path.name.lower().endswith("_gcamp.txt")
        is_small_text = suffix in _TEXT_SUFFIXES and size <= 1_000_000 and not is_gcamp
        if is_small_text:
            if inspect_text:
                text = path.read_text(encoding="utf-8", errors="replace")
                matches: list[dict[str, Any]] = []
                for line_number, line in enumerate(text.splitlines(), start=1):
                    if _PHYSICAL_TEXT_RE.search(line):
                        matches.append({"line": line_number, "text": line[:240]})
                        if len(matches) == 8:
                            break
                if matches:
                    content_hits.append({"path": relative, "matches": matches})
                    candidates.append({
                        "path": relative,
                        "bytes": int(size),
                        "evidence": "content_candidate",
                        "matched_terms": sorted({
                            match.group(0).lower()
                            for line in text.splitlines()
                            for match in _PHYSICAL_TEXT_RE.finditer(line)
                        }),
                    })
            # Hash local source/metadata text, not large gcamp arrays.
            hashes.append({
                "path": _relative(path),
                "bytes": int(size),
                "sha256": sha256_file(path),
            })

    return {
        "root": str(root),
        "present": True,
        "file_count": len(files),
        "suffix_counts": dict(sorted(suffix_counts.items())),
        "total_bytes": int(total_bytes),
        "files": files,
        "metadata_sha256": hashes,
        "candidate_files": candidates,
        "content_hits": content_hits,
    }


def _load_local_audit(registration: dict[str, Any]) -> dict[str, Any]:
    manifest_path = (ROOT / registration["settings"]["real_manifest"]).resolve()
    export_root = ROOT.parent / "exported_data"
    data_root = manifest_path.parent
    events_root = data_root / "opto_events"
    importer_path = ROOT / "data" / "ingest_randi.py"

    manifest_rows: list[dict[str, str]] = []
    manifest_fields: list[str] = []
    manifest_hash: str | None = None
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            manifest_fields = list(reader.fieldnames or [])
            manifest_rows = [dict(row) for row in reader]
        manifest_hash = sha256_file(manifest_path)

    event_files: list[dict[str, Any]] = []
    event_parse_errors: list[dict[str, Any]] = []
    missing_event_files: list[str] = []
    manifest_ids = {row.get("sample_id", "") for row in manifest_rows}
    if events_root.is_dir():
        paths = sorted(events_root.glob("*.json"), key=lambda path: path.name)
    else:
        paths = []
    seen_event_ids: set[str] = set()
    for path in paths:
        event_hash = sha256_file(path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            event_parse_errors.append({
                "path": _relative(path),
                "bytes": int(path.stat().st_size),
                "sha256": event_hash,
                "error": f"{type(error).__name__}: {error}",
            })
            continue
        events = payload.get("events", []) if isinstance(payload, dict) else None
        if not isinstance(events, list) or any(not isinstance(event, dict) for event in events):
            event_parse_errors.append({
                "path": _relative(path),
                "bytes": int(path.stat().st_size),
                "sha256": event_hash,
                "error": "ValueError: expected a JSON object with an events list of objects",
            })
            continue
        sample_id = str(payload.get("sample_id", path.stem))
        seen_event_ids.add(sample_id)
        event_files.append({
            "path": _relative(path),
            "bytes": int(path.stat().st_size),
            "sha256": event_hash,
            "sample_id": sample_id,
            "top_level_fields": sorted(payload),
            "target_index_base": payload.get("target_index_base"),
            "frame_index_base": payload.get("frame_index_base"),
            "target_vocab": payload.get("target_vocab"),
            "events": events,
        })
    for sample_id in sorted(manifest_ids - seen_event_ids):
        if sample_id:
            missing_event_files.append(str(events_root / f"{sample_id}.json"))

    raw_inventory = _root_inventory(export_root, inspect_text=True)
    generated_inventory = _root_inventory(data_root, inspect_text=True)
    raw_candidates = raw_inventory["candidate_files"]

    source_hashes: list[dict[str, Any]] = []
    if manifest_hash is not None:
        source_hashes.append({
            "path": _relative(manifest_path),
            "bytes": int(manifest_path.stat().st_size),
            "sha256": manifest_hash,
        })
    source_hashes.extend({
        "path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]
    } for item in event_files)
    source_hashes.extend({
        "path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]
    } for item in event_parse_errors)
    source_hashes.extend(raw_inventory["metadata_sha256"])
    source_hashes.extend(generated_inventory["metadata_sha256"])
    if importer_path.is_file():
        source_hashes.append({
            "path": _relative(importer_path),
            "bytes": int(importer_path.stat().st_size),
            "sha256": sha256_file(importer_path),
        })

    return {
        "manifest": {
            "path": str(manifest_path),
            "present": manifest_path.is_file(),
            "sha256": manifest_hash,
            "header_fields": manifest_fields,
            "rows": manifest_rows,
        },
        "event_json_files": event_files,
        "event_json_parse_errors": event_parse_errors,
        "missing_event_files_for_manifest_rows": missing_event_files,
        "event_json_sample_ids_without_manifest_rows": sorted(seen_event_ids - manifest_ids),
        "raw_export_inventory": raw_inventory,
        "generated_randi_export_inventory": generated_inventory,
        "importer_source": {
            "path": str(importer_path),
            "present": importer_path.is_file(),
            "sha256": sha256_file(importer_path) if importer_path.is_file() else None,
        },
        "source_hashes": source_hashes,
        "event_semantics": (
            "The exporter constructs end_frame by clipping start_frame + the configured "
            "15 s template length; duration_frames is end_frame - start_frame. These are "
            "importer-derived fields, not measured laser offsets or delivered durations."
        ),
        "physical_equivalence_claim": (
            "UNRESOLVED: local records do not establish physical command onset/offset or "
            "delivered optical dose. Source onset indices and generated template metadata "
            "are not independent physical calibration."
            if not raw_candidates else
            "UNRESOLVED: candidate raw-source metadata requires semantic review; no "
            "physical equivalence is claimed from filename/content matches alone."
        ),
        "raw_source_candidate_files": raw_candidates,
        "scope_roots": [str(export_root), str(data_root)],
        "excluded_payloads": (
            "Large *_gcamp.txt fluorescence matrices and generated .npy arrays were only "
            "inventoried by filename/size/type; their payloads were neither read nor hashed."
        ),
    }


def _number_or_none(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _audit_metrics(audit: dict[str, Any]) -> dict[str, Any]:
    manifest = audit["manifest"]
    rows = manifest["rows"]
    fields = manifest["header_fields"]
    profiles: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    normalizations: list[dict[str, Any]] = []
    for row in rows:
        sample_id = row.get("sample_id", "")
        profile_key = (
            row.get("dt_s") or "", row.get("pulse_levels") or "",
            row.get("pulse_widths_frames") or "", row.get("pulse_duration_s") or "",
        )
        profiles[profile_key] = {
            "dt_s": profile_key[0],
            "pulse_levels": profile_key[1],
            "pulse_widths_frames": profile_key[2],
            "pulse_duration_s": profile_key[3],
        }
        normalization_fields = (
            "preprocess_scale", "preprocess_range", "observation_space",
            "physical_calibration",
        )
        normalizations.append({
            "sample_id": sample_id,
            "fields_present": [name for name in normalization_fields if name in row],
            "values": {name: row.get(name) for name in normalization_fields if name in row},
        })

    event_files = audit["event_json_files"]
    event_records = [event for item in event_files for event in item["events"]]
    event_field_counts: Counter[str] = Counter()
    for event in event_records:
        event_field_counts.update(event.keys())
    all_event_fields = sorted(event_field_counts)
    with_end = [event for event in event_records if "end_frame" in event]
    with_duration = [event for event in event_records if "duration_frames" in event]
    duration_keys = ("start_frame", "end_frame", "duration_frames")
    consistent_derived_duration = sum(
        1 for event in event_records
        if all(key in event for key in duration_keys)
        and all(_number_or_none(event[key]) is not None for key in duration_keys)
        and _number_or_none(event["end_frame"]) - _number_or_none(event["start_frame"])
        == _number_or_none(event["duration_frames"])
    )
    duration_values = sorted({
        value for row in rows
        if (value := _number_or_none(row.get("pulse_duration_s"))) is not None
    })
    return {
        "manifest_row_count": len(rows),
        "manifest_field_names": fields,
        "manifest_fields_missing_from_all_rows": [
            name for name in fields
            if not any(row.get(name) not in (None, "") for row in rows)
        ],
        "constructed_template_profiles": [profiles[key] for key in sorted(profiles)],
        "distinct_constructed_pulse_duration_s": duration_values,
        "normalization_by_manifest_row": normalizations,
        "manifest_independent_physical_field_candidates": [
            name for name in fields
            if re.search(r"duration|dose|laser|power|calibrat|offset", name, re.IGNORECASE)
            and name not in {"pulse_duration_s"}
        ],
        "event_json_file_count": len(event_files),
        "event_json_event_count": len(event_records),
        "event_json_top_level_field_names": sorted({
            name for item in event_files for name in item["top_level_fields"]
        }),
        "event_json_event_field_names": all_event_fields,
        "event_json_event_field_occurrences": dict(sorted(event_field_counts.items())),
        "event_rows_with_end_frame": len(with_end),
        "event_rows_with_duration_frames": len(with_duration),
        "event_rows_matching_derived_end_minus_start_duration": consistent_derived_duration,
        "missing_event_file_count": len(audit["missing_event_files_for_manifest_rows"]),
        "raw_export_file_count": audit["raw_export_inventory"]["file_count"],
        "raw_export_suffix_counts": audit["raw_export_inventory"]["suffix_counts"],
        "raw_export_text_metadata_hash_count": len(audit["raw_export_inventory"]["metadata_sha256"]),
        "event_json_parse_error_count": len(audit["event_json_parse_errors"]),
        "raw_source_physical_evidence_candidate_count": len({
            item["path"] for item in audit["raw_source_candidate_files"]
        }),
        "physical_equivalence_status": (
            "unresolved_candidate_review" if audit["raw_source_candidate_files"]
            else "paused_missing_evidence"
        ),
        "independent_physical_duration_dose_evidence_verified": False,
        "candidate_raw_metadata_requires_review": bool(audit["raw_source_candidate_files"]),
        "physical_equivalence_claim": audit["physical_equivalence_claim"],
    }


def _plant_response(input_signal: np.ndarray, a: float, b: float) -> np.ndarray:
    response = np.zeros(input_signal.size, dtype=np.float64)
    state = 0.0
    for time_index, value in enumerate(input_signal):
        state = a * state + b * float(value)
        response[time_index] = state
    return response


def _synthetic_fixture(settings: dict[str, Any]) -> dict[str, np.ndarray]:
    horizon = int(settings["horizon"])
    dt_s = float(settings["dt_s"])
    widths = np.asarray(settings["actual_width_frames"], dtype=np.int64)
    actual = np.zeros((widths.size, horizon), dtype=np.float64)
    for index, width in enumerate(widths):
        actual[index, :int(width)] = 1.0

    template = np.repeat(
        np.asarray([3.0, 1.5, 0.75], dtype=np.float64),
        np.asarray([10, 10, 10], dtype=np.int64),
    )
    encoded = np.zeros((widths.size, horizon), dtype=np.float64)
    encoded[:, :min(horizon, template.size)] = template[:horizon]
    a = float(settings["plant_a"])
    b = float(settings["plant_b"])
    true_output = np.stack([_plant_response(signal, a, b) for signal in actual])
    encoded_output = np.stack([_plant_response(signal, a, b) for signal in encoded])
    mixture_prediction = np.mean(true_output, axis=0)
    return {
        "actual_width_frames": widths,
        "response_time_s": (np.arange(horizon, dtype=np.float64) + 1.0) * dt_s,
        "actual_input": actual,
        "encoded_input": encoded,
        "true_output": true_output,
        "encoded_output": encoded_output,
        "equal_mixture_prediction": mixture_prediction,
    }


def _synthetic_metrics(arrays: dict[str, np.ndarray], registration: dict[str, Any]) -> dict[str, Any]:
    settings = registration["settings"]
    criteria = registration["support_criteria"]
    encoded_difference = float(np.max(np.abs(arrays["encoded_input"][0] - arrays["encoded_input"][1])))
    output_difference = arrays["true_output"][0] - arrays["true_output"][1]
    response_separation = float(np.sqrt(np.mean(output_difference ** 2)))
    mixture = np.mean(arrays["true_output"], axis=0)
    mixture_array_difference = float(
        np.max(np.abs(arrays["equal_mixture_prediction"] - mixture))
    )
    equal_mixture_mse = float(np.sum(output_difference ** 2) / (4.0 * output_difference.size))
    prediction_spread = float(
        np.max(np.abs(arrays["encoded_output"][0] - arrays["encoded_output"][1]))
    )
    encoded_match = encoded_difference < float(criteria["encoded_max_difference_lt"])
    response_cutoff = float(criteria["true_response_rms_separation_gt"])
    response_separated = response_separation > response_cutoff
    if encoded_match and response_separated:
        counterexample_status = "supported_in_fixture"
    elif not encoded_match or math.isclose(
        response_separation, response_cutoff, rel_tol=1e-10, abs_tol=1e-12
    ):
        counterexample_status = "unresolved"
    else:
        counterexample_status = "refuted_in_fixture"
    return {
        "actual_width_frames": [int(value) for value in arrays["actual_width_frames"]],
        "actual_width_seconds": [
            float(value) * float(settings["dt_s"]) for value in arrays["actual_width_frames"]
        ],
        "encoded_max_difference": encoded_difference,
        "true_response_rms_separation": response_separation,
        "minimum_equal_mixture_mse": equal_mixture_mse,
        "equal_mixture_prediction_saved_array_max_abs_difference": mixture_array_difference,
        "encoded_prediction_max_difference": prediction_spread,
        "encoded_inputs_match_registered_cutoff": bool(encoded_match),
        "true_responses_exceed_registered_separation_cutoff": bool(response_separated),
        "counterexample_supported_by_registered_criteria": bool(encoded_match and response_separated),
        "counterexample_status": counterexample_status,
        "interpretation": (
            "A deterministic fixture showing information loss under this chosen encoding only; "
            "it does not establish varying delivered pulse durations or dose in real experiments."
        ),
    }


def _calculate_metrics(
    arrays: dict[str, np.ndarray], audit: dict[str, Any], registration: dict[str, Any]
) -> dict[str, Any]:
    return {
        "local_audit": _audit_metrics(audit),
        "synthetic_counterexample": _synthetic_metrics(arrays, registration),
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
    audit = _load_local_audit(registration)
    arrays = _synthetic_fixture(registration["settings"])
    metrics = _calculate_metrics(arrays, audit, registration)
    synthetic = metrics["synthetic_counterexample"]
    verdict = {
        "synthetic_information_loss_counterexample": synthetic["counterexample_status"],
        "physical_equivalence": metrics["local_audit"]["physical_equivalence_status"],
    }
    report = {
        "card_id": "C01",
        "round": 1,
        "scope": "Read-only local metadata audit plus a separate deterministic synthetic fixture.",
        "metrics": metrics,
        "local_audit_records": audit,
        "verdict": verdict,
        "scientific_limits": [
            "Importer-generated end_frame and duration_frames are not measured laser offsets.",
            "pulse_duration_s and the three-level pulse template describe importer construction, not delivered light.",
            "The exported source-start frame indices do not provide independent optical onset/offset calibration or dose.",
            "No source download, biological inference, or physical-equivalence claim is made.",
        ],
    }
    save_experiment("C01", 1, report, arrays, source=__file__)


def _recompute(round_number: int, registration: dict[str, Any]) -> None:
    report, arrays = read_experiment("C01", round_number)
    recalculated = _calculate_metrics(arrays, report["local_audit_records"], registration)
    agrees = _same_value(report["metrics"], recalculated)
    print(json.dumps({
        "card_id": "C01",
        "round": round_number,
        "recomputed_metrics": recalculated,
        "matches_saved_metrics": agrees,
        "comparison_tolerance": {"rtol": 1e-10, "atol": 1e-12},
    }, indent=2, sort_keys=True, allow_nan=False))
    if not agrees:
        raise AssertionError("recomputed C01 metrics differ from saved result")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    registration = load_registration("C01", args.round)
    if args.recompute:
        _recompute(args.round, registration)
    else:
        _run(registration)


if __name__ == "__main__":
    main()
