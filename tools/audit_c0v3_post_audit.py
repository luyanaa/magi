#!/usr/bin/env python3
"""Create a non-overwriting, post-hoc C0v3 diagnostic supplement.

This tool verifies frozen inputs and stored bases, then re-scores no models: it
only reprojects existing eligible bases onto the already-scored target test
coordinates and partitions the resulting reconstruction energy by channel set.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

for _thread_var in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_var] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
C0 = ROOT / "results" / "closure" / "c0"
PROTOCOL_PATH = C0 / "c0v3_masked_union_protocol.json"
AUDIT_PATH = C0 / "c0v3_masked_union_audit.json"
OUTPUT_PATH = C0 / "c0v3_post_audit_supplement.json"
HISTORICAL_INVENTORY_SHA256 = "0c830ac03262097bb88a89f21ef65789f7a02b490e40e1962c099d7e2ced0549"
FROZEN_SHA256 = {
    "results/closure/c0/c0v3_masked_union_protocol.json": "2ea49e702746fe410617ddc52e99c0517261b2807995fffbcb3ae731880f1360",
    "results/closure/c0/c0v3_masked_union_audit.json": "5958a06c0ef05ea1f6739c4201ab1fd44580bd7cae749ec2363114dce5b3cce0",
    "tools/audit_c0v3_masked_union.py": "b968a313d10fba5739e5af057475ae423c6de41afaba34ad3754584616ef0efa",
    "tools/recover_c0v3_masked_union.py": "c13575e0c7523e3cbc2681ee7bbed7f67611a45aaafabc5d07b2dd5138fa158c",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def check_file(path: Path, expected: str, label: str) -> str:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {actual} != {expected}")
    return actual


def canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def finite_mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def failure_reasons(attempt: dict[str, Any]) -> list[str]:
    diagnostics = attempt.get("diagnostics") or {}
    gates = diagnostics.get("numeric_gates") or {}
    failed = [name for name, passed in gates.items() if passed is not True]
    optimizer = attempt.get("optimizer") or {}
    if optimizer.get("success") is not True and "optimizer_success" not in failed:
        failed.append("optimizer_success")
    return sorted(failed)


def target_equal_bounds(rows: list[dict[str, Any]], value_key: str, targets: list[str], expected_per_target: int) -> dict[str, Any]:
    by_target: dict[str, list[dict[str, Any]]] = {target: [] for target in targets}
    for row in rows:
        by_target[str(row["target_sample_id"])].append(row)
    if set(by_target) != set(targets) or any(len(values) != expected_per_target for values in by_target.values()):
        raise ValueError(f"Unexpected planned target coverage for {value_key}")
    target_complete_case: dict[str, float | None] = {}
    target_bounds: dict[str, list[float]] = {}
    missing_total = 0
    for target, target_rows in by_target.items():
        known = [float(row[value_key]) for row in target_rows if row.get(value_key) is not None and np.isfinite(float(row[value_key]))]
        missing_rows = [row for row in target_rows if row.get(value_key) is None or not np.isfinite(float(row[value_key]))]
        if any(row.get("contrast_lower_bound") is None or row.get("contrast_upper_bound") is None for row in missing_rows):
            raise ValueError(f"Missing contrast lacks a paired-score algebraic bound: {target}")
        missing_total += len(missing_rows)
        target_complete_case[target] = finite_mean(known)
        target_bounds[target] = [
            (sum(known) + sum(float(row["contrast_lower_bound"]) for row in missing_rows)) / expected_per_target,
            (sum(known) + sum(float(row["contrast_upper_bound"]) for row in missing_rows)) / expected_per_target,
        ]
    complete = [value for value in target_complete_case.values() if value is not None]
    return {
        "contrast": value_key,
        "planned_rows": expected_per_target * len(targets),
        "observed_rows": expected_per_target * len(targets) - missing_total,
        "missing_rows": missing_total,
        "complete_case_equal_target_mean": finite_mean(complete),
        "complete_case_target_means": target_complete_case,
        "algebraic_equal_target_bound": [
            float(np.mean([target_bounds[target][0] for target in targets])),
            float(np.mean([target_bounds[target][1] for target in targets])),
        ],
        "per_target_planned_bounds": target_bounds,
        "assumption": "Each missing R is restricted to [0,1]; the paired observed comparator is retained to bound the missing contrast. No missing-at-random assumption, imputation, or confidence interval.",
    }

def collapse_to_target_seed(rows: list[dict[str, Any]], value_key: str, reference_key: str) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["target_sample_id"]), int(row["seed"])), []).append(row)
    result = []
    for (target_id, seed), seed_rows in sorted(grouped.items(), key=lambda item: (int(item[0][0]), item[0][1])):
        seed_rows = sorted(seed_rows, key=lambda row: int(row["fold"]))
        if len(seed_rows) != 5 or [int(row["fold"]) for row in seed_rows] != list(range(5)):
            raise ValueError(f"Unexpected fold coverage for target {target_id}, seed {seed}")
        references = [float(row[reference_key]) for row in seed_rows]
        values = [row.get(value_key) for row in seed_rows]
        known = [float(value) for value in values if value is not None and np.isfinite(float(value))]
        missing_indexes = [index for index, value in enumerate(values) if value is None or not np.isfinite(float(value))]
        result.append({
            "target_sample_id": target_id,
            "seed": seed,
            "contrast_value": finite_mean(known) if not missing_indexes else None,
            "contrast_lower_bound": (sum(known) - sum(references[index] for index in missing_indexes)) / 5,
            "contrast_upper_bound": (sum(known) + sum(1.0 - references[index] for index in missing_indexes)) / 5,
        })
    return result


def collapse_identity_seed(values_by_fold: dict[tuple[str, int], dict[int, dict[str, float | None]]]) -> list[dict[str, Any]]:
    result = []
    for (target_id, seed), folds in sorted(values_by_fold.items(), key=lambda item: (int(item[0][0]), item[0][1])):
        if sorted(folds) != list(range(5)):
            raise ValueError(f"Unexpected identity-score folds for target {target_id}, seed {seed}")
        observed_deltas = []
        missing_lowers = []
        missing_uppers = []
        for fold in range(5):
            correct = folds[fold].get("correct")
            shuffled = folds[fold].get("shuffled")
            if correct is not None and shuffled is not None:
                observed_deltas.append(float(correct) - float(shuffled))
            elif correct is None and shuffled is not None:
                missing_lowers.append(-float(shuffled))
                missing_uppers.append(1.0 - float(shuffled))
            elif correct is not None and shuffled is None:
                missing_lowers.append(float(correct) - 1.0)
                missing_uppers.append(float(correct))
            else:
                missing_lowers.append(-1.0)
                missing_uppers.append(1.0)
        missing_count = 5 - len(observed_deltas)
        result.append({
            "target_sample_id": target_id,
            "seed": seed,
            "correct_minus_shuffled": finite_mean(observed_deltas) if missing_count == 0 else None,
            "contrast_lower_bound": (sum(observed_deltas) + sum(missing_lowers)) / 5,
            "contrast_upper_bound": (sum(observed_deltas) + sum(missing_uppers)) / 5,
        })
    return result



def main() -> None:
    sidecar = OUTPUT_PATH.with_suffix(OUTPUT_PATH.suffix + ".sha256")
    if OUTPUT_PATH.exists() or sidecar.exists():
        raise FileExistsError(f"Refusing to overwrite supplement or sidecar: {OUTPUT_PATH}")

    verified_frozen = {
        name: check_file(ROOT / name, digest, name)
        for name, digest in FROZEN_SHA256.items()
    }
    protocol = load_json(PROTOCOL_PATH)
    audit = load_json(AUDIT_PATH)
    if audit.get("protocol_manifest_sha256") != verified_frozen["results/closure/c0/c0v3_masked_union_protocol.json"]:
        raise ValueError("Audit does not reference the frozen C0v3 protocol")
    if protocol.get("schema") != "magi_c0v3_masked_union_protocol_v1":
        raise ValueError("Unexpected C0v3 protocol schema")
    if audit.get("schema") != "magi_c0v3_masked_union_audit_v1":
        raise ValueError("Unexpected C0v3 audit schema")
    if audit.get("summary", {}).get("all_gates_passed") is not False:
        raise ValueError("Frozen all_gates_passed=false status changed")

    provenance_hashes: dict[str, str] = {}
    for item in protocol["input_provenance"]:
        for path_key, digest_key in (("calcium_path", "calcium_sha256"), ("channel_ids_path", "channel_ids_sha256")):
            path = Path(item[path_key])
            digest = str(item[digest_key])
            provenance_hashes[str(path)] = check_file(path, digest, f"input {item['sample_id']} {path_key}")
        if item.get("calcium_mask_present"):
            path = Path(item["calcium_mask_path"])
            provenance_hashes[str(path)] = check_file(path, str(item["calcium_mask_sha256"]), f"input {item['sample_id']} mask")

    from tools.audit_c0v2_2_pooling import _records_by_sample, _tderica_state
    v21b_report = load_json(Path(protocol["prior_artifacts"]["c0v2_1b_report_path"]))
    tderica_root, expected_tderica_hashes, _ = _tderica_state(v21b_report)
    if str(tderica_root) != protocol["tderica_source_path"] or expected_tderica_hashes != protocol["tderica_source_files_sha256"]:
        raise ValueError("Frozen TDE-RICA root or source hashes changed")
    tderica_hashes = {
        str(tderica_root / name): check_file(tderica_root / name, str(digest), f"TDE-RICA {name}")
        for name, digest in expected_tderica_hashes.items()
    }

    attempts = audit["fit_attempts"]
    score_rows = audit["score_results"]
    score_rows_by_key = {
        (row["fit_id"], row["evaluation_split"], int(row["fold"])): row
        for row in score_rows
        if row.get("fold") is not None
    }
    if len(attempts) != 1890 or len({item["fit_id"] for item in attempts}) != len(attempts):
        raise ValueError("Frozen fit-attempt inventory is incomplete or duplicated")
    if len(score_rows) != 9870:
        raise ValueError("Frozen calibration/test score-row inventory changed")

    basis_records = []
    basis_digest_by_path: dict[str, str] = {}
    for attempt in attempts:
        path = Path(attempt["basis_path"])
        expected = str(attempt["basis_sha256"])
        actual = check_file(path, expected, f"basis {attempt['fit_id']}")
        path_key = str(path)
        previous = basis_digest_by_path.setdefault(path_key, actual)
        if previous != actual:
            raise ValueError(f"One stored basis path has inconsistent hashes: {path}")
        basis_records.append({"fit_id": attempt["fit_id"], "basis_path": path_key, "basis_sha256": actual})
    if len(basis_records) != len(attempts):
        raise ValueError("Not every frozen basis reference was checked")
    basis_records.sort(key=lambda item: item["fit_id"])

    from tools import audit_c0v3_masked_union as runner

    c0_report = load_json(Path(protocol["prior_artifacts"]["c0_report_path"]))
    records = _records_by_sample(c0_report)
    sys.path.insert(0, str(tderica_root))
    from tderica import delayembed_batch, project  # noqa: E402

    pairs = {str(item["target_sample_id"]): item for item in protocol["design"]["target_pairs"]}
    plans = {(str(item["target_sample_id"]), int(item["width_frames"])): item for item in protocol["design"]["width_plans"]}
    target_folds: dict[tuple[str, int, int], dict[str, Any]] = {}
    raw_energy_by_target: dict[str, dict[str, float]] = {}
    window_energy_by_target_width: dict[tuple[str, int], dict[str, float]] = {}
    target_ids = sorted(pairs, key=int)
    for (target_id, width), plan in plans.items():
        pair = pairs[target_id]
        record = records[target_id]
        shared_names = set(pair["fixed_intersection_channel_names"])
        target_names = pair["target_evaluation_channel_names"]
        shared_cols = np.asarray([name in shared_names for name in target_names], dtype=bool)
        added_cols = ~shared_cols
        raw_energy = raw_energy_by_target.setdefault(target_id, {"shared": 0.0, "added": 0.0})
        window_energy = window_energy_by_target_width.setdefault((target_id, width), {"shared": 0.0, "added": 0.0})
        for fold in plan["test_folds"]:
            fold_id = int(fold["fold"])
            raw_values = runner._load_segment_values(record, target_names, fold["frame_range"])
            embedded = runner._embed_frames(raw_values, width, delayembed_batch)
            if embedded.shape[0] != int(fold["window_count"]):
                raise ValueError(f"Frozen test window count changed for target {target_id}, width {width}, fold {fold_id}")
            if width == 30:
                raw_energy["shared"] += float(np.square(raw_values[:, shared_cols]).sum())
                raw_energy["added"] += float(np.square(raw_values[:, added_cols]).sum())
            window_energy["shared"] += float(np.square(embedded[:, :, shared_cols]).sum())
            window_energy["added"] += float(np.square(embedded[:, :, added_cols]).sum())
            target_folds[(target_id, width, fold_id)] = {"embedded": embedded, "shared_cols": shared_cols, "added_cols": added_cols}

    decomposition_rows = []
    pooled_attempts = [
        item for item in attempts
        if item["model_mode"].startswith("pooled_")
        and item["identity_mode"] == "correct"
        and item["downstream_eligible"] is True
    ]
    for attempt in pooled_attempts:
        target_id = str(attempt["target_sample_id"])
        width = int(attempt["width_frames"])
        pair = pairs[target_id]
        union_names = pair["union_channel_names"]
        target_names = pair["target_evaluation_channel_names"]
        target_indices = np.asarray([union_names.index(name) for name in target_names], dtype=np.int64)
        shared_set = set(pair["fixed_intersection_channel_names"])
        shared_cols = np.asarray([name in shared_set for name in target_names], dtype=bool)
        basis = runner._load_basis(Path(attempt["basis_path"]), attempt["basis_sha256"])
        target_basis = basis[:, :, target_indices]
        flat_basis = target_basis.reshape(target_basis.shape[0], -1)
        for fold in plans[(target_id, width)]["test_folds"]:
            fold_id = int(fold["fold"])
            score = score_rows_by_key.get((attempt["fit_id"], "test", fold_id))
            if score is None or score.get("status") != "scored":
                raise ValueError(f"Eligible pooled attempt lacks a scored frozen test row: {attempt['fit_id']} fold {fold_id}")
            embedded = target_folds[(target_id, width, fold_id)]["embedded"]
            coefficients = project(embedded, target_basis)
            x = embedded.reshape(embedded.shape[0], -1)
            reconstructed = (coefficients @ flat_basis).reshape(embedded.shape)
            denominator = max(float(np.square(x).sum()), 1e-24)
            total_energy = float(np.square(reconstructed).sum()) / denominator
            shared_energy = float(np.square(reconstructed[:, :, shared_cols]).sum()) / denominator
            added_energy = float(np.square(reconstructed[:, :, ~shared_cols]).sum()) / denominator
            saved = float(score["metrics"]["projection_energy_retention_fraction"])
            if abs(total_energy - saved) > 1e-8:
                raise ValueError(f"Recomputed R differs from frozen score for {attempt['fit_id']} fold {fold_id}: {total_energy} != {saved}")
            if abs((shared_energy + added_energy) - total_energy) > 1e-10:
                raise ValueError(f"Shared/added partition does not sum to total for {attempt['fit_id']} fold {fold_id}")
            decomposition_rows.append({
                "fit_id": attempt["fit_id"], "target_sample_id": target_id,
                "width_frames": width, "regime": attempt["regime"],
                "observation_mode": attempt["observation_mode"], "seed": int(attempt["seed"]),
                "fold": fold_id, "R_saved": saved, "R_total_recomputed": total_energy,
                "R_shared_coordinate_energy": shared_energy,
                "R_added_coordinate_energy": added_energy,
            })
    if len(decomposition_rows) != 2050:
        raise ValueError(f"Expected 2,050 eligible correct-identity pooled fit-fold decompositions; got {len(decomposition_rows)}")

    decomposition_summary = []
    for regime in ("no_target_fit", "finite_calibration"):
        for width in (30, 120):
            for observation_mode in ("fixed_intersection", "masked_union", "matched_budget_union"):
                subset = [row for row in decomposition_rows if row["regime"] == regime and row["width_frames"] == width and row["observation_mode"] == observation_mode]
                target_means = {}
                for target_id in target_ids:
                    target_rows = [row for row in subset if row["target_sample_id"] == target_id]
                    target_means[target_id] = {
                        "R_total": finite_mean([row["R_total_recomputed"] for row in target_rows]),
                        "R_shared": finite_mean([row["R_shared_coordinate_energy"] for row in target_rows]),
                        "R_added": finite_mean([row["R_added_coordinate_energy"] for row in target_rows]),
                        "shared_fraction_of_projected_energy": finite_mean([
                            row["R_shared_coordinate_energy"] / row["R_total_recomputed"]
                            if row["R_total_recomputed"] > 0 else 0.0 for row in target_rows
                        ]),
                    }
                if any(target_means[target]["R_total"] is None for target in target_ids):
                    raise ValueError(f"Incomplete target coverage in decomposition summary: {regime}/{width}/{observation_mode}")
                decomposition_summary.append({
                    "regime": regime, "width_frames": width, "observation_mode": observation_mode,
                    "eligible_fit_fold_count": len(subset), "equal_target_mean_R": finite_mean([target_means[t]["R_total"] for t in target_ids]),
                    "equal_target_mean_R_shared": finite_mean([target_means[t]["R_shared"] for t in target_ids]),
                    "equal_target_mean_R_added": finite_mean([target_means[t]["R_added"] for t in target_ids]),
                    "equal_target_mean_of_target_shared_energy_fraction": finite_mean([target_means[t]["shared_fraction_of_projected_energy"] for t in target_ids]),
                    "per_target": target_means,
                    "interpretation": "Coordinate partition of one reconstruction projected with the full frozen target-restricted basis; not separate refits or causal contributions.",
                })

    target_seed_eligibility = []
    group_map: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for attempt in attempts:
        group_map.setdefault((str(attempt["target_sample_id"]), int(attempt["width_frames"]), int(attempt["seed"])), []).append(attempt)
    for (target_id, width, seed), group in sorted(group_map.items(), key=lambda item: (int(item[0][0]), item[0][1], item[0][2])):
        target_seed_eligibility.append({
            "target_sample_id": target_id, "width_frames": width, "seed": seed,
            "fit_attempt_count": len(group),
            "eligible_fit_count": sum(item.get("downstream_eligible") is True for item in group),
            "ineligible_fit_count": sum(item.get("downstream_eligible") is not True for item in group),
            "fits": [{
                "fit_id": item["fit_id"], "regime": item["regime"],
                "observation_mode": item["observation_mode"], "identity_mode": item["identity_mode"],
                "model_mode": item["model_mode"], "status": item["status"],
                "downstream_eligible": bool(item.get("downstream_eligible")),
                "observed_scalar_count": int(item["observed_scalar_count"]),
                "failed_gates": failure_reasons(item),
            } for item in sorted(group, key=lambda item: item["fit_id"])],
        })

    per_animal_counts = {}
    observed_scalar_counts = []
    for attempt in attempts:
        observed = int(attempt["observed_scalar_count"])
        observed_scalar_counts.append(observed)
        for block in attempt.get("block_observation_metadata", []):
            key = (attempt["regime"], attempt["observation_mode"], block["animal"])
            item = per_animal_counts.setdefault(key, {"fit_count": 0, "observed_scalar_count_sum": 0, "observed_scalar_count_min": None, "observed_scalar_count_max": None})
            value = int(block["observed_scalar_count"])
            item["fit_count"] += 1
            item["observed_scalar_count_sum"] += value
            item["observed_scalar_count_min"] = value if item["observed_scalar_count_min"] is None else min(item["observed_scalar_count_min"], value)
            item["observed_scalar_count_max"] = value if item["observed_scalar_count_max"] is None else max(item["observed_scalar_count_max"], value)
    observed_scalar_summary = {
        "fit_attempt_count": len(observed_scalar_counts), "total_observed_scalars_across_fit_attempts": int(sum(observed_scalar_counts)),
        "min_per_fit": int(min(observed_scalar_counts)), "median_per_fit": float(np.median(observed_scalar_counts)),
        "max_per_fit": int(max(observed_scalar_counts)),
        "per_regime_observation_mode_animal": [
            {"regime": key[0], "observation_mode": key[1], "animal": key[2], **value}
            for key, value in sorted(per_animal_counts.items())
        ],
        "warning": "Observed-scalar counts describe objective input coverage only; they are not measured-zero counts or direct loss-contribution estimates.",
    }

    comparisons = runner._comparison_rows(audit)
    calibrated = runner._calibrated_best_single_rows(comparisons, audit["calibration_source_selections"], audit)
    targets = target_ids
    planned_rows = 5  # five frozen seed-level cells, after averaging the five test folds within each target×seed
    no_target_fold_rows = [row for row in comparisons if row["regime"] == "no_target_fit" and int(row["width_frames"]) == 30 and row["observation_mode"] == "matched_budget_union" and row["identity_mode"] == "correct"]
    no_target = collapse_to_target_seed(no_target_fold_rows, "pool_minus_source_average", "R_source_average")
    calibrated_fold_rows = [row for row in calibrated if int(row["width_frames"]) == 30 and row["observation_mode"] == "matched_budget_union" and row["identity_mode"] == "correct"]
    calibrated_rows = collapse_to_target_seed(calibrated_fold_rows, "pool_minus_calibration_selected_single", "R_calibration_selected_single_source")
    identity_values: dict[tuple[str, int], dict[int, dict[str, float | None]]] = {}
    for row in score_rows:
        if row["evaluation_split"] == "test" and row["regime"] == "no_target_fit" and int(row["width_frames"]) == 30 and row["observation_mode"] == "matched_budget_union" and row["model_mode"].startswith("pooled_"):
            key = (str(row["target_sample_id"]), int(row["seed"]))
            fold = int(row["fold"])
            identity_values.setdefault(key, {}).setdefault(fold, {})[row["identity_mode"]] = runner._metric_value(row)
    identity_rows = collapse_identity_seed(identity_values)
    if len(no_target) != 35 or len(calibrated_rows) != 35 or len(identity_rows) != 35:
        raise ValueError("Failure-sensitivity coverage differs from the 7×5 frozen target×seed plan")
    sensitivity = [
        target_equal_bounds(no_target, "contrast_value", targets, planned_rows) | {"regime": "no_target_fit", "width_frames": 30, "observation_mode": "matched_budget_union", "contrast_definition": "mean over five folds of pooled minus matched single-source average, then target×seed aggregation", "complete_case_source": "eligible scored target×seed cells; missing pool values bounded against the paired observed source average"},
        target_equal_bounds(calibrated_rows, "contrast_value", targets, planned_rows) | {"regime": "finite_calibration", "width_frames": 30, "observation_mode": "matched_budget_union", "contrast_definition": "mean over five folds of pooled minus frozen calibration-selected single source, then target×seed aggregation", "complete_case_source": "frozen calibration choices and eligible scored target×seed cells; no reselection"},
        target_equal_bounds(identity_rows, "correct_minus_shuffled", targets, planned_rows) | {"regime": "no_target_fit", "width_frames": 30, "observation_mode": "matched_budget_union", "contrast_definition": "mean over five folds of correct-identity pooled R minus shuffled-identity pooled R, then target×seed aggregation", "complete_case_source": "eligible scored target×seed cells; missing side bounded against the paired observed identity score"},
    ]

    input_added_energy = []
    for target_id in target_ids:
        raw = raw_energy_by_target[target_id]
        raw_fraction = raw["added"] / max(raw["shared"] + raw["added"], 1e-24)
        for width in (30, 120):
            win = window_energy_by_target_width[(target_id, width)]
            input_added_energy.append({
                "target_sample_id": target_id, "width_frames": width,
                "raw_frame_added_channel_energy_fraction": raw_fraction,
                "delay_window_added_coordinate_energy_fraction": win["added"] / max(win["shared"] + win["added"], 1e-24),
            })

    status_counts = {}
    for attempt in attempts:
        status_counts[attempt["status"]] = status_counts.get(attempt["status"], 0) + 1
    score_counts = {}
    for row in score_rows:
        key = (row["evaluation_split"], row["status"])
        score_counts[key] = score_counts.get(key, 0) + 1

    supplement = {
        "schema": "magi_c0v3_post_audit_supplement_v1",
        "post_hoc_exploratory": True,
        "status": "completed_read_only_diagnostics",
        "scope": {
            "refit_performed": False, "source_reselection_performed": False,
            "optimizer_failures_retried": False, "failed_fit_scores_imputed": False,
            "target_test_values_used_only_for_existing_basis_scoring_and_posthoc_decomposition": True,
            "missing_neuron_ids_interpreted_as_measured_zeros": False,
            "interpretation_limit": "Descriptive post-audit decomposition and algebraic missing-score bounds; not causal attribution, confidence intervals, or inferential estimates.",
        },
        "frozen_artifacts": {
            "sha256": verified_frozen,
            "protocol_manifest_sha256_referenced_by_audit": audit["protocol_manifest_sha256"],
            "historical_basis_inventory_sha256_as_recorded_in_reproducibility_ledger": HISTORICAL_INVENTORY_SHA256,
            "historical_inventory_digest_reconstruction": "Not independently reconstructed; recorded as the existing ledger reference, not represented as verified by this supplement.",
            "new_basis_inventory": {
                "record_count": len(basis_records), "unique_basis_path_count": len(basis_digest_by_path),
                "sha256_algorithm": "SHA-256 of UTF-8 JSON for fit_id-sorted records [{fit_id,basis_path,basis_sha256}], sort_keys=true, separators=(',',':'), ensure_ascii default, allow_nan=false.",
                "sha256": canonical_digest(basis_records),
                "all_fit_attempt_basis_hashes_verified": True,
            },
            "raw_input_sha256_verified": provenance_hashes,
            "tderica_source_sha256_verified": tderica_hashes,
        },
        "coverage": {
            "fit_attempt_count": len(attempts), "fit_attempt_status_counts": status_counts,
            "downstream_eligible_fit_count": sum(item.get("downstream_eligible") is True for item in attempts),
            "downstream_ineligible_fit_count": sum(item.get("downstream_eligible") is not True for item in attempts),
            "optimizer_gate_failure_count": sum("optimizer_success" in failure_reasons(item) for item in attempts),
            "score_row_count": len(score_rows),
            "score_row_status_counts": [{"split": key[0], "status": key[1], "count": value} for key, value in sorted(score_counts.items())],
            "test_rows_expected": int(protocol["parameters"]["test_score_count_expected"]),
            "calibration_selection_rows_expected": int(protocol["parameters"]["calibration_selection_score_count_expected"]),
            "calibration_source_selection_count": len(audit["calibration_source_selections"]),
        },
        "observed_scalar_counts": observed_scalar_summary,
        "target_seed_eligibility": target_seed_eligibility,
        "shared_added_projection_energy": {
            "definition": "For each eligible correct-identity pooled basis, project once on the frozen target evaluation coordinates E_t, reconstruct Xhat, then partition Xhat's channel coordinates into shared E_t∩I and added E_t\\I; denominator is the same full target-test input energy for both pieces.",
            "fit_fold_count": len(decomposition_rows), "equal_target_summary": decomposition_summary,
            "fit_fold_rows": decomposition_rows,
            "added_input_energy_fractions": input_added_energy,
            "raw_frame_equal_target_mean_added_energy_fraction": finite_mean([item["raw_frame_added_channel_energy_fraction"] for item in input_added_energy]),
            "delay_window_equal_target_mean_added_energy_fraction": finite_mean([item["delay_window_added_coordinate_energy_fraction"] for item in input_added_energy]),
            "maximum_absolute_R_recalculation_difference": max(abs(row["R_saved"] - row["R_total_recomputed"]) for row in decomposition_rows),
            "maximum_absolute_additivity_error": max(abs(row["R_total_recomputed"] - row["R_shared_coordinate_energy"] - row["R_added_coordinate_energy"]) for row in decomposition_rows),
        },
        "optimizer_failure_sensitivity": {
            "optimizer_gate_failures": [
                {"fit_id": item["fit_id"], "target_sample_id": str(item["target_sample_id"]), "width_frames": int(item["width_frames"]), "regime": item["regime"], "observation_mode": item["observation_mode"], "identity_mode": item["identity_mode"], "model_mode": item["model_mode"], "seed": int(item["seed"]), "iterations": (item.get("optimizer") or {}).get("iterations"), "message": (item.get("optimizer") or {}).get("message"), "failed_gates": failure_reasons(item)}
                for item in attempts if "optimizer_success" in failure_reasons(item)
            ],
            "algebraic_bounds": sensitivity,
        },
        "frozen_audit_state_preserved": {
            "all_fit_attempts_completed": audit["summary"]["all_fit_attempts_completed"],
            "all_fit_numeric_gates_passed": audit["summary"]["all_fit_numeric_gates_passed"],
            "all_target_test_scores_passed": audit["summary"]["all_target_test_scores_passed"],
            "all_calibration_selection_scores_passed": audit["summary"]["all_calibration_selection_scores_passed"],
            "all_gates_passed": audit["summary"]["all_gates_passed"],
        },
    }

    # Recheck frozen inputs immediately before an exclusive create. No write occurs on mismatch.
    for name, digest in FROZEN_SHA256.items():
        check_file(ROOT / name, digest, f"final frozen check {name}")
    if OUTPUT_PATH.exists() or sidecar.exists():
        raise FileExistsError(f"Refusing to overwrite supplement or sidecar: {OUTPUT_PATH}")
    payload = json.dumps(supplement, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with OUTPUT_PATH.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    output_hash = sha256(OUTPUT_PATH)
    with sidecar.open("x", encoding="utf-8") as stream:
        stream.write(f"{output_hash}  {OUTPUT_PATH.name}\n")
    print(json.dumps({
        "output": str(OUTPUT_PATH.relative_to(ROOT)), "sha256": output_hash,
        "fit_attempts": len(attempts), "verified_basis_records": len(basis_records),
        "decomposed_fit_folds": len(decomposition_rows),
        "max_abs_R_difference": supplement["shared_added_projection_energy"]["maximum_absolute_R_recalculation_difference"],
        "optimizer_gate_failures": supplement["coverage"]["optimizer_gate_failure_count"],
        "all_gates_passed_unchanged": audit["summary"]["all_gates_passed"],
    }, indent=2))


if __name__ == "__main__":
    main()
