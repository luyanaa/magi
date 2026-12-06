#!/usr/bin/env python3
"""Recover C0v3.1 diagnostics and scores from saved fits without rerunning optimizers."""
from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import audit_c0v3_masked_union as parent  # noqa: E402
from tools import run_c0v3_1_mechanism_isolation as frozen_runner  # noqa: E402

DEFAULT_SOURCE = frozen_runner.REPORT_PATH
DEFAULT_OUTPUT = frozen_runner.C0_DIR / "c0v3_1_mechanism_isolation_recovered_audit.json"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _recover_one_attempt(
    attempt: dict[str, Any],
    pair: dict[str, Any],
    x: Any,
    observed: Any,
    *,
    expected_counts: dict[str, int],
    expected_weights: dict[str, float],
    width: int,
    parameters: dict[str, Any],
) -> bool:
    if (
        attempt.get("status") != "fit_failed"
        or attempt.get("exception_type") != "KeyError"
        or attempt.get("exception_message") != "'width_frames'"
    ):
        raise ValueError(f"Attempt is not covered by the saved-basis recovery: {attempt['fit_id']}")
    if "optimizer" not in attempt or "basis_sha256" not in attempt:
        raise ValueError(f"Attempt lacks a saved optimizer result or basis: {attempt['fit_id']}")
    if int(attempt["width_frames"]) != width:
        raise ValueError(f"Attempt width differs from frozen plan: {attempt['fit_id']}")
    if x.shape != observed.shape or int(attempt["training_window_count"]) != int(x.shape[0]) or int(attempt["full_feature_count"]) != int(x.shape[1]):
        raise ValueError(f"Rebuilt training matrix differs from saved attempt: {attempt['fit_id']}")
    if int(attempt["observed_scalar_count"]) != int(observed.sum()):
        raise ValueError(f"Rebuilt observation mask differs from saved count: {attempt['fit_id']}")
    if attempt["observed_scalar_counts_by_animal"] != expected_counts:
        raise ValueError(f"Rebuilt per-animal counts differ from saved attempt: {attempt['fit_id']}")
    stored_weights = attempt["objective_weights_alpha_by_animal"]
    if set(stored_weights) != set(expected_weights) or any(
        abs(float(stored_weights[name]) - float(expected_weights[name])) > 1e-12
        for name in expected_weights
    ):
        raise ValueError(f"Rebuilt objective weights differ from saved attempt: {attempt['fit_id']}")
    basis_path = Path(attempt["basis_path"])
    try:
        if not basis_path.is_file():
            raise FileNotFoundError(str(basis_path))
        coefficients = parent._load_basis(basis_path, attempt["basis_sha256"])
    except (FileNotFoundError, ValueError) as error:
        attempt["postfit_recovery"] = {
            "original_runner_status": "fit_failed",
            "original_exception_type": "KeyError",
            "original_exception_message": "'width_frames'",
            "recovered_from_saved_basis_and_optimizer_result": False,
            "optimizer_rerun": False,
            "saved_basis_verified": False,
            "saved_basis_unavailable_reason": f"{type(error).__name__}: {error}",
        }
        attempt.pop("exception_type", None)
        attempt.pop("exception_message", None)
        attempt["status"] = "fit_completed"
        attempt["diagnostics"] = {
            "diagnostic_recovery_status": "saved_basis_unavailable",
            "numeric_gates": {
                "optimizer_success": bool(attempt["optimizer"]["success"]),
                "finite_objective_and_gradient": (
                    attempt["optimizer"].get("objective") is not None
                    and attempt["optimizer"].get("gradient_inf_norm") is not None
                ),
                "full_union_rank_k": False,
                "target_evaluation_rank_k": False,
                "full_union_gram_condition": False,
                "target_evaluation_gram_condition": False,
                "observation_mask_nonempty": int(attempt["observed_scalar_count"]) > 0,
                "exact_component_count": False,
            },
            "numeric_gates_pass": False,
        }
        attempt["numeric_gates_pass"] = False
        attempt["downstream_eligible"] = False
        return False
    diagnostic_pair = {**pair, "width_frames": width}
    diagnostics = frozen_runner._fit_diagnostics(
        coefficients, attempt["optimizer"], diagnostic_pair, observed, parameters,
    )
    attempt["postfit_recovery"] = {
        "original_runner_status": "fit_failed",
        "original_exception_type": "KeyError",
        "original_exception_message": "'width_frames'",
        "recovered_from_saved_basis_and_optimizer_result": True,
        "optimizer_rerun": False,
        "saved_basis_verified": True,
        "reconstruction_of_W_or_new_fit": False,
    }
    attempt.pop("exception_type", None)
    attempt.pop("exception_message", None)
    attempt["status"] = "fit_completed"
    attempt["diagnostics"] = diagnostics
    attempt["numeric_gates_pass"] = bool(diagnostics["numeric_gates_pass"])
    attempt["downstream_eligible"] = bool(diagnostics["numeric_gates_pass"])

    return True

def _recover_h2_summary(report: dict[str, Any], rank: int, width: int) -> dict[str, Any]:
    rows = list(report["score_results"]) + list(report["reused_scores"]["h2_rank14"])
    lookup = frozen_runner._score_rows_by_fit_id(rows)
    by_target: dict[str, list[dict[str, Any]]] = {target: [] for target in frozen_runner.TARGETS}
    for target in frozen_runner.TARGETS:
        for seed in frozen_runner.SEEDS:
            ids = {}
            for model in ("single_source_A", "single_source_B", "pooled_source_A_plus_B"):
                ids[model] = (
                    frozen_runner._parent_fit_id(target, width, "matched_budget_union", model, seed)
                    if rank == 14
                    else frozen_runner._fit_id_h2(target, width, rank, model, seed)
                )
            bounds = {
                model: frozen_runner._score_bounds(
                    [lookup.get(fit_id, {}).get(fold) for fold in range(frozen_runner.TEST_FOLDS)],
                    frozen_runner.TEST_FOLDS,
                )
                for model, fit_id in ids.items()
            }
            lower = bounds["pooled_source_A_plus_B"][0] - 0.5 * (
                bounds["single_source_A"][1] + bounds["single_source_B"][1]
            )
            upper = bounds["pooled_source_A_plus_B"][1] - 0.5 * (
                bounds["single_source_A"][0] + bounds["single_source_B"][0]
            )
            complete = all(bounds[model][3] == 0 for model in ids)
            contrast = None
            if complete:
                pool_values = [
                    frozen_runner._score_value(lookup[ids["pooled_source_A_plus_B"]][fold])
                    for fold in range(frozen_runner.TEST_FOLDS)
                ]
                a_values = [
                    frozen_runner._score_value(lookup[ids["single_source_A"]][fold])
                    for fold in range(frozen_runner.TEST_FOLDS)
                ]
                b_values = [
                    frozen_runner._score_value(lookup[ids["single_source_B"]][fold])
                    for fold in range(frozen_runner.TEST_FOLDS)
                ]
                contrast = float(
                    sum(pool_values) / len(pool_values)
                    - 0.5 * (sum(a_values) / len(a_values) + sum(b_values) / len(b_values))
                )
            by_target[target].append({
                "seed": seed,
                "contrast": contrast,
                "lower": lower,
                "upper": upper,
                "complete": complete,
                "missing_test_folds": {model: bounds[model][3] for model in ids},
            })
    return frozen_runner._target_equal_summary(by_target)


def _per_target_seed_effects(report: dict[str, Any]) -> dict[str, Any]:
    new_scores = frozen_runner._score_rows_by_fit_id(report["score_results"])
    old_h1_scores = frozen_runner._score_rows_by_fit_id(
        report["reused_scores"]["h1_unweighted_reference"]
    )
    h2_scores = frozen_runner._score_rows_by_fit_id(
        list(report["score_results"]) + list(report["reused_scores"]["h2_rank14"])
    )
    h1_rows = []
    for width in frozen_runner.WIDTHS:
        for target in frozen_runner.TARGETS:
            for seed in frozen_runner.SEEDS:
                normalized_id = frozen_runner._fit_id_h1(target, width, seed)
                unweighted_id = frozen_runner._parent_fit_id(
                    target, width, "masked_union", "pooled_source_A_plus_B", seed,
                )
                normalized = frozen_runner._score_bounds(
                    [new_scores.get(normalized_id, {}).get(fold) for fold in range(frozen_runner.TEST_FOLDS)],
                    frozen_runner.TEST_FOLDS,
                )
                unweighted = frozen_runner._score_bounds(
                    [old_h1_scores.get(unweighted_id, {}).get(fold) for fold in range(frozen_runner.TEST_FOLDS)],
                    frozen_runner.TEST_FOLDS,
                )
                complete = normalized[3] == 0 and unweighted[3] == 0
                h1_rows.append({
                    "target_sample_id": target,
                    "width_frames": width,
                    "seed": seed,
                    "normalized_R_lower": normalized[0],
                    "normalized_R_upper": normalized[1],
                    "unweighted_R_lower": unweighted[0],
                    "unweighted_R_upper": unweighted[1],
                    "normalized_minus_unweighted_R": (
                        float(sum(normalized[2]) / len(normalized[2]) - sum(unweighted[2]) / len(unweighted[2]))
                        if complete else None
                    ),
                    "contrast_lower": normalized[0] - unweighted[1],
                    "contrast_upper": normalized[1] - unweighted[0],
                    "normalized_missing_test_folds": normalized[3],
                    "unweighted_missing_test_folds": unweighted[3],
                    "complete": complete,
                })

    h2_rows = []
    for rank in frozen_runner.RANKS:
        for width in frozen_runner.WIDTHS:
            for target in frozen_runner.TARGETS:
                for seed in frozen_runner.SEEDS:
                    ids = {
                        model: (
                            frozen_runner._parent_fit_id(target, width, "matched_budget_union", model, seed)
                            if rank == 14
                            else frozen_runner._fit_id_h2(target, width, rank, model, seed)
                        )
                        for model in ("single_source_A", "single_source_B", "pooled_source_A_plus_B")
                    }
                    bounds = {
                        model: frozen_runner._score_bounds(
                            [h2_scores.get(fit_id, {}).get(fold) for fold in range(frozen_runner.TEST_FOLDS)],
                            frozen_runner.TEST_FOLDS,
                        )
                        for model, fit_id in ids.items()
                    }
                    complete = all(bounds[model][3] == 0 for model in ids)
                    contrast = None
                    if complete:
                        pool_mean = sum(bounds["pooled_source_A_plus_B"][2]) / frozen_runner.TEST_FOLDS
                        a_mean = sum(bounds["single_source_A"][2]) / frozen_runner.TEST_FOLDS
                        b_mean = sum(bounds["single_source_B"][2]) / frozen_runner.TEST_FOLDS
                        contrast = float(pool_mean - 0.5 * (a_mean + b_mean))
                    h2_rows.append({
                        "rank": rank,
                        "width_frames": width,
                        "target_sample_id": target,
                        "seed": seed,
                        "pooled_R_lower": bounds["pooled_source_A_plus_B"][0],
                        "pooled_R_upper": bounds["pooled_source_A_plus_B"][1],
                        "single_source_A_R_lower": bounds["single_source_A"][0],
                        "single_source_A_R_upper": bounds["single_source_A"][1],
                        "single_source_B_R_lower": bounds["single_source_B"][0],
                        "single_source_B_R_upper": bounds["single_source_B"][1],
                        "pool_minus_mean_single_R": contrast,
                        "contrast_lower": bounds["pooled_source_A_plus_B"][0] - 0.5 * (
                            bounds["single_source_A"][1] + bounds["single_source_B"][1]
                        ),
                        "contrast_upper": bounds["pooled_source_A_plus_B"][1] - 0.5 * (
                            bounds["single_source_A"][0] + bounds["single_source_B"][0]
                        ),
                        "missing_test_folds": {model: bounds[model][3] for model in ids},
                        "complete": complete,
                    })
    return {"h1_normalized_vs_unweighted": h1_rows, "h2_same_rank_pool_vs_single": h2_rows}


def _run(source_path: Path, output_path: Path) -> dict[str, Any]:
    if output_path.exists() or output_path.with_suffix(output_path.suffix + ".sha256").exists():
        raise FileExistsError(f"Refusing to overwrite recovered C0v3.1 report: {output_path}")
    source_sha = parent._sha256(source_path)
    parent._verify_optional_sidecar(source_path, source_sha)
    protocol, protocol_sha = frozen_runner._protocol()
    source = _load_json(source_path)
    if (
        source.get("protocol_sha256") != protocol_sha
        or source.get("runner_sha256") != protocol["prefit_freeze"]["runner_sha256"]
        or source.get("fit_stage_complete") is not True
        or len(source.get("fit_attempts", [])) != frozen_runner.NEW_FITS_EXPECTED
        or len(source.get("score_results", [])) != frozen_runner.NEW_FITS_EXPECTED * frozen_runner.TEST_FOLDS
        or source.get("target_test_values_loaded") is not True
        or source.get("target_test_values_used_for_fit_or_selection") is not False
    ):
        raise ValueError("Original C0v3.1 artifact does not contain the completed frozen run")
    if any(
        attempt.get("status") != "fit_failed"
        or attempt.get("exception_type") != "KeyError"
        or attempt.get("exception_message") != "'width_frames'"
        or "optimizer" not in attempt
        or "basis_sha256" not in attempt
        for attempt in source["fit_attempts"]
    ):
        raise ValueError("Original report is not the known post-fit diagnostic failure artifact")
    if any(row.get("status") != "fit_not_eligible" for row in source["score_results"]):
        raise ValueError("Original score placeholders differ from the recoverable diagnostic failure")

    with tempfile.TemporaryDirectory(prefix="c0v3_1_recovery_preflight_") as temporary:
        temp_path = Path(temporary)
        frozen_parent, parent_sha, prior = parent._check_frozen_protocol(
            frozen_runner.PARENT_PROTOCOL_PATH,
            temp_path / "unused-report.json",
            temp_path / "unused-bases",
        )
    if parent_sha != protocol["frozen_parent"]["protocol_sha256"]:
        raise ValueError("Frozen C0v3 parent changed before diagnostic recovery")
    if parent._sha256(frozen_runner.PARENT_AUDIT_PATH) != protocol["frozen_parent"]["audit_sha256"]:
        raise ValueError("Frozen C0v3 audit changed before diagnostic recovery")
    if parent._sha256(frozen_runner.SUPPLEMENT_PATH) != protocol["frozen_parent"]["post_audit_supplement_sha256"]:
        raise ValueError("Frozen C0v3 supplement changed before diagnostic recovery")

    recovered = copy.deepcopy(source)
    recovered["pre_recovery_report_path"] = str(source_path.resolve())
    recovered["pre_recovery_report_sha256"] = source_sha
    recovered["report_path"] = str(output_path.resolve())
    recovered["status"] = "recovering_saved_fits_without_optimizer_retries"
    recovered["score_results"] = []
    recovered["progress"] = {"phase": "recompute_diagnostics_from_saved_bases", "optimizer_reruns": 0}

    tderica_root = Path(frozen_parent["tderica_source_path"])
    if str(tderica_root) not in sys.path:
        sys.path.insert(0, str(tderica_root))
    from tderica import delayembed_batch, project  # noqa: E402

    records = parent._records_by_sample(prior["c0_report"])
    plans = frozen_parent["design"]["width_plans"]
    pair_by_target = {
        str(pair["target_sample_id"]): pair
        for pair in frozen_parent["design"]["target_pairs"]
    }
    attempts_by_id = {attempt["fit_id"]: attempt for attempt in recovered["fit_attempts"]}
    if len(attempts_by_id) != frozen_runner.NEW_FITS_EXPECTED:
        raise ValueError("Duplicate saved fit IDs in original C0v3.1 report")
    parameters = frozen_parent["parameters"]
    recovered_ids: set[str] = set()
    verified_basis_count = 0
    unavailable_basis_fit_ids: list[str] = []

    for plan in plans:
        target = str(plan["target_sample_id"])
        width = int(plan["width_frames"])
        pair = pair_by_target[target]
        source_values = frozen_runner._source_fit_values(pair, records)
        x, observed, groups = frozen_runner._training_matrix(
            pair, plan, source_values, "masked_union", "pooled_source_A_plus_B", delayembed_batch,
        )
        counts, weights = frozen_runner._animal_weights(groups, normalize=True)
        for seed in frozen_runner.SEEDS:
            fit_id = frozen_runner._fit_id_h1(target, width, seed)
            if _recover_one_attempt(
                attempts_by_id[fit_id], pair, x, observed, expected_counts=counts,
                expected_weights=weights, width=width, parameters=parameters,
            ):
                verified_basis_count += 1
            else:
                unavailable_basis_fit_ids.append(fit_id)
            recovered_ids.add(fit_id)

        for model in ("single_source_A", "single_source_B", "pooled_source_A_plus_B"):
            x, observed, groups = frozen_runner._training_matrix(
                pair, plan, source_values, "matched_budget_union", model, delayembed_batch,
            )
            counts, weights = frozen_runner._animal_weights(groups, normalize=False)
            if model == "pooled_source_A_plus_B" and counts["source_a"] != counts["source_b"]:
                raise ValueError("Saved strict-budget pooled training counts are unequal")
            for rank in (7, 10, 18):
                for seed in frozen_runner.SEEDS:
                    fit_id = frozen_runner._fit_id_h2(target, width, rank, model, seed)
                    attempt = attempts_by_id[fit_id]
                    if _recover_one_attempt(
                        attempt, pair, x, observed, expected_counts=counts,
                        expected_weights=weights, width=width, parameters=parameters,
                    ):
                        verified_basis_count += 1
                    else:
                        unavailable_basis_fit_ids.append(fit_id)
                    recovered_ids.add(fit_id)

    if recovered_ids != set(attempts_by_id):
        raise ValueError("Saved fit matrix contains an unprocessed or unexpected attempt")
    optimizer_success_count = sum(bool(item["optimizer"]["success"]) for item in recovered["fit_attempts"])
    recovered["recovery"] = {
        "status": "completed_with_unavailable_basis_left_ineligible" if unavailable_basis_fit_ids else "completed",
        "source_report_sha256": source_sha,
        "original_runner_exception": "KeyError('width_frames') after each optimizer result and hashed basis were saved; the C0v3.1 plan stores width on its width-plan record, not the target/source pair.",
        "recovered_fit_attempt_count": len(recovered_ids),
        "saved_basis_count_verified": verified_basis_count,
        "unavailable_saved_basis_count": len(unavailable_basis_fit_ids),
        "unavailable_saved_basis_fit_ids": unavailable_basis_fit_ids,
        "optimizer_success_count": optimizer_success_count,
        "optimizer_failure_count": len(recovered_ids) - optimizer_success_count,
        "optimizer_reruns": 0,
        "max_iter_changed": False,
        "saved_coefficients_and_optimizer_results_reused": True,
        "actual_optimizer_mixing_W_persisted": False,
        "per_animal_actual_residual_loss_and_data_gradient_diagnostics": "unavailable: optimizer mixing W was not serialized before the diagnostic exception; no W refit or optimizer retry was performed",
        "per_animal_scalar_counts_and_objective_weights_retained": True,
        "target_test_use": "re-scored only after all 700 optimizer attempts completed; never used for fitting or selection",
    }

    new_attempts_by_pair: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for attempt in recovered["fit_attempts"]:
        key = (str(attempt["target_sample_id"]), int(attempt["width_frames"]))
        new_attempts_by_pair.setdefault(key, []).append(attempt)
    recovered["target_test_values_loaded"] = True
    for plan in plans:
        target = str(plan["target_sample_id"])
        width = int(plan["width_frames"])
        pair = pair_by_target[target]
        target_record = records[target]
        folds = []
        for fold in plan["test_folds"]:
            values = parent._load_segment_values(
                target_record, pair["target_evaluation_channel_names"], fold["frame_range"],
            )
            embedded = parent._embed_frames(values, width, delayembed_batch)
            if embedded.shape[0] != int(fold["window_count"]):
                raise ValueError("Frozen target test fold window count changed during recovery")
            folds.append((int(fold["fold"]), embedded))
        for attempt in new_attempts_by_pair[(target, width)]:
            for fold, embedded in folds:
                parent._score_one(recovered, attempt, pair, embedded, project, "test", fold)
        frozen_runner._validate_c0v3_1_test_space(recovered["score_results"], pair, width)

    if len(recovered["score_results"]) != frozen_runner.NEW_FITS_EXPECTED * frozen_runner.TEST_FOLDS:
        raise ValueError("Recovered score matrix does not contain all 3,500 fit-fold rows")

    frozen_runner._contrast_summary_for_h2 = _recover_h2_summary
    recovered["summary"] = frozen_runner._summarize_results(recovered)
    recovered["per_target_seed_effects"] = _per_target_seed_effects(recovered)
    recovered["status"] = (
        "completed_all_new_fits_and_scores_with_failures"
        if not recovered["summary"]["all_fit_and_score_gates_passed"]
        else "completed_all_new_fits_and_scores_passed"
    )
    recovered["completed_at_utc"] = frozen_runner._now()
    recovered.pop("progress", None)
    return parent._atomic_json(output_path, recovered), recovered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-report", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.source_report = args.source_report.resolve()
    args.output = args.output.resolve()
    digest, report = _run(args.source_report, args.output)
    print(json.dumps({
        "status": report["status"],
        "report_path": str(args.output),
        "report_sha256": digest,
        "source_report_sha256": report["pre_recovery_report_sha256"],
        "fit_attempt_count": len(report["fit_attempts"]),
        "optimizer_success_count": report["recovery"]["optimizer_success_count"],
        "optimizer_failure_count": report["recovery"]["optimizer_failure_count"],
        "unavailable_saved_basis_count": report["recovery"]["unavailable_saved_basis_count"],
        "new_test_score_rows": len(report["score_results"]),
        "all_fit_and_score_gates_passed": report["summary"]["all_fit_and_score_gates_passed"],
        "ranks_meeting_both_width_algebraic_gate": report["summary"]["ranks_meeting_both_width_algebraic_gate"],
        "optimizer_reruns": report["recovery"]["optimizer_reruns"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
