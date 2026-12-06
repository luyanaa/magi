#!/usr/bin/env python3
"""Restore the known missing C0v3 bases and resume held-out scoring."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_RUNNER_PATH = ROOT / "tools" / "audit_c0v3_masked_union.py"
_SPEC = importlib.util.spec_from_file_location("audit_c0v3_masked_union", _RUNNER_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"Cannot import frozen C0v3 runner: {_RUNNER_PATH}")
runner = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = runner
_SPEC.loader.exec_module(runner)

RECOVERABLE_FIT_IDS = frozenset({
    "t8_w120_no_target_fit_masked_union_correct_single_source_B_s42",
    "t8_w120_no_target_fit_masked_union_correct_single_source_B_s45",
    "t8_w120_no_target_fit_masked_union_correct_single_source_B_s46",
    "t8_w120_no_target_fit_masked_union_correct_pooled_source_A_plus_B_s45",
    "t8_w120_no_target_fit_masked_union_shuffled_single_source_A_s46",
    "t8_w120_no_target_fit_masked_union_shuffled_single_source_B_s43",
    "t8_w120_no_target_fit_masked_union_shuffled_single_source_B_s44",
    "t8_w120_no_target_fit_masked_union_shuffled_single_source_B_s45",
    "t8_w120_no_target_fit_matched_budget_union_correct_single_source_A_s45",
})

ATTEMPT_MATCH_FIELDS = (
    "fit_id",
    "regime",
    "target_sample_id",
    "source_sample_ids",
    "width_frames",
    "observation_mode",
    "identity_mode",
    "model_mode",
    "seed",
    "union_channel_count",
    "target_evaluation_channel_count",
    "training_window_count",
    "full_feature_count",
    "observed_scalar_count",
    "block_observation_metadata",
    "status",
    "basis_sha256",
    "optimizer",
    "diagnostics",
    "numeric_gates_pass",
    "downstream_eligible",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=runner.DEFAULT_PROTOCOL)
    parser.add_argument("--report", type=Path, default=runner.DEFAULT_REPORT)
    parser.add_argument("--basis-dir", type=Path, default=runner.DEFAULT_BASES)
    return parser.parse_args()


def _verified_protocol(
    protocol_path: Path,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="c0v3-recovery-preflight-") as directory:
        scratch = Path(directory)
        return runner._check_frozen_protocol(
            protocol_path,
            scratch / "unused-report.json",
            scratch / "unused-bases",
        )


def _validate_partial_audit(
    protocol: dict[str, Any],
    protocol_sha256: str,
    report_path: Path,
    basis_dir: Path,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    if not report_path.is_file():
        raise FileNotFoundError(report_path)
    audit_sha256 = runner._sha256(report_path)
    runner._verify_optional_sidecar(report_path, audit_sha256)
    audit = runner._load_json(report_path)
    if audit.get("schema") != "magi_c0v3_masked_union_audit_v1":
        raise ValueError("Partial audit schema is not C0v3")
    if audit.get("status") != "running":
        raise ValueError(f"Refusing recovery from report status {audit.get('status')!r}")
    if audit.get("protocol_manifest_sha256") != protocol_sha256:
        raise ValueError("Partial audit does not match the frozen C0v3 protocol")
    if audit.get("runner_script_sha256") != protocol.get("runner_script_sha256"):
        raise ValueError("Partial audit runner hash differs from the frozen protocol")
    if Path(audit["report_path"]).resolve() != report_path.resolve():
        raise ValueError("Partial audit report path differs from the requested report")
    if Path(audit["basis_directory"]).resolve() != basis_dir.resolve():
        raise ValueError("Partial audit basis directory differs from the requested directory")

    parameters = protocol["parameters"]
    attempts = audit.get("fit_attempts", [])
    expected_attempts = int(parameters["fit_attempt_count_expected"])
    progress = audit.get("fit_progress", {})
    if len(attempts) != expected_attempts or progress.get("completed") != expected_attempts:
        raise ValueError("Partial audit does not contain every completed fit attempt")
    if progress.get("phase") != "test_scoring":
        raise ValueError("Partial audit was not interrupted during test scoring")
    if any(attempt.get("status") != "fit_completed" for attempt in attempts):
        raise ValueError("Partial audit contains an incomplete fit attempt")
    by_fit_id = {attempt["fit_id"]: attempt for attempt in attempts}
    if len(by_fit_id) != len(attempts):
        raise ValueError("Partial audit contains duplicate fit IDs")
    if not RECOVERABLE_FIT_IDS.issubset(by_fit_id):
        raise ValueError("Partial audit lacks one or more known recoverable fit IDs")
    for fit_id in RECOVERABLE_FIT_IDS:
        attempt = by_fit_id[fit_id]
        if (
            str(attempt["target_sample_id"]) != "8"
            or int(attempt["width_frames"]) != 120
            or attempt["regime"] != "no_target_fit"
            or not attempt.get("downstream_eligible")
        ):
            raise ValueError(f"Known recovery ID has unexpected fit conditions: {fit_id}")

    if audit.get("no_target_fit_completed_before_target_calibration_values_loaded") is not True:
        raise ValueError("No-target fits were not frozen before target calibration access")
    if audit.get("target_calibration_fits_completed_before_target_test_values_loaded") is not True:
        raise ValueError("Calibration fits were not completed before target test access")
    if audit.get("calibration_source_selection_completed_before_target_test_values_loaded") is not True:
        raise ValueError("Calibration-based source selections were not frozen before test access")
    if audit.get("target_test_values_used_for_fit_or_selection") is not False:
        raise ValueError("Target-test values were used for fitting or source selection")
    expected_selections = int(parameters["calibration_source_selection_count_expected"])
    selections = audit.get("calibration_source_selections", [])
    if len(selections) != expected_selections or any(
        selection.get("target_test_values_used_for_selection") is not False
        for selection in selections
    ):
        raise ValueError("Calibration source selections are incomplete or test-contaminated")

    expected_calibration_scores = int(parameters["calibration_selection_score_count_expected"])
    calibration_rows = [
        row for row in audit.get("score_results", [])
        if row.get("evaluation_split") == "calibration_for_source_selection"
    ]
    calibration_keys = [(row["fit_id"], row.get("fold")) for row in calibration_rows]
    if (
        len(calibration_rows) != expected_calibration_scores
        or len(set(calibration_keys)) != len(calibration_keys)
    ):
        raise ValueError("Partial audit calibration-selection score rows are incomplete or duplicated")

    pairs = protocol["design"]["target_pairs"]
    plans = protocol["design"]["width_plans"]
    pair_by_target = {str(pair["target_sample_id"]): pair for pair in pairs}
    plan_by_key = {
        (str(plan["target_sample_id"]), int(plan["width_frames"])): plan
        for plan in plans
    }
    expected_test_keys: set[tuple[str, int]] = set()
    for attempt in attempts:
        key = (str(attempt["target_sample_id"]), int(attempt["width_frames"]))
        plan = plan_by_key.get(key)
        if plan is None or key[0] not in pair_by_target:
            raise ValueError(f"Fit attempt has no frozen target/width plan: {attempt['fit_id']}")
        for fold in plan["test_folds"]:
            expected_test_keys.add((attempt["fit_id"], int(fold["fold"])))
    test_rows = [
        row for row in audit.get("score_results", [])
        if row.get("evaluation_split") == "test"
    ]
    test_keys = [(row["fit_id"], int(row["fold"])) for row in test_rows]
    if len(set(test_keys)) != len(test_keys) or not set(test_keys).issubset(expected_test_keys):
        raise ValueError("Partial audit test-score keys are duplicated or outside the frozen plan")
    missing_test_keys = expected_test_keys - set(test_keys)
    expected_test_count = int(parameters["test_score_count_expected"])
    if len(expected_test_keys) != expected_test_count or len(missing_test_keys) != 675:
        raise ValueError("Partial audit is not at the expected single-plan scoring boundary")
    missing_attempts = [
        by_fit_id[fit_id]
        for fit_id, _fold in missing_test_keys
    ]
    if any(
        str(attempt["target_sample_id"]) != "8"
        or int(attempt["width_frames"]) != 120
        for attempt in missing_attempts
    ):
        raise ValueError("Missing test scores extend beyond target 8, width 120")

    recovery_progress = audit.get("recovery_progress")
    if recovery_progress is None:
        partial_audit_sha256 = audit_sha256
    else:
        initial_ids = set(
            recovery_progress.get("basis_ids_missing_at_initial_recovery", [])
        )
        expected_hashes = {
            fit_id: by_fit_id[fit_id].get("basis_sha256")
            for fit_id in initial_ids
        }
        if recovery_progress.get("recovery_tool_sha256") != runner._sha256(Path(__file__)):
            raise ValueError("Recovery utility changed while a recovery checkpoint is pending")
        if recovery_progress.get("basis_files_restored_and_verified") is not True:
            raise ValueError("Recovery checkpoint does not confirm verified basis restoration")
        if not initial_ids.issubset(RECOVERABLE_FIT_IDS):
            raise ValueError("Recovery checkpoint contains an unexpected fit ID")
        if recovery_progress.get("basis_sha256_by_fit_id") != expected_hashes:
            raise ValueError("Recovery checkpoint basis hashes differ from the pre-crash audit")
        partial_audit_sha256 = recovery_progress.get(
            "partial_audit_sha256_before_recovery"
        )
        if not isinstance(partial_audit_sha256, str) or len(partial_audit_sha256) != 64:
            raise ValueError("Recovery checkpoint lacks the original partial-audit digest")
    return audit, attempts, partial_audit_sha256


def _verify_basis_inventory(
    attempts: list[dict[str, Any]],
    basis_dir: Path,
) -> list[dict[str, Any]]:
    missing = []
    for attempt in attempts:
        path = Path(attempt["basis_path"])
        expected_path = basis_dir / f"{attempt['fit_id']}.npz"
        if path.resolve() != expected_path.resolve():
            raise ValueError(f"Unexpected basis path for {attempt['fit_id']}: {path}")
        if path.is_file():
            digest = runner._sha256(path)
            if digest != attempt.get("basis_sha256"):
                raise ValueError(f"Existing basis digest mismatch for {attempt['fit_id']}")
        else:
            if attempt["fit_id"] not in RECOVERABLE_FIT_IDS:
                raise FileNotFoundError(f"Unexpected missing basis: {path}")
            missing.append(attempt)
    return missing


def _copy_verified_basis(source: Path, destination: Path, expected_sha256: str) -> None:
    if runner._sha256(source) != expected_sha256:
        raise ValueError(f"Staged basis digest mismatch before restore: {source}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.restore-",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as target, source.open("rb") as original:
            shutil.copyfileobj(original, target)
            target.flush()
            os.fsync(target.fileno())
        if runner._sha256(temporary) != expected_sha256:
            raise ValueError(f"Restored temporary basis digest mismatch: {temporary}")
        if destination.exists():
            if runner._sha256(destination) != expected_sha256:
                raise FileExistsError(f"A conflicting basis appeared during recovery: {destination}")
            return
        os.replace(temporary, destination)
        if runner._sha256(destination) != expected_sha256:
            raise ValueError(f"Restored basis digest mismatch: {destination}")
    finally:
        temporary.unlink(missing_ok=True)


def _recover_missing_bases(
    missing: list[dict[str, Any]],
    protocol: dict[str, Any],
    prior: dict[str, Any],
    basis_dir: Path,
) -> list[str]:
    if not missing:
        return []
    records = runner._records_by_sample(prior["c0_report"])
    pair_by_target = {
        str(pair["target_sample_id"]): pair
        for pair in protocol["design"]["target_pairs"]
    }
    plan_by_key = {
        (str(plan["target_sample_id"]), int(plan["width_frames"])): plan
        for plan in protocol["design"]["width_plans"]
    }
    tderica_root = Path(protocol["tderica_source_path"])
    if str(tderica_root) not in sys.path:
        sys.path.insert(0, str(tderica_root))
    from tderica import _rica, delayembed_batch  # noqa: E402

    restored_ids = []
    source_values_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="c0v3-recovery-bases-") as directory:
        stage_dir = Path(directory) / "bases"
        stage_dir.mkdir()
        for original in missing:
            target_key = (
                str(original["target_sample_id"]), int(original["width_frames"])
            )
            pair = pair_by_target[target_key[0]]
            plan = plan_by_key[target_key]
            if target_key not in source_values_by_key:
                source_a_id = pair["source_a_sample_id"]
                source_b_id = pair["source_b_sample_id"]
                source_values_by_key[target_key] = {
                    source_a_id: runner._load_segment_values(
                        records[source_a_id],
                        pair["source_a_native_channel_names"],
                        records[source_a_id]["split"]["fit"],
                    ),
                    source_b_id: runner._load_segment_values(
                        records[source_b_id],
                        pair["source_b_native_channel_names"],
                        records[source_b_id]["split"]["fit"],
                    ),
                }
            samples = runner._build_samples(
                pair,
                plan,
                source_values_by_key[target_key],
                original["observation_mode"],
                original["identity_mode"],
                "no_target_fit",
                original["model_mode"],
                delayembed_batch,
            )
            replay_audit: dict[str, Any] = {"fit_attempts": []}
            replay = runner._fit_one(
                replay_audit,
                pair,
                plan,
                stage_dir,
                "no_target_fit",
                original["observation_mode"],
                original["identity_mode"],
                original["model_mode"],
                int(original["seed"]),
                samples,
                protocol["parameters"],
                _rica,
                flush=False,
            )
            if replay.get("status") != "fit_completed":
                raise RuntimeError(
                    f"Frozen-runner basis replay failed for {original['fit_id']}: {replay}"
                )
            mismatch = [
                field for field in ATTEMPT_MATCH_FIELDS
                if replay.get(field) != original.get(field)
            ]
            if mismatch:
                raise ValueError(
                    f"Frozen-runner replay differs from the pre-crash audit for "
                    f"{original['fit_id']}: {mismatch}"
                )
            staged_path = Path(replay["basis_path"])
            destination = Path(original["basis_path"])
            _copy_verified_basis(staged_path, destination, original["basis_sha256"])
            restored_ids.append(original["fit_id"])
    return restored_ids


def _resume_test_scores(
    audit: dict[str, Any],
    protocol: dict[str, Any],
    prior: dict[str, Any],
) -> int:
    tderica_root = Path(protocol["tderica_source_path"])
    if str(tderica_root) not in sys.path:
        sys.path.insert(0, str(tderica_root))
    from tderica import delayembed_batch, project  # noqa: E402

    records = runner._records_by_sample(prior["c0_report"])
    pair_by_target = {
        str(pair["target_sample_id"]): pair
        for pair in protocol["design"]["target_pairs"]
    }
    plan_by_key = {
        (str(plan["target_sample_id"]), int(plan["width_frames"])): plan
        for plan in protocol["design"]["width_plans"]
    }
    expected_keys = set()
    attempts_by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for attempt in audit["fit_attempts"]:
        key = (str(attempt["target_sample_id"]), int(attempt["width_frames"]))
        plan = plan_by_key[key]
        attempts_by_key.setdefault(key, []).append(attempt)
        expected_keys.update(
            (attempt["fit_id"], int(fold["fold"])) for fold in plan["test_folds"]
        )
    existing_keys = {
        (row["fit_id"], int(row["fold"]))
        for row in audit["score_results"]
        if row.get("evaluation_split") == "test"
    }
    missing_keys = expected_keys - existing_keys
    original_missing_count = len(missing_keys)

    for key, plan in plan_by_key.items():
        plan_attempts = attempts_by_key.get(key, [])
        plan_missing = {
            (fit_id, fold)
            for fit_id, fold in missing_keys
            if fit_id in {attempt["fit_id"] for attempt in plan_attempts}
        }
        if not plan_missing:
            continue
        pair = pair_by_target[key[0]]
        target = records[pair["target_sample_id"]]
        fold_embeddings = []
        for fold in plan["test_folds"]:
            values = runner._load_segment_values(
                target,
                pair["target_evaluation_channel_names"],
                fold["frame_range"],
            )
            embedded = runner._embed_frames(
                values, int(plan["width_frames"]), delayembed_batch
            )
            if embedded.shape[0] != int(fold["window_count"]):
                raise ValueError("Frozen test-fold window count changed during recovery")
            fold_embeddings.append({"fold": int(fold["fold"]), "embedded": embedded})
        audit["target_test_values_loaded"] = True
        for attempt in sorted(plan_attempts, key=lambda item: int(item["attempt_index"])):
            needed = {
                (attempt["fit_id"], int(fold["fold"])) for fold in fold_embeddings
            } & plan_missing
            if not needed:
                continue
            coefficients = (
                runner._load_basis(
                    Path(attempt["basis_path"]), attempt["basis_sha256"]
                )
                if attempt.get("downstream_eligible") else None
            )
            for fold in fold_embeddings:
                score_key = (attempt["fit_id"], fold["fold"])
                if score_key not in needed:
                    continue
                runner._score_one(
                    audit,
                    attempt,
                    pair,
                    fold["embedded"],
                    project,
                    "test",
                    fold["fold"],
                    coefficients=coefficients,
                )
                missing_keys.remove(score_key)
        runner._validate_common_test_space(
            audit["score_results"], pair, int(plan["width_frames"])
        )

    if missing_keys:
        raise RuntimeError(f"Recovery left test-score rows missing: {len(missing_keys)}")
    if original_missing_count != 675:
        raise ValueError(f"Unexpected resumed test-score count: {original_missing_count}")
    return original_missing_count


def _finalize(
    audit: dict[str, Any],
    protocol: dict[str, Any],
    report_path: Path,
) -> str:
    runner._summarize(audit, protocol)
    parameters = protocol["parameters"]
    attempts = audit["fit_attempts"]
    expected = int(parameters["fit_attempt_count_expected"])
    target_rows = [
        row for row in audit["score_results"] if row["evaluation_split"] == "test"
    ]
    calibration_rows = [
        row for row in audit["score_results"]
        if row["evaluation_split"] == "calibration_for_source_selection"
    ]
    all_fits_complete = len(attempts) == expected and all(
        attempt.get("status") == "fit_completed" for attempt in attempts
    )
    all_gates_pass = all(
        attempt.get("downstream_eligible") is True for attempt in attempts
    )
    expected_test_scores = int(parameters["test_score_count_expected"])
    expected_calibration_scores = int(
        parameters["calibration_selection_score_count_expected"]
    )
    expected_selections = int(parameters["calibration_source_selection_count_expected"])
    selections = audit["calibration_source_selections"]
    calibration_selections_frozen = (
        audit["calibration_source_selection_completed_before_target_test_values_loaded"] is True
        and len(selections) == expected_selections
        and all(item["target_test_values_used_for_selection"] is False for item in selections)
    )
    all_target_scores_pass = len(target_rows) == expected_test_scores and all(
        row.get("status") == "scored" for row in target_rows
    )
    all_calibration_scores_pass = len(calibration_rows) == expected_calibration_scores and all(
        row.get("status") == "scored" for row in calibration_rows
    )
    audit["summary"].update({
        "fit_attempt_count": len(attempts),
        "fit_attempt_count_expected": expected,
        "all_fit_attempts_completed": all_fits_complete,
        "all_fit_numeric_gates_passed": all_gates_pass,
        "target_test_score_count": len(target_rows),
        "target_test_score_count_expected": expected_test_scores,
        "all_target_test_scores_passed": all_target_scores_pass,
        "calibration_selection_score_count": len(calibration_rows),
        "calibration_selection_score_count_expected": expected_calibration_scores,
        "calibration_source_selection_count": len(selections),
        "calibration_source_selection_count_expected": expected_selections,
        "calibration_source_selection_completed_before_target_test_values_loaded": (
            audit["calibration_source_selection_completed_before_target_test_values_loaded"]
        ),
        "all_calibration_selection_scores_passed": all_calibration_scores_pass,
        "all_gates_passed": (
            all_fits_complete and all_gates_pass and all_target_scores_pass
            and all_calibration_scores_pass and calibration_selections_frozen
        ),
    })
    audit["status"] = (
        "completed_all_fits_and_common_space_scores_passed"
        if audit["summary"]["all_gates_passed"]
        else "completed_with_fit_or_score_failures"
    )
    audit.pop("recovery_progress", None)
    audit.pop("fit_progress", None)
    return runner._atomic_json(report_path, audit)


def main() -> None:
    args = _parse_args()
    args.protocol = args.protocol.resolve()
    args.report = args.report.resolve()
    args.basis_dir = args.basis_dir.resolve()

    protocol, protocol_sha256, prior = _verified_protocol(args.protocol)
    audit, attempts, partial_sha256 = _validate_partial_audit(
        protocol, protocol_sha256, args.report, args.basis_dir
    )
    missing = _verify_basis_inventory(attempts, args.basis_dir)
    missing_ids = {attempt["fit_id"] for attempt in missing}
    progress = audit.get("recovery_progress")
    initial_missing_ids = (
        set(progress["basis_ids_missing_at_initial_recovery"])
        if progress is not None else missing_ids
    )
    if not missing_ids.issubset(initial_missing_ids):
        raise ValueError(f"Unexpected missing basis IDs: {sorted(missing_ids - initial_missing_ids)}")

    restored_ids = _recover_missing_bases(
        missing, protocol, prior, args.basis_dir
    )
    remaining = _verify_basis_inventory(attempts, args.basis_dir)
    if remaining:
        raise RuntimeError(f"Basis inventory remains incomplete: {len(remaining)} files")
    if progress is None:
        by_fit_id = {attempt["fit_id"]: attempt for attempt in attempts}
        progress = {
            "recovery_tool_sha256": runner._sha256(Path(__file__)),
            "partial_audit_sha256_before_recovery": partial_sha256,
            "basis_ids_missing_at_initial_recovery": sorted(initial_missing_ids),
            "basis_sha256_by_fit_id": {
                fit_id: by_fit_id[fit_id]["basis_sha256"]
                for fit_id in sorted(initial_missing_ids)
            },
            "basis_files_restored_and_verified": True,
        }
        audit["recovery_progress"] = progress
    runner._atomic_json(args.report, audit)

    score_rows_added = _resume_test_scores(audit, protocol, prior)
    for pair in protocol["design"]["target_pairs"]:
        for width in runner.WIDTHS:
            runner._validate_common_test_space(
                audit["score_results"], pair, int(width)
            )

    gate_failures = [
        attempt["fit_id"]
        for attempt in attempts
        if attempt.get("downstream_eligible") is not True
    ]
    audit["recovery"] = {
        "recovery_tool_sha256": runner._sha256(Path(__file__)),
        "partial_audit_sha256_before_recovery": partial_sha256,
        "predeclared_missing_basis_ids": sorted(RECOVERABLE_FIT_IDS),
        "basis_ids_missing_at_recovery_start": progress[
            "basis_ids_missing_at_initial_recovery"
        ],
        "basis_ids_restored_in_recovery": progress[
            "basis_ids_missing_at_initial_recovery"
        ],
        "basis_ids_restored_this_invocation": sorted(restored_ids),
        "restored_basis_hashes_match_precrash_audit": True,
        "completed_test_score_rows_added": score_rows_added,
        "target_test_values_used_only_for_missing_held_out_scores": True,
        "calibration_source_selections_reused_without_changes": True,
        "fit_ids_failing_frozen_numeric_gates": gate_failures,
        "method": (
            "Replayed only the known missing no-target fits through the unchanged, "
            "hash-verified C0v3 runner; installed each basis only after its SHA-256 "
            "matched the pre-crash audit; scored only missing held-out folds."
        ),
    }
    report_sha256 = _finalize(audit, protocol, args.report)
    print(json.dumps({
        "status": audit["status"],
        "report_path": str(args.report),
        "report_sha256": report_sha256,
        "basis_ids_restored": sorted(restored_ids),
        "test_score_rows_added": score_rows_added,
        "test_score_rows_total": audit["summary"]["target_test_score_count"],
        "fit_attempt_count": len(attempts),
        "fit_numeric_gate_failures": len(gate_failures),
        "all_gates_passed": audit["summary"]["all_gates_passed"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
