#!/usr/bin/env python3
"""Run the pre-registered C0v3.1 normalization and rank experiments once."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

for _thread_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_var] = "1"

import numpy as np
import scipy
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import audit_c0v3_masked_union as parent  # noqa: E402

C0_DIR = ROOT / "results" / "closure" / "c0"
PROTOCOL_PATH = C0_DIR / "c0v3_1_mechanism_isolation_protocol.json"
PARENT_PROTOCOL_PATH = C0_DIR / "c0v3_masked_union_protocol.json"
PARENT_AUDIT_PATH = C0_DIR / "c0v3_masked_union_audit.json"
SUPPLEMENT_PATH = C0_DIR / "c0v3_post_audit_supplement.json"
REPORT_PATH = C0_DIR / "c0v3_1_mechanism_isolation_audit.json"
BASIS_DIR = C0_DIR / "c0v3_1_bases"
RANKS = (7, 10, 14, 18)
SEEDS = (42, 43, 44, 45, 46)
WIDTHS = (30, 120)
TARGETS = ("2", "3", "4", "5", "6", "7", "8")
H1_REFERENCE_FITS = 70
H2_REUSED_FITS = 210
NEW_FITS_EXPECTED = 700
TEST_FOLDS = 5


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return parent._sha256(path)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _protocol() -> tuple[dict[str, Any], str]:
    protocol = _load_json(PROTOCOL_PATH)
    digest = _sha256(PROTOCOL_PATH)
    parent._verify_optional_sidecar(PROTOCOL_PATH, digest)
    if protocol.get("schema") != "magi_c0v3_1_mechanism_isolation_protocol_v1":
        raise ValueError("C0v3.1 protocol schema mismatch")
    freeze = protocol.get("prefit_freeze", {})
    if (
        protocol.get("status") != "frozen_for_execution"
        or protocol.get("prefit_freeze_complete") is not True
        or protocol.get("fit_authorized") is not True
        or freeze.get("runner_sha256") != _sha256(Path(__file__))
        or freeze.get("protocol_status_at_freeze") != "frozen_for_execution"
    ):
        raise ValueError("C0v3.1 protocol is not fully frozen for this runner")
    expected = protocol["frozen_parent"]
    if _sha256(PARENT_PROTOCOL_PATH) != expected["protocol_sha256"]:
        raise ValueError("Frozen C0v3 parent protocol changed")
    if _sha256(PARENT_AUDIT_PATH) != expected["audit_sha256"]:
        raise ValueError("Frozen C0v3 parent audit changed")
    if _sha256(SUPPLEMENT_PATH) != expected["post_audit_supplement_sha256"]:
        raise ValueError("Frozen C0v3 post-audit supplement changed")
    return protocol, digest


def _check_new_outputs(report_path: Path, basis_dir: Path) -> None:
    if report_path.exists() or report_path.with_suffix(report_path.suffix + ".sha256").exists():
        raise FileExistsError(f"Refusing to overwrite C0v3.1 report: {report_path}")
    if basis_dir.exists():
        raise FileExistsError(f"Refusing to reuse or overwrite C0v3.1 bases: {basis_dir}")


def _weighted_objective(
    params: np.ndarray,
    x: np.ndarray,
    observed: np.ndarray,
    groups: list[dict[str, Any]],
    animal_weights: dict[str, float],
    components: int,
    lambda_: float,
    rica_module: Any,
) -> tuple[float, np.ndarray]:
    n_samples, n_features = x.shape
    w = params[: n_samples * components].reshape(n_samples, components)
    m = params[n_samples * components :].reshape(components, n_features)
    row_weights = np.ones(n_samples, dtype=np.float64)
    for group in groups:
        row_weights[group["start"] : group["stop"]] = animal_weights[group["animal"]]
    weighted_observed = observed * row_weights[:, None]
    residual = (x - w @ m) * weighted_observed
    reconstruction_loss = 0.5 * np.sum((x - w @ m) * residual)
    penalty = lambda_ * np.sum(rica_module._contrast_super_gaussian(m))
    gradient_w = -(residual @ m.T)
    gradient_m = -(w.T @ residual) + lambda_ * rica_module._contrast_super_gaussian_deriv(m)
    return float(reconstruction_loss + penalty), np.concatenate((gradient_w.ravel(), gradient_m.ravel()))


def _animal_weights(groups: list[dict[str, Any]], *, normalize: bool) -> tuple[dict[str, int], dict[str, float]]:
    counts = {group["animal"]: int(group["observed_scalar_count"]) for group in groups}
    if any(value <= 0 for value in counts.values()):
        raise ValueError("Every contributing animal must have observed training scalars")
    if not normalize:
        return counts, {animal: 1.0 for animal in counts}
    total = sum(counts.values())
    n_animals = len(counts)
    weights = {animal: total / (n_animals * count) for animal, count in counts.items()}
    if not math.isclose(sum(weights[a] * counts[a] for a in counts), total, rel_tol=0, abs_tol=1e-10):
        raise AssertionError("Animal normalization changed total reconstruction weight")
    return counts, weights


def _training_matrix(
    pair: dict[str, Any],
    plan: dict[str, Any],
    values_by_sample: dict[str, np.ndarray],
    observation_mode: str,
    model_mode: str,
    delayembed_batch: Any,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    samples = parent._build_samples(
        pair, plan, values_by_sample, observation_mode, "correct",
        "no_target_fit", model_mode, delayembed_batch,
    )
    x_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []
    groups: list[dict[str, Any]] = []
    offset = 0
    for sample in samples:
        x_part, mask_part, _ = parent._embed_masked_blocks(
            sample["values"], sample["native_names"], pair["union_channel_names"],
            pair["fixed_intersection_channel_names"], sample["blocks"],
            int(plan["width_frames"]), observation_mode, sample["true_to_label"],
            int(sample["segment_origin"]), delayembed_batch,
        )
        stop = offset + int(x_part.shape[0])
        groups.append({
            "animal": sample["animal_label"],
            "sample_id": sample["sample_id"],
            "start": offset,
            "stop": stop,
            "window_count": int(x_part.shape[0]),
            "observed_scalar_count": int(mask_part.sum()),
        })
        x_parts.append(x_part)
        mask_parts.append(mask_part)
        offset = stop
    x = np.concatenate(x_parts, axis=0)
    observed = np.concatenate(mask_parts, axis=0)
    expected_windows = int(plan["no_target_fit"]["window_count_per_fit"])
    if x.shape != observed.shape or x.shape[0] != expected_windows or not np.isfinite(x).all():
        raise ValueError("C0v3.1 training matrix violates the frozen window/mask contract")
    return x, observed, groups


def _fit_once(
    x: np.ndarray,
    observed: np.ndarray,
    groups: list[dict[str, Any]],
    weights: dict[str, float],
    components: int,
    seed: int,
    parameters: dict[str, Any],
    rica_module: Any,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if x.shape != observed.shape or not np.isfinite(x).all() or not np.any(observed):
        raise ValueError("Invalid finite masked RICA training input")
    n_samples, n_features = x.shape
    if n_samples < components or n_features < components:
        raise ValueError("Frozen training input is smaller than requested rank")
    rng = np.random.default_rng(seed)
    initial_m = rng.standard_normal((components, n_features)) * 0.01
    initial_w = rng.standard_normal((n_samples, components)) * 0.01
    initial = np.concatenate((initial_w.ravel(), initial_m.ravel()))
    result = minimize(
        _weighted_objective,
        initial,
        args=(x, observed, groups, weights, components, float(parameters["lambda"]), rica_module),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(parameters["max_iter"]), "ftol": float(parameters["tolerance"]), "gtol": float(parameters["tolerance"])},
    )
    w = result.x[: n_samples * components].reshape(n_samples, components)
    m = result.x[n_samples * components :].reshape(components, n_features)
    optimizer = {
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "iterations": int(result.nit),
        "function_evaluations": int(getattr(result, "nfev", 0)),
        "objective": float(result.fun) if np.isfinite(result.fun) else None,
        "gradient_inf_norm": float(np.max(np.abs(result.jac))) if result.jac is not None and np.isfinite(result.jac).all() else None,
    }
    return m, w, optimizer


def _rank_diagnostics(coefficients: np.ndarray, tolerance: float) -> dict[str, Any]:
    flat = coefficients.reshape(coefficients.shape[0], -1)
    singular = np.linalg.svd(flat, compute_uv=False)
    relative = singular / singular[0] if singular.size and singular[0] > 0 else np.zeros_like(singular)
    condition = float(np.linalg.cond(flat @ flat.T))
    return {
        "component_count": int(coefficients.shape[0]),
        "feature_count": int(flat.shape[1]),
        "component_rank": int(np.count_nonzero(relative > tolerance)),
        "relative_singular_values": [float(value) for value in relative],
        "gram_condition_number": condition if np.isfinite(condition) else None,
    }


def _contribution_diagnostics(
    x: np.ndarray,
    observed: np.ndarray,
    groups: list[dict[str, Any]],
    weights: dict[str, float],
    coefficients: np.ndarray,
    mixing: np.ndarray,
) -> list[dict[str, Any]]:
    raw_residual = (x - mixing @ coefficients) * observed
    output = []
    for group in groups:
        start, stop = group["start"], group["stop"]
        alpha = weights[group["animal"]]
        residual = raw_residual[start:stop]
        w_a = mixing[start:stop]
        output.append({
            "animal": group["animal"],
            "sample_id": group["sample_id"],
            "observed_scalar_count": group["observed_scalar_count"],
            "alpha": float(alpha),
            "weighted_scalar_mass": float(alpha * group["observed_scalar_count"]),
            "weighted_reconstruction_loss": float(0.5 * alpha * np.sum(residual * residual)),
            "data_gradient_W_frobenius_norm": float(np.linalg.norm(-alpha * (residual @ coefficients.T))),
            "data_gradient_M_frobenius_norm": float(np.linalg.norm(-alpha * (w_a.T @ residual))),
        })
    return output


def _fit_diagnostics(
    coefficients: np.ndarray,
    optimizer: dict[str, Any],
    pair: dict[str, Any],
    observed: np.ndarray,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    rank = int(coefficients.shape[0])
    tolerance = float(parameters["relative_singular_value_tolerance"])
    full = _rank_diagnostics(coefficients, tolerance)
    target_indices = [pair["union_channel_names"].index(name) for name in pair["target_evaluation_channel_names"]]
    target_coefficients = coefficients.reshape(rank, int(pair["width_frames"]), len(pair["union_channel_names"]))[:, :, target_indices]
    target = _rank_diagnostics(target_coefficients, tolerance)
    max_condition = float(parameters["maximum_gram_condition_number"])
    gates = {
        "optimizer_success": bool(optimizer["success"]),
        "finite_objective_and_gradient": optimizer["objective"] is not None and optimizer["gradient_inf_norm"] is not None,
        "full_union_rank_k": full["component_rank"] == rank,
        "target_evaluation_rank_k": target["component_rank"] == rank,
        "full_union_gram_condition": full["gram_condition_number"] is not None and full["gram_condition_number"] <= max_condition,
        "target_evaluation_gram_condition": target["gram_condition_number"] is not None and target["gram_condition_number"] <= max_condition,
        "observation_mask_nonempty": bool(np.any(observed)),
        "exact_component_count": coefficients.shape[0] == rank,
    }
    return {
        "full_union": full,
        "target_evaluation_restriction": target,
        "numeric_gates": gates,
        "numeric_gates_pass": all(gates.values()),
        "normal_equation_gate_scope": "each held-out projection score; checked after all new fits",
    }


def _fit_id_h1(target: str, width: int, seed: int) -> str:
    return f"c0v3_1_h1_normalized_t{target}_w{width}_s{seed}"


def _fit_id_h2(target: str, width: int, rank: int, model: str, seed: int) -> str:
    return f"c0v3_1_h2_k{rank}_t{target}_w{width}_{model}_s{seed}"


def _parent_fit_id(target: str, width: int, observation: str, model: str, seed: int) -> str:
    return f"t{target}_w{width}_no_target_fit_{observation}_correct_{model}_s{seed}"


def _source_fit_values(pair: dict[str, Any], records: dict[str, dict[str, Any]]) -> dict[str, np.ndarray]:
    return {
        pair["source_a_sample_id"]: parent._load_segment_values(
            records[pair["source_a_sample_id"]], pair["source_a_native_channel_names"],
            records[pair["source_a_sample_id"]]["split"]["fit"],
        ),
        pair["source_b_sample_id"]: parent._load_segment_values(
            records[pair["source_b_sample_id"]], pair["source_b_native_channel_names"],
            records[pair["source_b_sample_id"]]["split"]["fit"],
        ),
    }


def _start_attempt(
    report: dict[str, Any],
    *,
    fit_id: str,
    hypothesis: str,
    pair: dict[str, Any],
    plan: dict[str, Any],
    observation_mode: str,
    model_mode: str,
    seed: int,
    rank: int,
    x: np.ndarray,
    observed: np.ndarray,
    groups: list[dict[str, Any]],
    counts: dict[str, int],
    weights: dict[str, float],
    basis_dir: Path,
    parameters: dict[str, Any],
    rica_module: Any,
) -> dict[str, Any]:
    basis_path = basis_dir / f"{fit_id}.npz"
    if basis_path.exists():
        raise FileExistsError(f"Refusing a retry or overwrite: {basis_path}")
    attempt = {
        "fit_id": fit_id,
        "hypothesis": hypothesis,
        "regime": "no_target_fit",
        "target_sample_id": pair["target_sample_id"],
        "source_sample_ids": [group["sample_id"] for group in groups],
        "width_frames": int(plan["width_frames"]),
        "rank": rank,
        "observation_mode": observation_mode,
        "identity_mode": "correct",
        "model_mode": model_mode,
        "seed": seed,
        "training_window_count": int(x.shape[0]),
        "full_feature_count": int(x.shape[1]),
        "observed_scalar_count": int(observed.sum()),
        "observed_scalar_counts_by_animal": counts,
        "objective_weights_alpha_by_animal": weights,
        "training_group_metadata": [
            {
                "animal": group["animal"],
                "sample_id": group["sample_id"],
                "window_count": group["window_count"],
                "observed_scalar_count": group["observed_scalar_count"],
            }
            for group in groups
        ],
        "optimizer_config": {
            "name": "L-BFGS-B",
            "lambda": float(parameters["lambda"]),
            "max_iter": int(parameters["max_iter"]),
            "tolerance": float(parameters["tolerance"]),
            "restarts": 0,
        },
        "training_windows_are_overlapping_delay_windows": True,
        "target_calibration_values_loaded_for_fit": False,
        "target_test_values_loaded_for_fit": False,
        "basis_path": str(basis_path),
        "status": "started",
    }
    report["fit_attempts"].append(attempt)
    parent._atomic_json(Path(report["report_path"]), report)
    try:
        coefficients_flat, mixing, optimizer = _fit_once(
            x, observed, groups, weights, rank, seed, parameters, rica_module,
        )
        coefficients = coefficients_flat.reshape(rank, int(plan["width_frames"]), len(pair["union_channel_names"]))
        attempt["optimizer"] = optimizer
        attempt["basis_sha256"] = parent._save_basis(
            basis_path, coefficients, pair["union_channel_names"], int(plan["width_frames"]),
        )
        diagnostics = _fit_diagnostics(coefficients, optimizer, pair, observed, parameters)
        attempt.update({
            "status": "fit_completed",
            "diagnostics": diagnostics,
            "numeric_gates_pass": bool(diagnostics["numeric_gates_pass"]),
            "downstream_eligible": bool(diagnostics["numeric_gates_pass"]),
        })
        attempt["animal_residual_and_gradient_diagnostics"] = _contribution_diagnostics(
            x, observed, groups, weights, coefficients, mixing,
        )
    except Exception as error:
        attempt.update({
            "status": "fit_failed",
            "exception_type": type(error).__name__,
            "exception_message": str(error),
            "numeric_gates_pass": False,
            "downstream_eligible": False,
        })
    report["progress"] = {
        "new_fit_attempts_completed_or_failed": sum(
            item.get("status") in {"fit_completed", "fit_failed"} for item in report["fit_attempts"]
        ),
        "new_fit_attempts_expected": NEW_FITS_EXPECTED,
        "phase": hypothesis,
    }
    parent._atomic_json(Path(report["report_path"]), report)
    return attempt
def _smoke() -> None:
    class Contrast:
        @staticmethod
        def _contrast_super_gaussian(value: np.ndarray) -> np.ndarray:
            return np.logaddexp(value, -value) - math.log(2.0)

        @staticmethod
        def _contrast_super_gaussian_deriv(value: np.ndarray) -> np.ndarray:
            return np.tanh(value)

    x = np.array([[0.1, 0.4], [0.2, -0.3], [0.7, 0.8], [-0.2, 0.5]], dtype=np.float64)
    observed = np.array([[1, 1], [1, 0], [1, 1], [0, 1]], dtype=bool)
    groups = [
        {"animal": "A", "start": 0, "stop": 2, "observed_scalar_count": 3},
        {"animal": "B", "start": 2, "stop": 4, "observed_scalar_count": 3},
    ]
    counts, weights = _animal_weights(groups, normalize=True)
    assert counts == {"A": 3, "B": 3} and weights == {"A": 1.0, "B": 1.0}
    components = 1
    params = np.linspace(-0.2, 0.3, x.shape[0] * components + components * x.shape[1])
    value, gradient = _weighted_objective(params, x, observed, groups, weights, components, 0.001, Contrast)
    numeric = np.empty_like(gradient)
    step = 1e-6
    for index in range(params.size):
        plus = params.copy(); plus[index] += step
        minus = params.copy(); minus[index] -= step
        numeric[index] = (
            _weighted_objective(plus, x, observed, groups, weights, components, 0.001, Contrast)[0]
            - _weighted_objective(minus, x, observed, groups, weights, components, 0.001, Contrast)[0]
        ) / (2.0 * step)
    if not np.isfinite(value) or not np.allclose(gradient, numeric, rtol=1e-5, atol=1e-7):
        raise AssertionError("C0v3.1 weighted objective gradient smoke failed")
    unequal = [
        {"animal": "A", "observed_scalar_count": 2},
        {"animal": "B", "observed_scalar_count": 6},
    ]
    _, unequal_weights = _animal_weights(unequal, normalize=True)
    assert unequal_weights == {"A": 2.0, "B": 2.0 / 3.0}
    assert math.isclose(sum(unequal_weights[g["animal"]] * g["observed_scalar_count"] for g in unequal), 8.0)
    print(json.dumps({"status": "synthetic_objective_smoke_passed", "gradient_max_abs_error": float(np.max(np.abs(gradient - numeric))), "equal_budget_weights": weights, "unequal_budget_weights": unequal_weights}, sort_keys=True))


def _freeze_preflight(protocol: dict[str, Any], protocol_sha: str) -> tuple[dict[str, Any], dict[str, Any]]:
    _check_new_outputs(REPORT_PATH, BASIS_DIR)
    parent_protocol = _load_json(PARENT_PROTOCOL_PATH)
    with tempfile.TemporaryDirectory(prefix="c0v3_1_preflight_") as temp:
        temp_path = Path(temp)
        verified, verified_sha, prior = parent._check_frozen_protocol(
            PARENT_PROTOCOL_PATH, temp_path / "unused-report.json", temp_path / "unused-bases",
        )
    if verified_sha != protocol["frozen_parent"]["protocol_sha256"]:
        raise ValueError("C0v3 parent protocol hash differs from frozen C0v3.1 reference")
    if _sha256(PARENT_AUDIT_PATH) != protocol["frozen_parent"]["audit_sha256"]:
        raise ValueError("C0v3 parent audit hash differs from frozen reference")
    if _sha256(SUPPLEMENT_PATH) != protocol["frozen_parent"]["post_audit_supplement_sha256"]:
        raise ValueError("Post-audit supplement hash differs from frozen reference")
    if protocol["prefit_freeze"]["runner_sha256"] != _sha256(Path(__file__)):
        raise ValueError("Runner source changed after prefit freeze")
    if len(verified["design"]["target_pairs"]) != len(TARGETS):
        raise ValueError("Frozen target count changed")
    if sum(plan["width_frames"] in WIDTHS for plan in verified["design"]["width_plans"]) != len(TARGETS) * len(WIDTHS):
        raise ValueError("Frozen target-width plan count changed")
    expected_new = len(TARGETS) * len(SEEDS) * len(WIDTHS) + len(TARGETS) * len(SEEDS) * len(WIDTHS) * 3 * (len(RANKS) - 1)
    if expected_new != NEW_FITS_EXPECTED or protocol["h2_rank_sensitivity"]["planned_new_fit_attempt_count"] != 630:
        raise ValueError("C0v3.1 frozen fit matrix count mismatch")
    if protocol["h1_animal_level_normalization"]["planned_new_fit_attempt_count"] != 70:
        raise ValueError("C0v3.1 H1 fit count mismatch")
    if protocol["h2_rank_sensitivity"]["planned_fit_slots"] != 840 or protocol["h2_rank_sensitivity"]["rank_14_reused_fit_attempt_count"] != H2_REUSED_FITS:
        raise ValueError("C0v3.1 H2 slot/reuse count mismatch")
    contract = protocol["shared_contract"]
    parent_parameters = verified["parameters"]
    if (
        tuple(contract["widths_frames"]) != WIDTHS
        or tuple(contract["seeds"]) != SEEDS
        or int(contract["test_folds"]) != TEST_FOLDS
        or int(contract["rank_14_baseline"]) != 14
        or contract["optimizer"] != "L-BFGS-B"
        or float(contract["lambda"]) != float(parent_parameters["lambda"])
        or int(contract["max_iter"]) != int(parent_parameters["max_iter"])
        or float(contract["tolerance"]) != float(parent_parameters["tolerance"])
        or bool(contract["whiten"]) != bool(parent_parameters["whiten"])
    ):
        raise ValueError("C0v3.1 shared optimizer or schedule differs from its frozen parent")
    if (
        tuple(protocol["h2_rank_sensitivity"]["rank_grid"]) != RANKS
        or protocol["h1_animal_level_normalization"]["observation_mode"] != "masked_union"
        or protocol["h2_rank_sensitivity"]["observation_mode"] != "matched_budget_union"
        or protocol["h2_rank_sensitivity"]["identity_mode"] != "correct"
    ):
        raise ValueError("C0v3.1 hypothesis matrix differs from its frozen runner")
    planned_pairs = tuple(str(pair["target_sample_id"]) for pair in verified["design"]["target_pairs"])
    planned_cells = {
        (str(plan["target_sample_id"]), int(plan["width_frames"]))
        for plan in verified["design"]["width_plans"]
    }
    if planned_pairs != TARGETS or planned_cells != {(target, width) for target in TARGETS for width in WIDTHS}:
        raise ValueError("Frozen target or target-width cells changed")
    if protocol["prefit_freeze"]["planned_new_fit_attempts"] != {
        "h1_native_normalized": 70, "h2_non_rank14": 630, "total": NEW_FITS_EXPECTED,
    }:
        raise ValueError("C0v3.1 frozen attempt-count declaration changed")
    if len(parent_protocol["design"]["target_pairs"]) != len(TARGETS):
        raise ValueError("C0v3 target/source design mismatch")
    return verified, prior
def _validate_c0v3_1_test_space(
    score_rows: list[dict[str, Any]],
    pair: dict[str, Any],
    width: int,
) -> None:
    target = str(pair["target_sample_id"])
    by_seed_fold: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in score_rows:
        if (
            row["evaluation_split"] == "test"
            and row["target_sample_id"] == target
            and int(row["width_frames"]) == width
        ):
            key = (int(row["seed"]), int(row["fold"]))
            by_seed_fold.setdefault(key, []).append(row)
    expected_keys = {(seed, fold) for seed in SEEDS for fold in range(TEST_FOLDS)}
    if set(by_seed_fold) != expected_keys:
        raise ValueError(f"C0v3.1 test-space seed/fold grid changed for target {target}")
    expected_names = tuple(pair["target_evaluation_channel_names"])
    for (seed, fold), rows in by_seed_fold.items():
        expected_ids = {
            _fit_id_h1(target, width, seed),
            *(
                _fit_id_h2(target, width, rank, model, seed)
                for rank in (7, 10, 18)
                for model in ("single_source_A", "single_source_B", "pooled_source_A_plus_B")
            ),
        }
        if len(rows) != 10 or {row["fit_id"] for row in rows} != expected_ids:
            raise ValueError(f"C0v3.1 test-space fit rows changed for target {target}, seed {seed}, fold {fold}")
        signatures = {
            (
                tuple(row["target_evaluation_channel_names"]),
                int(row["target_evaluation_channel_count"]),
                int(row["evaluation_feature_count_per_window"]),
                int(row["window_count"]),
            )
            for row in rows
        }
        if len(signatures) != 1:
            raise ValueError("C0v3.1 models do not share target-test coordinates and windows")
        names, count, features, _ = signatures.pop()
        if names != expected_names or count != len(expected_names) or features != width * len(expected_names):
            raise ValueError("C0v3.1 target evaluation coordinates changed from frozen E_t")


def _fit_stage(protocol: dict[str, Any], protocol_sha: str, output_path: Path, basis_dir: Path) -> dict[str, Any]:
    frozen, prior = _freeze_preflight(protocol, protocol_sha)
    tderica_root = Path(frozen["tderica_source_path"])
    if str(tderica_root) not in sys.path:
        sys.path.insert(0, str(tderica_root))
    from tderica import _rica, delayembed_batch, project  # noqa: E402

    records = parent._records_by_sample(prior["c0_report"])
    plans = frozen["design"]["width_plans"]
    pair_by_target = {pair["target_sample_id"]: pair for pair in frozen["design"]["target_pairs"]}
    parameters = frozen["parameters"]
    basis_dir.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "schema": "magi_c0v3_1_mechanism_isolation_audit_v1",
        "status": "running",
        "started_at_utc": _now(),
        "protocol_path": str(PROTOCOL_PATH),
        "protocol_sha256": protocol_sha,
        "runner_sha256": _sha256(Path(__file__)),
        "frozen_parent_hashes": protocol["frozen_parent"],
        "input_provenance": frozen["input_provenance"],
        "upstream_provenance": {
            "prior_artifact_hashes": frozen["prior_artifact_hashes"],
            "code_sha256": {
                "c0v3_runner": frozen["runner_script_sha256"],
                "shared_c0v2_1_runner": frozen["shared_c0v2_1_runner_sha256"],
                "window_planning_helper": frozen["window_planning_helper_sha256"],
                "c0v2_2_runner": frozen["c0v2_2_runner_sha256"],
            },
            "tderica_source_path": frozen["tderica_source_path"],
            "tderica_package_version": frozen["tderica_package_version"],
            "tderica_source_files_sha256": frozen["tderica_source_files_sha256"],
        },
        "software_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "report_path": str(output_path.resolve()),
        "basis_directory": str(basis_dir.resolve()),
        "expected_new_fit_attempt_count": NEW_FITS_EXPECTED,
        "fit_attempts": [],
        "reused_attempts": {"h1_unweighted_reference": [], "h2_rank14": []},
        "reused_scores": {"h1_unweighted_reference": [], "h2_rank14": []},
        "score_results": [],
        "target_calibration_values_loaded": False,
        "target_test_values_loaded": False,
        "target_test_values_used_for_fit_or_selection": False,
        "rank_or_method_selected_from_test_results": False,
        "fit_stage_complete": False,
        "source_only_fit_inputs": True,
        "summary": None,
    }
    parent._atomic_json(output_path, report)

    # H1 is fitted first. Only source fit-prefix values are loaded here.
    for plan in plans:
        target = str(plan["target_sample_id"])
        width = int(plan["width_frames"])
        pair = pair_by_target[target]
        values = _source_fit_values(pair, records)
        x, observed, groups = _training_matrix(pair, plan, values, "masked_union", "pooled_source_A_plus_B", delayembed_batch)
        counts, weights = _animal_weights(groups, normalize=True)
        if len(counts) != 2:
            raise ValueError("H1 pooled fit must contain exactly the two frozen source animals")
        for seed in SEEDS:
            _start_attempt(
                report, fit_id=_fit_id_h1(target, width, seed), hypothesis="H1_animal_level_normalization",
                pair=pair, plan=plan, observation_mode="masked_union", model_mode="pooled_source_A_plus_B",
                seed=seed, rank=int(parameters["components"]), x=x, observed=observed, groups=groups,
                counts=counts, weights=weights, basis_dir=basis_dir, parameters=parameters, rica_module=_rica,
            )

    # H2 fits every non-rank-14 cell; all rank-14 slots are frozen C0v3 reuses.
    for plan in plans:
        target = str(plan["target_sample_id"])
        width = int(plan["width_frames"])
        pair = pair_by_target[target]
        values = _source_fit_values(pair, records)
        for model_mode in ("single_source_A", "single_source_B", "pooled_source_A_plus_B"):
            x, observed, groups = _training_matrix(pair, plan, values, "matched_budget_union", model_mode, delayembed_batch)
            counts, weights = _animal_weights(groups, normalize=False)
            if model_mode == "pooled_source_A_plus_B" and len(counts) == 2 and counts["source_a"] != counts["source_b"]:
                raise ValueError("Strict matched-budget pooled animals have unequal observed scalar counts")
            for rank in (7, 10, 18):
                for seed in SEEDS:
                    _start_attempt(
                        report, fit_id=_fit_id_h2(target, width, rank, model_mode, seed), hypothesis="H2_rank_sensitivity",
                        pair=pair, plan=plan, observation_mode="matched_budget_union", model_mode=model_mode,
                        seed=seed, rank=rank, x=x, observed=observed, groups=groups, counts=counts,
                        weights=weights, basis_dir=basis_dir, parameters=parameters, rica_module=_rica,
                    )

    if len(report["fit_attempts"]) != NEW_FITS_EXPECTED:
        raise RuntimeError(f"C0v3.1 new fit count mismatch: {len(report['fit_attempts'])}")
    incomplete = [item["fit_id"] for item in report["fit_attempts"] if item.get("status") not in {"fit_completed", "fit_failed"}]
    if incomplete:
        raise RuntimeError(f"C0v3.1 contains nonterminal fit attempts: {incomplete[:3]}")
    report["fit_stage_complete"] = True
    report["fit_stage_completed_at_utc"] = _now()
    report["progress"] = {"new_fit_attempts_completed_or_failed": len(report["fit_attempts"]), "new_fit_attempts_expected": NEW_FITS_EXPECTED, "phase": "fit_stage_complete_before_any_new_test_scoring"}
    parent._atomic_json(output_path, report)

    # Only now read prior held-out scores for the paired/frozen rank-14 reference.
    if _sha256(PARENT_AUDIT_PATH) != protocol["frozen_parent"]["audit_sha256"]:
        raise ValueError("C0v3 parent audit changed before reference score reuse")
    old_audit = _load_json(PARENT_AUDIT_PATH)
    old_attempts = {item["fit_id"]: item for item in old_audit["fit_attempts"]}
    old_scores: dict[str, list[dict[str, Any]]] = {}
    for row in old_audit["score_results"]:
        if row.get("evaluation_split") == "test":
            old_scores.setdefault(row["fit_id"], []).append(row)
    h1_ids = [
        _parent_fit_id(target, width, "masked_union", "pooled_source_A_plus_B", seed)
        for target in TARGETS for width in WIDTHS for seed in SEEDS
    ]
    h2_ids = [
        _parent_fit_id(target, width, "matched_budget_union", model, seed)
        for target in TARGETS for width in WIDTHS
        for model in ("single_source_A", "single_source_B", "pooled_source_A_plus_B") for seed in SEEDS
    ]
    if len(h1_ids) != H1_REFERENCE_FITS or len(h2_ids) != H2_REUSED_FITS:
        raise AssertionError("Reference slot enumeration changed")
    report["reference_reuse_validation"] = {}
    for category, ids in (("h1_unweighted_reference", h1_ids), ("h2_rank14", h2_ids)):
        eligible_count = 0
        ineligible_ids = []
        expected_observation = "masked_union" if category == "h1_unweighted_reference" else "matched_budget_union"
        for fit_id in ids:
            attempt = old_attempts.get(fit_id)
            score_rows = old_scores.get(fit_id, [])
            score_folds = {int(row["fold"]) for row in score_rows}
            if (
                attempt is None
                or len(score_rows) != TEST_FOLDS
                or score_folds != set(range(TEST_FOLDS))
            ):
                raise ValueError(f"Frozen C0v3 reference attempt/score set is incomplete: {fit_id}")
            if (
                attempt.get("regime") != "no_target_fit"
                or attempt.get("observation_mode") != expected_observation
                or attempt.get("identity_mode") != "correct"
            ):
                raise ValueError(f"Frozen C0v3 reference fit contract changed: {fit_id}")
            eligible = attempt.get("downstream_eligible") is True
            if eligible:
                coefficients = parent._load_basis(Path(attempt["basis_path"]), attempt["basis_sha256"])
                if coefficients.shape[0] != 14:
                    raise ValueError(f"Frozen C0v3 reused basis is not rank 14: {fit_id}")
                eligible_count += 1
            else:
                ineligible_ids.append(fit_id)
                if category == "h1_unweighted_reference":
                    raise ValueError(f"Frozen C0v3 H1 unweighted reference is ineligible: {fit_id}")
            report["reused_attempts"][category].append({
                "fit_id": fit_id,
                "source": "frozen_C0v3_attempt",
                "status": attempt.get("status"),
                "downstream_eligible": attempt.get("downstream_eligible"),
                "basis_sha256": attempt.get("basis_sha256"),
                "numeric_gates": attempt.get("diagnostics", {}).get("numeric_gates"),
            })
            report["reused_scores"][category].extend(score_rows)
        expected_eligible = H1_REFERENCE_FITS if category == "h1_unweighted_reference" else 208
        if eligible_count != expected_eligible:
            raise ValueError(f"Frozen C0v3 reference eligibility count changed: {category}={eligible_count}")
        report["reference_reuse_validation"][category] = {
            "slot_count": len(ids),
            "eligible_count": eligible_count,
            "ineligible_count": len(ineligible_ids),
            "ineligible_fit_ids": ineligible_ids,
            "test_folds_per_fit_verified": TEST_FOLDS,
        }

    # New C0v3.1 target-test values are first loaded after all 700 new fits terminate.
    if not report["fit_stage_complete"]:
        raise AssertionError("Held-out scoring cannot precede fit completion")
    report["target_test_values_loaded"] = True
    new_attempts_by_pair: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for attempt in report["fit_attempts"]:
        key = (str(attempt["target_sample_id"]), int(attempt["width_frames"]))
        new_attempts_by_pair.setdefault(key, []).append(attempt)
    for plan in plans:
        target = str(plan["target_sample_id"])
        width = int(plan["width_frames"])
        pair = pair_by_target[target]
        target_record = records[target]
        folds = []
        for fold in plan["test_folds"]:
            values = parent._load_segment_values(target_record, pair["target_evaluation_channel_names"], fold["frame_range"])
            embedded = parent._embed_frames(values, width, delayembed_batch)
            if embedded.shape[0] != int(fold["window_count"]):
                raise ValueError("Frozen target test fold window count changed")
            folds.append((int(fold["fold"]), embedded))
        for attempt in new_attempts_by_pair[(target, width)]:
            for fold, embedded in folds:
                parent._score_one(report, attempt, pair, embedded, project, "test", fold)
        _validate_c0v3_1_test_space(report["score_results"], pair, width)
        report["progress"] = {"new_fit_attempts_completed_or_failed": NEW_FITS_EXPECTED, "new_fit_attempts_expected": NEW_FITS_EXPECTED, "phase": f"test_scoring_target_{target}_width_{width}"}
        parent._atomic_json(output_path, report)

    report["summary"] = _summarize_results(report)
    report["status"] = "completed_all_new_fits_and_scores_with_failures" if not report["summary"]["all_fit_and_score_gates_passed"] else "completed_all_new_fits_and_scores_passed"
    report["completed_at_utc"] = _now()
    report.pop("progress", None)
    parent._atomic_json(output_path, report)
    return report


def _score_rows_by_fit_id(rows: list[dict[str, Any]]) -> dict[str, dict[int, dict[str, Any]]]:
    lookup: dict[str, dict[int, dict[str, Any]]] = {}
    for row in rows:
        if row.get("evaluation_split") != "test":
            continue
        fit_id = str(row["fit_id"])
        fold = int(row["fold"])
        fit_rows = lookup.setdefault(fit_id, {})
        if fold in fit_rows:
            raise ValueError(f"Duplicate test score for {fit_id}, fold {fold}")
        fit_rows[fold] = row
    return lookup


def _score_value(row: dict[str, Any] | None) -> float | None:
    return parent._metric_value(row)


def _score_bounds(rows: list[dict[str, Any] | None], expected: int) -> tuple[float, float, list[float], int]:
    values = [_score_value(row) for row in rows]
    valid = [value for value in values if value is not None]
    missing = expected - len(valid)
    if missing < 0:
        raise ValueError("Observed score count exceeds planned fold count")
    lower = sum(valid) / expected
    upper = (sum(valid) + missing) / expected
    return lower, upper, valid, missing


def _target_equal_summary(rows_by_target: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    targets = list(TARGETS)
    lower_by_target = []
    upper_by_target = []
    complete_by_target = []
    complete_seed_cells = 0
    target_missing = {}
    for target in targets:
        cells = rows_by_target.get(target, [])
        lower_by_target.append(float(np.mean([cell["lower"] for cell in cells])) if cells else 0.0)
        upper_by_target.append(float(np.mean([cell["upper"] for cell in cells])) if cells else 1.0)
        complete = [cell["contrast"] for cell in cells if cell["complete"]]
        complete_seed_cells += len(complete)
        complete_by_target.append(float(np.mean(complete)) if complete else None)
        target_missing[target] = {
            "planned_seed_cells": len(SEEDS),
            "complete_seed_cells": len(complete),
            "missing_seed_cells": len(SEEDS) - len(complete),
        }
    complete_targets = [value for value in complete_by_target if value is not None]
    return {
        "equal_target_algebraic_lower_bound": float(np.mean(lower_by_target)),
        "equal_target_algebraic_upper_bound": float(np.mean(upper_by_target)),
        "complete_case_equal_target_mean": float(np.mean(complete_targets)) if complete_targets else None,
        "complete_case_target_count": len(complete_targets),
        "complete_target_seed_cell_count": complete_seed_cells,
        "planned_target_count": len(targets),
        "all_targets_in_bound_denominator": True,
        "per_target_missingness": target_missing,
        "interpretation": "algebraic worst-case sensitivity bounds using R in [0,1]; not confidence intervals",
    }


def _h1_contrasts(report: dict[str, Any]) -> dict[str, Any]:
    new = _score_rows_by_fit_id(report["score_results"])
    old = _score_rows_by_fit_id(report["reused_scores"]["h1_unweighted_reference"])
    result: dict[str, Any] = {}
    for width in WIDTHS:
        by_target: dict[str, list[dict[str, Any]]] = {target: [] for target in TARGETS}
        for target in TARGETS:
            for seed in SEEDS:
                new_id = _fit_id_h1(target, width, seed)
                old_id = _parent_fit_id(target, width, "masked_union", "pooled_source_A_plus_B", seed)
                new_rows = new.get(new_id, {})
                old_rows = old.get(old_id, {})
                norm_lo, norm_hi, norm_valid, norm_missing = _score_bounds([new_rows.get(fold) for fold in range(TEST_FOLDS)], TEST_FOLDS)
                base_lo, base_hi, base_valid, base_missing = _score_bounds([old_rows.get(fold) for fold in range(TEST_FOLDS)], TEST_FOLDS)
                complete = norm_missing == 0 and base_missing == 0
                contrast = float(np.mean(norm_valid) - np.mean(base_valid)) if complete else None
                by_target[target].append({
                    "seed": seed, "contrast": contrast, "lower": norm_lo - base_hi,
                    "upper": norm_hi - base_lo, "complete": complete,
                    "normalized_missing_test_folds": norm_missing,
                    "unweighted_missing_test_folds": base_missing,
                })
        result[str(width)] = _target_equal_summary(by_target)
    # Strict-budget gate is the rank-14 H2 contrast, where alpha_A=alpha_B=1 exactly.
    result["strict_budget_gate"] = {
        str(width): _contrast_summary_for_h2(report, rank=14, width=width)
        for width in WIDTHS
    }
    result["native_objective_effect_interpretation"] = "paired normalized-minus-unweighted native masked-union R; does not identify actual loss/gradient equality or establish strict-budget transfer"
    return result


def _contrast_summary_for_h2(report: dict[str, Any], rank: int, width: int) -> dict[str, Any]:
    rows = list(report["score_results"]) + list(report["reused_scores"]["h2_rank14"])
    lookup = _score_rows_by_fit_id(rows)
    by_target: dict[str, list[dict[str, Any]]] = {target: [] for target in TARGETS}
    for target in TARGETS:
        for seed in SEEDS:
            ids = {}
            for model in ("single_source_A", "single_source_B", "pooled_source_A_plus_B"):
                ids[model] = (
                    _parent_fit_id(target, width, "matched_budget_union", model, seed)
                    if rank == 14 else _fit_id_h2(target, width, rank, model, seed)
                )
            method_bounds = {
                model: _score_bounds([lookup.get(fit_id, {}).get(fold) for fold in range(TEST_FOLDS)], TEST_FOLDS)
                for model, fit_id in ids.items()
            }
            lo = method_bounds["pooled_source_A_plus_B"][0] - 0.5 * (method_bounds["single_source_A"][1] + method_bounds["single_source_B"][1])
            hi = method_bounds["pooled_source_A_plus_B"][1] - 0.5 * (method_bounds["single_source_A"][0] + method_bounds["single_source_B"][0])
            complete = all(method_bounds[model][3] == 0 for model in ids)
            if complete:
                pool_values = [_score_value(lookup[ids["pooled_source_A_plus_B"]][fold]) for fold in range(TEST_FOLDS)]
                a_values = [_score_value(lookup[ids["single_source_A"]][fold]) for fold in range(TEST_FOLDS)]
                b_values = [_score_value(lookup[ids["single_source_B"]][fold]) for fold in range(TEST_FOLDS)]
                contrast = float(np.mean(pool_values) - 0.5 * (np.mean(a_values) + np.mean(b_values)))
            by_target[target].append({
                "seed": seed, "contrast": contrast, "lower": lo, "upper": hi, "complete": complete,
                "missing_test_folds": {model: method_bounds[model][3] for model in ids},
            })
    return _target_equal_summary(by_target)


def _summarize_results(report: dict[str, Any]) -> dict[str, Any]:
    h2 = {
        str(rank): {
            str(width): _contrast_summary_for_h2(report, rank, width)
            for width in WIDTHS
        }
        for rank in RANKS
    }
    all_new_fit_complete = len(report["fit_attempts"]) == NEW_FITS_EXPECTED and all(
        attempt.get("status") in {"fit_completed", "fit_failed"} for attempt in report["fit_attempts"]
    )
    all_new_score_rows = len(report["score_results"]) == NEW_FITS_EXPECTED * TEST_FOLDS
    all_new_score_rows_pass = all_new_score_rows and all(row.get("status") in {"scored", "fit_not_eligible"} for row in report["score_results"])
    all_fit_gates = all(attempt.get("downstream_eligible") is True for attempt in report["fit_attempts"])
    all_projection_gates = all(row.get("status") in {"scored", "fit_not_eligible"} for row in report["score_results"])
    h1 = _h1_contrasts(report)
    migration = {
        str(rank): {
            str(width): h2[str(rank)][str(width)]["equal_target_algebraic_lower_bound"] > 0
            for width in WIDTHS
        }
        for rank in RANKS
    }
    eligible_ranks = [rank for rank in RANKS if all(migration[str(rank)].values())]
    return {
        "new_fit_attempt_count": len(report["fit_attempts"]),
        "new_fit_attempt_count_expected": NEW_FITS_EXPECTED,
        "h1_reference_attempt_count_reused": len(report["reused_attempts"]["h1_unweighted_reference"]),
        "h2_rank14_attempt_count_reused": len(report["reused_attempts"]["h2_rank14"]),
        "new_test_score_rows": len(report["score_results"]),
        "new_test_score_rows_expected": NEW_FITS_EXPECTED * TEST_FOLDS,
        "all_new_fit_attempts_terminal": all_new_fit_complete,
        "all_new_fit_numeric_gates_passed": all_fit_gates,
        "all_new_score_rows_accounted_for": all_new_score_rows,
        "all_projection_rows_accounted_for": all_projection_gates,
        "h1_native_normalization": h1,
        "h2_rank_sensitivity": h2,
        "rank_migration_gate_by_width": migration,
        "ranks_meeting_both_width_algebraic_gate": eligible_ranks,
        "best_rank_selected": False,
        "rank_gate_is_statistical_guarantee": False,
        "strict_budget_animal_normalization_is_identical_to_unweighted": True,
        "rank_by_observation_coverage_interaction_tested": False,
        "all_fit_and_score_gates_passed": all_new_fit_complete and all_new_score_rows_pass and all_fit_gates and all_projection_gates,
        "overlapping_delay_windows_are_independent_replicates": False,
        "inference": "descriptive target-equal summaries; no p-values or confidence claims; all-seven-target algebraic bounds are not statistical guarantees",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "fit"), required=True)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--basis-dir", type=Path, default=BASIS_DIR)
    args = parser.parse_args()
    args.report = args.report.resolve()
    args.basis_dir = args.basis_dir.resolve()
    if args.phase == "smoke":
        _smoke()
        return
    protocol, protocol_sha = _protocol()
    _check_new_outputs(args.report, args.basis_dir)
    report = _fit_stage(protocol, protocol_sha, args.report, args.basis_dir)
    print(json.dumps({
        "status": report["status"],
        "report_path": str(args.report),
        "report_sha256": _sha256(args.report),
        "basis_directory": str(args.basis_dir),
        "new_fit_attempt_count": len(report["fit_attempts"]),
        "new_test_score_rows": len(report["score_results"]),
        "all_fit_and_score_gates_passed": report["summary"]["all_fit_and_score_gates_passed"],
        "ranks_meeting_both_width_algebraic_gate": report["summary"]["ranks_meeting_both_width_algebraic_gate"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
