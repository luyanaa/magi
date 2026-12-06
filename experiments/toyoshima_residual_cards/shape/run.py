"""H_shape orchestration: common P mean, prefix shape context, nested eta LOAO.

The mean is always the original full-P conditional mixture mean (the prior
round's selected anchor or ``Ppolicy(Q)`` for inner validations); shape arms only
add zero-mean error densities.  Nothing here reads the H_mean results,
``mean/selection_mean.json`` or any mean correction.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.dont_write_bytecode = True

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from experiments.toyoshima_residual_cards import baseline
from experiments.toyoshima_residual_cards.mean.run import (
    MeanError,
    PolicyMemo,
    load_outer_baseline,
    outer_baseline as mean_outer_baseline,
)
from experiments.toyoshima_residual_cards.shape import model as shape_model

HERE = Path(__file__).resolve().parent
ROOT = baseline.ROOT
DESIGN_MANIFEST = baseline.HERE / "freeze_manifest.json"
SHAPE_PROTOCOL = HERE / "protocol.json"
SHAPE_CARD = HERE / "EXPERIMENT_CARD.zh-CN.md"
RESULTS_PATH = HERE / "results_shape.json"
SELECTION_PATH = HERE / "selection_shape.json"

ARMS = ("X0", "X1")
ETA_GRID = shape_model.ETA_GRID
EXPECTED_ERRORS = (
    baseline.BaselineError,
    shape_model.ShapeError,
    baseline.old_density.DensityError,
    baseline.old_background.BackgroundError,
    np.linalg.LinAlgError,
    FloatingPointError,
)
OUTER_PROVIDER_ERRORS = EXPECTED_ERRORS + (MeanError,)


class ShapeRunError(RuntimeError):
    def __init__(self, message: str, *, status: str,
                 context: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.status = str(status)
        self.context = dict(context or {})


_SHA256_CACHE: dict[str, str] = {}


def _sha256(path: Path) -> str:
    resolved = Path(path).resolve()
    key = str(resolved)
    if key not in _SHA256_CACHE:
        _SHA256_CACHE[key] = baseline.old_data.sha256_file(resolved)
    return _SHA256_CACHE[key]


def design_fingerprints() -> dict[str, Any]:
    manifest = baseline.old_data.read_json(DESIGN_MANIFEST)
    recorded = {str(entry["path"]): str(entry["sha256"])
                for entry in manifest["design_files"]}
    actual: dict[str, str] = {}
    problems: list[str] = []
    for path in (SHAPE_PROTOCOL, SHAPE_CARD):
        relative = str(Path(path).resolve().relative_to(ROOT))
        expected = recorded.get(relative)
        found = _sha256(Path(path))
        actual[relative] = found
        if expected != found:
            problems.append(relative)
    if problems:
        raise ShapeRunError("frozen H_shape design fingerprint mismatch",
                            status="design_fingerprint_mismatch",
                            context={"files": problems})
    return {
        "manifest_path": str(DESIGN_MANIFEST),
        "manifest_sha256": _sha256(DESIGN_MANIFEST),
        "protocol_path": str(SHAPE_PROTOCOL),
        "protocol_sha256": actual[str(SHAPE_PROTOCOL.resolve().relative_to(ROOT))],
        "card_path": str(SHAPE_CARD),
        "card_sha256": actual[str(SHAPE_CARD.resolve().relative_to(ROOT))],
    }


def prior_results() -> dict[str, Any]:
    manifest = baseline.old_data.read_json(DESIGN_MANIFEST)
    parent = manifest["parent_source"]
    path = ROOT / str(parent["prior_results_path"])
    actual = _sha256(path)
    if actual != str(parent["prior_results_sha256"]):
        raise ShapeRunError("prior results file changed", status="prior_results_mismatch")
    results = baseline.old_data.read_json(path)
    if results.get("input_identity") != baseline.PURE_INPUT_IDENTITY:
        raise ShapeRunError("prior results input identity mismatch",
                            status="prior_results_mismatch")
    return {"results": results, "path": str(path), "sha256": actual}


def prefix_covariance(prefix_states: np.ndarray) -> np.ndarray:
    """ddof-1 prefix covariance upper triangle ``[S11, S12, S22]``."""
    states = np.asarray(prefix_states, dtype=np.float64)
    count = states.shape[0]
    if count < 2:
        raise ShapeRunError("prefix covariance needs at least two windows",
                            status="prefix_too_short")
    centered = states - states.mean(axis=0, keepdims=True)
    covariance = (centered.T @ centered) / float(count - 1)
    return np.array([covariance[0, 0], covariance[0, 1], covariance[1, 1]],
                    dtype=np.float64)


def row_features(dataset: Mapping[str, Any], indices: np.ndarray,
                 x_b: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``X0=[B,Vprefix]`` (8) and ``X1=[X0,d]`` (10) for the given rows."""
    rows = dataset["rows"]
    states = dataset["states"]
    prefix = np.empty((len(indices), 3), dtype=np.float64)
    for position, index in enumerate(indices):
        row = rows[int(index)]
        z = np.asarray(states[str(row["record_id"])]["Z"], dtype=np.float64)
        current = int(row["current"])
        prefix[position] = prefix_covariance(z[: current + 1])
    x0 = np.concatenate([np.asarray(x_b, dtype=np.float64), prefix], axis=1)
    x1 = np.concatenate([x0, np.asarray(d, dtype=np.float64)], axis=1)
    return x0, x1


def _record_weight(entry: Mapping[str, Any], dataset: Mapping[str, Any],
                   donors: int) -> np.ndarray:
    rows = dataset["rows"]
    counts = dataset["tables"]["transition_counts"]
    records = len(entry["record_ids"])
    if donors <= 0 or records <= 0:
        raise ShapeRunError("empty source pool", status="empty_source_pool")
    return np.array([
        1.0 / (donors * records
               * int(counts[str(rows[int(index)]["record_id"])]))
        for index in entry["indices"]], dtype=np.float64)


def build_pool_stack(dataset: Mapping[str, Any], anesthesia: str,
                     pool: Sequence[str], memo: PolicyMemo) -> dict[str, Any]:
    """Source-OOF centered errors and arm features for one donor pool Q."""
    parts: dict[str, list[np.ndarray]] = {"X0": [], "X1": [], "e": [], "w": []}
    animals: dict[str, Any] = {}
    reasons: list[dict[str, Any]] = []
    for animal in pool:
        policy_pool = tuple(item for item in pool if item != animal)
        policy = memo.get(anesthesia, policy_pool)
        if policy["status"] != "ok":
            reasons.append({"animal": animal, "stage": "baseline_policy",
                            "status": str(policy["status"]),
                            "errors": list(policy["errors"])})
            continue
        try:
            entry = baseline.predict_rows(dataset, anesthesia, animal, policy)
        except EXPECTED_ERRORS as error:
            reasons.append({"animal": animal, "stage": "forecast",
                            "status": str(getattr(error, "status", type(error).__name__)),
                            "context": dict(getattr(error, "context", {}) or {})})
            continue
        problem = baseline.row_support_problem(entry)
        if problem is not None:
            reasons.append({"animal": animal, "stage": "source_rows", **problem})
            continue
        x0, x1 = row_features(dataset, entry["indices"], entry["X_b"], entry["d"])
        errors = np.asarray(entry["Y"], dtype=np.float64) - np.asarray(
            entry["full_mean"], dtype=np.float64)
        weights = _record_weight(entry, dataset, len(pool))
        parts["X0"].append(x0)
        parts["X1"].append(x1)
        parts["e"].append(errors)
        parts["w"].append(weights)
        records = list(entry["record_ids"])
        records_weighted = sorted({
            record: float(math.fsum(
                float(weights[position])
                for position, index in enumerate(entry["indices"])
                if str(dataset["rows"][int(index)]["record_id"]) == record))
            for record in records
        }.items())
        animals[animal] = {
            "rows": int(entry["indices"].size),
            "source_records": records,
            "source_policy_identity": policy["policy_identity"],
            "policy_identity": policy["policy_identity"],
            "refit_key": (policy["refit_job"] or {}).get("key"),
            "selected": {"rho": float(policy["selected"][0]),
                         "eta": float(policy["selected"][1])},
            "baseline_rows": int(entry["required_rows"]),
            "raw_weight_sum": float(weights.sum()),
            "raw_weight_by_record": dict(records_weighted),
            "raw_weight_per_row": float(weights[0]) if weights.size else None,
        }
    if reasons:
        return {"status": "unavailable", "reasons": reasons, "animals": animals}
    merged = {name: np.concatenate(parts[name], axis=0)
              for name in ("X0", "X1", "e", "w")}
    raw_total = float(merged["w"].sum())
    if not math.isfinite(raw_total) or raw_total <= 0.0:
        raise ShapeRunError("source stack weights are invalid",
                            status="source_weight_failure")
    merged["w"] = merged["w"] / raw_total
    rms = shape_model.zero_centered_rms(merged["e"], merged["w"])
    identity = hashlib.sha256(json.dumps({
        "input_identity": dataset.get("input_identity"),
        "anesthesia": str(anesthesia),
        "pool": list(pool),
        "source_records": [
            record for animal in pool for record in animals[animal]["source_records"]
        ],
        "animals": {animal: entry["policy_identity"] for animal, entry in animals.items()},
        "weight_formula": "1/(D_s*R_a*T_r)",
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    per_animal_masses = {
        animal: float(entry["raw_weight_sum"]) for animal, entry in animals.items()
    }
    return {
        "status": "ok",
        "animals": animals,
        "X0": merged["X0"],
        "X1": merged["X1"],
        "e": merged["e"],
        "w": merged["w"],
        "rms": rms,
        "rows": int(merged["e"].shape[0]),
        "weight_sum": float(merged["w"].sum()),
        "unnormalized_weight_sum": raw_total,
        "per_animal_raw_weight_sums": per_animal_masses,
        "identity": identity,
    }


def validation_context(dataset: Mapping[str, Any], anesthesia: str,
                       validation: str, pool: Sequence[str],
                       memo: PolicyMemo) -> dict[str, Any]:
    """Validation-v features/errors from ``Ppolicy(Q)`` and ``G^Q`` only."""
    policy = memo.get(anesthesia, pool)
    if policy["status"] != "ok":
        return {"status": str(policy["status"]),
                "policy_identity": policy["policy_identity"]}
    try:
        entry = baseline.predict_rows(dataset, anesthesia, validation, policy)
        problem = baseline.row_support_problem(entry)
    except EXPECTED_ERRORS as error:
        return {"status": str(getattr(error, "status", type(error).__name__)),
                "policy_identity": policy["policy_identity"]}
    if problem is not None:
        return {"status": str(problem.get("status")),
                "detail": dict(problem),
                "policy_identity": policy["policy_identity"]}
    x0, x1 = row_features(dataset, entry["indices"], entry["X_b"], entry["d"])
    errors = np.asarray(entry["Y"], dtype=np.float64) - np.asarray(
        entry["full_mean"], dtype=np.float64)
    return {
        "X0": x0,
        "X1": x1,
        "e": errors,
        "indices": entry["indices"],
        "record_ids": list(entry["record_ids"]),
        "policy_identity": policy["policy_identity"],
        "policy_pool_animals": list(policy["pool_animals"]),
        "policy_source_records": baseline.old_data.pool_records(
            dataset["tables"], str(anesthesia), list(policy["pool_animals"])),
        "selected": {"rho": float(policy["selected"][0]),
                     "eta": float(policy["selected"][1])},
    }
def _policy_lineage(dataset: Mapping[str, Any],
                    policy: Mapping[str, Any]) -> dict[str, Any]:
    """Serialize one actual Ppolicy and every ordered fold/candidate source."""
    anesthesia = str(policy["anesthesia"])
    pool = tuple(str(item) for item in policy.get("pool_animals") or [])
    source_records = baseline.old_data.pool_records(
        dataset["tables"], anesthesia, list(pool))
    folds = []
    for fold in policy.get("folds") or []:
        fit_animals = tuple(str(item) for item in fold["fit_animals"])
        jobs = [baseline.pool_job(dataset, anesthesia, fit_animals, cell)
                for cell in baseline.P_CELLS]
        folds.append({
            "validation_animal": str(fold["validation_animal"]),
            "validation_source_records": baseline.old_data.pool_records(
                dataset["tables"], anesthesia, [str(fold["validation_animal"])]),
            "fit_pool_animals": list(fit_animals),
            "fit_source_records": jobs[0]["source_records"] if jobs else [],
            "fit_status": str(fold["fit_status"]),
            "fit_rows": int(fold.get("fit_rows", 0) or 0),
            "fold_jobs_sha256": str(fold["fold_jobs_sha256"]),
            "candidate_job_keys": [job["key"] for job in jobs],
        })
    cell_scores = policy.get("cell_scores") or {}
    candidate_scores = []
    for model, rho, eta in baseline.P_CELLS:
        if model != "P":
            continue
        values = cell_scores.get((float(rho), float(eta)), [])
        if len(values) == len(folds):
            by_validation = [
                {"validation_animal": fold["validation_animal"],
                 "raw_nll2": (None if value is None
                              or not math.isfinite(float(value))
                              else float(value))}
                for fold, value in zip(folds, values)
            ]
            unmapped_values = None
        else:
            by_validation = []
            unmapped_values = [
                None if value is None or not math.isfinite(float(value))
                else float(value) for value in values
            ]
        candidate_scores.append({
            "rho": float(rho), "eta": float(eta),
            "by_validation": by_validation,
            "unmapped_values": unmapped_values,
        })
    selected = policy.get("selected")
    refit_job = policy.get("refit_job") or {}
    return {
        "policy_identity": str(policy.get("policy_identity")),
        "status": str(policy.get("status")),
        "anesthesia": anesthesia,
        "pool_animals": list(pool),
        "source_records": source_records,
        "pool_kind": str(policy.get("pool_kind")),
        "input_identity": baseline.PURE_INPUT_IDENTITY,
        "pure_fit_code_identity": dict(baseline.PURE_CODE_IDENTITY),
        "selector_code_sha256": str(policy.get("selector_code_sha256")),
        "folds": folds,
        "candidate_scores": candidate_scores,
        "selection": policy.get("selection"),
        "selected": (None if selected is None else
                     {"rho": float(selected[0]), "eta": float(selected[1])}),
        "refit": {
            "key": refit_job.get("key"),
            "status": policy.get("refit_status"),
            "training_rows": int(policy.get("training_rows", 0) or 0),
            "source_records": list(refit_job.get("source_records") or []),
        },
        "errors": list(policy.get("errors") or []),
    }


def _shape_fit_identity(dataset: Mapping[str, Any], anesthesia: str,
                        pool: Sequence[str], arm: str, eta: float,
                        stack: Mapping[str, Any] | None) -> tuple[str, dict[str, Any]]:
    ordered_pool = tuple(str(item) for item in pool)
    animals = (stack or {}).get("animals") or {}
    source_records_by_animal: dict[str, list[str]] = {}
    source_policy_identities: dict[str, str | None] = {}
    for animal in ordered_pool:
        info = animals.get(animal) or {}
        source_records_by_animal[animal] = list(info.get("source_records") or
            baseline.old_data.pool_records(dataset["tables"], str(anesthesia), [animal]))
        source_policy_identities[animal] = info.get("policy_identity")
    payload = {
        "schema": "toyoshima_residual_cards_shape_fit_identity_v1",
        "input_identity": dataset.get("input_identity"),
        "shape_model_sha256": _sha256(Path(shape_model.__file__)),
        "shape_run_sha256": _sha256(Path(__file__)),
        "anesthesia": str(anesthesia),
        "ordered_pool_animals": list(ordered_pool),
        "ordered_source_records": [
            record for animal in ordered_pool
            for record in source_records_by_animal[animal]
        ],
        "source_records_by_animal": source_records_by_animal,
        "source_policy_identities": source_policy_identities,
        "source_stack_identity": (stack or {}).get("identity"),
        "model": "K2_zero_mean_full_covariance_mixture",
        "arm": str(arm),
        "eta": float(eta),
        "seeds": [int(seed) for seed in shape_model.SEEDS],
        "components": int(shape_model.COMPONENTS),
    }
    identity = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()
    return identity, payload


def _score_rows(fit: Any, features: np.ndarray, errors: np.ndarray,
                indices: np.ndarray, dataset: Mapping[str, Any],
                positions: Sequence[int] | None = None
                ) -> tuple[list[float | None], list[str], list[dict[str, Any]]]:
    """Score cells separately so a numeric failure cannot poison a valid row."""
    x = np.asarray(features, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    row_indices = np.asarray(indices, dtype=np.int64)
    values: list[float | None] = [None] * len(row_indices)
    statuses = ["not_scored"] * len(row_indices)
    failures: list[dict[str, Any]] = []
    selected = range(len(row_indices)) if positions is None else positions
    for position in selected:
        position = int(position)
        index = int(row_indices[position])
        if (not np.isfinite(x[position]).all()
                or not np.isfinite(e[position]).all()):
            statuses[position] = "nonfinite_score_input"
            failures.append({"index": index, "status": statuses[position]})
            continue
        try:
            score = np.asarray(fit.nll(x[position:position + 1],
                                       e[position:position + 1]),
                               dtype=np.float64)
        except EXPECTED_ERRORS as error:
            statuses[position] = str(getattr(error, "status", type(error).__name__))
            failures.append({"index": index, "status": statuses[position],
                             "context": dict(getattr(error, "context", {}) or {})})
            continue
        if score.size != 1 or not math.isfinite(float(score.reshape(-1)[0])):
            statuses[position] = "nonfinite_nll2"
            failures.append({"index": index, "status": statuses[position]})
            continue
        values[position] = float(score.reshape(-1)[0])
        statuses[position] = "scored"
    return values, statuses, failures


def _cell_row_scores(values: Sequence[float | None], statuses: Sequence[str],
                     indices: np.ndarray, dataset: Mapping[str, Any]
                     ) -> list[dict[str, Any]]:
    rows = dataset["rows"]
    return [{
        "index": int(index),
        "record_id": str(rows[int(index)]["record_id"]),
        "nll2": value,
        "status": str(status),
    } for index, value, status in zip(indices, values, statuses)]


def _serialize_fit_cache(dataset: Mapping[str, Any],
                         fit_cache: Mapping[Any, Any]) -> list[dict[str, Any]]:
    records = []
    for key, fit in fit_cache.items():
        if not isinstance(key, tuple) or not key or key[0] not in {"fit", "outer_fit"}:
            continue
        kind, anesthesia, pool, arm, eta = key
        stack = fit_cache.get(("stack", str(anesthesia), tuple(pool)))
        identity, identity_payload = _shape_fit_identity(
            dataset, str(anesthesia), pool, str(arm), float(eta), stack)
        failed = isinstance(fit, Mapping)
        records.append({
            "fit_identity": identity,
            "identity_payload": identity_payload,
            "fit_kind": "inner_unique" if kind == "fit" else "outer_selected",
            "anesthesia": str(anesthesia),
            "pool_animals": list(pool),
            "arm": str(arm),
            "eta": float(eta),
            "status": str(fit.get("status")) if failed else "ok",
            "failure": (dict(fit) if failed else None),
            "parameters": None if failed else fit.to_json_dict(),
        })
    return sorted(records, key=lambda item: (
        item["fit_kind"], item["anesthesia"], tuple(item["pool_animals"]),
        item["arm"], item["eta"]))


def selection_artifact(dataset: Mapping[str, Any], memo: PolicyMemo,
                       fit_cache: Mapping[Any, Any],
                       directed_cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    policies = [_policy_lineage(dataset, policy) for _, policy in sorted(
        memo.items.items(), key=lambda item: (item[0][0], item[0][1]))]
    fits = _serialize_fit_cache(dataset, fit_cache)
    inner_fits = [item for item in fits if item["fit_kind"] == "inner_unique"]
    outer_fits = [item for item in fits if item["fit_kind"] == "outer_selected"]
    return {
        "schema": "toyoshima_residual_cards_shape_selection_v1",
        "input_identity": dataset.get("input_identity"),
        "shape_model_sha256": _sha256(Path(shape_model.__file__)),
        "shape_run_sha256": _sha256(Path(__file__)),
        "p_policy_count": len(policies),
        "p_policies": policies,
        "unique_inner_fit_count": len(inner_fits),
        "unique_outer_fit_count": len(outer_fits),
        "unique_shape_fit_count": len(fits),
        "shape_fits": fits,
        "directed_validation_score_cell_count": len(directed_cells),
        "directed_validation_score_cells": list(directed_cells),
        "note": "Role-free fit identities are shared across swapped h/v contexts; directed validation scores retain separate h/v records.",
    }




def _record_equal_mean(values: np.ndarray, indices: np.ndarray,
                       rows: Sequence[Mapping[str, Any]]) -> float:
    by_record: dict[str, list[float]] = {}
    for position, index in enumerate(indices):
        by_record.setdefault(str(rows[int(index)]["record_id"]), []).append(
            float(values[position]))
    per_record = [math.fsum(items) / len(items) for items in by_record.values()]
    return math.fsum(per_record) / len(per_record)


def select_eta(dataset: Mapping[str, Any], anesthesia: str, target: str,
               memo: PolicyMemo, fit_cache: dict, fitter=shape_model.fit_shape
               ) -> dict[str, Any]:
    """Fit each role-free Q/arm/eta cell once; score directed validations separately."""
    rows = dataset["rows"]
    source = [animal for animal in baseline.an_universe(dataset["tables"], anesthesia)
              if animal != target]
    scores = {arm: {float(eta): [] for eta in ETA_GRID} for arm in ARMS}
    contexts: list[dict[str, Any]] = []
    directed_cells: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for validation in source:
        pool = tuple(animal for animal in source if animal != validation)
        stack_key = (str(anesthesia), tuple(pool))
        stack = fit_cache.get(("stack",) + stack_key)
        if stack is None:
            stack = build_pool_stack(dataset, anesthesia, pool, memo)
            fit_cache[("stack",) + stack_key] = stack
        try:
            context = validation_context(dataset, anesthesia, validation, pool, memo)
        except EXPECTED_ERRORS as error:
            context = {"status": str(getattr(error, "status", type(error).__name__))}
        context_status = context.get("status")
        policy_identity = context.get("policy_identity")
        context_meta = {
            "validation": str(validation),
            "pool_animals": list(pool),
            "stack_identity": stack.get("identity"),
            "stack_status": str(stack.get("status")),
            "stack_reasons": stack.get("reasons", []),
            "context_status": context_status or "ok",
            "validation_policy_identity": policy_identity,
            "validation_policy_pool_animals": context.get("policy_pool_animals", []),
            "validation_policy_source_records": context.get("policy_source_records", []),
            "validation_source_records": context.get("record_ids", []),
            "validation_selected": context.get("selected"),
        }
        contexts.append(context_meta)
        for arm in ARMS:
            for candidate in ETA_GRID:
                eta = float(candidate)
                key = (str(anesthesia), tuple(pool), arm, eta)
                fit_key = ("fit",) + key
                fit = fit_cache.get(fit_key)
                if fit is None and stack["status"] == "ok":
                    try:
                        fit = fitter(stack[arm], stack["e"], stack["w"],
                                     eta, stack["rms"])
                        fit_cache[fit_key] = fit
                    except EXPECTED_ERRORS as error:
                        fit = {"status": str(getattr(error, "status",
                                                     type(error).__name__)),
                               "context": dict(getattr(error, "context", {}) or {})}
                        fit_cache[fit_key] = fit

                fit_identity, _ = _shape_fit_identity(
                    dataset, str(anesthesia), pool, arm, eta, stack)
                if stack["status"] != "ok":
                    row_scores: list[float | None] = []
                    row_statuses: list[str] = []
                    score_value = None
                    score_status = "source_stack_unavailable"
                    score_rows: list[dict[str, Any]] = []
                elif isinstance(fit, Mapping):
                    row_scores = []
                    row_statuses = []
                    score_value = None
                    score_status = str(fit.get("status", "shape_fit_unavailable"))
                    score_rows = []
                elif context_status:
                    row_scores = []
                    row_statuses = []
                    score_value = None
                    score_status = str(context_status)
                    score_rows = []
                else:
                    row_scores, row_statuses, row_failures = _score_rows(
                        fit, context[arm], context["e"], context["indices"], dataset)
                    score_rows = _cell_row_scores(
                        row_scores, row_statuses, context["indices"], dataset)
                    if row_failures:
                        failures.append({
                            "pool_animals": list(pool), "validation": str(validation),
                            "arm": arm, "eta": eta,
                            "status": "validation_cell_failure",
                            "rows": row_failures,
                        })
                    if (len(row_scores) != len(context["indices"])
                            or any(value is None for value in row_scores)):
                        score_value = None
                        score_status = "incomplete_validation_support"
                    else:
                        score_value = _record_equal_mean(
                            np.asarray(row_scores, dtype=np.float64),
                            np.asarray(context["indices"], dtype=np.int64), rows)
                        score_status = "scored"
                scores[arm][eta].append(score_value)
                directed_cells.append({
                    "outer_target_animal": str(target),
                    "validation_animal": str(validation),
                    "pool_animals": list(pool),
                    "arm": arm,
                    "eta": eta,
                    "fit_identity": fit_identity,
                    "fit_status": ("not_attempted" if stack["status"] != "ok"
                                   else str(fit.get("status")) if isinstance(fit, Mapping)
                                   else "ok"),
                    "source_stack_identity": stack.get("identity"),
                    "validation_policy_identity": policy_identity,
                    "validation_policy_pool_animals": context.get(
                        "policy_pool_animals", []),
                    "validation_policy_source_records": context.get(
                        "policy_source_records", []),
                    "validation_source_records": context.get("record_ids", []),
                    "score_status": score_status,
                    "record_equal_raw_nll2": score_value,
                    "row_scores": score_rows,
                })
    selected: dict[str, Any] = {}
    for arm in ARMS:
        summary: dict[str, Any] = {}
        best: tuple[float, float] | None = None
        for candidate in ETA_GRID:
            values = scores[arm][float(candidate)]
            label = f"eta={float(candidate)}"
            if any(value is None for value in values) or len(values) != len(source):
                summary[label] = None
                continue
            mean = math.fsum(float(value) for value in values) / len(values)
            summary[label] = mean
            if best is None or mean < best[0] or (
                    mean == best[0] and float(candidate) > best[1]):
                best = (mean, float(candidate))
        selected[arm] = {"eta": None if best is None else best[1],
                         "score": None if best is None else best[0],
                         "candidates": summary}
    return {
        "selected": selected,
        "validations": contexts,
        "directed_score_cells": directed_cells,
        "failures": failures,
        "scores": {arm: {str(key): value for key, value in values.items()}
                   for arm, values in scores.items()},
    }


def compute_unit(dataset: Mapping[str, Any], anesthesia: str, target: str,
                 prior: Mapping[str, Any], memo: PolicyMemo, fit_cache: dict,
                 fitter=shape_model.fit_shape,
                 baseline_provider=None) -> dict[str, Any]:
    """Common original-P mean and rowwise, per-arm shape scores for one animal."""
    unit = f"{target}|{anesthesia}"
    rows = dataset["rows"]
    record: dict[str, Any] = {
        "unit": unit, "anesthesia": str(anesthesia), "target_animal": str(target),
        "status": "unavailable", "reasons": [], "rows": [],
        "baseline": None, "stack": None, "eta": {}, "models": {},
        "directed_score_cells": [],
    }
    record_ids = baseline.old_data.pool_records(
        dataset["tables"], str(anesthesia), [target])
    indices = [int(index) for record_id in record_ids
               for index in dataset["rows_by_record"].get(record_id, [])]
    row_map = {index: {
        "index": index, "record_id": str(rows[index]["record_id"]),
        "animal": str(rows[index]["animal"]), "unit": unit,
        "target": int(rows[index]["target"]),
        "Y": [None if not math.isfinite(float(v)) else float(v)
              for v in np.asarray(rows[index]["Y"], dtype=np.float64)],
        "status": "pending", "weight": float(
            dataset["target_row_weight"][str(rows[index]["record_id"])]),
        "m_P": None, "nll_X0": None, "nll_X1": None,
        "nll_X0_status": "not_scored", "nll_X1_status": "not_scored",
        "source_stack_identity_sha256": None,
    } for index in indices}
    record["rows"] = [row_map[index] for index in sorted(row_map)]
    selection = select_eta(dataset, anesthesia, target, memo, fit_cache, fitter)
    record["eta"] = selection["selected"]
    record["validations"] = selection["validations"]
    record["validation_detail"] = selection["scores"]
    record["directed_score_cells"] = selection["directed_score_cells"]
    record["reasons"].extend(selection["failures"])

    provider = baseline_provider if baseline_provider is not None else mean_outer_baseline
    try:
        base = provider(dataset, anesthesia, target, prior)
    except OUTER_PROVIDER_ERRORS as error:
        status = str(getattr(error, "status", type(error).__name__))
        record["reasons"].append({"stage": "outer_baseline", "status": status})
        for row in record["rows"]:
            row["status"] = f"unavailable_{status}"
        record["status"] = f"unavailable_{status}"
        return record
    record["baseline"] = {
        "rho": base["rho"], "eta": base["eta"], "job_key": base["job_key"],
        "cache_file": base.get("cache_file"),
        "source_records": list(base["source_records"]),
        "source_animals": list(base["source_animals"]),
        "identity": base["identity"],
        "model": base["model_params"],
    }
    block = baseline.old_runner._block(
        dataset, record_ids, base["nuisance"], baseline.old_background)
    if block.get("status") != baseline.old_data.STATUS_OBSERVED:
        reason = str(block.get("status"))
        for row in record["rows"]:
            row["status"] = reason
        record["reasons"].append({"stage": "target_block", "status": reason})
        record["status"] = f"unavailable_{reason}"
        return record

    invalid = {int(item["index"]): str(item["reason"])
               for item in block.get("invalid_rows") or []}
    for index, reason in invalid.items():
        if index in row_map:
            row_map[index]["status"] = reason
            row_map[index]["nll_X0_status"] = reason
            row_map[index]["nll_X1_status"] = reason
    block_indices = np.asarray(block["indices"], dtype=np.int64)
    available = np.asarray(block["target_available"], dtype=bool)
    X_b = np.asarray(block["X_b"], dtype=np.float64)
    Y = np.asarray(block["Y"], dtype=np.float64)
    d = np.asarray(block["d"], dtype=np.float64)
    g = np.asarray(block["g"], dtype=np.float64)
    m_P = np.asarray(
        base["model"].conditional(X_b, shift=g + base["rho"] * d).mean,
        dtype=np.float64)
    X0_h, X1_h = row_features(dataset, block_indices, X_b, d)
    errors = Y - m_P
    prediction_finite = np.isfinite(m_P).all(axis=1)
    label_finite = np.isfinite(Y).all(axis=1)
    error_finite = np.isfinite(errors).all(axis=1)
    scoreable = available & label_finite & prediction_finite & error_finite
    for position, index in enumerate(block_indices):
        row = row_map[int(index)]
        row["m_P"] = ([float(value) for value in m_P[position]]
                      if bool(prediction_finite[position]) else None)
        if not bool(available[position]):
            row["status"] = "target_label_unavailable"
            row["nll_X0_status"] = "target_label_unavailable"
            row["nll_X1_status"] = "target_label_unavailable"
        elif not bool(prediction_finite[position]):
            row["status"] = "nonfinite_prediction"
            row["nll_X0_status"] = "nonfinite_prediction"
            row["nll_X1_status"] = "nonfinite_prediction"
        elif not bool(label_finite[position]):
            row["status"] = "nonfinite_label"
            row["nll_X0_status"] = "nonfinite_label"
            row["nll_X1_status"] = "nonfinite_label"
        elif not bool(error_finite[position]):
            row["status"] = "nonfinite_score_input"
            row["nll_X0_status"] = "nonfinite_score_input"
            row["nll_X1_status"] = "nonfinite_score_input"
    if invalid or not bool(scoreable.all()):
        record["reasons"].append({
            "stage": "target_rows",
            "status": "incomplete_target_support",
            "invalid_rows": len(invalid),
            "unavailable_labels": int((~available).sum()),
            "unscorable_observable_rows": int((~scoreable).sum()),
        })

    source = [animal for animal in baseline.an_universe(dataset["tables"], anesthesia)
              if animal != target]
    stack_key = ("stack", str(anesthesia), tuple(source))
    stack = fit_cache.get(stack_key)
    if stack is None:
        stack = build_pool_stack(dataset, anesthesia, source, memo)
        fit_cache[stack_key] = stack
    record["stack"] = {
        "status": stack["status"], "animals": stack.get("animals", {}),
        "rows": int(stack.get("rows", 0) or 0),
        "weight_sum": float(stack.get("weight_sum", 0.0) or 0.0),
        "unnormalized_weight_sum": float(
            stack.get("unnormalized_weight_sum", 0.0) or 0.0),
        "per_animal_raw_weight_sums": stack.get("per_animal_raw_weight_sums", {}),
        "rms": None if stack.get("rms") is None else
        [float(value) for value in stack["rms"]],
        "identity": stack.get("identity"),
        "reasons": stack.get("reasons", []),
    }
    if stack["status"] != "ok":
        record["reasons"].extend(stack["reasons"])
        for row in record["rows"]:
            if row["status"] == "pending":
                row["status"] = "source_stack_unavailable"
                row["nll_X0_status"] = "source_stack_unavailable"
                row["nll_X1_status"] = "source_stack_unavailable"


    arm_values: dict[str, list[float | None]] = {}
    arm_statuses: dict[str, list[str]] = {}
    score_positions = [int(position) for position in np.flatnonzero(scoreable)]
    by_index = {int(index): position for position, index in enumerate(block_indices)}
    for arm in ARMS:
        chosen = selection["selected"][arm]
        values: list[float | None] = [None] * len(block_indices)
        statuses = ["not_scored"] * len(block_indices)
        if stack["status"] != "ok":
            statuses = [
                "target_label_unavailable" if not bool(available[pos]) else
                "nonfinite_prediction" if not bool(prediction_finite[pos]) else
                "nonfinite_label" if not bool(label_finite[pos]) else
                "nonfinite_score_input" if not bool(error_finite[pos]) else
                "source_stack_unavailable"
                for pos in range(len(block_indices))]
            arm_values[arm] = values
            arm_statuses[arm] = statuses
            continue
        if chosen["eta"] is None:
            record["reasons"].append({"stage": "eta_selection", "arm": arm,
                                      "status": "eta_unavailable"})
            statuses = [
                "target_label_unavailable" if not bool(available[pos]) else
                "nonfinite_prediction" if not bool(prediction_finite[pos]) else
                "nonfinite_label" if not bool(label_finite[pos]) else
                "nonfinite_score_input" if not bool(error_finite[pos]) else
                "eta_unavailable"
                for pos in range(len(block_indices))]
            arm_values[arm] = values
            arm_statuses[arm] = statuses
            continue
        eta = float(chosen["eta"])
        fit_key = ("outer_fit", str(anesthesia), tuple(source), arm, eta)
        fit = fit_cache.get(fit_key)
        if fit is None:
            try:
                fit = fitter(stack[arm], stack["e"], stack["w"], eta, stack["rms"])
                fit_cache[fit_key] = fit
            except EXPECTED_ERRORS as error:
                fit = {"status": str(getattr(error, "status", type(error).__name__)),
                       "context": dict(getattr(error, "context", {}) or {})}
                fit_cache[fit_key] = fit
        if isinstance(fit, Mapping):
            record["reasons"].append({"stage": "shape_fit", "arm": arm,
                                      "status": str(fit.get("status"))})
            statuses = [
                "target_label_unavailable" if not bool(available[pos]) else
                "nonfinite_prediction" if not bool(prediction_finite[pos]) else
                "nonfinite_label" if not bool(label_finite[pos]) else
                "nonfinite_score_input" if not bool(error_finite[pos]) else
                str(fit.get("status", "shape_fit_unavailable"))
                for pos in range(len(block_indices))]
            arm_values[arm] = values
            arm_statuses[arm] = statuses
            continue
        fit_identity, fit_identity_payload = _shape_fit_identity(
            dataset, str(anesthesia), source, arm, eta, stack)
        fit_scores, fit_statuses, score_failures = _score_rows(
            fit, X1_h if arm == "X1" else X0_h, errors,
            block_indices, dataset, positions=score_positions)
        values = fit_scores
        statuses = fit_statuses
        for position in range(len(block_indices)):
            if not bool(available[position]):
                statuses[position] = "target_label_unavailable"
            elif not bool(prediction_finite[position]):
                statuses[position] = "nonfinite_prediction"
            elif not bool(label_finite[position]):
                statuses[position] = "nonfinite_label"
            elif not bool(error_finite[position]):
                statuses[position] = "nonfinite_score_input"
        if score_failures:
            record["reasons"].append({"stage": "shape_score", "arm": arm,
                                      "failures": score_failures})
        fit_cache[fit_key] = fit
        record["models"][arm] = {
            "fit_identity": fit_identity,
            "identity_payload": fit_identity_payload,
            "parameters": fit.to_json_dict(),
        }
        arm_values[arm] = values
        arm_statuses[arm] = statuses

    for row in record["rows"]:
        position = by_index.get(int(row["index"]))
        if position is None:
            continue
        row["source_stack_identity_sha256"] = stack.get("identity")
        row["nll_X0"] = arm_values["X0"][position]
        row["nll_X1"] = arm_values["X1"][position]
        row["nll_X0_status"] = arm_statuses["X0"][position]
        row["nll_X1_status"] = arm_statuses["X1"][position]
        if row["status"] in {"pending", "not_scored"}:
            if row["nll_X0"] is not None and row["nll_X1"] is not None:
                row["status"] = "scored"
            elif row["nll_X0"] is not None or row["nll_X1"] is not None:
                row["status"] = "scored_partial"
            elif row["nll_X0_status"] == "target_label_unavailable":
                row["status"] = "target_label_unavailable"
            elif row["nll_X0_status"] == "nonfinite_prediction":
                row["status"] = "nonfinite_prediction"
            elif row["nll_X0_status"] == "nonfinite_score_input":
                row["status"] = "nonfinite_score_input"
            else:
                row["status"] = "unscored"
    usable = sum(1 for row in record["rows"]
                 if row["nll_X0"] is not None and row["nll_X1"] is not None)
    record["usable_rows"] = usable
    record["status"] = ("scored" if usable == len(record["rows"])
                        and not record["reasons"] else "partial_support")
    return record



def per_arm_summary(rows: Sequence[Mapping[str, Any]], arm: str,
                   row_weight: Mapping[str, float]) -> dict[str, Any]:
    """Report an arm mean only on the complete registered support."""
    field = f"nll_{arm}"
    missing = [row for row in rows
               if row.get(field) is None or not math.isfinite(float(row[field]))]
    mean = None
    if not missing and rows:
        mean = math.fsum(
            float(row_weight[str(row["record_id"])]) * float(row[field])
            for row in rows)
    return {
        "status": "full_support" if not missing else "incomplete_support",
        "mean": mean,
        "required_rows": len(rows),
        "valid_rows": len(rows) - len(missing),
        "missing_rows": len(missing),
        "missing_row_indices": [int(row["index"]) for row in missing],
    }


def compute_contrast(rows: Sequence[Mapping[str, Any]],
                     row_weight: Mapping[str, float]) -> dict[str, Any]:
    """``delta_shape_d_vs_prefix`` = weighted mean of NLL2(X1) - NLL2(X0).

    Both arms must have finite scores on every registered row; otherwise the full
    contrast is unavailable and no reduced support is substituted.
    """
    weights = np.array([float(row_weight[str(row["record_id"])]) for row in rows],
                       dtype=np.float64)
    total = float(math.fsum(weights.tolist()))
    missing = [int(row["index"]) for row in rows
               if row.get("nll_X0") is None or row.get("nll_X1") is None
               or not math.isfinite(float(row["nll_X0"]))
               or not math.isfinite(float(row["nll_X1"]))]
    reasons = []
    if abs(total - 1.0) > 1e-12:
        reasons.append("target_weight_sum_mismatch")
    value = None
    if not missing and not reasons:
        value = math.fsum(
            float(w) * (float(row["nll_X1"]) - float(row["nll_X0"]))
            for w, row in zip(weights, rows))
    return {
        "name": "delta_shape_d_vs_prefix",
        "value": value,
        "status": "available" if value is not None else "unavailable",
        "registered_rows": len(rows),
        "rows": len(rows) - len(missing),
        "missing_rows": len(missing),
        "missing_row_indices": missing,
        "weight_sum": total,
        "reasons": reasons,
    }


def plan(dataset: Mapping[str, Any]) -> dict[str, Any]:
    """Enumerate exact H_shape sources, pure P jobs, and score cells without fitting."""
    fingerprints = design_fingerprints()
    prior = prior_results()
    policy_uses: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]] = {}
    shape_pool_uses: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]] = {}
    outer_anchors = []
    outer_fit_tasks = []
    directed_tasks = []

    def register_policy(anesthesia: str, animals: Sequence[str],
                        usage: Mapping[str, Any]) -> tuple[str, ...]:
        canonical = baseline.canonical_animals(
            dataset["tables"], str(anesthesia), list(animals))
        policy_uses.setdefault((str(anesthesia), canonical), []).append(dict(usage))
        return canonical

    groups = baseline.old_data.animal_an_groups(dataset["tables"])
    for anesthesia, animals in sorted(groups.items()):
        universe = baseline.an_universe(dataset["tables"], anesthesia)
        for target in animals:
            source = tuple(animal for animal in universe if animal != target)
            anchor = load_outer_baseline(dataset, anesthesia, target, prior)
            outer_anchors.append({
                "unit": f"{target}|{anesthesia}",
                "anesthesia": str(anesthesia),
                "target_animal": str(target),
                "pool_animals": list(anchor["source_animals"]),
                "source_records": list(anchor["source_records"]),
                "rho": float(anchor["rho"]),
                "eta": float(anchor["eta"]),
                "job_key": str(anchor["job_key"]),
                "cache_file": str(anchor["cache_file"]),
                "identity": str(anchor["identity"]),
                "model_parameters_sha256": hashlib.sha256(json.dumps(
                    anchor["model_params"], sort_keys=True, separators=(",", ":"),
                    allow_nan=False).encode("utf-8")).hexdigest(),
            })
            outer_fit_tasks.extend({
                "outer_target_animal": str(target),
                "anesthesia": str(anesthesia),
                "pool_animals": list(source),
                "source_records": baseline.old_data.pool_records(
                    dataset["tables"], str(anesthesia), list(source)),
                "arm": arm,
                "eta_selected_only_after_source_LOAO": list(ETA_GRID),
                "model": "K2_zero_mean_full_covariance_mixture",
            } for arm in ARMS)
            for training in source:
                training_policy = tuple(item for item in source if item != training)
                register_policy(anesthesia, training_policy, {
                    "role": "outer_oof_residual",
                    "outer_target_animal": str(target),
                    "training_animal": str(training),
                })
            for validation in source:
                pool = tuple(item for item in source if item != validation)
                validation_policy = register_policy(anesthesia, pool, {
                    "role": "inner_validation_mean",
                    "outer_target_animal": str(target),
                    "validation_animal": str(validation),
                })
                for training in pool:
                    residual_policy = tuple(item for item in pool if item != training)
                    register_policy(anesthesia, residual_policy, {
                        "role": "inner_oof_residual",
                        "outer_target_animal": str(target),
                        "validation_animal": str(validation),
                        "training_animal": str(training),
                    })
                stack_key = (str(anesthesia), pool)
                shape_pool_uses.setdefault(stack_key, []).append({
                    "outer_target_animal": str(target),
                    "validation_animal": str(validation),
                })
                task_id_payload = {
                    "schema": "toyoshima_residual_shape_planned_fit_v1",
                    "input_identity": dataset.get("input_identity"),
                    "shape_model_sha256": _sha256(Path(shape_model.__file__)),
                    "shape_run_sha256": _sha256(Path(__file__)),
                    "anesthesia": str(anesthesia),
                    "pool_animals": list(pool),
                    "pool_source_records": baseline.old_data.pool_records(
                        dataset["tables"], str(anesthesia), list(pool)),
                    "source_oof_policy_pools": {
                        training: {
                            "pool_animals": [item for item in pool if item != training],
                            "source_records": baseline.old_data.pool_records(
                                dataset["tables"], str(anesthesia),
                                [item for item in pool if item != training]),
                        } for training in pool
                    },
                    "arm": None,
                    "eta": None,
                    "model": "K2_zero_mean_full_covariance_mixture",
                    "seeds": [int(seed) for seed in shape_model.SEEDS],
                }
                for arm in ARMS:
                    for eta in ETA_GRID:
                        task_payload = dict(task_id_payload)
                        task_payload["arm"] = arm
                        task_payload["eta"] = float(eta)
                        task_id = hashlib.sha256(json.dumps(
                            task_payload, sort_keys=True, separators=(",", ":"),
                            allow_nan=False).encode("utf-8")).hexdigest()
                        directed_tasks.append({
                            "anesthesia": str(anesthesia),
                            "outer_target_animal": str(target),
                            "validation_animal": str(validation),
                            "pool_animals": list(pool),
                            "pool_source_records": task_payload["pool_source_records"],
                            "validation_policy_pool_animals": list(validation_policy),
                            "validation_policy_source_records": baseline.old_data.pool_records(
                                dataset["tables"], str(anesthesia),
                                list(validation_policy)),
                            "validation_source_records": baseline.old_data.pool_records(
                                dataset["tables"], str(anesthesia), [str(validation)]),
                            "arm": arm,
                            "eta": float(eta),
                            "planned_fit_task_sha256": task_id,
                            "score_status": "not_performed",
                        })

    policies = []
    pure_pools: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    for (anesthesia, pool), uses in sorted(policy_uses.items()):
        records = baseline.old_data.pool_records(
            dataset["tables"], anesthesia, list(pool))
        folds = []
        fold_keys = []
        for validation in pool:
            fit_pool = tuple(animal for animal in pool if animal != validation)
            fit_records = baseline.old_data.pool_records(
                dataset["tables"], anesthesia, list(fit_pool))
            jobs = [baseline.pool_job(dataset, anesthesia, fit_pool, cell)
                    for cell in baseline.P_CELLS]
            fold_keys.extend(job["key"] for job in jobs)
            folds.append({
                "validation_animal": validation,
                "validation_source_records": baseline.old_data.pool_records(
                    dataset["tables"], anesthesia, [validation]),
                "fit_pool_animals": list(fit_pool),
                "fit_source_records": fit_records,
                "candidate_job_keys": [job["key"] for job in jobs],
            })
            pure_pools.setdefault((anesthesia, fit_pool), {
                "anesthesia": anesthesia,
                "pool_animals": list(fit_pool),
                "source_records": fit_records,
                "kind": baseline.pool_kind(dataset["tables"], anesthesia, fit_pool),
                "excluded_animals": len(universe := baseline.an_universe(
                    dataset["tables"], anesthesia)) - len(fit_pool),
                "cell_job_keys": [job["key"] for job in jobs],
            })
        refit_jobs = [baseline.pool_job(dataset, anesthesia, pool, cell)
                      for cell in baseline.P_CELLS]
        pure_pools.setdefault((anesthesia, pool), {
            "anesthesia": anesthesia,
            "pool_animals": list(pool),
            "source_records": records,
            "kind": baseline.pool_kind(dataset["tables"], anesthesia, pool),
            "excluded_animals": len(baseline.an_universe(
                dataset["tables"], anesthesia)) - len(pool),
            "cell_job_keys": [job["key"] for job in refit_jobs],
        })
        pool_descriptor = {
            "input_identity": dataset.get("input_identity"),
            "pure_fit_code_identity": dict(baseline.PURE_CODE_IDENTITY),
            "selector_code_sha256": baseline.selector_code_sha256(),
            "anesthesia": anesthesia,
            "pool_animals": list(pool),
            "source_records": records,
            "fold_job_key_sha256": hashlib.sha256(json.dumps(
                fold_keys, sort_keys=True).encode("utf-8")).hexdigest(),
        }
        policies.append({
            "pool_descriptor_sha256": hashlib.sha256(json.dumps(
                pool_descriptor, sort_keys=True, separators=(",", ":"),
                allow_nan=False).encode("utf-8")).hexdigest(),
            **pool_descriptor,
            "pool_kind": baseline.pool_kind(dataset["tables"], anesthesia, pool),
            "folds": folds,
            "refit_candidate_job_keys": [job["key"] for job in refit_jobs],
            "uses": uses,
        })

    pure_pool_list = sorted(pure_pools.values(), key=lambda item: (
        item["anesthesia"], item["excluded_animals"], tuple(item["pool_animals"])))
    by_exclusion: dict[int, int] = {}
    for item in pure_pool_list:
        n = int(item["excluded_animals"])
        by_exclusion[n] = by_exclusion.get(n, 0) + 1
    shape_fit_tasks = []
    for (anesthesia, pool), uses in sorted(shape_pool_uses.items()):
        source_oof = {
            training: {
                "pool_animals": [item for item in pool if item != training],
                "source_records": baseline.old_data.pool_records(
                    dataset["tables"], anesthesia,
                    [item for item in pool if item != training]),
            } for training in pool
        }
        source_records = [
            record for animal in pool for record in baseline.old_data.pool_records(
                dataset["tables"], anesthesia, [animal])
        ]
        for arm in ARMS:
            for eta in ETA_GRID:
                task = {
                    "input_identity": dataset.get("input_identity"),
                    "shape_model_sha256": _sha256(Path(shape_model.__file__)),
                    "shape_run_sha256": _sha256(Path(__file__)),
                    "anesthesia": anesthesia,
                    "pool_animals": list(pool),
                    "ordered_source_records": source_records,
                    "source_oof_policy_pools": source_oof,
                    "arm": arm, "eta": float(eta),
                    "model": "K2_zero_mean_full_covariance_mixture",
                    "seeds": [int(seed) for seed in shape_model.SEEDS],
                    "uses": uses,
                }
                task_id_payload = {key: value for key, value in task.items()
                                   if key != "uses"}
                task["planned_fit_task_sha256"] = hashlib.sha256(json.dumps(
                    task_id_payload, sort_keys=True, separators=(",", ":"),
                    allow_nan=False).encode("utf-8")).hexdigest()
                shape_fit_tasks.append(task)
    supported = list(dataset["tables"]["supported"])
    counts = {
        "physical_animals": len({
            str(dataset["tables"]["animals"][record]) for record in supported
        }),
        "animal_an_units": len({
            str(dataset["tables"]["unit_of"][record]) for record in supported
        }),
        "supported_records": len(supported),
        "registered_target_rows": len(dataset["rows"]),
        "target_weight_sum": math.fsum(
            float(dataset["target_row_weight"][str(row["record_id"])])
            for row in dataset["rows"]),
        "units": len(outer_anchors),
        "outer_original_P_anchors": len(outer_anchors),
        "unique_Ppolicy_pools": len(policies),
        "Ppolicy_pools_by_exclusions": {
            str(n): sum(1 for item in policies
                        if len(baseline.an_universe(dataset["tables"], item["anesthesia"]))
                        - len(item["pool_animals"]) == n)
            for n in (2, 3)
        },
        "minimum_Ppolicy_donors": min(
            len(item["pool_animals"]) for item in policies),
        "minimum_P_fit_donors": min(
            len(item["pool_animals"]) for item in pure_pool_list),
        "minimum_G_crossfit_donors": min(
            len(fold["fit_pool_animals"]) - 1
            for item in policies for fold in item["folds"]),
        "minimum_shape_source_donors": min(
            len(pool) for _, pool in shape_pool_uses),
        "unique_pure_P_fit_pools": len(pure_pool_list),
        "pure_P_pools_by_exclusions": {str(k): by_exclusion[k]
                                       for k in sorted(by_exclusion)},
        "pure_P_candidate_cells": len(pure_pool_list) * len(baseline.P_CELLS),
        "new_four_exclusion_P_candidate_cells": (
            by_exclusion.get(4, 0) * len(baseline.P_CELLS)),
        "directed_validation_contexts": len({
            (cell["anesthesia"], cell["outer_target_animal"],
             cell["validation_animal"])
            for cell in directed_tasks
        }),
        "unique_inner_shape_pools": len(shape_pool_uses),
        "unique_inner_shape_fits": len(shape_fit_tasks),
        "directed_validation_scoring_cells": len(directed_tasks),
        "outer_shape_fits": len(outer_fit_tasks),
        "total_unique_shape_fits": len(shape_fit_tasks) + len(outer_fit_tasks),
    }
    expected = {
        "physical_animals": 17,
        "animal_an_units": 19,
        "supported_records": 19,
        "registered_target_rows": 1176,
        "units": 19,
        "outer_original_P_anchors": 19,
        "unique_Ppolicy_pools": 304,
        "Ppolicy_pools_by_exclusions": {"2": 83, "3": 221},
        "minimum_Ppolicy_donors": 5,
        "minimum_P_fit_donors": 4,
        "minimum_G_crossfit_donors": 3,
        "minimum_shape_source_donors": 6,
        "pure_P_pools_by_exclusions": {"2": 83, "3": 221, "4": 400},
        "pure_P_candidate_cells": 17600,
        "new_four_exclusion_P_candidate_cells": 10000,
        "directed_validation_contexts": 166,
        "unique_inner_shape_pools": 83,
        "unique_inner_shape_fits": 830,
        "directed_validation_scoring_cells": 1660,
        "outer_shape_fits": 38,
        "total_unique_shape_fits": 868,
    }
    discrepancies = {
        key: {"planned": counts[key], "frozen": expected_value}
        for key, expected_value in expected.items()
        if counts.get(key) != expected_value
    }
    if not math.isclose(counts["target_weight_sum"], 1.0, rel_tol=0.0, abs_tol=1e-12):
        discrepancies["target_weight_sum"] = {
            "planned": counts["target_weight_sum"], "frozen": 1.0}
    if discrepancies:
        raise ShapeRunError("enumerated H_shape plan disagrees with frozen counts",
                            status="predeclared_plan_count_mismatch",
                            context={"discrepancies": discrepancies})
    return {
        "schema": "toyoshima_residual_cards_shape_plan_v1",
        "design": fingerprints,
        "prior": {"path": prior["path"], "sha256": prior["sha256"]},
        "input_identity": dataset.get("input_identity"),
        "shape_model_sha256": _sha256(Path(shape_model.__file__)),
        "shape_run_sha256": _sha256(Path(__file__)),
        "pure_fit_code_identity": dict(baseline.PURE_CODE_IDENTITY),
        "selector_code_sha256": baseline.selector_code_sha256(),
        "counts": counts,
        "outer_original_P_anchors": outer_anchors,
        "Ppolicy_pools": policies,
        "unique_pure_P_fit_pools": pure_pool_list,
        "inner_shape_fit_tasks": shape_fit_tasks,
        "outer_shape_fit_tasks": outer_fit_tasks,
        "directed_validation_score_cells": directed_tasks,
        "not_performed": {
            "new_real_shape_fits": 0,
            "new_real_target_predictions": 0,
            "new_real_held_target_scores": 0,
            "P_fit_or_score": 0,
            "note": "The plan verifies frozen metadata/input geometry, original-P cache identities and exact job/source enumeration only.",
        },
    }


def run(dataset: Mapping[str, Any], cache: Any = None,
        *, units: Sequence[tuple[str, str]] | None = None,
        fitter=shape_model.fit_shape, baseline_provider=None) -> dict[str, Any]:
    """Compute every requested unit and assemble the H_shape card results."""
    fingerprints = design_fingerprints()
    prior = prior_results()
    memo = PolicyMemo(dataset, cache)
    fit_cache: dict[Any, Any] = {}
    wanted = None
    if units is not None:
        wanted = {(str(a), str(t)) for a, t in units}
    unit_records: dict[str, dict[str, Any]] = {}
    for anesthesia, animals in sorted(
            baseline.old_data.animal_an_groups(dataset["tables"]).items()):
        for target in animals:
            if wanted is not None and (str(anesthesia), str(target)) not in wanted:
                continue
            record = compute_unit(dataset, anesthesia, target, prior, memo,
                                  fit_cache, fitter, baseline_provider)
            unit_records[record["unit"]] = record

    rows_by_index: dict[int, dict[str, Any]] = {}
    for record in unit_records.values():
        for row in record["rows"]:
            rows_by_index[int(row["index"])] = row
    rows: list[dict[str, Any]] = []
    for index, source_row in enumerate(dataset["rows"]):
        entry = rows_by_index.get(index)
        if entry is None:
            entry = {
                "index": int(index),
                "record_id": str(source_row["record_id"]),
                "animal": str(source_row["animal"]),
                "unit": str(source_row["unit"]),
                "target": int(source_row["target"]),
                "Y": [None if not math.isfinite(float(value)) else float(value)
                      for value in np.asarray(source_row["Y"], dtype=np.float64)],
                "status": "unit_not_computed",
                "weight": float(dataset["target_row_weight"].get(
                    str(source_row["record_id"]), 0.0)),
                "m_P": None, "nll_X0": None, "nll_X1": None,
                "nll_X0_status": "unit_not_computed",
                "nll_X1_status": "unit_not_computed",
                "source_stack_identity_sha256": None,
            }
        rows.append(entry)
    contrast = compute_contrast(rows, dataset["target_row_weight"])
    per_arm = {
        arm: per_arm_summary(rows, arm, dataset["target_row_weight"])
        for arm in ARMS
    }
    status_counts: dict[str, int] = {}
    for row in rows:
        status = str(row["status"])
        status_counts[status] = status_counts.get(status, 0) + 1
    directed_cells = [
        cell for record in unit_records.values()
        for cell in record.get("directed_score_cells", [])
    ]
    selection = selection_artifact(dataset, memo, fit_cache, directed_cells)
    selection["outer_original_P_anchors"] = [
        {
            "unit": record["unit"],
            "anesthesia": record["anesthesia"],
            "target_animal": record["target_animal"],
            "rho": record["baseline"]["rho"],
            "eta": record["baseline"]["eta"],
            "job_key": record["baseline"]["job_key"],
            "cache_file": record["baseline"]["cache_file"],
            "source_records": record["baseline"]["source_records"],
            "source_animals": record["baseline"]["source_animals"],
            "identity": record["baseline"]["identity"],
        }
        for record in unit_records.values() if record.get("baseline") is not None
    ]
    selection["counts"] = {
        "units": len(unit_records),
        "p_policies": selection["p_policy_count"],
        "inner_unique_fits": selection["unique_inner_fit_count"],
        "outer_selected_fits": selection["unique_outer_fit_count"],
        "unique_shape_fits": selection["unique_shape_fit_count"],
        "directed_validation_score_cells":
            selection["directed_validation_score_cell_count"],
    }
    return {
        "schema": "toyoshima_residual_cards_shape_results_v1",
        "status": "completed" if contrast["status"] == "available" else "incomplete",
        "rows": rows,
        "units": unit_records,
        "contrast": contrast,
        "per_arm": per_arm,
        "status_counts": status_counts,
        "design": fingerprints,
        "prior": {"path": prior["path"], "sha256": prior["sha256"]},
        "input_identity": dataset.get("input_identity"),
        "selection_artifact": selection,
    }
