"""Synthetic-only fixtures and subprocess smoke for matched-eta Card A."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

for _name in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

from experiments.toyoshima_residual_cards import baseline
from experiments.toyoshima_residual_cards import synthetic as old_synthetic
from experiments.toyoshima_residual_cards.shape import model as shape_model
from experiments.toyoshima_residual_cards.shape import run as shape_run
from experiments.toyoshima_shape_generalization_round.matched_eta import matched_eta as core


SMOKE_EXPECTATIONS = core.CARD_DIR / "smoke_expectations.json"
SMOKE_ARCHIVE = core.CARD_DIR / "synthetic_smoke"
SYNTHETIC_SEED = 642031
SYNTHETIC_ID = hashlib.sha256(
    b"toyoshima-shape-generalization-matched-eta-synthetic-v1:seed=642031:animals=6:windows=20"
).hexdigest()


def _json_sha(path: Path) -> str:
    return core.sha256_file(path)


def _unit_rows(result: Mapping[str, Any], unit: str) -> list[dict[str, Any]]:
    return [row for row in result["rows"] if row["unit"] == unit]


def _float_list(value: Any) -> list[float]:
    return [float(item) for item in np.asarray(value, dtype=np.float64).reshape(-1)]


class SyntheticTraceCache:
    """Trace the ordinary frozen cache API inside an isolated synthetic root."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.inner = baseline.CompositeCache(root=self.root / "pure", allow_legacy=False)
        self.accesses: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []

    def _record(self, job: Mapping[str, Any], action: str, status: str) -> None:
        path = Path(self.inner.path(job)).resolve()
        try:
            display_path = str(path.relative_to(self.root))
        except ValueError as error:
            raise core.ProducerError(
                "synthetic_cache_escape", "Synthetic cache resolved outside its isolated root",
                {"path": str(path), "root": str(self.root)},
            ) from error
        record = {
            "job_key": str(job["key"]), "action": action, "cache_status": status,
            "path": display_path, "sha256": _json_sha(path) if path.is_file() else None,
            "anesthesia": str(job["anesthesia"]),
            "pool_animals": list(job["pool_animals"]),
            "source_records": list(job["source_records"]),
            "model": str(job["model"]), "rho": job.get("rho"), "eta": float(job["eta"]),
            "artifact_mode": "synthetic_only",
        }
        self.accesses[str(job["key"])] = record
        self.events.append(record)

    def load(self, job: Mapping[str, Any]) -> dict[str, Any] | None:
        payload = self.inner.load(job)
        status = "cache_miss" if payload is None else str(payload.get("status", "cache_hit"))
        self._record(job, "load", status)
        return payload

    def store(self, job: Mapping[str, Any], payload: Mapping[str, Any]) -> None:
        self.inner.store(job, payload)
        self._record(job, "store", str(payload.get("status", "stored")))


def _fixed_synthetic_cell() -> tuple[str, float | None, float]:
    cells = [cell for cell in baseline.P_CELLS if cell[0] == "P"]
    if not cells:
        raise core.ProducerError("synthetic_P_cell_missing", "Frozen baseline exposes no P cell for synthetic fixtures")
    return cells[0]


class SyntheticPolicyMemo:
    """Fit one ordinary frozen P cell per synthetic source pool, without selection."""

    def __init__(self, dataset: Mapping[str, Any], cache: SyntheticTraceCache):
        self.dataset = dataset
        self.cache = cache
        self.items: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
        self.cell = _fixed_synthetic_cell()

    def get(self, anesthesia: str, animals: Sequence[str]) -> dict[str, Any]:
        canonical = baseline.canonical_animals(self.dataset["tables"], anesthesia, animals)
        key = (str(anesthesia), canonical)
        if key in self.items:
            return self.items[key]
        records = baseline.old_data.pool_records(self.dataset["tables"], str(anesthesia), canonical)
        fitted = baseline.fit_pool(
            self.dataset, str(anesthesia), canonical, self.cache, cells=[self.cell],
        )
        entry = fitted["models"].get(self.cell)
        if fitted.get("status") != "ok" or not isinstance(entry, Mapping) or entry.get("status") != "ok":
            raise core.ProducerError(
                "synthetic_P_fixture_unavailable", "Frozen P fitter did not produce the synthetic source policy",
                {"anesthesia": str(anesthesia), "pool_animals": list(canonical),
                 "pool_status": fitted.get("status"), "cell_status": (entry or {}).get("status")},
            )
        model = entry["model"]
        nuisance, _weights = baseline.old_runner._fit_nuisance(
            baseline.old_background, self.dataset, records,
        )
        job = baseline.pool_job(self.dataset, str(anesthesia), canonical, self.cell)
        cell_value = [str(self.cell[0]), float(self.cell[1]), float(self.cell[2])]
        identity_payload = {
            "artifact_mode": "synthetic_only", "input_identity": self.dataset["input_identity"],
            "anesthesia": str(anesthesia), "pool_animals": list(canonical),
            "source_records": records, "cell": cell_value,
            "policy": "single-fixed-synthetic-P-cell-no-CV",
        }
        policy_identity = hashlib.sha256(json.dumps(
            identity_payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")).hexdigest()
        try:
            cache_path = Path(self.cache.inner.path(job)).resolve().relative_to(self.cache.root)
        except ValueError as error:
            raise core.ProducerError("synthetic_cache_escape", "Synthetic P cache path escaped its root") from error
        policy = {
            "status": "ok", "anesthesia": str(anesthesia), "pool_animals": list(canonical),
            "source_records": records, "pool_kind": baseline.pool_kind(self.dataset["tables"], str(anesthesia), canonical),
            "folds": [], "selection": {"status": "synthetic_fixed_cell_no_CV", "cell": cell_value},
            "selected": (float(self.cell[1]), float(self.cell[2])), "model": model,
            "model_params": model.to_json_dict(), "nuisance": nuisance,
            "policy_identity": policy_identity,
            "selector_entry": {"identity_payload": identity_payload, "policy_identity": policy_identity},
            "refit_job": job, "refit_status": "ok", "training_rows": int(fitted.get("training_rows", 0)),
            "anchor": {
                "synthetic_cache_path": str(cache_path),
                "synthetic_cache_sha256": _json_sha(self.cache.root / cache_path),
                "synthetic_fixture_identity": policy_identity,
            },
            "artifact_mode": "synthetic_only",
        }
        self.items[key] = policy
        return policy


def _make_prior_fixtures(
    dataset: dict[str, Any], memo: SyntheticPolicyMemo, fixtures_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    eta_grid = tuple(float(value) for value in shape_model.ETA_GRID)
    eta0 = next((value for value in eta_grid if value == 0.05), None)
    eta1_different = next((value for value in eta_grid if value == 0.1), None)
    if eta0 is None or eta1_different is None:
        raise core.ProducerError("synthetic_eta_fixture_grid_mismatch", "Synthetic fixture requires inherited 0.05 and 0.1 eta values")
    groups = baseline.old_data.animal_an_groups(dataset["tables"])
    target_units = [f"{animal}|{anesthesia}" for anesthesia in sorted(groups) for animal in groups[anesthesia]]
    units: dict[str, Any] = {}
    shape_fits: list[dict[str, Any]] = []
    old_results: dict[str, Any] = {
        "schema": "toyoshima_shape_generalization_synthetic_prior_results_v1",
        "artifact_mode": "synthetic_only", "input_identity": dataset["input_identity"],
        "units": units,
    }
    old_selection: dict[str, Any] = {
        "schema": "toyoshima_shape_generalization_synthetic_prior_selection_v1",
        "artifact_mode": "synthetic_only", "input_identity": dataset["input_identity"],
        "shape_fits": shape_fits,
    }
    mismatch_unit = target_units[0]
    for unit in target_units:
        target, anesthesia = unit.rsplit("|", 1)
        source_pool = [animal for animal in groups[anesthesia] if animal != target]
        excluding_memo = core.ExcludingMemo(memo, dataset, anesthesia, target)
        stack = shape_run.build_pool_stack(dataset, anesthesia, source_pool, excluding_memo)
        if stack.get("status") != "ok":
            raise core.ProducerError("synthetic_shape_stack_unavailable", "Could not build a synthetic prior source stack", {"unit": unit, "status": stack.get("status")})
        x0_id, x0_identity = shape_run._shape_fit_identity(dataset, anesthesia, source_pool, "X0", eta0, stack)
        eta1 = eta1_different if unit == mismatch_unit else eta0
        x1_id, x1_identity = shape_run._shape_fit_identity(dataset, anesthesia, source_pool, "X1", eta1, stack)
        x0_fit = shape_model.fit_shape(stack["X0"], stack["e"], stack["w"], eta0, stack["rms"])
        x1_fit = shape_model.fit_shape(stack["X1"], stack["e"], stack["w"], eta1, stack["rms"])
        shape_fits.extend([
            {"fit_identity": x0_id, "identity_payload": x0_identity, "fit_kind": "outer_selected", "status": "ok", "arm": "X0", "eta": eta0, "parameters": x0_fit.to_json_dict(), "artifact_mode": "synthetic_only"},
            {"fit_identity": x1_id, "identity_payload": x1_identity, "fit_kind": "outer_selected", "status": "ok", "arm": "X1", "eta": eta1, "parameters": x1_fit.to_json_dict(), "artifact_mode": "synthetic_only"},
        ])
        target_policy = memo.get(anesthesia, source_pool)
        target_entry = baseline.predict_rows(dataset, anesthesia, target, target_policy)
        indices = np.asarray(target_entry["indices"], dtype=np.int64)
        means = np.asarray(target_entry["full_mean"], dtype=np.float64)
        labels = np.asarray(target_entry["Y"], dtype=np.float64)
        errors = labels - means
        x0, x1 = shape_run.row_features(dataset, indices, target_entry["X_b"], target_entry["d"])
        scoreable = (
            np.asarray(target_entry["target_available"], dtype=bool)
            & np.isfinite(labels).all(axis=1)
            & np.isfinite(means).all(axis=1)
            & np.isfinite(errors).all(axis=1)
        )
        positions = [int(value) for value in np.flatnonzero(scoreable)]
        x0_scores, x0_statuses, _ = shape_run._score_rows(x0_fit, x0, errors, indices, dataset, positions=positions)
        x1_scores, x1_statuses, _ = shape_run._score_rows(x1_fit, x1, errors, indices, dataset, positions=positions)
        scores = {f"eta={value:.8g}": (0.0 if value == eta0 else 1.0 + grid_index) for grid_index, value in enumerate(eta_grid)}
        unit_rows = []
        for position, raw_index in enumerate(indices):
            index = int(raw_index)
            row = dataset["rows"][index]
            unit_rows.append({
                "index": index, "record_id": str(row["record_id"]), "animal": str(row["animal"]),
                "anesthesia": str(anesthesia), "unit": unit,
                "current": int(row["current"]), "target": int(row["target"]),
                "weight": float(dataset["target_row_weight"][str(row["record_id"])]),
                "Y": _float_list(labels[position]), "m_P": _float_list(means[position]),
                "nll_X0": x0_scores[position], "nll_X0_status": x0_statuses[position],
                "nll_X1": x1_scores[position], "nll_X1_status": x1_statuses[position],
            })
        units[unit] = {
            "eta": {
                "X0": {"eta": eta0, "score": scores[f"eta={eta0:.8g}"], "candidates": scores},
                "X1": {"eta": eta1, "score": 0.0 if eta1 == eta0 else 1.0},
            },
            "models": {"X0": {"fit_identity": x0_id}, "X1": {"fit_identity": x1_id}},
            "rows": unit_rows,
        }
    old_results_path = fixtures_dir / "prior_results.json"
    old_selection_path = fixtures_dir / "prior_selection_shape.json"
    core.write_json_exclusive(old_results_path, old_results)
    core.write_json_exclusive(old_selection_path, old_selection)
    return old_results, old_selection, str(old_results_path), str(old_selection_path)


def _check_close(actual: Any, expected: Any, atol: float, rtol: float) -> bool:
    return bool(np.allclose(np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64), atol=atol, rtol=rtol, equal_nan=True))


def _run_single(
    *, dataset: dict[str, Any], unit: str, selector_sha: str, selection_sha: str,
    memo: SyntheticPolicyMemo, shape_cache_root: Path, expected_weight: float,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    groups = baseline.old_data.animal_an_groups(dataset["tables"])
    old_results_path = "../fixtures/prior_results.json"
    old_selection_path = "../fixtures/prior_selection_shape.json"
    # The fixture mappings are retained in this subprocess and carry synthetic-only identities.
    old_results, old_selection = _PRIOR_FIXTURES
    target_policy = lambda ds, anesthesia, target: memo.get(
        anesthesia, [animal for animal in groups[anesthesia] if animal != target],
    )
    return core.run_matched(
        dataset=dataset, old_results=old_results, old_selection=old_selection,
        selector_path=old_results_path, selector_sha256=selector_sha,
        selection_path=old_selection_path, selection_sha256=selection_sha,
        policy_memo=memo, target_policy_provider=target_policy,
        shape_cache_root=shape_cache_root, artifact_mode="synthetic_only",
        verify_prior_rows=False, unit_filter={unit}, require_full_support=False,
        expected_weight_override=expected_weight,
    )


_PRIOR_FIXTURES: tuple[dict[str, Any], dict[str, Any]]


def run_child(output_dir: Path, cache_dir: Path) -> int:
    output_dir, cache_dir = Path(output_dir).resolve(), Path(cache_dir).resolve()
    core._assert_not_old_root(output_dir)
    core._assert_not_old_root(cache_dir)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise core.ProducerError("unexpected_existing_output", "Synthetic child output must be new or empty", {"path": str(output_dir)})
    if cache_dir.exists() and (not cache_dir.is_dir() or any(cache_dir.iterdir())):
        raise core.ProducerError("unexpected_existing_synthetic_cache", "Synthetic child cache must be new or empty", {"path": str(cache_dir)})
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=False)
    if not cache_dir.exists():
        cache_dir.mkdir(parents=True, exist_ok=False)
    fixtures_dir = output_dir.parent / "fixtures"
    if fixtures_dir.exists() and (not fixtures_dir.is_dir() or any(fixtures_dir.iterdir())):
        raise core.ProducerError("unexpected_existing_synthetic_fixtures", "Synthetic fixture directory must be new or empty", {"path": str(fixtures_dir)})
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    expectations_sha = _json_sha(SMOKE_EXPECTATIONS)
    dataset = old_synthetic.dataset(per_an=6, windows=20, seed=SYNTHETIC_SEED, strata=("0",))
    dataset["input_identity"] = SYNTHETIC_ID
    trace_cache = SyntheticTraceCache(cache_dir)
    memo = SyntheticPolicyMemo(dataset, trace_cache)
    old_results, old_selection, old_results_file, old_selection_file = _make_prior_fixtures(dataset, memo, fixtures_dir)
    global _PRIOR_FIXTURES
    _PRIOR_FIXTURES = (old_results, old_selection)
    selector_sha = _json_sha(Path(old_results_file))
    selection_sha = _json_sha(Path(old_selection_file))
    groups = baseline.old_data.animal_an_groups(dataset["tables"])
    target_provider = lambda ds, anesthesia, target: memo.get(
        anesthesia, [animal for animal in groups[anesthesia] if animal != target],
    )
    results, fits, arrays = core.run_matched(
        dataset=dataset, old_results=old_results, old_selection=old_selection,
        selector_path="../fixtures/prior_results.json", selector_sha256=selector_sha,
        selection_path="../fixtures/prior_selection_shape.json", selection_sha256=selection_sha,
        policy_memo=memo, target_policy_provider=target_provider,
        shape_cache_root=cache_dir / "shape", artifact_mode="synthetic_only",
        verify_prior_rows=True,
    )
    fresh_synthetic_policy_keys = {
        event["job_key"] for event in trace_cache.events
        if event["action"] == "store" and event["cache_status"] == "ok"
    }
    fits["synthetic_fixture_activity"] = {
        "status": "synthetic_only_fixture_construction",
        "input_identity": SYNTHETIC_ID,
        "prior_shape_model_fits": len(old_selection["shape_fits"]),
        "synthetic_P_policy_cache_keys_fitted": len(fresh_synthetic_policy_keys),
        "synthetic_P_cell": [str(memo.cell[0]), float(memo.cell[1]), float(memo.cell[2])],
        "not_included_in_matched_card_fit_counters": True,
        "artifact_mode": "synthetic_only",
    }
    core.write_bundle(output_dir, results, fits, arrays)
    scenario_cache = cache_dir / "shape"
    unit = next(
        key for key, value in old_results["units"].items()
        if float(value["eta"]["X0"]["eta"]) == float(value["eta"]["X1"]["eta"])
    )
    base_rows = _unit_rows(results, unit)
    if not base_rows:
        raise core.ProducerError("synthetic_base_unit_missing", "Exact-reuse scenario unit is absent from baseline output", {"unit": unit})
    baseline_row = base_rows[0]
    baseline_pos = int(np.flatnonzero(arrays["target_indices"] == int(baseline_row["index"]))[0])
    unit_expected_weight = math.fsum(float(row["weight"]) for row in base_rows)
    tolerances = json.loads(SMOKE_EXPECTATIONS.read_text(encoding="utf-8"))["numeric_tolerances"]

    # Future-label mutation: same observed prefix and model predictions, new score from current Y.
    target_animal, target_anesthesia = unit.rsplit("|", 1)
    mutated = copy.deepcopy(dataset)
    old_synthetic.set_animal_targets(mutated, target_animal, 10.0, anesthesia=target_anesthesia)
    mutated_memo = SyntheticPolicyMemo(mutated, trace_cache)
    mut_results, mut_fits, mut_arrays = _run_single(
        dataset=mutated, unit=unit, selector_sha=selector_sha, selection_sha=selection_sha,
        memo=mutated_memo, shape_cache_root=scenario_cache, expected_weight=unit_expected_weight,
    )
    mut_row = _unit_rows(mut_results, unit)[0]
    mut_pos = int(np.flatnonzero(mut_arrays["target_indices"] == int(mut_row["index"]))[0])
    same_forecast_mutation = _check_close(mut_row["m_P"], baseline_row["m_P"], tolerances["forecast_atol"], tolerances["forecast_rtol"])
    same_features_mutation = (
        _check_close(mut_arrays["target_X0"][mut_pos], arrays["target_X0"][baseline_pos], tolerances["feature_atol"], tolerances["feature_rtol"])
        and _check_close(mut_arrays["target_X1"][mut_pos], arrays["target_X1"][baseline_pos], tolerances["feature_atol"], tolerances["feature_rtol"])
    )
    reused_params = mut_fits["units"][unit]["models"]["X1_matched_eta0"]["parameters"]
    reused_model = shape_model.ShapeMixture.from_json_dict(reused_params)
    mutated_error = np.asarray(mut_row["Y"], dtype=np.float64) - np.asarray(mut_row["m_P"], dtype=np.float64)
    direct_mutated_score = float(np.asarray(reused_model.nll(
        mut_arrays["target_X1"][mut_pos:mut_pos + 1], mutated_error.reshape(1, -1),
    )).reshape(-1)[0])
    score_recomputed_mutation = math.isclose(
        float(mut_row["nll_matched_X1"]), direct_mutated_score,
        abs_tol=tolerances["score_atol"], rel_tol=tolerances["score_rtol"],
    )
    score_changed_mutation = not math.isclose(
        float(mut_row["nll_matched_X1"]), float(baseline_row["nll_matched_X1"]),
        abs_tol=tolerances["score_atol"], rel_tol=tolerances["score_rtol"],
    )

    # Corrupt only a post-label suffix; the chosen first prediction must remain invariant.
    suffix = copy.deepcopy(dataset)
    old_synthetic.corrupt_window(suffix, target_animal, window=19, anesthesia=target_anesthesia)
    suffix_memo = SyntheticPolicyMemo(suffix, trace_cache)
    suffix_results, _suffix_fits, suffix_arrays = _run_single(
        dataset=suffix, unit=unit, selector_sha=selector_sha, selection_sha=selection_sha,
        memo=suffix_memo, shape_cache_root=scenario_cache, expected_weight=unit_expected_weight,
    )
    suffix_row = _unit_rows(suffix_results, unit)[0]
    suffix_pos = int(np.flatnonzero(suffix_arrays["target_indices"] == int(suffix_row["index"]))[0])
    suffix_invariant = (
        suffix_row["status"] == "scored"
        and _check_close(suffix_row["m_P"], baseline_row["m_P"], tolerances["forecast_atol"], tolerances["forecast_rtol"])
        and _check_close(suffix_arrays["target_X0"][suffix_pos], arrays["target_X0"][baseline_pos], tolerances["feature_atol"], tolerances["feature_rtol"])
        and _check_close(suffix_arrays["target_X1"][suffix_pos], arrays["target_X1"][baseline_pos], tolerances["feature_atol"], tolerances["feature_rtol"])
        and math.isclose(float(suffix_row["nll_matched_X1"]), float(baseline_row["nll_matched_X1"]), abs_tol=tolerances["score_atol"], rel_tol=tolerances["score_rtol"])
    )

    # Missing label retains the forecast and registered row weight, but no score or full contrast.
    missing = copy.deepcopy(dataset)
    missing_index = old_synthetic.mark_missing_target(missing, target_animal, anesthesia=target_anesthesia)
    missing_memo = SyntheticPolicyMemo(missing, trace_cache)
    missing_results, _missing_fits, missing_arrays = _run_single(
        dataset=missing, unit=unit, selector_sha=selector_sha, selection_sha=selection_sha,
        memo=missing_memo, shape_cache_root=scenario_cache, expected_weight=unit_expected_weight,
    )
    missing_row = next(row for row in _unit_rows(missing_results, unit) if int(row["index"]) == missing_index)
    base_missing_row = next(row for row in base_rows if int(row["index"]) == missing_index)
    missing_pos = int(np.flatnonzero(missing_arrays["target_indices"] == missing_index)[0])
    missing_row_check = (
        missing_row["status"] == "target_label_unavailable"
        and missing_row["nll_X0"] is None
        and missing_row["nll_matched_X1"] is None
        and _check_close(missing_row["m_P"], base_missing_row["m_P"], tolerances["forecast_atol"], tolerances["forecast_rtol"])
        and _check_close(missing_arrays["target_X0"][missing_pos], arrays["target_X0"][baseline_pos], tolerances["feature_atol"], tolerances["feature_rtol"])
        and _check_close(missing_arrays["target_X1"][missing_pos], arrays["target_X1"][baseline_pos], tolerances["feature_atol"], tolerances["feature_rtol"])
    )
    full_missing_rows = [dict(row) for row in results["rows"]]
    full_missing_rows[int(missing_index)] = dict(missing_row)
    fixed_full_weight = float(results["contrasts"]["delta_matched_eta"]["weight_sum"])
    missing_full_contrast = core._contrast(full_missing_rows, fixed_full_weight)
    missing_full_unavailable = (
        missing_full_contrast["status"] == "incomplete_registered_support"
        and missing_full_contrast["value"] is None
        and math.isclose(missing_full_contrast["weight_sum"], fixed_full_weight, abs_tol=tolerances["weight_atol"], rel_tol=tolerances["weight_rtol"])
        and math.isclose(float(missing_results["contrasts"]["delta_matched_eta"]["weight_sum"]), unit_expected_weight, abs_tol=tolerances["weight_atol"], rel_tol=tolerances["weight_rtol"])
    )

    base_counts = results["verification"]
    exact_count = sum(value["models"]["X1_matched_eta0"]["origin"] == "reused_exact_identity" for value in fits["units"].values())
    new_count = sum(value["models"]["X1_matched_eta0"]["origin"] == "fit_new_eta0" for value in fits["units"].values())
    source_exclusion_and_mean = (
        all(value["source"]["target_excluded"] for value in fits["units"].values())
        and all(value["source"]["numeric_verification"]["status"] == "verified" for value in fits["units"].values())
        and all(row["nll_matched_X0"] == row["nll_X0"] for row in results["rows"])
        and all(value["target_P_anchor"]["source_animals"] == value["source"]["ordered_animals"] for value in fits["units"].values())
    )
    decomposition = results["contrasts"]
    decomposition_ok = (
        decomposition["delta_original"]["value"] is not None
        and decomposition["delta_matched_eta"]["value"] is not None
        and decomposition["selector_policy_increment"]["value"] is not None
        and math.isclose(float(decomposition["decomposition_residual"]), 0.0, abs_tol=1e-9, rel_tol=1e-10)
    )
    checks = {
        "schema": "toyoshima_shape_generalization_matched_eta_synthetic_smoke_checks_v1",
        "status": "passed",
        "artifact_mode": "synthetic_only",
        "input_identity": SYNTHETIC_ID,
        "expectations_sha256": expectations_sha,
        "baseline": {
            "status": results["status"], "primary_status": decomposition["delta_matched_eta"]["status"],
            "primary_value": decomposition["delta_matched_eta"]["value"],
            "units": len(fits["units"]), "rows": len(results["rows"]),
            "eta0_required_X1_refit_cells": base_counts["eta0_required_X1_refit_cells"],
            "fresh_X1_fits_this_process": base_counts["fresh_X1_fits_this_process"],
            "exact_reused_X1_fits": base_counts["exact_reused_X1_fits"],
            "existing_X1_cache_reuses": base_counts["existing_X1_cache_reuses"],
            "decomposition_residual": decomposition["decomposition_residual"],
            "artifact_mode": "synthetic_only",
        },
        "scenarios": {
            "source_exclusion_and_shared_mean": {
                "status": "passed" if source_exclusion_and_mean else "failed",
                "all_target_animals_excluded_from_source_policies": all(value["source"]["target_excluded"] for value in fits["units"].values()),
                "all_source_scalers_and_RMS_verified": all(value["source"]["numeric_verification"]["status"] == "verified" for value in fits["units"].values()),
                "matched_X0_equals_original_X0_row_scores": all(row["nll_matched_X0"] == row["nll_X0"] for row in results["rows"]),
                "both_shape_arms_share_original_P_mean": all(value["target_P_anchor"]["source_animals"] == value["source"]["ordered_animals"] for value in fits["units"].values()),
            },
            "target_future_y_score_recomputation": {
                "status": "passed" if same_forecast_mutation and same_features_mutation and score_recomputed_mutation and score_changed_mutation else "failed",
                "forecast_unchanged": same_forecast_mutation,
                "features_unchanged": same_features_mutation,
                "score_recomputed": score_recomputed_mutation,
                "score_changed": score_changed_mutation,
                "direct_nll": direct_mutated_score,
                "reported_nll": mut_row["nll_matched_X1"],
            },
            "post_label_suffix_invariance": {
                "status": "passed" if suffix_invariant else "failed",
                "forecast_unchanged": _check_close(suffix_row["m_P"], baseline_row["m_P"], tolerances["forecast_atol"], tolerances["forecast_rtol"]),
                "features_unchanged": _check_close(suffix_arrays["target_X1"][suffix_pos], arrays["target_X1"][baseline_pos], tolerances["feature_atol"], tolerances["feature_rtol"]),
                "score_unchanged": math.isclose(float(suffix_row["nll_matched_X1"]), float(baseline_row["nll_matched_X1"]), abs_tol=tolerances["score_atol"], rel_tol=tolerances["score_rtol"]),
            },
            "missing_label_fixed_support_unavailable": {
                "status": "passed" if missing_row_check and missing_full_unavailable else "failed",
                "row_status": missing_row["status"], "forecast_unchanged": missing_row_check,
                "nll_X0": missing_row["nll_X0"], "nll_X1_matched": missing_row["nll_matched_X1"],
                "primary_status": missing_full_contrast["status"], "primary_value": missing_full_contrast["value"],
                "weight_sum_unchanged": math.isclose(missing_full_contrast["weight_sum"], fixed_full_weight, abs_tol=tolerances["weight_atol"], rel_tol=tolerances["weight_rtol"]),
            },
        },
        "synthetic_fixture_activity": fits["synthetic_fixture_activity"],
        "artifact_mode": "synthetic_only",
    }
    if any(scenario["status"] != "passed" for scenario in checks["scenarios"].values()):
        raise core.ProducerError("synthetic_scenario_failed", "At least one bound synthetic scenario failed", checks)
    if results["status"] != "scored" or decomposition["delta_matched_eta"]["status"] != "available" or len(fits["units"]) != 6 or len(results["rows"]) != 84:
        raise core.ProducerError("synthetic_baseline_fixture_mismatch", "Synthetic baseline did not match the bound fixture support", checks)
    if exact_count != 5 or new_count != 1 or base_counts["eta0_required_X1_refit_cells"] != 1 or base_counts["fresh_X1_fits_this_process"] != 1 or base_counts["existing_X1_cache_reuses"] != 0:
        raise core.ProducerError("synthetic_fit_path_mismatch", "Synthetic baseline did not exercise the expected exact-reuse and new-fit paths", checks)
    if not decomposition_ok:
        raise core.ProducerError("synthetic_decomposition_mismatch", "Matched/original selector decomposition failed in synthetic baseline", checks)
    core.write_json_exclusive(output_dir / "smoke_checks.json", checks)
    if _json_sha(SMOKE_EXPECTATIONS) != expectations_sha:
        raise core.ProducerError("smoke_expectations_changed", "Bound synthetic expectations changed during the child run")
    print(json.dumps({
        "status": "synthetic_smoke_child_complete", "artifact_mode": "synthetic_only",
        "input_identity": SYNTHETIC_ID, "rows": len(results["rows"]),
        "units": len(fits["units"]), "primary": decomposition["delta_matched_eta"],
        "fresh_X1_fits": base_counts["fresh_X1_fits_this_process"],
        "exact_reuses": base_counts["exact_reused_X1_fits"],
    }, sort_keys=True, allow_nan=False))
    return 0


def _validate_child_artifacts(root: Path, expected: Mapping[str, Any], expectations_sha: str) -> dict[str, Any]:
    output = root / "output"
    files = ("results.json", "fits.json", "numerics.npz", "artifact_manifest.json", "smoke_checks.json")
    missing = [name for name in files if not (output / name).is_file()]
    if missing:
        raise core.ProducerError("synthetic_artifact_missing", "Synthetic child did not create every bound artifact", {"missing": missing})
    results = core.read_json(output / "results.json")
    fits = core.read_json(output / "fits.json")
    manifest = core.read_json(output / "artifact_manifest.json")
    checks = core.read_json(output / "smoke_checks.json")
    result_expected = expected["expected_artifacts"]["results.json"]
    primary = results["contrasts"]["delta_matched_eta"]
    actual_result = {
        "artifact_mode": results["artifact_mode"], "status": results["status"],
        "target_units": len(fits["units"]), "registered_rows": len(results["rows"]),
        "primary_status": primary["status"],
    }
    for key, value in result_expected.items():
        if actual_result.get(key) != value:
            raise core.ProducerError("synthetic_result_expectation_mismatch", "Synthetic results differ from bound expectations", {"field": key, "expected": value, "actual": actual_result.get(key)})
    fit_expected = expected["expected_artifacts"]["fits.json"]
    counts = fits["verification"]
    actual_fit = {
        "artifact_mode": fits["artifact_mode"], "target_units": len(fits["units"]),
        "matched_x1_exact_reuse": counts["exact_reused_X1_fits"],
        "matched_x1_new_fit": counts["fresh_X1_fits_this_process"],
        "x0_new_fits": counts["new_X0_fits"], "inner_eta_fits": counts["new_inner_eta_fits"],
        "pure_p_fits": counts["new_pure_P_fits"],
    }
    for key, value in fit_expected.items():
        if actual_fit.get(key) != value:
            raise core.ProducerError("synthetic_fit_expectation_mismatch", "Synthetic fit metadata differs from bound expectations", {"field": key, "expected": value, "actual": actual_fit.get(key)})
    if checks.get("status") != "passed" or checks.get("expectations_sha256") != expectations_sha or checks.get("artifact_mode") != "synthetic_only":
        raise core.ProducerError("synthetic_scenario_check_mismatch", "Synthetic scenario report is not a passing report bound to current expectations")
    manifest_expected = expected["expected_artifacts"]["artifact_manifest.json"]
    if manifest.get("status") != manifest_expected["status"] or manifest.get("artifact_mode") != "synthetic_only":
        raise core.ProducerError("synthetic_manifest_status_mismatch", "Synthetic artifact manifest status/mode differs from expectations")
    for name in ("results.json", "fits.json", "numerics.npz"):
        if manifest.get("files", {}).get(name, {}).get("sha256") != _json_sha(output / name):
            raise core.ProducerError("synthetic_manifest_hash_mismatch", "Synthetic manifest file hash does not match", {"file": name})
    with np.load(output / "numerics.npz", allow_pickle=False) as archive:
        contains = set(expected["expected_artifacts"]["numerics.npz"]["contains"])
        absent = sorted(contains - set(archive.files))
        if absent:
            raise core.ProducerError("synthetic_numerics_missing", "Synthetic numerical archive lacks expected arrays", {"missing": absent})
        if archive["target_weights"].shape != (84,) or not np.isfinite(archive["target_mP"]).all():
            raise core.ProducerError("synthetic_numerics_shape_mismatch", "Synthetic numerical arrays do not match expected support")
    if not (root / "fixtures" / "prior_results.json").is_file() or not (root / "fixtures" / "prior_selection_shape.json").is_file():
        raise core.ProducerError("synthetic_fixture_missing", "Synthetic prior selector/model fixtures are not retained")
    return {
        "result": actual_result, "fits": actual_fit, "artifact_manifest_sha256": _json_sha(output / "artifact_manifest.json"),
        "smoke_checks_sha256": _json_sha(output / "smoke_checks.json"),
        "expectations_sha256": expectations_sha, "artifact_mode": "synthetic_only",
    }


def run_smoke() -> int:
    expectations_sha = _json_sha(SMOKE_EXPECTATIONS)
    expected = core.read_json(SMOKE_EXPECTATIONS)
    if expected.get("status") != "BOUND_BEFORE_SMOKE" or expected.get("artifact_mode") != "synthetic_only":
        raise core.ProducerError("smoke_expectations_unbound", "Synthetic smoke expectations are not in the pre-bound state")
    core._assert_not_old_root(SMOKE_ARCHIVE)
    if SMOKE_ARCHIVE.exists():
        raise core.ProducerError("synthetic_smoke_archive_exists", "Refusing to overwrite previous synthetic smoke artifacts", {"path": str(SMOKE_ARCHIVE)})
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    with tempfile.TemporaryDirectory(prefix="toyoshima-matched-eta-synthetic-") as temporary:
        root = Path(temporary)
        output = root / "output"
        cache = root / "cache"
        output.mkdir()
        cache.mkdir()
        command = [
            sys.executable, "-B", "-m", expected["subprocess"]["module"], "--synthetic-child",
            "--output-dir", str(output), "--cache-dir", str(cache),
        ]
        completed = subprocess.run(
            command, cwd=core.REPO_ROOT, env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        if _json_sha(SMOKE_EXPECTATIONS) != expectations_sha:
            raise core.ProducerError("smoke_expectations_changed", "Bound expectations changed during synthetic subprocess")
        if completed.returncode != int(expected["subprocess"]["exit_code"]):
            raise core.ProducerError("synthetic_subprocess_failed", "Synthetic CLI subprocess returned a non-bound exit code", {
                "returncode": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr,
            })
        validated = _validate_child_artifacts(root, expected, expectations_sha)
        archive = SMOKE_ARCHIVE
        archive.mkdir(parents=True, exist_ok=False)
        shutil.copytree(output, archive / "output")
        shutil.copytree(cache, archive / "cache")
        shutil.copytree(root / "fixtures", archive / "fixtures")
        (archive / "stdout.log").write_text(completed.stdout, encoding="utf-8")
        (archive / "stderr.log").write_text(completed.stderr, encoding="utf-8")
        (archive / "exit_code.txt").write_text(f"{completed.returncode}\n", encoding="utf-8")
        receipt = {
            "schema": "toyoshima_shape_generalization_matched_eta_synthetic_process_receipt_v1",
            "status": "complete", "artifact_mode": "synthetic_only",
            "command": command, "cwd": str(core.REPO_ROOT),
            "environment": {key: env[key] for key in expected["subprocess"]["environment"]},
            "exit_code": completed.returncode,
            "stdout_sha256": _json_sha(archive / "stdout.log"),
            "stderr_sha256": _json_sha(archive / "stderr.log"),
            "exit_code_file_sha256": _json_sha(archive / "exit_code.txt"),
            "expectations_path": core._relative(SMOKE_EXPECTATIONS),
            "expectations_sha256": expectations_sha,
            "validation": validated,
            "artifact_mode_detail": "Synthetic fixtures and synthetic cache only; no real cohort payload or result was loaded or written.",
        }
        core.write_json_exclusive(archive / "process_receipt.json", receipt)
    print(json.dumps({"status": "synthetic_smoke_passed", "artifact_mode": "synthetic_only", "archive": core._relative(SMOKE_ARCHIVE), "validation": validated}, sort_keys=True, allow_nan=False))
    return 0
