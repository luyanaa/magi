"""CLI for the Toyoshima continuous RIMR/RMED mode-transition round.

Stage boundaries are explicit:

* ``design``, ``inputs``, ``extract`` and ``jobs`` are metadata/feature stages
  and produce receipts only — no fit and no score.
* ``fit`` and ``score`` require the model backend (``background.py`` /
  ``density.py``) delivered by the model owner plus the Parent's Oracle gate 1.
  Until then they fail closed with an explicit prerequisite message instead of
  fabricating results.

Thread counts are pinned to one before NumPy is imported; parallelism, when it
is enabled for the real run, is at the process level.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "PYTHONDONTWRITEBYTECODE",
):
    os.environ.setdefault(_key, "1")
sys.dont_write_bytecode = True

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from experiments.toyoshima_mode_transition_round import data

HERE = data.HERE
RECEIPTS = HERE / "receipts"
CACHE = HERE / "cache"

GATE_CLOSED = (
    "Oracle gate 1 has not been declared by the Parent. Main scientific fit, "
    "held-animal scoring and the full LOAO run remain closed; stage-A commands "
    "(design, inputs, extract, jobs) are available."
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _protocol() -> dict[str, Any]:
    return data.read_json(data.PROTOCOL_PATH)


def cmd_design(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    design = data.verify_frozen_design(_protocol())
    path = RECEIPTS / "design_verification.json"
    sha = data.write_create_only(path, design, overwrite=args.overwrite)
    return {
        "stage": "design",
        "artifact": str(path.relative_to(HERE)),
        "artifact_sha256": sha,
        "status": design["status"],
        "runtime_seconds": time.perf_counter() - started,
    }


def cmd_inputs(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    protocol = _protocol()
    design = data.verify_frozen_design(protocol)
    receipt = data.verify_inputs(protocol)
    receipt["design_sha256"] = design["design_sha256"]
    receipt["protocol_sha256"] = design["protocol_sha256"]
    receipt["verified_utc"] = _utc_now()
    path = RECEIPTS / "input_receipt.json"
    sha = data.write_create_only(path, receipt, overwrite=args.overwrite)
    return {
        "stage": "inputs",
        "artifact": str(path.relative_to(HERE)),
        "artifact_sha256": sha,
        "status": receipt["status"],
        "signals": receipt["signal_file_count"],
        "labels": receipt["label_file_count"],
        "total_file_bytes": int(sum(row["file_bytes"] for row in receipt["signals"])),
        "runtime_seconds": time.perf_counter() - started,
    }


def _save_features(
    tables: Mapping[str, Any],
    states: Mapping[str, Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    *,
    overwrite: bool,
) -> tuple[Path, str]:
    path = CACHE / "features.npz"
    if path.exists() and not overwrite:
        raise data.PipelineError(f"refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    record_index = {rid: index for index, rid in enumerate(tables["cohort"])}
    for rid in tables["cohort"]:
        state = states[rid]
        if state["Z"] is not None:
            arrays[f"Z__{rid}"] = np.asarray(state["Z"], dtype=np.float64)
    arrays["row_record_index"] = np.array(
        [record_index[str(row["record_id"])] for row in rows], dtype=np.int32)
    arrays["row_current"] = np.array([int(row["current"]) for row in rows], dtype=np.int32)
    arrays["row_target"] = np.array([int(row["target"]) for row in rows], dtype=np.int32)
    arrays["row_animal_index"] = np.array(
        [sorted({str(r["animal"]) for r in rows}).index(str(row["animal"])) for row in rows],
        dtype=np.int32,
    )
    arrays["row_unit_index"] = np.array(
        [sorted({str(r["unit"]) for r in rows}).index(str(row["unit"])) for row in rows],
        dtype=np.int32,
    )
    arrays["row_phase"] = np.array([int(row["phase"]) for row in rows], dtype=np.int8)
    arrays["row_Y"] = np.array([row["Y"] for row in rows], dtype=np.float64)
    arrays["row_current_value"] = np.array(
        [row["current_value"] for row in rows], dtype=np.float64)
    arrays["row_prefix_mean"] = np.array(
        [row["prefix_mean"] for row in rows], dtype=np.float64)
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(tmp, path)
    return path, data.sha256_file(path)


def cmd_extract(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    protocol = _protocol()
    design = data.verify_frozen_design(protocol)
    receipt = data.verify_inputs(protocol)
    tables = data.cohort_tables(protocol)
    states = data.extract_states(tables, inputs_verified=True)
    rows = data.build_design_rows(tables, states)
    identity = data.input_identity(receipt, design)

    expected_rows = int(
        protocol["observable_and_time_geometry"]["warmup_and_target"]
        ["panel_supported_expected_target_rows"]
    )
    if len(rows) != expected_rows:
        raise data.PipelineError(
            f"prediction-row count {len(rows)} disagrees with the frozen contract {expected_rows}")
    for row in rows:
        if row["target"] != row["current"] + 1 or row["current"] < 5:
            raise data.PipelineError("prediction origin violates the frozen warmup contract")

    feature_path, feature_sha = _save_features(tables, states, rows, overwrite=args.overwrite)

    weight_table = data.target_weights(tables)
    roster_table = data.rosters(tables)
    status_counts: dict[str, int] = {}
    for state in states.values():
        status_counts[state["status"]] = status_counts.get(state["status"], 0) + 1
    row_status_counts: dict[str, int] = {}
    for row in rows:
        row_status_counts[row["status"]] = row_status_counts.get(row["status"], 0) + 1

    payload = {
        "schema": "toyoshima_mode_transition_round_extraction_receipt_v1",
        "status": "complete",
        "created_utc": _utc_now(),
        "input_identity": identity,
        "protocol_sha256": design["protocol_sha256"],
        "design_sha256": design["design_sha256"],
        "verified_inputs": {
            "signals": receipt["signal_file_count"],
            "labels": receipt["label_file_count"],
            "policy": receipt["policy"],
        },
        "cohort": {
            "records": len(tables["cohort"]),
            "physical_animals": len({tables["animals"][rid] for rid in tables["cohort"]}),
            "animal_an_units": len(tables["unit_records"]),
            "panel_supported_records": len(tables["supported"]),
            "panel_unsupported_records": list(tables["unsupported"]),
        },
        "geometry": {
            "states": int(sum(tables["geometry"][rid]["L"] for rid in tables["supported"])),
            "target_rows": len(rows),
            "per_record": tables["geometry_rows"],
        },
        "record_status_counts": status_counts,
        "row_status_counts": row_status_counts,
        "target_weights": {
            "complete": bool(weight_table["complete"]),
            "sum_target_row_weight": weight_table["sum_target_row_weight"],
            "target_transition_count": weight_table["target_transition_count"],
            "missing_expected_animals": weight_table["missing_expected_animals"],
            "missing_expected_units": weight_table["missing_expected_units"],
            "missing_expected_records": weight_table["missing_expected_records"],
            "unexpected_records": weight_table["unexpected_records"],
        },
        "rosters": {
            "unit_count": roster_table["unit_count"],
            "units": list(roster_table["units"]),
            "minimum_outer_source_donors": min(
                len(entry["target_g_source_animals"])
                for entry in roster_table["rosters"].values()
            ),
        },
        "feature_cache": {
            "path": str(feature_path.relative_to(HERE)),
            "sha256": feature_sha,
            "arrays": sorted(
                ["row_record_index", "row_current", "row_target", "row_animal_index",
                 "row_unit_index", "row_phase", "row_Y", "row_current_value",
                 "row_prefix_mean"]
                + [f"Z__{rid}" for rid in tables["supported"]]
            ),
            "note": "float64 window means in raw processed-ratio units; no filtering, no imputation, no model output.",
        },
        "no_fit_or_score": True,
    }
    path = RECEIPTS / "extraction_receipt.json"
    sha = data.write_create_only(path, payload, overwrite=args.overwrite)
    return {
        "stage": "extract",
        "artifact": str(path.relative_to(HERE)),
        "artifact_sha256": sha,
        "rows": len(rows),
        "states": payload["geometry"]["states"],
        "record_status_counts": status_counts,
        "row_status_counts": row_status_counts,
        "input_identity": identity,
        "runtime_seconds": time.perf_counter() - started,
    }


def cmd_jobs(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    protocol = _protocol()
    design = data.verify_frozen_design(protocol)
    receipt = data.read_json(RECEIPTS / "input_receipt.json") if (
        RECEIPTS / "input_receipt.json").is_file() else data.verify_inputs(protocol)
    tables = data.cohort_tables(protocol)
    identity = data.input_identity(receipt, design)
    inner = data.two_held_out_pools(tables)
    outer = data.outer_pools(tables)
    jobs = data.fit_jobs(tables, identity=identity)
    inner_jobs = [job for job in jobs if job["kind"] == "inner"]
    outer_jobs = [job for job in jobs if job["kind"] == "outer"]
    if len(inner_jobs) != len(inner) * 35:
        raise data.PipelineError("inner job grid does not match 35 cells per pool")
    if len(outer_jobs) != len(outer) * 3:
        raise data.PipelineError("outer job set does not match 3 selected models per unit")
    if len({job["key"] for job in jobs}) != len(jobs):
        raise data.PipelineError("fit-job cache keys are not unique")

    payload = {
        "schema": "toyoshima_mode_transition_round_fit_plan_v1",
        "status": "planned",
        "created_utc": _utc_now(),
        "input_identity": identity,
        "code_identity": data.code_identity(),
        "grid": {
            "K": data.K_COMPONENTS,
            "seeds": list(data.GMM_SEEDS),
            "eta": list(data.ETA_GRID),
            "rho": list(data.RHO_GRID),
            "max_iterations": data.EM_MAX_ITERATIONS,
            "tolerance": data.EM_TOLERANCE,
        },
        "counts": {
            "inner_pools": len(inner),
            "inner_jobs": len(inner_jobs),
            "outer_pools": len(outer),
            "outer_jobs": len(outer_jobs),
            "total_jobs": len(jobs),
        },
        "inner_pools": [
            {
                "anesthesia": pool["anesthesia"],
                "held_out_animals": pool["held_out"],
                "pool_animals": pool["pool_animals"],
                "source_records": data.pool_records(
                    tables, pool["anesthesia"], pool["pool_animals"]),
            }
            for pool in inner
        ],
        "outer_pools": [
            {
                "anesthesia": pool["anesthesia"],
                "target_animal": pool["target_animal"],
                "target_units": pool["target_units"],
                "source_records": data.pool_records(
                    tables, pool["anesthesia"], pool["pool_animals"]),
            }
            for pool in outer
        ],
        "job_keys_sha256": hashlib.sha256(
            json.dumps([job["key"] for job in jobs], sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "note": "plan only; no fit, no response-derived selection and no target value.",
    }
    path = RECEIPTS / "fit_plan.json"
    sha = data.write_create_only(path, payload, overwrite=args.overwrite)
    return {
        "stage": "jobs",
        "artifact": str(path.relative_to(HERE)),
        "artifact_sha256": sha,
        "counts": payload["counts"],
        "input_identity": identity,
        "runtime_seconds": time.perf_counter() - started,
    }


# ---------------------------------------------------------------------------
# Model orchestration (wired to the delivered core; executes only after gate 1)
# ---------------------------------------------------------------------------


def _backend_modules() -> tuple[Any, Any]:
    """Import the model owner's delivered core modules."""
    from experiments.toyoshima_mode_transition_round import background, density

    return background, density


def _error_cell(error: Exception) -> dict[str, Any]:
    return {
        "status": str(getattr(error, "status", type(error).__name__)),
        "context": getattr(error, "context", {}),
        "message": str(error),
    }


def load_dataset() -> dict[str, Any]:
    """Re-verify the inputs and build the in-memory execution dataset."""
    protocol = _protocol()
    design = data.verify_frozen_design(protocol)
    receipt = data.verify_inputs(protocol)
    tables = data.cohort_tables(protocol)
    states = data.extract_states(tables, inputs_verified=True)
    rows = data.build_design_rows(tables, states)
    row_weights = data.target_row_weights(tables)
    rows_by_record: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        rows_by_record.setdefault(str(row["record_id"]), []).append(index)
    return {
        "protocol": protocol,
        "design": design,
        "receipt": receipt,
        "tables": tables,
        "states": states,
        "rows": rows,
        "rows_by_record": rows_by_record,
        "target_row_weight": row_weights,
        "input_identity": data.input_identity(receipt, design),
    }


def _pool_records(dataset: Mapping[str, Any], anesthesia: str, animals: Iterable[str]) -> list[str]:
    return data.pool_records(dataset["tables"], anesthesia, list(animals))


def _fit_nuisance(
    background: Any,
    dataset: Mapping[str, Any],
    records: Sequence[str],
) -> tuple[Any, dict[str, Any]]:
    tables = dataset["tables"]
    if len(records) < 2:
        raise data.PipelineError("G nuisance needs at least two source records")
    weights = data.source_weights(tables, records)
    record_weights = np.array(
        [weights["record_weight"][rid] for rid in records], dtype=np.float64)
    total = float(record_weights.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise data.PipelineError("invalid G record weights")
    nuisance = background.fit_background(
        [dataset["states"][rid]["Z"] for rid in records],
        record_weights / total,
    )
    return nuisance, weights


def _block(
    dataset: Mapping[str, Any],
    records: Sequence[str],
    nuisance: Any,
    background: Any,
) -> dict[str, Any]:
    """Features for every row whose own input prefix is observed.

    Rows are kept independently: a bad later window invalidates only the
    origins whose prefix actually consumes it.  Invalid-prefix rows are
    reported in ``invalid_rows`` with a reason instead of being dropped
    silently or deleting earlier, still predictable origins.
    """
    rows = dataset["rows"]
    indices: list[int] = []
    g_parts: list[np.ndarray] = []
    invalid: list[dict[str, Any]] = []
    for rid in records:
        rid_rows = dataset["rows_by_record"].get(rid, [])
        if not rid_rows:
            continue
        valid = [
            index for index in rid_rows
            if rows[index]["prefix_status"] == data.STATUS_OBSERVED
        ]
        for index in rid_rows:
            if rows[index]["prefix_status"] != data.STATUS_OBSERVED:
                invalid.append({
                    "index": int(index),
                    "record_id": str(rid),
                    "animal": str(rows[index]["animal"]),
                    "unit": str(rows[index]["unit"]),
                    "target": int(rows[index]["target"]),
                    "reason": str(rows[index]["prefix_status"]),
                })
        if not valid:
            continue
        counts = np.array([rows[index]["prefix_count"] for index in valid], dtype=np.int64)
        g = background.prefix_background(nuisance, dataset["states"][rid]["Z"], counts)
        indices.extend(valid)
        g_parts.append(np.asarray(g, dtype=np.float64))
    if not indices:
        reason = invalid[0]["reason"] if invalid else data.STATUS_EMPTY_WINDOW
        return {"status": reason, "indices": np.array([], dtype=np.int64),
                "invalid_rows": invalid}
    index_array = np.array(indices, dtype=np.int64)
    g_array = np.vstack(g_parts)
    matrices = data.design_matrices([rows[index] for index in indices], g_array)
    matrices["indices"] = index_array
    matrices["g"] = g_array
    matrices["target_available"] = np.array(
        [rows[index]["target_status"] == data.STATUS_OBSERVED for index in indices],
        dtype=bool,
    )
    matrices["invalid_rows"] = invalid
    matrices["status"] = data.STATUS_OBSERVED
    return matrices


def _row_weights(
    dataset: Mapping[str, Any],
    indices: np.ndarray,
    transition_weight: Mapping[str, float],
) -> np.ndarray:
    rows = dataset["rows"]
    return np.array(
        [float(transition_weight[rows[int(index)]["record_id"]]) for index in indices],
        dtype=np.float64,
    )


def _concat(parts: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    return {
        "X_b": np.vstack([part["X_b"] for part in parts]),
        "X_t": np.vstack([part["X_t"] for part in parts]),
        "Y": np.vstack([part["Y"] for part in parts]),
        "d": np.vstack([part["d"] for part in parts]),
        "g": np.vstack([part["g"] for part in parts]),
        "indices": np.concatenate([part["indices"] for part in parts]),
        "target_available": np.concatenate(
            [part["target_available"] for part in parts]),
    }


def _fit_errors(density: Any) -> tuple[type[BaseException], ...]:
    """Exceptions that mean a numeric fit cell failed, not a caller bug."""
    return (density.DensityError, np.linalg.LinAlgError, FloatingPointError)


def _background_errors(background: Any) -> tuple[type[BaseException], ...]:
    return (background.BackgroundError, np.linalg.LinAlgError, FloatingPointError)


def _fit_cells(
    density: Any,
    X_b: np.ndarray,
    X_t: np.ndarray,
    Y: np.ndarray,
    g: np.ndarray,
    d: np.ndarray,
    weights: np.ndarray,
    cells: Sequence[tuple[str, float | None, float]],
    *,
    cache: Any = None,
    job_for: Any = None,
) -> dict[tuple[str, float | None, float], dict[str, Any]]:
    """Fit the requested grid cells with the frozen shared target scaler.

    Reuses serialized core models through the create-only cache; a cached
    failure is replayed as the same explicit status, never as a successful fit.
    """
    results: dict[tuple[str, float | None, float], dict[str, Any]] = {}
    shared_y = None
    prepared_b = prepared_t = None
    prepared_p: dict[float, Any] = {}
    for model, rho, eta in cells:
        key = (model, rho, eta)
        job = job_for(key) if job_for is not None else None
        if cache is not None and job is not None:
            cached = cache.load(job)
            if cached is not None:
                if cached.get("status") == "ok" and cached.get("model"):
                    results[key] = {
                        "status": "ok",
                        "model": density.ConditionalGMM.from_json_dict(cached["model"]),
                        "diagnostics": dict(cached.get("diagnostics", {})),
                        "cached": True,
                    }
                else:
                    results[key] = {
                        "status": str(cached.get("status")),
                        "error": cached.get("error"),
                        "cached": True,
                    }
                continue
        try:
            if shared_y is None:
                shared_y = density.WeightedScaler.fit(Y, weights)
            if model in ("Mb", "Mt"):
                if prepared_b is None:
                    prepared_b = density.prepare_joint(
                        X_b, Y, weights, y_scaler=shared_y)
                if prepared_t is None:
                    prepared_t = density.prepare_joint(
                        X_t, Y, weights, y_scaler=shared_y)
                prepared = prepared_b if model == "Mb" else prepared_t
                fitted = density.fit_prepared(prepared, eta)
            else:
                assert rho is not None
                if rho not in prepared_p:
                    residual = Y - g - float(rho) * d
                    scaler = density.WeightedScaler.fit(residual, weights)
                    prepared_p[rho] = density.prepare_joint(
                        X_b, residual, weights, y_scaler=scaler)
                fitted = density.fit_prepared(prepared_p[rho], eta)
            results[key] = {
                "status": "ok",
                "model": fitted,
                "diagnostics": dict(fitted.diagnostics),
            }
        except _fit_errors(density) as error:
            results[key] = {"status": _error_cell(error)["status"],
                            "error": _error_cell(error)}
        if cache is not None and job is not None:
            entry = results[key]
            if entry["status"] == "ok":
                cache.store(job, {
                    "status": "ok",
                    "model": entry["model"].to_json_dict(),
                    "diagnostics": entry["diagnostics"],
                })
            else:
                cache.store(job, {
                    "status": entry["status"],
                    "model": None,
                    "error": entry.get("error"),
                })
    return results


def _all_cells() -> list[tuple[str, float | None, float]]:
    cells: list[tuple[str, float | None, float]] = []
    for model in ("Mb", "Mt"):
        for eta in data.ETA_GRID:
            cells.append((model, None, float(eta)))
    for rho in data.RHO_GRID:
        for eta in data.ETA_GRID:
            cells.append(("P", float(rho), float(eta)))
    return cells


def _fit_pool(
    dataset: Mapping[str, Any],
    anesthesia: str,
    animals: Sequence[str],
    backend: tuple[Any, Any],
    cells: Sequence[tuple[str, float | None, float]] | None = None,
    *,
    kind: str = "inner",
    cache: Any = None,
) -> dict[str, Any]:
    """Fit one source pool: whole-animal cross-fitted G and the requested cells."""
    background, density = backend
    tables = dataset["tables"]
    animals = tuple(animals)
    records = _pool_records(dataset, anesthesia, animals)
    requested = list(_all_cells() if cells is None else cells)
    result: dict[str, Any] = {
        "anesthesia": anesthesia,
        "pool_animals": list(animals),
        "source_records": records,
        "cell_count": len(requested),
        "status": "ok",
        "errors": [],
        "models": {},
    }
    try:
        nuisance_all, pool_weights = _fit_nuisance(background, dataset, records)
    except _background_errors(background) as error:
        result["status"] = _error_cell(error)["status"]
        result["errors"].append(_error_cell(error))
        return result
    result["nuisance_all"] = nuisance_all
    result["nuisance_diagnostics"] = dict(nuisance_all.diagnostics)

    parts: list[dict[str, Any]] = []
    for animal in animals:
        animal_records = [rid for rid in records if tables["animals"][rid] == animal]
        donor_records = [rid for rid in records if tables["animals"][rid] != animal]
        if len({tables["animals"][rid] for rid in donor_records}) < 2:
            result["status"] = data.STATUS_INSUFFICIENT_SOURCE
            result["errors"].append({
                "status": data.STATUS_INSUFFICIENT_SOURCE,
                "context": {"training_animal": animal},
            })
            return result
        try:
            nuisance_donor, _ = _fit_nuisance(background, dataset, donor_records)
            block = _block(dataset, animal_records, nuisance_donor, background)
        except _background_errors(background) as error:
            result["status"] = _error_cell(error)["status"]
            result["errors"].append(_error_cell(error))
            return result
        if block.get("status") != data.STATUS_OBSERVED or block.get("invalid_rows"):
            reason = (block["invalid_rows"][0]["reason"]
                      if block.get("invalid_rows") else str(block.get("status")))
            result["status"] = reason
            result["errors"].append({
                "status": reason,
                "context": {"training_animal": animal,
                            "invalid_prefix_rows": len(block.get("invalid_rows", []))},
            })
            return result
        if not bool(block["target_available"].all()):
            failed = [
                dataset["rows"][int(index)]["target_status"]
                for index in block["indices"]
                if not dataset["rows"][int(index)]["target_status"] == data.STATUS_OBSERVED
            ]
            result["status"] = str(failed[0])
            result["errors"].append({
                "status": str(failed[0]),
                "context": {"training_animal": animal,
                            "missing_target_rows": len(failed)},
            })
            return result
        parts.append(block)

    training = _concat(parts)
    missing_target = [
        rows_status for rows_status, available in zip(
            (dataset["rows"][int(index)]["target_status"]
             for index in training["indices"]),
            training["target_available"],
        )
        if not available
    ]
    if missing_target:
        result["status"] = str(missing_target[0])
        result["errors"].append({
            "status": str(missing_target[0]),
            "context": {"training_rows": int(training["indices"].size),
                        "missing_target_rows": len(missing_target)},
        })
        return result
    weights = _row_weights(dataset, training["indices"], pool_weights["transition_weight"])
    result["training_rows"] = int(training["Y"].shape[0])
    result["training_weight_sum"] = float(weights.sum())
    identity = dataset.get("input_identity")

    def job_for(key: tuple[str, float | None, float]) -> dict[str, Any]:
        return _fit_job(dataset, kind, anesthesia, animals, key)

    result["models"] = _fit_cells(
        density, training["X_b"], training["X_t"], training["Y"],
        training["g"], training["d"], weights, requested,
        cache=cache,
        job_for=job_for if identity is not None else None,
    )
    if all(entry["status"] != "ok" for entry in result["models"].values()):
        result["status"] = data.STATUS_GMM_NO_VALID_START
    return result


def _score_rows(
    density: Any,
    models: Mapping[tuple[str, float | None, float], Mapping[str, Any]],
    keys: Sequence[tuple[str, float | None, float]],
    X_b: np.ndarray,
    X_t: np.ndarray,
    Y: np.ndarray,
    g: np.ndarray,
    d: np.ndarray,
    *,
    with_diagnostics: bool = True,
    target_available: np.ndarray | None = None,
) -> dict[tuple[str, float | None, float], dict[str, Any]]:
    """Raw-coordinate NLL_2 per cell, with diagnostics kept independent.

    A failed interval/mean diagnostic never erases an already valid NLL, and an
    unavailable future label leaves that row's score missing without changing
    the origin's ``X``/``g`` or the forecast.
    """
    n_rows = int(Y.shape[0])
    if target_available is None:
        mask = np.ones(n_rows, dtype=bool)
    else:
        mask = np.asarray(target_available, dtype=bool)
        if mask.shape != (n_rows,):
            raise data.PipelineError("target availability mask must align with rows")
    output: dict[tuple[str, float | None, float], dict[str, Any]] = {}
    for key in keys:
        entry = models.get(key)
        result: dict[str, Any] = {
            "nll": None,
            "mse": None,
            "coverage_50": None,
            "coverage_90": None,
            "score_status": None,
            "diagnostics_status": None,
        }
        if entry is None or entry.get("status") != "ok":
            result["score_status"] = (entry or {}).get("status", "missing_cell")
            output[key] = result
            continue
        if not mask.any():
            result["score_status"] = data.STATUS_NONFINITE_WINDOW
            output[key] = result
            continue
        model, rho, _eta = key
        try:
            if rho is None:
                distribution = entry["model"].conditional(
                    (X_t if model == "Mt" else X_b)[mask])
            else:
                distribution = entry["model"].conditional(
                    X_b[mask], shift=(g + float(rho) * d)[mask])
            log_q = np.asarray(distribution.logpdf(Y[mask]), dtype=np.float64)
            nll = np.full(n_rows, np.nan, dtype=np.float64)
            nll[mask] = -0.5 * log_q
            result["nll"] = nll
            if np.isfinite(log_q).all():
                result["score_status"] = data.STATUS_SCORED
            else:
                result["score_status"] = data.STATUS_NONFINITE_LOG_DENSITY
        except _fit_errors(density) as error:
            cell = _error_cell(error)
            result["score_status"] = cell["status"]
            result["score_error"] = cell
            output[key] = result
            continue
        if with_diagnostics and result["score_status"] == data.STATUS_SCORED:
            try:
                mean = np.full((n_rows, len(data.PANEL_LABELS)), np.nan)
                mean[mask] = distribution.mean
                interval_50 = distribution.marginal_interval(0.50)
                interval_90 = distribution.marginal_interval(0.90)
                mse = np.full(n_rows, np.nan)
                mse[mask] = 0.5 * np.sum((Y[mask] - mean[mask]) ** 2, axis=1)
                cov_50 = np.full((n_rows, len(data.PANEL_LABELS)), np.nan)
                cov_90 = np.full((n_rows, len(data.PANEL_LABELS)), np.nan)
                cov_50[mask] = ((Y[mask] >= interval_50[:, :, 0])
                                & (Y[mask] <= interval_50[:, :, 1]))
                cov_90[mask] = ((Y[mask] >= interval_90[:, :, 0])
                                & (Y[mask] <= interval_90[:, :, 1]))
                result.update({
                    "mse": mse,
                    "coverage_50": cov_50,
                    "coverage_90": cov_90,
                    "diagnostics_status": "ok",
                })
            except _fit_errors(density) as error:
                cell = _error_cell(error)
                result["diagnostics_status"] = cell["status"]
                result["diagnostics_error"] = cell
        output[key] = result
    return output


def _record_mean_scores(
    nll: np.ndarray,
    indices: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
) -> float | None:
    by_record: dict[str, list[float]] = {}
    for position, index in enumerate(indices):
        value = float(nll[position])
        if not math.isfinite(value):
            return None
        by_record.setdefault(str(rows[int(index)]["record_id"]), []).append(value)
    if not by_record:
        return None
    per_record = [math.fsum(values) / len(values) for values in by_record.values()]
    return math.fsum(per_record) / len(per_record)


def _validation_scores(
    dataset: Mapping[str, Any],
    anesthesia: str,
    animal: str,
    pool_result: Mapping[str, Any],
    backend: tuple[Any, Any],
) -> dict[str, dict[Any, float | None]]:
    background, density = backend
    rows = dataset["rows"]
    records = _pool_records(dataset, anesthesia, [animal])
    expected = sum(len(dataset["rows_by_record"].get(rid, [])) for rid in records)
    empty = {model: {} for model in data.MODELS}
    if not pool_result.get("models"):
        return empty
    try:
        block = _block(dataset, records, pool_result["nuisance_all"], background)
    except _background_errors(background):
        return empty
    if block.get("status") != data.STATUS_OBSERVED:
        return empty
    if block.get("invalid_rows"):
        return empty
    if int(block["indices"].size) != expected:
        return empty
    if not bool(block["target_available"].all()):
        return empty
    scores = _score_rows(
        density, pool_result["models"], list(pool_result["models"]),
        block["X_b"], block["X_t"], block["Y"], block["g"], block["d"],
        with_diagnostics=False,
        target_available=block["target_available"],
    )
    output: dict[str, dict[Any, float | None]] = {model: {} for model in data.MODELS}
    for key, values in scores.items():
        model, rho, eta = key
        param = eta if model != "P" else (float(rho), eta)
        if values["nll"] is None:
            output[model][param] = None
            continue
        output[model][param] = _record_mean_scores(
            values["nll"], block["indices"], rows)
    return output


def _select_candidate(
    candidate_cells: Mapping[Any, Sequence[float | None]],
    model: str,
    expected_cells: int,
) -> dict[str, Any]:
    """Minimum mean validation NLL with the frozen tie rule; +inf on any failed cell.

    A candidate is valid only when every prespecified inner validation animal
    produced a finite score; a missing cell can never be averaged away.
    """
    scored: dict[Any, float | None] = {}
    for param, values in candidate_cells.items():
        if len(values) != expected_cells or any(value is None for value in values):
            scored[param] = None
            continue
        scored[param] = math.fsum(float(value) for value in values) / len(values)
    valid = {param: value for param, value in scored.items()
             if value is not None and math.isfinite(value)}
    if not valid:
        return {"status": data.STATUS_INNER_CV_FAILURE, "selected": None,
                "candidates": scored}
    if model == "P":
        best = min(valid, key=lambda param: (valid[param], -param[1], -param[0]))
    else:
        best = min(valid, key=lambda param: (valid[param], -float(param)))
    return {"status": "selected", "selected": best, "candidates": scored}


def _status_counts(values: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return dict(sorted(counts.items()))


def _selection_summary(model: str, selection: Mapping[str, Any]) -> dict[str, Any]:
    """JSON-safe selection record (tuple grid keys become stable labels)."""
    def label(param: Any) -> str:
        if model == "P":
            rho, eta = param
            return f"rho={float(rho)}|eta={float(eta)}"
        return f"eta={float(param)}"

    selected = selection["selected"]
    candidates = {
        label(param): (None if value is None else float(value))
        for param, value in selection.get("candidates", {}).items()
    }
    return {
        "status": selection["status"],
        "selected": None if selected is None else label(selected),
        "candidates": candidates,
    }


def _fit_job(
    dataset: Mapping[str, Any],
    kind: str,
    anesthesia: str,
    animals: Sequence[str],
    key: tuple[str, float | None, float],
) -> dict[str, Any]:
    model, rho, eta = key
    records = data.pool_records(dataset["tables"], anesthesia, list(animals))
    job = {
        "kind": kind,
        "anesthesia": anesthesia,
        "pool_animals": list(animals),
        "source_records": records,
        "model": model,
        "rho": None if rho is None else float(rho),
        "eta": None if eta is None else float(eta),
        "input_identity": dataset.get("input_identity"),
        "code_identity": data.code_identity(),
    }
    job["key"] = data.job_key(job)
    return job


def _selected_key(model: str, param: Any) -> tuple[str, float | None, float]:
    if model == "P":
        rho, eta = param
        return ("P", float(rho), float(eta))
    return (model, None, float(param))


def run_round(
    dataset: Mapping[str, Any],
    backend: tuple[Any, Any],
    *,
    progress: Any = None,
    cache: Any = None,
) -> dict[str, Any]:
    """Fit all inner pools, select settings, fit outer folds, and score."""
    tables = dataset["tables"]
    rows = dataset["rows"]
    an_groups = data.animal_an_groups(tables)

    pool_results: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    for index, pool in enumerate(data.two_held_out_pools(tables), start=1):
        result = _fit_pool(dataset, pool["anesthesia"], pool["pool_animals"], backend,
                           kind="inner", cache=cache)
        for held in pool["held_out"]:
            result.setdefault("validation", {})[held] = _validation_scores(
                dataset, pool["anesthesia"], held, result, backend)
        pool_results[(pool["anesthesia"], tuple(sorted(pool["pool_animals"])))] = result
        if progress is not None and index % 10 == 0:
            progress(f"inner pools {index}")

    selections: dict[str, Any] = {}
    for anesthesia, animals in an_groups.items():
        for target in animals:
            unit = tables["unit_of"][data.pool_records(tables, anesthesia, [target])[0]]
            selections[unit] = {}
            for model in data.MODELS:
                cells: dict[Any, list[float | None]] = {}
                for validation in animals:
                    if validation == target:
                        continue
                    pool_key = (anesthesia, tuple(sorted(set(animals) - {target, validation})))
                    pool_result = pool_results[pool_key]
                    scores = pool_result.get("validation", {}).get(validation, {}).get(model, {})
                    for param, value in scores.items():
                        cells.setdefault(param, []).append(value)
                selection = _select_candidate(cells, model, len(animals) - 1)
                selections[unit][model] = selection

    outer_status: dict[str, int] = {}
    nll: dict[str, np.ndarray] = {
        model: np.full(len(rows), np.nan, dtype=np.float64) for model in data.MODELS
    }
    mse: dict[str, np.ndarray] = {
        model: np.full(len(rows), np.nan, dtype=np.float64) for model in data.MODELS
    }
    coverage: dict[str, dict[float, np.ndarray]] = {
        model: {
            0.50: np.full((len(rows), len(data.PANEL_LABELS)), np.nan),
            0.90: np.full((len(rows), len(data.PANEL_LABELS)), np.nan),
        }
        for model in data.MODELS
    }
    unit_status: dict[str, Any] = {}
    background, density = backend

    for anesthesia, animals in an_groups.items():
        for target in animals:
            records = data.pool_records(tables, anesthesia, [target])
            unit = tables["unit_of"][records[0]]
            requested: list[tuple[str, float | None, float]] = []
            unit_selection = selections[unit]
            failures: dict[str, str] = {}
            outer_models = {}
            for model in data.MODELS:
                selection = unit_selection[model]
                if selection["selected"] is None:
                    failures[model] = selection["status"]
                    continue
                requested.append(_selected_key(model, selection["selected"]))
            outer_diagnostics: dict[str, Any] = {}
            selected_cache: dict[str, Any] = {}
            for key in requested:
                job = _fit_job(dataset, "outer", anesthesia,
                               [animal for animal in animals if animal != target], key)
                selected_cache[key[0]] = {
                    "model": key[0],
                    "rho": key[1],
                    "eta": key[2],
                    "cache_key": job["key"],
                    "cache_file": str(data.FitCache().path(job).relative_to(HERE)),
                    "anesthesia": anesthesia,
                    "pool_animals": job["pool_animals"],
                    "source_records": data.pool_records(
                        dataset["tables"], anesthesia, job["pool_animals"]),
                }
            if requested:
                pool_animals = [animal for animal in animals if animal != target]
                outer = _fit_pool(dataset, anesthesia, pool_animals, backend,
                                  cells=requested, kind="outer", cache=cache)
                outer_models = outer.get("models", {})
                outer_key = str(outer.get("status", "unknown"))
                outer_status[outer_key] = outer_status.get(outer_key, 0) + 1
                if outer.get("status") != "ok":
                    failures["outer"] = outer["status"]
                for key, entry in outer_models.items():
                    if entry.get("status") != "ok":
                        outer_diagnostics[key[0]] = {"status": entry.get("status")}
                        continue
                    diagnostics = entry.get("diagnostics", {})
                    outer_diagnostics[key[0]] = {
                        "rho": key[1],
                        "eta": key[2],
                        "selected_seed": diagnostics.get("selected_seed"),
                        "iterations": diagnostics.get("selected_start_iterations"),
                        "start_status": diagnostics.get("selected_start_status"),
                        "valid_start_count": diagnostics.get("valid_start_count"),
                        "mixture_weights": entry["model"].mixture_weights.tolist(),
                    }
            else:
                outer = {"nuisance_all": None}
            if outer.get("nuisance_all") is not None and requested:
                block = None
                try:
                    block = _block(dataset, records, outer["nuisance_all"], background)
                except _background_errors(background) as error:
                    failures["target_features"] = _error_cell(error)["status"]
                if block is not None and block.get("invalid_rows"):
                    failures["invalid_prefix_rows"] = str(len(block["invalid_rows"]))
                if block is not None and block.get("status") == data.STATUS_OBSERVED:
                    scores = _score_rows(
                        density, outer_models, requested,
                        block["X_b"], block["X_t"], block["Y"],
                        block["g"], block["d"],
                        target_available=block["target_available"],
                    )
                    for key, values in scores.items():
                        model = key[0]
                        indices = block["indices"]
                        if values["nll"] is not None:
                            nll[model][indices] = values["nll"]
                        if values["mse"] is not None:
                            mse[model][indices] = values["mse"]
                        if values["coverage_50"] is not None:
                            coverage[model][0.50][indices] = values["coverage_50"]
                        if values["coverage_90"] is not None:
                            coverage[model][0.90][indices] = values["coverage_90"]
                        if values["score_status"] not in (None, data.STATUS_SCORED):
                            failures[f"{model}:score"] = str(values["score_status"])
                        if values["diagnostics_status"] not in (None, "ok"):
                            failures[f"{model}:diagnostics"] = str(
                                values["diagnostics_status"])
                elif block is not None:
                    failures["target_features"] = str(block.get("status"))
            unit_status[unit] = {
                "selected": {
                    model: _selection_summary(model, unit_selection[model])["selected"]
                    for model in data.MODELS
                },
                "selected_diagnostics": outer_diagnostics,
                "selected_cache": selected_cache,
                "failures": failures,
                "rows": sum(len(dataset["rows_by_record"].get(rid, []))
                            for rid in records),
            }

    expected_keys = data.registered_row_keys(tables)
    weight_map = dataset["target_row_weight"]
    coverage_reasons: dict[tuple[str, float], str] = {}
    for unit, status in unit_status.items():
        for failure_key, reason in status.get("failures", {}).items():
            model_name = failure_key.split(":")[0]
            if model_name in data.MODELS:
                for level in (0.50, 0.90):
                    coverage_reasons.setdefault((model_name, level), str(reason))
    primary = data.paired_difference(
        rows, nll["Mt"], nll["Mb"], expected_keys=expected_keys,
        row_weight_by_record=weight_map)
    persistence = data.paired_difference(
        rows, nll["P"], nll["Mb"], expected_keys=expected_keys,
        row_weight_by_record=weight_map, require_full_support=False)
    mode_vs_persistence = data.paired_difference(
        rows, nll["Mt"], nll["P"], expected_keys=expected_keys,
        row_weight_by_record=weight_map, require_full_support=False)
    mse_contrast = data.paired_difference(
        rows, mse["Mt"], mse["Mb"], expected_keys=expected_keys,
        row_weight_by_record=weight_map)
    phases = data.phase_differences(
        rows, nll["Mt"], nll["Mb"], row_weight_by_record=weight_map)
    coverage_summary = {
        model: {
            str(level): {
                "RIMR": data.pooled_indicator(
                    rows, coverage[model][level][:, 0].tolist(),
                    expected_keys=expected_keys,
                    row_weight_by_record=weight_map,
                    unknown_reason=coverage_reasons.get(
                        (model, level), "coverage_not_constructed")),
                "RMED": data.pooled_indicator(
                    rows, coverage[model][level][:, 1].tolist(),
                    expected_keys=expected_keys,
                    row_weight_by_record=weight_map,
                    unknown_reason=coverage_reasons.get(
                        (model, level), "coverage_not_constructed")),
            }
            for level in (0.50, 0.90)
        }
        for model in data.MODELS
    }
    row_records = [
        {
            "record_id": row["record_id"],
            "animal": row["animal"],
            "unit": row["unit"],
            "target": int(row["target"]),
            "phase": int(row["phase"]),
            "nll_Mb": float(nll["Mb"][index]) if math.isfinite(nll["Mb"][index]) else None,
            "nll_Mt": float(nll["Mt"][index]) if math.isfinite(nll["Mt"][index]) else None,
            "nll_P": float(nll["P"][index]) if math.isfinite(nll["P"][index]) else None,
            "mse_Mb": float(mse["Mb"][index]) if math.isfinite(mse["Mb"][index]) else None,
            "mse_Mt": float(mse["Mt"][index]) if math.isfinite(mse["Mt"][index]) else None,
            "mse_P": float(mse["P"][index]) if math.isfinite(mse["P"][index]) else None,
        }
        for index, row in enumerate(rows)
    ]
    scored_rows = {
        model: int(np.isfinite(nll[model]).sum()) for model in data.MODELS
    }
    return {
        "schema": "toyoshima_mode_transition_round_results_v1",
        "status": ("primary_defined" if primary["status"] == "defined"
                   else "primary_unavailable_full_support"),
        "input_identity": dataset["input_identity"],
        "protocol_sha256": dataset["design"]["protocol_sha256"],
        "design_sha256": dataset["design"]["design_sha256"],
        "freeze_manifest_sha256": dataset["design"].get("freeze_manifest_sha256"),
        "support": {
            "rows": len(rows),
            "expected_rows": len(expected_keys),
            "scored_rows": scored_rows,
            "units": len(selections),
            "animals": len({row["animal"] for row in rows}),
        },
        "primary": {"delta_mode": primary},
        "secondary": {
            "delta_persistence": persistence,
            "delta_mode_vs_persistence": mode_vs_persistence,
            "delta_MSE2": mse_contrast,
        },
        "phases": phases,
        "coverage": coverage_summary,
        "record_ledger": data.record_ledger(tables, dataset["rows_by_record"]),
        "selected_models": [
            dict(entry, unit=unit)
            for unit, status in unit_status.items()
            for entry in status.get("selected_cache", {}).values()
        ],
        "linked_receipts": {
            name: {
                "path": str((RECEIPTS / f"{name}.json").relative_to(HERE)),
                "sha256": (data.sha256_file(RECEIPTS / f"{name}.json")
                           if (RECEIPTS / f"{name}.json").is_file() else None),
            }
            for name in ("design_verification", "input_receipt",
                         "extraction_receipt", "fit_plan")
        },
        "fit_diagnostics": {
            "inner_pools": len(pool_results),
            "inner_pool_status": _status_counts(
                pool_result["status"] for pool_result in pool_results.values()),
            "inner_cell_status": _status_counts(
                entry["status"]
                for pool_result in pool_results.values()
                for entry in pool_result.get("models", {}).values()
            ),
            "outer_pool_status": dict(outer_status),
            "cache_root": str((CACHE / "fits").relative_to(HERE)),
        },
        "selections": {
            unit: {
                model: _selection_summary(model, selection)
                for model, selection in unit_selection.items()
            }
            for unit, unit_selection in selections.items()
        },
        "unit_status": unit_status,
        "row_scores": row_records,
        "not_performed": [
            "p-values", "confidence intervals", "bootstrap", "permutation inference",
            "equivalence test", "effect-size threshold", "global scientific pass",
            "scientific all-animal/all-stratum veto", "median/majority veto",
        ],
        "notes": [
            "NLL_2 = -log q(Y|X)/2 in raw joint RIMR/RMED window-mean coordinates.",
            "Primary full-support mean is unavailable if any registered row pair is missing.",
            "Available-paired secondary means never replace or shrink the primary.",
            "Finite extreme row scores are retained; no clipping or trimming.",
            "Row status 'observed' only means the input prefix/target window is available; "
            "'scored' is reserved for a successful density log score.",
            "Cache identity includes whole-file input checksums strictly as invalidation "
            "tokens; they never enter features, RNG streams, fitting or selection.",
        ],
    }


def cmd_fit(args: argparse.Namespace) -> dict[str, Any]:
    if not args.gate1:
        raise data.PipelineError(GATE_CLOSED)
    started = time.perf_counter()
    backend = _backend_modules()
    dataset = load_dataset()
    results = run_round(
        dataset, backend,
        progress=lambda message: print(message, file=sys.stderr, flush=True),
        cache=data.FitCache(),
    )
    sha = data.write_create_only(HERE / "results.json", results, overwrite=args.overwrite)
    selected = {
        key: {model: entry["selected"] for model, entry in value.items()}
        for key, value in results["selections"].items()
    }
    receipt = {
        "schema": "toyoshima_mode_transition_round_fit_receipt_v1",
        "status": results["status"],
        "gate1": True,
        "argv": list(sys.argv if args is not None else []),
        "started_utc": _utc_now(),
        "runtime_seconds": time.perf_counter() - started,
        "input_identity": results["input_identity"],
        "protocol_sha256": results["protocol_sha256"],
        "results_sha256": sha,
        "support": results["support"],
        "selected_counts": {
            model: {
                "selected": sum(1 for entry in selected.values()
                                if entry.get(model) is not None),
                "units": len(selected),
            }
            for model in data.MODELS
        },
        "threads": {key: os.environ.get(key) for key in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS")},
        "no_inference": True,
    }
    data.write_create_only(RECEIPTS / "fit_receipt.json", receipt, overwrite=args.overwrite)
    return {
        "stage": "fit",
        "artifact": "results.json",
        "artifact_sha256": sha,
        "status": results["status"],
        "support": results["support"],
        "runtime_seconds": receipt["runtime_seconds"],
    }


COMMANDS = {
    "design": cmd_design,
    "inputs": cmd_inputs,
    "extract": cmd_extract,
    "jobs": cmd_jobs,
    "fit": cmd_fit,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Toyoshima mode-transition density round CLI (stage A)")
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--overwrite", action="store_true",
                        help="replace this round's own artifacts")
    parser.add_argument("--gate1", action="store_true",
                        help="acknowledge the Parent's Oracle gate 1; required for fit")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    started_utc = _utc_now()
    try:
        summary = COMMANDS[args.command](args)
    except data.PipelineError as exc:
        print(json.dumps({
            "command": args.command,
            "status": "error",
            "error": str(exc),
            "started_utc": started_utc,
            "runtime_seconds": time.perf_counter() - started,
        }, indent=2, ensure_ascii=False))
        return 2
    summary = dict(summary)
    summary["command"] = args.command
    summary["started_utc"] = started_utc
    summary["exit_status"] = 0
    print(json.dumps(summary, indent=2, sort_keys=True, default=str, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
