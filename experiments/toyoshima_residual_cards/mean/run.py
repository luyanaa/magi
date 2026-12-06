"""H_mean orchestration: fixed full-P baseline, source-OOF residual stack and
the two fixed-lambda ridge arms.

Nothing here selects a lambda, a P family, a rho grid or a model by held-target
performance.  The outer baseline is the prior round's exact selected full-P
model, loaded through its recomputed pure-fit key; the correction is fitted on
strictly out-of-animal P residuals produced by ``Ppolicy(S - a)``.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

sys.dont_write_bytecode = True

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from experiments.toyoshima_residual_cards import baseline
from experiments.toyoshima_residual_cards.mean import model as ridge

HERE = Path(__file__).resolve().parent
ROOT = baseline.ROOT
DESIGN_MANIFEST = baseline.HERE / "freeze_manifest.json"
MEAN_PROTOCOL = HERE / "protocol.json"
MEAN_CARD = HERE / "EXPERIMENT_CARD.zh-CN.md"
RESULTS_PATH = HERE / "results_mean.json"
SELECTION_PATH = HERE / "selection_mean.json"

LAMBDA = ridge.LAMBDA
ARMS = ("B", "Bd")
EXPECTED_ERRORS = (
    baseline.BaselineError,
    ridge.RidgeError,
    baseline.old_density.DensityError,
    baseline.old_background.BackgroundError,
    np.linalg.LinAlgError,
    FloatingPointError,
)


class MeanError(RuntimeError):
    """A card-contract violation with a machine-readable status."""

    def __init__(self, message: str, *, status: str, context: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.status = str(status)
        self.context = dict(context or {})


# ---------------------------------------------------------------------------
# Frozen design and prior-result verification
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return baseline.old_data.sha256_file(Path(path))


def design_fingerprints() -> dict[str, Any]:
    """Verify the frozen H_mean design files against the frozen manifest."""
    manifest = baseline.old_data.read_json(DESIGN_MANIFEST)
    recorded = {str(entry["path"]): str(entry["sha256"])
                for entry in manifest["design_files"]}
    actual: dict[str, str] = {}
    problems: list[str] = []
    for path in (MEAN_PROTOCOL, MEAN_CARD):
        relative = str(Path(path).resolve().relative_to(ROOT))
        expected = recorded.get(relative)
        found = _sha256(Path(path))
        actual[relative] = found
        if expected != found:
            problems.append(relative)
    if problems:
        raise MeanError(
            "frozen H_mean design fingerprint mismatch",
            status="design_fingerprint_mismatch",
            context={"files": problems, "recorded": recorded, "actual": actual},
        )
    return {
        "manifest_path": str(DESIGN_MANIFEST),
        "manifest_sha256": _sha256(DESIGN_MANIFEST),
        "protocol_path": str(MEAN_PROTOCOL),
        "protocol_sha256": actual[str(MEAN_PROTOCOL.resolve().relative_to(ROOT))],
        "card_path": str(MEAN_CARD),
        "card_sha256": actual[str(MEAN_CARD.resolve().relative_to(ROOT))],
        "design_files": recorded,
    }


def prior_results(fingerprints: Mapping[str, Any]) -> dict[str, Any]:
    """Load the prior round's results after checking every frozen pin."""
    manifest = baseline.old_data.read_json(DESIGN_MANIFEST)
    parent = manifest["parent_source"]
    path = ROOT / str(parent["prior_results_path"])
    actual = _sha256(path)
    if actual != str(parent["prior_results_sha256"]):
        raise MeanError(
            "prior results file changed", status="prior_results_mismatch",
            context={"path": str(path), "expected": parent["prior_results_sha256"],
                     "actual": actual})
    results = baseline.old_data.read_json(path)
    if results.get("protocol_sha256") != str(parent["prior_protocol_sha256"]):
        raise MeanError("prior results protocol pin mismatch",
                        status="prior_results_mismatch")
    if results.get("input_identity") != baseline.PURE_INPUT_IDENTITY:
        raise MeanError("prior results input identity mismatch",
                        status="prior_results_mismatch")
    for name, expected in dict(parent["prior_code_sha256"]).items():
        if baseline.PURE_CODE_IDENTITY.get(f"{name}.py") != str(expected):
            raise MeanError("prior code pin disagrees with the shared layer",
                            status="prior_results_mismatch",
                            context={"module": name})
    return {"results": results, "path": str(path), "sha256": actual}


# ---------------------------------------------------------------------------
# Outer full-P baseline (old selected model, verified identity)
# ---------------------------------------------------------------------------


def load_outer_baseline(
    dataset: Mapping[str, Any],
    anesthesia: str,
    target_animal: str,
    prior: Mapping[str, Any],
) -> dict[str, Any]:
    """Load and identity-verify the prior selected full-P model for one unit.

    No G moment fit and no prediction happens here, so this is also the
    read-only audit entry point.
    """
    tables = dataset["tables"]
    unit = f"{target_animal}|{anesthesia}"
    entries = [
        entry for entry in prior["results"]["selected_models"]
        if str(entry.get("unit")) == unit and entry.get("model") == "P"
    ]
    if len(entries) != 1:
        raise MeanError(
            "prior selected P model is missing or duplicated",
            status="prior_selected_model_missing",
            context={"unit": unit, "entries": len(entries)},
        )
    entry = entries[0]
    universe = baseline.an_universe(tables, anesthesia)
    source = tuple(animal for animal in universe if animal != target_animal)
    canonical = baseline.canonical_animals(tables, anesthesia, source)
    if sorted(map(str, entry.get("pool_animals") or [])) != sorted(canonical):
        raise MeanError(
            "prior selected model pool disagrees with the outer source set",
            status="prior_selected_model_mismatch",
            context={"unit": unit, "recorded": entry.get("pool_animals"),
                     "expected": list(canonical)},
        )
    records = baseline.old_data.pool_records(tables, str(anesthesia), list(canonical))
    if [str(item) for item in entry.get("source_records") or []] != records:
        raise MeanError(
            "prior selected model source records disagree",
            status="prior_selected_model_mismatch",
            context={"unit": unit},
        )
    rho = float(entry["rho"])
    eta = float(entry["eta"])
    job = baseline.pool_job(dataset, anesthesia, canonical, ("P", rho, eta))
    if str(entry.get("cache_key")) != job["key"]:
        raise MeanError(
            "recomputed pure-fit key disagrees with the prior selected model",
            status="prior_selected_model_mismatch",
            context={"unit": unit, "recorded": entry.get("cache_key"),
                     "recomputed": job["key"]},
        )
    expected_relative = (f"cache/fits/AN{anesthesia}/{job['key'][:2]}"
                         f"/{job['key']}.json")
    if str(entry.get("cache_file")) != expected_relative:
        raise MeanError(
            "prior cache file path disagrees with the recomputed key",
            status="prior_selected_model_mismatch",
            context={"unit": unit, "recorded": entry.get("cache_file"),
                     "expected": expected_relative},
        )
    payload_path = (baseline.LEGACY_ROOT / f"AN{anesthesia}" / job["key"][:2]
                    / f"{job['key']}.json")
    if not payload_path.is_file():
        raise MeanError("prior selected model cache file is absent",
                        status="prior_selected_model_missing",
                        context={"unit": unit, "path": str(payload_path)})
    payload = baseline.old_data.read_json(payload_path)
    problems: list[str] = []
    if payload.get("key") != job["key"]:
        problems.append("key")
    if str(payload.get("anesthesia")) != str(anesthesia):
        problems.append("anesthesia")
    if payload.get("rho") != rho or payload.get("eta") != eta:
        problems.append("cell")
    if payload.get("input_identity") != job["input_identity"]:
        problems.append("input_identity")
    if dict(payload.get("code_identity") or {}) != dict(job["code_identity"]):
        problems.append("code_identity")
    if [str(item) for item in payload.get("source_records") or []] != records:
        problems.append("source_records")
    if payload.get("schema") != baseline.CompositeCache.LEGACY_SCHEMA:
        problems.append("schema")
    if problems:
        raise MeanError(
            "prior selected model payload identity mismatch",
            status="prior_selected_model_mismatch",
            context={"unit": unit, "problems": problems},
        )
    params = payload.get("model")
    if not isinstance(params, Mapping):
        raise MeanError("prior selected model payload has no parameters",
                        status="prior_selected_model_mismatch",
                        context={"unit": unit})
    fitted = baseline.old_density.ConditionalGMM.from_json_dict(params)
    identity = hashlib.sha256(json.dumps({
        "unit": unit,
        "job_key": job["key"],
        "source_records": records,
        "rho": rho,
        "eta": eta,
        "model_sha256": hashlib.sha256(
            json.dumps(params, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {
        "unit": unit,
        "anesthesia": str(anesthesia),
        "target_animal": str(target_animal),
        "source_animals": list(canonical),
        "source_records": records,
        "rho": rho,
        "eta": eta,
        "job_key": job["key"],
        "cache_file": expected_relative,
        "model": fitted,
        "model_params": params,
        "identity": identity,
    }


def outer_baseline(
    dataset: Mapping[str, Any],
    anesthesia: str,
    target_animal: str,
    prior: Mapping[str, Any],
) -> dict[str, Any]:
    """Verified prior selected full-P model plus the G moments of its source set."""
    loaded = load_outer_baseline(dataset, anesthesia, target_animal, prior)
    nuisance, source_weights = baseline.old_runner._fit_nuisance(
        baseline.old_background, dataset, loaded["source_records"])
    loaded["nuisance"] = nuisance
    loaded["source_weight_sum"] = float(source_weights["sum_transition_weight"])
    return loaded


def verify_prior_baselines(dataset: Mapping[str, Any]) -> dict[str, Any]:
    """Read-only identity audit of every prior selected outer P model."""
    fingerprints = design_fingerprints()
    prior = prior_results(fingerprints)
    groups = baseline.old_data.animal_an_groups(dataset["tables"])
    units: dict[str, Any] = {}
    for anesthesia, animals in sorted(groups.items()):
        for target in animals:
            unit = f"{target}|{anesthesia}"
            try:
                loaded = load_outer_baseline(dataset, anesthesia, target, prior)
            except MeanError as error:
                units[unit] = {"status": "failed", "reason": error.status,
                               "context": error.context}
                continue
            units[unit] = {
                "status": "verified",
                "job_key": loaded["job_key"],
                "cache_file": loaded["cache_file"],
                "rho": loaded["rho"],
                "eta": loaded["eta"],
                "source_records": loaded["source_records"],
                "identity": loaded["identity"],
                "model_parameter_keys": sorted(loaded["model_params"]),
            }
    verified = sum(1 for entry in units.values() if entry["status"] == "verified")
    return {
        "schema": "toyoshima_residual_cards_mean_baseline_verification_v1",
        "prior_results": {"path": prior["path"], "sha256": prior["sha256"]},
        "units": units,
        "verified_units": verified,
        "unit_count": len(units),
        "status": "verified" if verified == len(units) else "failed",
    }


# ---------------------------------------------------------------------------
# Source out-of-fold residual stack
# ---------------------------------------------------------------------------


class PolicyMemo:
    """Per-run memo of ``Ppolicy(Q)`` keyed only by the exact source identity."""

    def __init__(self, dataset: Mapping[str, Any], cache: Any = None):
        self.dataset = dataset
        self.cache = cache
        self.items: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}

    def get(self, anesthesia: str, animals: Iterable[str]) -> dict[str, Any]:
        canonical = baseline.canonical_animals(
            self.dataset["tables"], anesthesia, list(animals))
        key = (str(anesthesia), canonical)
        if key not in self.items:
            self.items[key] = baseline.select(
                self.dataset, anesthesia, canonical, self.cache)
        return self.items[key]


def _row_weights_for(entry: Mapping[str, Any], dataset: Mapping[str, Any],
                     source_animals: Sequence[str]) -> np.ndarray:
    """Fixed source row weight ``1/(D_s R_a T_r)`` for the animal's own rows.

    ``D_s`` is the correction-training source size ``|S|`` (not the donor count
    of the P policy that predicts this animal), ``R_a`` the animal's record
    count and ``T_r`` the record's target count.  Each source animal therefore
    carries raw mass ``1/|S|`` and the raw stack sums to 1.
    """
    rows = dataset["rows"]
    counts = dataset["tables"]["transition_counts"]
    donors = len(source_animals)
    if donors <= 0:
        raise MeanError("correction source set is empty",
                        status="empty_source_set")
    records_of_animal = len(entry["record_ids"])
    if records_of_animal <= 0:
        raise MeanError("predicted animal has no record",
                        status="empty_source_set",
                        context={"animal": entry.get("animal")})
    return np.array([
        1.0 / (donors * records_of_animal
               * int(counts[str(rows[int(index)]["record_id"])]))
        for index in entry["indices"]
    ], dtype=np.float64)


def build_stack(
    dataset: Mapping[str, Any],
    anesthesia: str,
    target_animal: str,
    memo: PolicyMemo,
) -> dict[str, Any]:
    """Build the source-OOF residual stack for one outer target."""
    tables = dataset["tables"]
    universe = baseline.an_universe(tables, anesthesia)
    source = tuple(animal for animal in universe if animal != target_animal)
    parts: list[dict[str, np.ndarray]] = []
    animals: dict[str, Any] = {}
    reasons: list[dict[str, Any]] = []
    for animal in source:
        policy_pool = tuple(item for item in source if item != animal)
        policy = memo.get(anesthesia, policy_pool)
        if policy["status"] != "ok":
            reasons.append({
                "animal": animal,
                "stage": "baseline_policy",
                "status": str(policy["status"]),
                "policy_identity": policy["policy_identity"],
                "errors": list(policy["errors"]),
            })
            continue
        try:
            entry = baseline.predict_rows(dataset, anesthesia, animal, policy)
        except EXPECTED_ERRORS as error:
            reasons.append({
                "animal": animal,
                "stage": "forecast",
                "status": str(getattr(error, "status", type(error).__name__)),
                "context": dict(getattr(error, "context", {}) or {}),
                "policy_identity": policy["policy_identity"],
            })
            continue
        problem = baseline.row_support_problem(entry)
        if problem is not None:
            reasons.append({
                "animal": animal,
                "stage": "source_rows",
                "policy_identity": policy["policy_identity"],
                **problem,
            })
            continue
        row_weights = _row_weights_for(entry, dataset, source)
        parts.append({
            "indices": entry["indices"],
            "X_b": entry["X_b"],
            "X_t": np.concatenate(
                [np.asarray(entry["X_b"], dtype=np.float64),
                 np.asarray(entry["d"], dtype=np.float64)], axis=1),
            "Y": entry["Y"],
            "full_mean": entry["full_mean"],
            "weights": row_weights,
        })
        animals[animal] = {
            "rows": int(entry["indices"].size),
            "weight_sum": float(row_weights.sum()),
            "weight_per_row": float(row_weights[0]) if row_weights.size else None,
            "policy_identity": policy["policy_identity"],
            "refit_key": (policy["refit_job"] or {}).get("key"),
            "selected": {"rho": float(policy["selected"][0]),
                         "eta": float(policy["selected"][1])},
            "baseline_rows": int(entry["required_rows"]),
        }
    if reasons:
        return {"status": "unavailable", "reasons": reasons, "animals": animals}
    merged = {name: np.concatenate([part[name] for part in parts], axis=0)
              for name in ("indices", "X_b", "X_t", "Y", "full_mean", "weights")}
    raw_total = float(merged["weights"].sum())
    if not math.isfinite(raw_total) or raw_total <= 0.0:
        raise MeanError("source stack weights are invalid",
                        status="source_weight_failure")
    # The frozen recipe normalizes the donor/record/window weights to sum 1;
    # before this step every donor animal carries the same 1/D_s mass.
    merged["weights"] = merged["weights"] / raw_total
    merged["u"] = merged["Y"] - merged["full_mean"]
    per_animal_totals = _animal_weight_totals(
        merged["indices"], merged["weights"], dataset)
    identity = hashlib.sha256(json.dumps(
        {"anesthesia": str(anesthesia), "target": str(target_animal),
         "animals": {animal: entry["policy_identity"] for animal, entry in animals.items()}},
        sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {
        "status": "ok",
        "animals": animals,
        "X_b": merged["X_b"],
        "X_t": merged["X_t"],
        "Y": merged["Y"],
        "full_mean": merged["full_mean"],
        "u": merged["u"],
        "weights": merged["weights"],
        "weight_sum": float(merged["weights"].sum()),
        "unnormalized_weight_sum": raw_total,
        "rows": int(merged["indices"].size),
        "per_animal_weight_totals": per_animal_totals,
        "identity": identity,
    }


def _animal_weight_totals(
    indices: np.ndarray,
    weights: np.ndarray,
    dataset: Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    rows = dataset["rows"]
    totals: dict[str, dict[str, float]] = {}
    for position, index in enumerate(indices):
        animal = str(rows[int(index)]["animal"])
        bucket = totals.setdefault(animal, {"weight": 0.0, "rows": 0.0})
        bucket["weight"] += float(weights[position])
        bucket["rows"] += 1.0
    return totals


# ---------------------------------------------------------------------------
# One unit: baseline + stack + both ridge arms + paired scores
# ---------------------------------------------------------------------------


def _unit_row_indices(dataset: Mapping[str, Any], anesthesia: str,
                      target_animal: str) -> list[int]:
    tables = dataset["tables"]
    records = baseline.old_data.pool_records(
        tables, str(anesthesia), [target_animal])
    indices: list[int] = []
    for record in records:
        indices.extend(dataset["rows_by_record"].get(record, []))
    return indices


def _json_coordinates(values: Any) -> list[float | None]:
    """JSON-safe coordinate list: only non-finite entries become ``None``.

    Used at the result boundary for a registered label that is unavailable by
    construction; nothing else is sanitised and a finite extreme value stays.
    """
    return [None if not math.isfinite(float(value)) else float(value)
            for value in np.asarray(values, dtype=np.float64)]


def _weighted_mean(values: Sequence[float], weights: np.ndarray) -> float | None:
    if not values or weights.size != len(values):
        return None
    total = float(weights.sum())
    if total <= 0.0 or not math.isfinite(total):
        return None
    return float(math.fsum(float(value) * float(weight)
                          for value, weight in zip(values, weights)) / total)


def compute_unit(
    dataset: Mapping[str, Any],
    anesthesia: str,
    target_animal: str,
    prior: Mapping[str, Any],
    memo: PolicyMemo,
    baseline_provider: Any = None,
    fitter: Any = None,
) -> dict[str, Any]:
    """Baseline mean, source-OOF stack, both ridge arms and paired row scores.

    The original full-P mean and its scores are produced before the correction
    stack, so a correction failure never removes a legitimate baseline point
    prediction.  Each arm is fitted independently; ``fitter`` defaults to the
    frozen ridge fitter and exists only so a test can force a genuine numeric
    failure of one arm.
    """
    fit_arm = fitter if fitter is not None else ridge.fit_weighted_ridge
    provider = baseline_provider if baseline_provider is not None else outer_baseline
    # Only the anchor/provider boundary may turn a classified MeanError
    # into a unit failure; every other MeanError is an internal
    # invariant that must stop the run.
    anchor_errors = (MeanError,) + EXPECTED_ERRORS
    unit = f"{target_animal}|{anesthesia}"
    record: dict[str, Any] = {
        "unit": unit,
        "anesthesia": str(anesthesia),
        "target_animal": str(target_animal),
        "status": "unavailable",
        "reasons": [],
        "rows": [],
        "baseline": None,
        "stack": None,
        "ridge": {},
        "mse": {},
        "model_status": {"P": "missing", "B": "missing", "Bd": "missing"},
    }
    # Registered rows exist before any baseline work, so an unavailable unit
    # still reports every slot with its weight and a typed reason.
    rows = dataset["rows"]
    row_by_index: dict[int, dict[str, Any]] = {}
    for index in _unit_row_indices(dataset, anesthesia, target_animal):
        row_by_index[int(index)] = {
            "index": int(index),
            "record_id": str(rows[index]["record_id"]),
            "animal": str(rows[index]["animal"]),
            "unit": unit,
            "target": int(rows[index]["target"]),
            "Y": _json_coordinates(rows[index]["Y"]),
            "status": "pending",
            "weight": float(dataset["target_row_weight"][str(rows[index]["record_id"])]),
            "m_P": None,
            "m_B": None,
            "m_Bd": None,
            "mse_P": None,
            "mse_B": None,
            "mse_Bd": None,
            "source_policy_identity_sha256": None,
        }
    record["rows"] = [row_by_index[index] for index in sorted(row_by_index)]

    try:
        base = provider(dataset, anesthesia, target_animal, prior)
    except anchor_errors as error:
        status = str(getattr(error, "status", type(error).__name__))
        record["reasons"].append({"stage": "outer_baseline", "status": status,
                                  "context": dict(getattr(error, "context", {}) or {})})
        for row in record["rows"]:
            row["status"] = f"unavailable_{status}"
        record["status"] = f"unavailable_{status}"
        return record
    record["baseline"] = {
        "rho": base["rho"], "eta": base["eta"], "job_key": base["job_key"],
        "cache_file": base["cache_file"], "source_records": base["source_records"],
        "source_animals": base["source_animals"], "identity": base["identity"],
        "source_weight_sum": base["source_weight_sum"],
        "model": base["model_params"],
    }
    block = baseline.old_runner._block(
        dataset, baseline.old_data.pool_records(
            dataset["tables"], str(anesthesia), [target_animal]),
        base["nuisance"], baseline.old_background)
    if block.get("status") != baseline.old_data.STATUS_OBSERVED:
        reason = str(block.get("status"))
        for row in record["rows"]:
            row["status"] = reason
        record["reasons"].append({
            "stage": "target_block", "status": reason,
            "invalid_rows": len(block.get("invalid_rows") or []),
        })
        record["status"] = f"unavailable_{reason}"
        return record
    if block.get("invalid_rows"):
        invalid = {int(item["index"]): str(item["reason"])
                   for item in block["invalid_rows"]}
        for index, reason in invalid.items():
            if index in row_by_index:
                row_by_index[index]["status"] = reason
        record["reasons"].append({
            "stage": "target_rows", "status": "invalid_prefixes",
            "invalid_rows": len(invalid), "blocked_rows": sorted(invalid),
        })
    available = np.asarray(block["target_available"], dtype=bool)
    unavailable = int((~available).sum())
    if unavailable:
        for position, index in enumerate(block["indices"]):
            if not available[position]:
                row_by_index[int(index)]["status"] = "target_label_unavailable"
        record["reasons"].append({
            "stage": "target_rows", "status": "target_label_unavailable",
            "unavailable_labels": unavailable,
        })

    X_b = np.asarray(block["X_b"], dtype=np.float64)
    Y = np.asarray(block["Y"], dtype=np.float64)
    d = np.asarray(block["d"], dtype=np.float64)
    g = np.asarray(block["g"], dtype=np.float64)
    X_t = np.concatenate([X_b, d], axis=1)
    shift = g + base["rho"] * d
    try:
        m_P = np.asarray(base["model"].conditional(X_b, shift=shift).mean,
                         dtype=np.float64)
        if not np.isfinite(m_P).all():
            raise ridge.RidgeError("non-finite full-P mean",
                                   status="nonfinite_baseline_mean")
    except EXPECTED_ERRORS as error:
        status = str(getattr(error, "status", type(error).__name__))
        record["reasons"].append({
            "stage": "baseline_mean", "status": status,
            "context": dict(getattr(error, "context", {}) or {}),
        })
        for row in record["rows"]:
            if row["status"] == "pending":
                row["status"] = "baseline_mean_unavailable"
        record["status"] = f"unavailable_{status}"
        return record
    record["model_status"]["P"] = "ok"

    mse: dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore"):
        mse["P"] = 0.5 * np.sum((Y - m_P) ** 2, axis=1)
    for position, index in enumerate(block["indices"]):
        row = row_by_index[int(index)]
        row["m_P"] = [float(value) for value in m_P[position]]
        if available[position] and math.isfinite(float(mse["P"][position])):
            row["mse_P"] = float(mse["P"][position])
        elif available[position]:
            row["score_reason"] = "nonfinite_mse_P"

    try:
        stack = build_stack(dataset, anesthesia, target_animal, memo)
    except EXPECTED_ERRORS as error:
        status = str(getattr(error, "status", type(error).__name__))
        record["reasons"].append({
            "stage": "source_stack", "status": status,
            "context": dict(getattr(error, "context", {}) or {}),
        })
        for row in record["rows"]:
            if row["status"] == "pending":
                row["status"] = "scored_partial"
        record["status"] = "partial_scoring" if any(
            row["mse_P"] is not None for row in record["rows"]) else "unavailable_source_stack"
        _finalise_unit(record, fit_b_arms=False)
        return record
    record["stack"] = {
        "status": stack["status"],
        "animals": stack.get("animals", {}),
        "rows": int(stack.get("rows", 0) or 0),
        "weight_sum": float(stack.get("weight_sum", 0.0) or 0.0),
        "unnormalized_weight_sum": float(stack.get("unnormalized_weight_sum", 0.0) or 0.0),
        "per_animal_weight_totals": stack.get("per_animal_weight_totals", {}),
        "identity": stack.get("identity"),
        "reasons": stack.get("reasons", []),
    }
    if stack["status"] != "ok":
        record["reasons"].extend(stack.get("reasons", []))
        for row in record["rows"]:
            if row["status"] == "pending":
                row["status"] = "scored_partial"
        record["status"] = "partial_scoring" if any(
            row["mse_P"] is not None for row in record["rows"]) else "unavailable_source_stack"
        _finalise_unit(record, fit_b_arms=False)
        return record

    predictions: dict[str, np.ndarray] = {}
    for arm, stack_key, features in (("B", "X_b", X_b), ("Bd", "X_t", X_t)):
        try:
            fitted = fit_arm(stack[stack_key], stack["u"], stack["weights"], LAMBDA)
            correction = np.asarray(fitted.predict_raw(features), dtype=np.float64)
            if not np.isfinite(correction).all():
                raise ridge.RidgeError("non-finite ridge correction",
                                       status="nonfinite_correction",
                                       context={"arm": arm})
            predictions[arm] = m_P + correction
            record["ridge"][arm] = fitted.to_json_dict()
            record["model_status"][arm] = "ok"
        except EXPECTED_ERRORS as error:
            status = str(getattr(error, "status", type(error).__name__))
            record["reasons"].append({
                "stage": "ridge", "arm": arm, "status": status,
                "context": dict(getattr(error, "context", {}) or {}),
            })
            record["model_status"][arm] = status

    arm_mse: dict[str, np.ndarray] = {}
    for arm in ("B", "Bd"):
        if arm in predictions:
            with np.errstate(invalid="ignore"):
                arm_mse[arm] = 0.5 * np.sum((Y - predictions[arm]) ** 2, axis=1)
    for position, index in enumerate(block["indices"]):
        row = row_by_index[int(index)]
        for arm in ("B", "Bd"):
            if arm in predictions:
                row[f"m_{arm}"] = [float(value) for value in predictions[arm][position]]
            if arm in arm_mse and available[position]:
                value = float(arm_mse[arm][position])
                if math.isfinite(value):
                    row[f"mse_{arm}"] = value
                else:
                    row["score_reason"] = f"nonfinite_mse_{arm}"
        row["source_policy_identity_sha256"] = stack["identity"]
        if not available[position]:
            row["status"] = "target_label_unavailable"
            continue
        complete = all(row[f"mse_{name}"] is not None
                       for name in ("P", "B", "Bd"))
        row["status"] = "scored" if complete else "scored_partial"
    for row in record["rows"]:
        if row["status"] == "pending":
            row["status"] = "scored_partial"
        if row["mse_P"] is None and "score_reason" not in row:
            row["score_reason"] = "score_unavailable"
    _finalise_unit(record, fit_b_arms=True)
    return record


def _support_summary(rows: Sequence[Mapping[str, Any]],
                     field: str) -> dict[str, Any]:
    """Full-support check for one model's registered rows."""
    total = len(rows)
    valid = [row for row in rows
             if row.get(field) is not None and math.isfinite(float(row[field]))]
    return {
        "status": "full_support" if len(valid) == total else "incomplete_support",
        "required_rows": total,
        "valid_rows": len(valid),
        "missing_rows": total - len(valid),
    }


def _model_mean(rows: Sequence[Mapping[str, Any]],
                field: str) -> tuple[float | None, dict[str, Any]]:
    """Weighted mean only over the model's complete registered row set."""
    support = _support_summary(rows, field)
    if support["status"] != "full_support":
        return None, support
    weights = np.array([float(row["weight"]) for row in rows], dtype=np.float64)
    return _weighted_mean([float(row[field]) for row in rows], weights), support


def _finalise_unit(record: dict[str, Any], *, fit_b_arms: bool) -> None:
    """Per-model descriptive summaries and the descriptive unit status.

    Each model is summarised over its own complete registered row set; a partial
    score set yields ``None`` plus explicit support counts instead of a
    renormalised mean, and one model's failure never changes another model's
    summary.
    """
    rows = record["rows"]
    for model_name in ("P", "B", "Bd"):
        field = f"mse_{model_name}"
        value, support = _model_mean(rows, field)
        record["mse"][model_name] = value
        record["mse"][f"{model_name}_support"] = support
    record["mse"]["rows"] = sum(
        1 for row in rows
        if all(row[f"mse_{name}"] is not None for name in ("P", "B", "Bd")))
    record["scored_rows"] = record["mse"]["rows"]
    if not fit_b_arms:
        return
    if record["mse"]["rows"] == len(record["rows"]) and not record["reasons"]:
        record["status"] = "scored"
    elif any(record["mse"][name] is not None for name in ("P", "B", "Bd")):
        record["status"] = "partial_scoring"
    else:
        first = record["reasons"][0]["status"] if record["reasons"] else "no_scores"
        record["status"] = f"unavailable_{first}"


CONTRAST_SPECS: tuple[tuple[str, str, str], ...] = (
    ("delta_mean_vs_P", "mse_Bd", "mse_P"),
    ("delta_mean_d_vs_B", "mse_Bd", "mse_B"),
    ("delta_mean_B_vs_P", "mse_B", "mse_P"),
)


def compute_contrasts(rows: Sequence[Mapping[str, Any]],
                      row_weight: Mapping[str, float]) -> dict[str, Any]:
    """Fixed-weight paired contrasts, each checked against its own two models.

    A contrast is available only when both of its models have finite scores on
    every registered row.  A failure of one arm therefore removes only the
    contrasts that need it; the remaining contrasts keep their fixed-support
    values, and nothing is renormalised.
    """
    weights = np.array([float(row_weight[str(row["record_id"])]) for row in rows],
                       dtype=np.float64)
    total = float(math.fsum(weights.tolist()))
    weight_reason = None if abs(total - 1.0) <= 1e-12 else "target_weight_sum_mismatch"
    entries: dict[str, Any] = {}
    for name, left, right in CONTRAST_SPECS:
        missing = [
            int(row["index"]) for row in rows
            if row.get(left) is None
            or row.get(right) is None
            or not math.isfinite(float(row[left]))
            or not math.isfinite(float(row[right]))
        ]
        reasons: list[str] = []
        if missing:
            reasons.append(f"missing_or_nonfinite_{left}_or_{right}")
        if weight_reason is not None:
            reasons.append(weight_reason)
        value = None
        if not reasons:
            value = math.fsum(
                float(w) * (float(row[left]) - float(row[right]))
                for w, row in zip(weights, rows))
        entries[name] = {
            "value": value,
            "status": "available" if value is not None else "unavailable",
            "left_model": left,
            "right_model": right,
            "rows": len(rows) - len(missing),
            "missing_rows": len(missing),
            "missing_row_indices": missing,
            "reasons": reasons,
        }
    statuses = {entry["status"] for entry in entries.values()}
    if statuses == {"available"}:
        overall = "available"
    elif "available" in statuses:
        overall = "partial"
    else:
        overall = "unavailable"
    return {
        "status": overall,
        "registered_rows": len(rows),
        "weight_sum": total,
        "reasons": sorted({reason for entry in entries.values()
                           for reason in entry["reasons"]}),
        **entries,
    }


def animal_summary(rows: Sequence[Mapping[str, Any]],
                   row_weight: Mapping[str, float]) -> dict[str, Any]:
    animals: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        animals.setdefault(str(row["animal"]), []).append(row)
    summary: dict[str, Any] = {}
    for animal, items in sorted(animals.items(), key=lambda item: (len(item[0]), item[0])):
        models: dict[str, Any] = {}
        for model_name, field in (("P", "mse_P"), ("B", "mse_B"), ("Bd", "mse_Bd")):
            value, support = _model_mean(items, field)
            models[model_name] = {"mean": value, **support}
        summary[animal] = {
            "rows": len(items),
            "units": sorted({str(row["unit"]) for row in items}),
            "models": models,
        }
    return summary


def record_ledger(dataset: Mapping[str, Any],
                  rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    tables = dataset["tables"]
    supported = {str(record) for record in tables["supported"]}
    support_table = tables.get("support") or {}
    ledger: list[dict[str, Any]] = []
    for record_id in tables["cohort"]:
        support = support_table.get(record_id) or {}
        missing = [str(label) for label in (support.get("missing_labels") or [])]
        if str(record_id) in supported:
            panel_status = "present"
        elif missing:
            panel_status = "unsupported_joint_panel_missing_" + "_".join(missing)
        else:
            panel_status = "unsupported"
        record_rows = [row for row in rows if str(row["record_id"]) == str(record_id)]
        ledger.append({
            "record_id": str(record_id),
            "animal": str(tables["animals"][record_id]),
            "anesthesia": str(tables["anesthesia"][record_id]),
            "unit": str(tables["unit_of"][record_id]),
            "panel_status": panel_status,
            "expected_rows": int(tables["transition_counts"].get(record_id, 0)),
            "registered_rows": len(record_rows),
            "scored_rows": sum(1 for row in record_rows if row["status"] == "scored"),
            "target_row_weight": float(dataset["target_row_weight"].get(record_id, 0.0))
            if record_id in dataset["target_row_weight"] else None,
        })
    return ledger


def selection_artifact(dataset: Mapping[str, Any], memo: PolicyMemo) -> dict[str, Any]:
    policies: dict[str, Any] = {}
    cell_keys = [cell for cell in baseline.P_CELLS]
    for (anesthesia, animals), policy in sorted(
            memo.items.items(), key=lambda item: (item[0][0], item[0][1])):
        folds = []
        for fold in policy["folds"]:
            fit_animals = tuple(fold["fit_animals"])
            folds.append({
                "validation_animal": fold["validation_animal"],
                "fit_pool_animals": list(fit_animals),
                "fit_status": fold["fit_status"],
                "fit_rows": fold["fit_rows"],
                "fold_jobs_sha256": fold["fold_jobs_sha256"],
                "job_keys": [
                    baseline.pool_job(dataset, anesthesia, fit_animals, cell)["key"]
                    for cell in cell_keys
                ],
            })
        policies[policy["policy_identity"]] = {
            "anesthesia": str(anesthesia),
            "pool_animals": list(animals),
            "pool_kind": policy["pool_kind"],
            "status": policy["status"],
            "selection": policy["selection"],
            "refit": {
                "key": (policy["refit_job"] or {}).get("key"),
                "status": policy["refit_status"],
                "training_rows": policy["training_rows"],
            },
            "selector_code_sha256": policy["selector_code_sha256"],
            "errors": list(policy["errors"]),
            "folds": folds,
        }
    return {
        "schema": "toyoshima_residual_cards_mean_selection_v1",
        "policy_count": len(policies),
        "fold_count": sum(len(policy["folds"]) for policy in policies.values()),
        "cell_key_count": sum(len(fold["job_keys"])
                              for policy in policies.values()
                              for fold in policy["folds"]),
        "policies": policies,
    }


def run(
    dataset: Mapping[str, Any],
    cache: Any = None,
    *,
    units: Sequence[tuple[str, str]] | None = None,
    baseline_provider: Any = None,
    fitter: Any = None,
) -> dict[str, Any]:
    """Compute every requested unit and assemble the card results.

    ``fitter`` is passed through to ``compute_unit`` and exists for fault
    isolation tests; the production path always uses the frozen ridge fitter.
    """
    fingerprints = design_fingerprints()
    prior = prior_results(fingerprints)
    memo = PolicyMemo(dataset, cache)
    groups = baseline.old_data.animal_an_groups(dataset["tables"])
    wanted = None
    if units is not None:
        wanted = {(str(anesthesia), str(target)) for anesthesia, target in units}
    unit_records: dict[str, dict[str, Any]] = {}
    for anesthesia, animals in sorted(groups.items()):
        for target in animals:
            if wanted is not None and (str(anesthesia), str(target)) not in wanted:
                continue
            record = compute_unit(dataset, anesthesia, target, prior, memo,
                                  baseline_provider, fitter)
            unit_records[record["unit"]] = record

    rows_by_index: dict[int, dict[str, Any]] = {}
    for record in unit_records.values():
        for row in record["rows"]:
            rows_by_index[int(row["index"])] = row
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(dataset["rows"]):
        entry = rows_by_index.get(index)
        if entry is None:
            entry = {
                "index": int(index),
                "record_id": str(row["record_id"]),
                "animal": str(row["animal"]),
                "unit": str(row["unit"]),
                "target": int(row["target"]),
                "Y": _json_coordinates(row["Y"]),
                "status": "unit_not_computed",
                "weight": float(dataset["target_row_weight"].get(
                    str(row["record_id"]), 0.0)),
            }
        rows.append(entry)
    contrasts = compute_contrasts(rows, dataset["target_row_weight"])
    ledger = record_ledger(dataset, rows)
    animals = sorted({str(row["animal"]) for row in dataset["rows"]},
                     key=lambda value: (len(value), value))
    status_counts: dict[str, int] = {}
    for row in rows:
        status_counts[str(row["status"])] = status_counts.get(str(row["status"]), 0) + 1
    unit_status = {
        unit: {
            "status": record["status"],
            "reasons": record["reasons"],
            "rows": len(record["rows"]),
            "scored_rows": sum(1 for row in record["rows"]
                               if row["status"] == "scored"),
            "mse": record.get("mse", {}),
            "model_status": record.get("model_status", {}),
            "baseline": {key: value for key, value in (record.get("baseline") or {}).items()
                         if key != "model"},
            "stack": {key: value for key, value in (record.get("stack") or {}).items()
                      if key not in {"reasons"}},
            "ridge": record.get("ridge", {}),
        }
        for unit, record in sorted(unit_records.items())
    }
    selection = selection_artifact(dataset, memo)
    primary_available = contrasts["delta_mean_vs_P"]["status"] == "available"
    if contrasts["status"] == "available":
        results_status = "completed"
    elif primary_available:
        results_status = "partial"
    else:
        results_status = "incomplete"
    return {
        "results": {
            "schema": "toyoshima_residual_cards_mean_results_v2",
            "status": results_status,
            "lambda": LAMBDA,
            "arms": list(ARMS),
            "design": fingerprints,
            "prior_results": {"path": prior["path"], "sha256": prior["sha256"]},
            "input_identity": dataset.get("input_identity"),
            "selector_code_sha256": baseline.selector_code_sha256(),
            "counts": {
                "rows": len(rows),
                "registered_rows": len(dataset["rows"]),
                "record_slots": len(ledger),
                "supported_records": len(dataset["tables"]["supported"]),
                "animals": len(animals),
                "units": len(unit_records),
                "ridge_fits": sum(len(entry.get("ridge", {}))
                                  for entry in unit_records.values()),
            },
            "contrasts": contrasts,
            "unit_status": unit_status,
            "row_status_counts": dict(sorted(status_counts.items())),
            "animal_summary": animal_summary(rows, dataset["target_row_weight"]),
            "record_ledger": ledger,
            "rows": rows,
            "not_performed": [
                "no correction-level lambda CV",
                "no nonlinear basis, lag/embedding or alternative family",
                "no rho-grid refinement or MSE2-tuned P policy",
                "no H_shape model, four-exclusion pools or shape scoring",
                "no inference, interval, permutation or threshold",
            ],
        },
        "selection": selection,
        "cache_stats": dict(getattr(cache, "stats", {})) if cache is not None else {},
        "unit_records": unit_records,
        "memo": memo,
    }


# ---------------------------------------------------------------------------
# No-fit job plan
# ---------------------------------------------------------------------------


def plan(dataset: Mapping[str, Any], cache: Any = None) -> dict[str, Any]:
    """Enumerate every job the card would run, without fitting anything."""
    fingerprints = design_fingerprints()
    prior = prior_results(fingerprints)
    groups = baseline.old_data.animal_an_groups(dataset["tables"])
    policies: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    units: list[dict[str, Any]] = []
    for anesthesia, animals in sorted(groups.items()):
        for target in animals:
            source = tuple(animal for animal in animals if animal != target)
            entry = {
                "unit": f"{target}|{anesthesia}",
                "anesthesia": str(anesthesia),
                "target_animal": str(target),
                "source_animals": list(source),
                "source_policies": {},
                "ridge_fits": 2,
            }
            for animal in source:
                pool = tuple(item for item in source if item != animal)
                policies.setdefault((str(anesthesia), pool), {"animals": list(pool)})
                entry["source_policies"][animal] = list(pool)
            units.append(entry)
    fold_pools: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    refits: list[dict[str, Any]] = []
    for (anesthesia, pool), info in policies.items():
        for validation in info["animals"]:
            fit_pool = tuple(item for item in info["animals"] if item != validation)
            fold_pools.setdefault((anesthesia, fit_pool), {"animals": list(fit_pool)})
        refits.append({
            "anesthesia": anesthesia,
            "pool_animals": list(info["animals"]),
        })
    cells: list[dict[str, Any]] = []
    presence = {"new": 0, "legacy": 0, "missing": 0}
    for (anesthesia, pool_animals), info in sorted(fold_pools.items()):
        for cell in baseline.P_CELLS:
            job = baseline.pool_job(dataset, anesthesia, info["animals"], cell)
            state = cache.presence(job) if cache is not None else "unknown"
            presence[state] = presence.get(state, 0) + 1
            cells.append({
                "anesthesia": anesthesia,
                "pool_animals": info["animals"],
                "source_records": job["source_records"],
                "kind": job["kind"],
                "rho": job["rho"],
                "eta": job["eta"],
                "key": job["key"],
                "presence": state,
            })
    return {
        "schema": "toyoshima_residual_cards_mean_plan_v1",
        "design": {key: fingerprints[key] for key in
                   ("protocol_sha256", "card_sha256", "manifest_sha256")},
        "prior_results_sha256": prior["sha256"],
        "lambda": LAMBDA,
        "counts": {
            "units": len(units),
            "unique_source_policies": len(policies),
            "unique_fold_pools": len(fold_pools),
            "new_p_grid_cells": len(cells),
            "ridge_fits": sum(entry["ridge_fits"] for entry in units),
            "lambda_validation_cells": 0,
            "policy_refits": len(refits),
        },
        "cell_presence": presence,
        "note": (
            "Policy refit cells depend on the (rho, eta) selected inside each "
            "Ppolicy(Q) at fit time, so they cannot be enumerated before fitting; "
            "the no-fit plan covers only the 25-cell candidate grids."
        ),
        "units": units,
        "cells": cells,
        "not_performed": [
            "no fit of any kind",
            "no four-exclusion pools",
            "no correction-level lambda cells",
        ],
    }
