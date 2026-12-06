"""Gate 2 independent replay for the H_mean card.

Independence boundary (set by Main):

- this file never imports ``experiments.toyoshima_residual_cards.baseline``,
  ``...mean.run`` or ``...mean.model`` and never calls this card's prediction,
  scoring, selection or solver code;
- it may import the frozen prior experiment (``runner``/``data``/``background``)
  for input-SHA verification, feature extraction and the G operator, which is a
  retained shared base and not an independence claim about the whole stack;
- the ridge reference comes from Good's
  ``review/gate1_mean_ridge_reference.fit_reference`` (augmented least squares).

It replays: fixed row weights against the published rows, cache/pure-fit and
anchor identity, the conditional P density (joint mixture marginalised over X,
own Cholesky), every selection fold and candidate, the source-OOF residual
stack with its published weights/lineage, both reference ridge arms, all 1,176
paired scores, the three fixed-weight contrasts and the per-model full-support
summaries.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

FORBIDDEN_PREFIXES = (
    "experiments.toyoshima_residual_cards.baseline",
    "experiments.toyoshima_residual_cards.mean.model",
    "experiments.toyoshima_residual_cards.mean.run",
)
NEW_SCHEMA = "toyoshima_residual_cards_fit_cache_v1"
LEGACY_SCHEMA = "toyoshima_mode_transition_round_fit_cache_v1"
LAMBDA = 0.1
TOLERANCES = {
    "row_weight": 1e-15,
    "rows_field": 0.0,
    "selection_score": 1e-9,
    "conditional_mean": 1e-9,
    "mse2": 1e-9,
    "contrast": 1e-10,
    "ridge_coefficient": 1e-9,
    "ridge_scaler": 1e-12,
    "summary_mean": 1e-9,
    "stack_weight": 1e-12,
    "lambda": 0.0,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _guard_imports() -> None:
    bad = [name for name in sys.modules
           if any(name == prefix or name.startswith(prefix + ".")
                  for prefix in FORBIDDEN_PREFIXES)]
    if bad:
        raise SystemExit("forbidden producer import: " + ", ".join(sorted(bad)))


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
    peak = np.max(values, axis=axis, keepdims=True)
    total = peak + np.log(np.sum(np.exp(values - peak), axis=axis, keepdims=True))
    return np.squeeze(total, axis=axis)


def _gaussian_logpdf(x: np.ndarray, mean: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Gaussian log density with one mean vector shared by every row."""
    x = np.asarray(x, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    return _gaussian_logpdf_rows(x, np.broadcast_to(mean, x.shape), covariance)


def _gaussian_logpdf_rows(x: np.ndarray, means: np.ndarray,
                          covariance: np.ndarray) -> np.ndarray:
    """Gaussian log density with one mean vector per row."""
    x = np.asarray(x, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    covariance = np.asarray(covariance, dtype=np.float64)
    if means.shape != x.shape:
        raise SystemExit("row-wise Gaussian means disagree with the data shape")
    dimension = x.shape[1]
    cholesky = np.linalg.cholesky(covariance)
    diff = x - means
    solved = np.linalg.solve(cholesky, diff.T).T
    log_det = 2.0 * float(np.sum(np.log(np.diag(cholesky))))
    return -0.5 * (dimension * math.log(2.0 * math.pi) + log_det
                   + np.sum(solved * solved, axis=1))


def _model_parts(payload: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Read the frozen serialized joint-GMM parameters (truth schema)."""
    params = payload["model"]
    if not isinstance(params, Mapping):
        raise SystemExit("cache payload has no model parameters")
    return {
        "mixture_weights": np.asarray(params["mixture_weights"], dtype=np.float64),
        "joint_means": np.asarray(params["standardized_joint_means"], dtype=np.float64),
        "joint_covariances": np.asarray(
            params["standardized_joint_covariances"], dtype=np.float64),
        "input_mean": np.asarray(params["input_scaler"]["mean"], dtype=np.float64),
        "input_scale": np.asarray(params["input_scaler"]["scale"], dtype=np.float64),
        "output_mean": np.asarray(params["output_scaler"]["mean"], dtype=np.float64),
        "output_scale": np.asarray(params["output_scaler"]["scale"], dtype=np.float64),
    }


def conditional_components(parts: Mapping[str, np.ndarray], X: np.ndarray,
                           e: np.ndarray) -> dict[str, np.ndarray]:
    """Conditional mixture of the residual ``e`` given ``X`` in raw units.

    The mixture weights are the X-marginal posterior weights, so the returned
    density is ``p(e | X)`` and not the joint density of ``(X, e)``.
    """
    x = np.asarray(X, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    x_z = (x - parts["input_mean"][None, :]) / parts["input_scale"][None, :]
    e_z = (e - parts["output_mean"][None, :]) / parts["output_scale"][None, :]
    n_x = x.shape[1]
    n_y = e.shape[1]
    n_rows = x.shape[0]
    component_count = parts["mixture_weights"].size
    log_prior = np.empty((n_rows, component_count), dtype=np.float64)
    conditional_means = np.empty((n_rows, component_count, n_y), dtype=np.float64)
    conditional_covariances = np.empty((component_count, n_y, n_y), dtype=np.float64)
    log_component_density = np.empty((n_rows, component_count), dtype=np.float64)
    for component in range(component_count):
        means = parts["joint_means"][component]
        covariance = parts["joint_covariances"][component]
        mean_x, mean_e = means[:n_x], means[n_x:]
        cov_xx = covariance[:n_x, :n_x]
        cov_xe = covariance[:n_x, n_x:]
        cov_ee = covariance[n_x:, n_x:]
        gain = np.linalg.solve(cov_xx, cov_xe)
        conditional_mean = mean_e[None, :] + (x_z - mean_x[None, :]) @ gain
        conditional_covariance = cov_ee - cov_xe.T @ gain
        conditional_covariance = (conditional_covariance + conditional_covariance.T) / 2.0
        conditional_means[:, component, :] = conditional_mean
        conditional_covariances[component] = conditional_covariance
        log_prior[:, component] = (math.log(float(parts["mixture_weights"][component]))
                                   + _gaussian_logpdf(x_z, mean_x, cov_xx))
        log_component_density[:, component] = _gaussian_logpdf_rows(
            e_z, conditional_mean, conditional_covariance)
    log_marginal_x = _logsumexp(log_prior, axis=1)
    log_posterior = log_prior - log_marginal_x[:, None]
    weights = np.exp(log_posterior)
    log_density = _logsumexp(log_posterior + log_component_density, axis=1)
    log_density = log_density - float(np.sum(np.log(parts["output_scale"])))
    raw_mean = np.einsum("nk,nky->ny", weights, conditional_means) \
        * parts["output_scale"][None, :] + parts["output_mean"][None, :]
    return {
        "weights": weights,
        "log_marginal_x": log_marginal_x,
        "raw_residual_mean": raw_mean,
        "log_density": log_density,
        "nll": -0.5 * log_density,
    }


class Collector:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.max_abs: dict[str, float] = {}

    def compare(self, name: str, got: Any, want: Any, tolerance: float, *,
                detail: Mapping[str, Any] | None = None) -> None:
        got_array = np.asarray(got, dtype=np.float64)
        want_array = np.asarray(want, dtype=np.float64)
        if got_array.shape != want_array.shape:
            self.checks.append({"check": name, "status": "shape_mismatch",
                                "got_shape": list(got_array.shape),
                                "want_shape": list(want_array.shape)})
            return
        if got_array.size == 0:
            return
        diff = float(np.max(np.abs(got_array - want_array)))
        self.max_abs[name] = max(self.max_abs.get(name, 0.0), diff)
        self.checks.append({"check": name,
                            "status": "pass" if diff <= tolerance else "fail",
                            "max_abs_diff": diff, "tolerance": tolerance,
                            **dict(detail or {})})

    def flag(self, name: str, ok: bool, *, detail: Mapping[str, Any] | None = None) -> None:
        self.checks.append({"check": name, "status": "pass" if ok else "fail",
                            **dict(detail or {})})

    @property
    def failed(self) -> list[dict[str, Any]]:
        return [entry for entry in self.checks if entry["status"] != "pass"]


def _roster(tables: Mapping[str, Any]) -> dict[str, list[str]]:
    return {str(an): list(animals) for an, animals in tables["_roster"].items()}


def _canonical(tables: Mapping[str, Any], anesthesia: str,
               animals: Sequence[str]) -> list[str]:
    wanted = {str(item) for item in animals}
    return [item for item in _roster(tables)[str(anesthesia)] if item in wanted]


def _records_of(tables: Mapping[str, Any], anesthesia: str,
                animals: Sequence[str]) -> list[str]:
    wanted = {str(item) for item in animals}
    return [str(record) for record in tables["supported"]
            if str(tables["anesthesia"][record]) == str(anesthesia)
            and str(tables["animals"][record]) in wanted]


def _p_cells(old_data) -> tuple[tuple[str, float, float], ...]:
    return tuple(("P", float(rho), float(eta))
                 for rho in old_data.RHO_GRID for eta in old_data.ETA_GRID)


def _job(old_data, old_runner, tables: Mapping[str, Any], anesthesia: str,
         animals: Sequence[str], cell: tuple[str, float, float],
         input_identity: str) -> dict[str, Any]:
    canonical = _canonical(tables, anesthesia, animals)
    kind = "outer" if len(canonical) == len(_roster(tables)[str(anesthesia)]) - 1 else "inner"
    frozen = old_runner._fit_job({"tables": tables, "input_identity": input_identity},
                                 kind, str(anesthesia), canonical, cell)
    return frozen


def _payload_path(root: Path, job: Mapping[str, Any]) -> Path:
    key = str(job["key"])
    return root / f"AN{job['anesthesia']}" / key[:2] / f"{key}.json"


def _read_payload(new_cache: Path, old_cache: Path, job: Mapping[str, Any],
                  new_ok: bool = True) -> dict[str, Any]:
    """Read-only lookup in the new root first, then the prior root."""
    for root, schema in ((new_cache, NEW_SCHEMA), (old_cache, LEGACY_SCHEMA)):
        if root == new_cache and not new_ok:
            continue
        path = _payload_path(root, job)
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        problems = []
        if payload.get("schema") != schema:
            problems.append("schema")
        if payload.get("key") != job["key"]:
            problems.append("key")
        if str(payload.get("anesthesia")) != str(job["anesthesia"]):
            problems.append("anesthesia")
        if float(payload.get("rho")) != float(job["rho"]) or \
                float(payload.get("eta")) != float(job["eta"]):
            problems.append("cell")
        if [str(item) for item in payload.get("source_records") or []] != \
                [str(item) for item in job["source_records"]]:
            problems.append("source_records")
        if payload.get("input_identity") != job["input_identity"]:
            problems.append("input_identity")
        if dict(payload.get("code_identity") or {}) != dict(job["code_identity"]):
            problems.append("code_identity")
        if not isinstance(payload.get("model"), Mapping):
            problems.append("model")
        if problems:
            raise SystemExit(f"payload identity mismatch at {path}: {problems}")
        return payload
    raise FileNotFoundError(f"payload absent in both roots for {job['key']}")


def _load_reference(repo: Path):
    path = repo / "experiments/toyoshima_residual_cards/review/gate1_mean_ridge_reference.py"
    spec = importlib.util.spec_from_file_location("gate1_mean_ridge_reference", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _ridge_apply(fit: Mapping[str, Any], features: np.ndarray) -> np.ndarray:
    x_z = (features - fit["x_mean"][None, :]) / fit["x_scale"][None, :]
    design = np.column_stack([np.ones(features.shape[0], dtype=np.float64), x_z])
    return fit["u_mean"][None, :] + fit["u_scale"][None, :] * (design @ fit["theta_wls"])


def _parse_selected(label: str) -> tuple[float, float]:
    parts = dict(item.split("=") for item in label.split("|"))
    return float(parts["rho"]), float(parts["eta"])


def main() -> int:
    repo = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo))
    root = repo / "experiments/toyoshima_residual_cards"
    started = _utc_now()

    from experiments.toyoshima_mode_transition_round import background as old_background
    from experiments.toyoshima_mode_transition_round import data as old_data
    from experiments.toyoshima_mode_transition_round import runner as old_runner

    _guard_imports()
    reference = _load_reference(repo)

    dataset = old_runner.load_dataset()
    tables = dict(dataset["tables"])
    tables["_roster"] = {str(an): list(animals) for an, animals in
                         old_data.animal_an_groups(dataset["tables"]).items()}
    input_identity = str(dataset["input_identity"])
    code_identity = dict(old_data.code_identity())
    cells = _p_cells(old_data)
    rows = dataset["rows"]
    results = json.loads((root / "mean" / "results_mean.json").read_text(encoding="utf-8"))
    selection = json.loads((root / "mean" / "selection_mean.json").read_text(encoding="utf-8"))
    prior = json.loads((repo / "experiments/toyoshima_mode_transition_round"
                        / "results.json").read_text(encoding="utf-8"))
    new_cache = root / "cache" / "fits"
    old_cache = repo / "experiments/toyoshima_mode_transition_round" / "cache" / "fits"
    producer_rows = {int(row["index"]): row for row in results["rows"]}
    producer_units = results["unit_status"]
    collector = Collector()

    # ------------------------------------------------------------- step 1
    unit_records: dict[str, list[str]] = {}
    for record in tables["supported"]:
        unit_records.setdefault(str(tables["unit_of"][record]), []).append(str(record))
    animal_units: dict[str, set[str]] = {}
    for unit in unit_records:
        animal_units.setdefault(unit.split("|")[0], set()).add(unit)
    weight_by_record: dict[str, float] = {}
    for record in tables["supported"]:
        animal = str(tables["animals"][record])
        unit = str(tables["unit_of"][record])
        weight_by_record[record] = 1.0 / (17 * len(animal_units[animal])
                                          * len(unit_records[unit])
                                          * int(tables["transition_counts"][record]))
    row_weights = np.array([weight_by_record[str(row["record_id"])] for row in rows])
    collector.flag("support_shape",
                   len(rows) == 1176 and len(tables["supported"]) == 19
                   and len(tables["cohort"]) == 20 and len(animal_units) == 17
                   and len(unit_records) == 19,
                   detail={"rows": len(rows), "supported_records": len(tables["supported"]),
                           "record_slots": len(tables["cohort"]),
                           "animals": len(animal_units), "units": len(unit_records)})
    collector.compare("row_weight", row_weights,
                      np.array([float(row["weight"]) for row in results["rows"]]),
                      TOLERANCES["row_weight"])
    collector.compare("contrast_weight_sum", float(row_weights.sum()),
                      float(results["contrasts"]["weight_sum"]), 1e-12)

    published_keys = {
        "record_id": [str(row["record_id"]) for row in results["rows"]],
        "animal": [str(row["animal"]) for row in results["rows"]],
        "unit": [str(row["unit"]) for row in results["rows"]],
        "target": [int(row["target"]) for row in rows],
        "index": [int(row["index"]) for row in results["rows"]],
    }
    collector.flag("published_rows_identity",
                   published_keys["index"] == list(range(len(rows)))
                   and published_keys["record_id"] == [str(row["record_id"]) for row in rows]
                   and published_keys["animal"] == [str(row["animal"]) for row in rows]
                   and published_keys["unit"] == [str(row["unit"]) for row in rows]
                   and published_keys["target"] == [int(row["target"]) for row in rows],
                   detail={"rows": len(results["rows"])})
    row_y = []
    for index, row in enumerate(rows):
        produced = producer_rows[index]
        row_y.append([float(row["Y"][0]), float(row["Y"][1])])
        for key in ("m_P", "m_B", "m_Bd", "mse_P", "mse_B", "mse_Bd"):
            if produced[key] is None:
                collector.flag(f"published_{key}:{index}", False)
    collector.compare("published_row_y",
                      np.array(row_y),
                      np.array([[float(value) for value in producer_rows[index]["Y"]]
                                for index in range(len(rows))]),
                      TOLERANCES["rows_field"])
    collector.flag("published_all_scored",
                   all(producer_rows[index]["status"] == "scored" for index in range(len(rows))),
                   detail={"status_counts": results["row_status_counts"]})
    vertical = [producer_units[unit]["baseline"]["rho"] for unit in producer_units]
    collector.flag("published_lambda",
                   float(results["lambda"]) == LAMBDA
                   and all(float(model["lambda"]) == LAMBDA
                           for unit in producer_units.values()
                           for model in unit["ridge"].values()),
                   detail={"results_lambda": results["lambda"],
                           "ridge_models": sum(len(u["ridge"]) for u in producer_units.values()),
                           "rho_values": len(vertical)})

    ledger = {str(entry["record_id"]): entry for entry in results["record_ledger"]}
    ledger_ok = (len(results["record_ledger"]) == 20
                 and ledger["24"]["panel_status"] == "unsupported_joint_panel_missing_RIMR"
                 and ledger["24"]["registered_rows"] == 0
                 and ledger["23"]["panel_status"] == "present"
                 and ledger["23"]["anesthesia"] == "0"
                 and int(ledger["23"]["expected_rows"]) == 54)
    for record_id, entry in ledger.items():
        if record_id not in weight_by_record:
            continue
        expected_rows = int(tables["transition_counts"][record_id])
        if (int(entry["expected_rows"]) != expected_rows
                or int(entry["registered_rows"]) != expected_rows
                or int(entry["scored_rows"]) != expected_rows
                or abs(float(entry["target_row_weight"]) - weight_by_record[record_id]) > 1e-15):
            ledger_ok = False
    collector.flag("published_ledger", ledger_ok,
                   detail={"slots": len(results["record_ledger"]),
                           "record_24": ledger["24"]["panel_status"]})

    # ------------------------------------------------------------- step 2
    policies = selection["policies"]
    policy_index = {(str(item["anesthesia"]), tuple(sorted(item["pool_animals"]))): item
                    for item in policies.values()}
    collector.flag("policy_count", len(policies) == 83 and len(policy_index) == 83,
                   detail={"policies": len(policies)})
    fold_count = 0
    payload_count = 0
    strict_failures: list[str] = []
    for identity, policy in policies.items():
        anesthesia = str(policy["anesthesia"])
        pool = list(policy["pool_animals"])
        for fold in policy["folds"]:
            fold_count += 1
            fit_pool = list(fold["fit_pool_animals"])
            if sorted(fit_pool) != sorted(set(pool) - {fold["validation_animal"]}):
                strict_failures.append(f"fold_pool:{identity}")
            recorded_keys = fold["job_keys"]
            expected_keys = [_job(old_data, old_runner, tables, anesthesia, fit_pool, cell,
                                  input_identity)["key"] for cell in cells]
            if recorded_keys != expected_keys:
                strict_failures.append(f"job_keys:{identity}")
            for cell, key in zip(cells, expected_keys):
                job = _job(old_data, old_runner, tables, anesthesia, fit_pool, cell,
                           input_identity)
                path = _payload_path(new_cache, job)
                if not path.is_file():
                    strict_failures.append(f"missing_payload:{key}")
                    continue
                payload_count += 1
                if not isinstance(json.loads(path.read_text(encoding="utf-8")).get("model"),
                                  Mapping):
                    strict_failures.append(f"payload_model:{key}")
    collector.flag("fold_partition_and_cache_identity",
                   not strict_failures and fold_count == 663 and payload_count == 16575,
                   detail={"folds": fold_count, "payloads": payload_count,
                           "failures": strict_failures[:5]})

    anchors: dict[str, dict[str, Any]] = {}
    anchor_failures: list[str] = []
    for entry in prior["selected_models"]:
        if entry.get("model") != "P":
            continue
        unit = str(entry["unit"])
        target, anesthesia = unit.split("|")
        universe = _roster(tables)[anesthesia]
        source = [animal for animal in universe if animal != target]
        cell = ("P", float(entry["rho"]), float(entry["eta"]))
        job = _job(old_data, old_runner, tables, anesthesia, source, cell, input_identity)
        payload = _read_payload(new_cache, old_cache, job, new_ok=False)
        recorded = producer_units[unit]["baseline"]
        ok = (job["key"] == str(entry["cache_key"]) == recorded["job_key"]
              and list(job["source_records"]) == list(recorded["source_records"])
              and sorted(source) == sorted(recorded["source_animals"])
              and float(entry["rho"]) == float(recorded["rho"]) == cell[1]
              and float(entry["eta"]) == float(recorded["eta"]) == cell[2]
              and isinstance(payload.get("model"), Mapping))
        if not ok:
            anchor_failures.append(unit)
        anchors[unit] = {"anesthesia": anesthesia, "target": target, "source": source,
                         "rho": cell[1], "eta": cell[2], "payload": payload, "job": job}
    collector.flag("anchor_identity", len(anchors) == 19 and not anchor_failures,
                   detail={"anchors": len(anchors), "failures": anchor_failures[:5]})

    # --------------------------------------------------------- steps 3 and 4
    selection_diffs: list[float] = []
    selection_failures: list[str] = []
    selected_mismatch: list[str] = []
    for identity, policy in policies.items():
        anesthesia = str(policy["anesthesia"])
        pool = list(policy["pool_animals"])
        scores: dict[tuple[float, float], list[float | None]] = {
            (cell[1], cell[2]): [] for cell in cells}
        for fold in policy["folds"]:
            fit_pool = list(fold["fit_pool_animals"])
            validation = str(fold["validation_animal"])
            nuisance, _ = old_runner._fit_nuisance(
                old_background, dataset, _records_of(tables, anesthesia, fit_pool))
            block = old_runner._block(
                dataset, _records_of(tables, anesthesia, [validation]),
                nuisance, old_background)
            if (block.get("status") != old_data.STATUS_OBSERVED
                    or block.get("invalid_rows")
                    or not bool(block["target_available"].all())):
                for param in scores:
                    scores[param].append(None)
                continue
            X = np.asarray(block["X_b"], dtype=np.float64)
            Y = np.asarray(block["Y"], dtype=np.float64)
            d = np.asarray(block["d"], dtype=np.float64)
            g = np.asarray(block["g"], dtype=np.float64)
            indices = np.asarray(block["indices"], dtype=np.int64)
            for cell in cells:
                job = _job(old_data, old_runner, tables, anesthesia, fit_pool, cell,
                           input_identity)
                payload = _read_payload(new_cache, old_cache, job, new_ok=True)
                parts = _model_parts(payload)
                nll = conditional_components(parts, X, Y - (g + cell[1] * d))["nll"]
                by_record: dict[str, list[float]] = {}
                for position, index in enumerate(indices):
                    by_record.setdefault(str(rows[int(index)]["record_id"]), []).append(
                        float(nll[position]))
                per_record = [math.fsum(values) / len(values)
                              for values in by_record.values()]
                scores[(cell[1], cell[2])].append(math.fsum(per_record) / len(per_record))
        candidates: dict[str, float | None] = {}
        for param, values in scores.items():
            label = f"rho={param[0]}|eta={param[1]}"
            if len(values) != len(pool) or any(value is None for value in values):
                candidates[label] = None
            else:
                candidates[label] = math.fsum(values) / len(values)
        for label, value in policy["selection"]["candidates"].items():
            mine = candidates.get(label)
            if mine is None or value is None:
                if (mine is None) != (value is None):
                    selection_failures.append(f"availability:{identity}:{label}")
                continue
            selection_diffs.append(abs(float(mine) - float(value)))
        valid = {label: value for label, value in candidates.items() if value is not None}
        if valid:
            best = min(valid, key=lambda label: (
                valid[label], -_parse_selected(label)[1], -_parse_selected(label)[0]))
            if best != policy["selection"]["selected"]:
                selected_mismatch.append(f"{identity}:{best}!={policy['selection']['selected']}")
    collector.flag("selection_replay",
                   not selection_failures and not selected_mismatch,
                   detail={"policies": len(policies), "folds": fold_count,
                           "max_score_diff": max(selection_diffs) if selection_diffs else None,
                           "score_tolerance": TOLERANCES["selection_score"],
                           "mismatches": selected_mismatch[:5],
                           "failures": selection_failures[:5]})
    if selection_diffs:
        collector.compare("selection_score", max(selection_diffs), 0.0,
                          TOLERANCES["selection_score"])

    # ------------------------------------------------------------- step 5
    reference_predictions: dict[int, dict[str, np.ndarray]] = {}
    stack_checks: dict[str, Any] = {}
    marginal_worst = 0.0
    for unit, anchor in anchors.items():
        anesthesia = anchor["anesthesia"]
        target = anchor["target"]
        source = anchor["source"]
        nuisance_source, _ = old_runner._fit_nuisance(
            old_background, dataset, _records_of(tables, anesthesia, source))
        block_target = old_runner._block(
            dataset, _records_of(tables, anesthesia, [target]),
            nuisance_source, old_background)
        X_target = np.asarray(block_target["X_b"], dtype=np.float64)
        Y_target = np.asarray(block_target["Y"], dtype=np.float64)
        d_target = np.asarray(block_target["d"], dtype=np.float64)
        g_target = np.asarray(block_target["g"], dtype=np.float64)
        anchor_parts = _model_parts(anchor["payload"])
        shift_target = g_target + anchor["rho"] * d_target
        m_P = shift_target + conditional_components(
            anchor_parts, X_target, Y_target - shift_target)["raw_residual_mean"]

        stack_b, stack_bd, stack_u, stack_w = [], [], [], []
        raw_mass: dict[str, float] = {}
        row_mass: dict[str, float] = {}
        lineage_ok = True
        for animal in source:
            policy_pool = [item for item in source if item != animal]
            policy = policy_index[(anesthesia, tuple(sorted(policy_pool)))]
            rho, eta = _parse_selected(policy["selection"]["selected"])
            job = _job(old_data, old_runner, tables, anesthesia, policy_pool,
                       ("P", rho, eta), input_identity)
            payload = _read_payload(new_cache, old_cache, job, new_ok=True)
            recorded = producer_units[unit]["stack"]["animals"][animal]
            if (recorded["policy_identity"] != policy.get("selector_code_sha256")
                    and recorded["policy_identity"] != next(
                        identity for identity, item in policies.items() if item is policy)):
                lineage_ok = False
            if (recorded["refit_key"] != job["key"]
                    or float(recorded["selected"]["rho"]) != rho
                    or float(recorded["selected"]["eta"]) != eta):
                lineage_ok = False
            nuisance_pool, _ = old_runner._fit_nuisance(
                old_background, dataset, _records_of(tables, anesthesia, policy_pool))
            animal_records = _records_of(tables, anesthesia, [animal])
            block = old_runner._block(dataset, animal_records, nuisance_pool, old_background)
            X = np.asarray(block["X_b"], dtype=np.float64)
            d = np.asarray(block["d"], dtype=np.float64)
            g = np.asarray(block["g"], dtype=np.float64)
            Y = np.asarray(block["Y"], dtype=np.float64)
            parts = _model_parts(payload)
            m_P_animal = g + rho * d + conditional_components(
                parts, X, Y - (g + rho * d))["raw_residual_mean"]
            weights = np.array([
                1.0 / (len(source) * len(animal_records)
                       * int(tables["transition_counts"][str(rows[int(index)]["record_id"])]))
                for index in block["indices"]], dtype=np.float64)
            stack_b.append(X)
            stack_bd.append(np.concatenate([X, d], axis=1))
            stack_u.append(Y - m_P_animal)
            stack_w.append(weights)
            raw_mass[animal] = float(weights.sum())
            row_mass[animal] = float(weights[0]) if weights.size else 0.0
            if (abs(raw_mass[animal] - recorded["weight_sum"]) > TOLERANCES["stack_weight"]
                    or abs(row_mass[animal] - float(recorded["weight_per_row"]))
                    > TOLERANCES["stack_weight"]):
                lineage_ok = False
        stack_w = np.concatenate(stack_w)
        total = float(stack_w.sum())
        recorded_stack = producer_units[unit]["stack"]
        normalized = float(sum(raw_mass.values()) / total) if total else 0.0
        producer_totals = recorded_stack["per_animal_weight_totals"]
        mass_ok = all(
            abs(raw_mass[animal] / total
                - float(producer_totals[animal]["weight"])) <= TOLERANCES["stack_weight"]
            for animal in raw_mass)
        mass_ok = mass_ok and abs(total - float(recorded_stack["unnormalized_weight_sum"])) <= 1e-10
        mass_ok = mass_ok and abs(1.0 - float(recorded_stack["weight_sum"])) <= 1e-12
        collector.flag(f"stack_weights:{unit}", mass_ok and lineage_ok,
                       detail={"raw_total": total, "animals": len(raw_mass),
                               "normalized_mass": normalized})
        fit_b = reference.fit_reference(np.vstack(stack_b), np.vstack(stack_u), stack_w)
        fit_bd = reference.fit_reference(np.vstack(stack_bd), np.vstack(stack_u), stack_w)
        m_B = m_P + _ridge_apply(fit_b, X_target)
        m_Bd = m_P + _ridge_apply(fit_bd, np.concatenate([X_target, d_target], axis=1))
        ridge_unit = producer_units[unit]["ridge"]
        for arm, fit, produced in (("B", fit_b, ridge_unit["B"]),
                                   ("Bd", fit_bd, ridge_unit["Bd"])):
            coefficients = np.asarray(produced["coefficients"], dtype=np.float64)
            collector.compare(f"ridge_coefficients:{unit}:{arm}", fit["theta_wls"],
                              coefficients, TOLERANCES["ridge_coefficient"])
            for label, got, want in (
                    ("feature_mean", fit["x_mean"], produced["feature"]["mean"]),
                    ("feature_scale", fit["x_scale"], produced["feature"]["scale"]),
                    ("output_mean", fit["u_mean"], produced["output"]["mean"]),
                    ("output_scale", fit["u_scale"], produced["output"]["scale"])):
                collector.compare(f"ridge_{label}:{unit}:{arm}", got, np.asarray(want),
                                  TOLERANCES["ridge_scaler"])
            if float(produced["lambda"]) != LAMBDA:
                collector.flag(f"ridge_lambda:{unit}:{arm}", False)
        for position, index in enumerate(block_target["indices"]):
            index = int(index)
            reference_predictions[index] = {
                "m_P": m_P[position], "m_B": m_B[position], "m_Bd": m_Bd[position]}
            produced = producer_rows[index]
            for key in ("m_P", "m_B", "m_Bd"):
                marginal_worst = max(
                    marginal_worst,
                    float(np.max(np.abs(np.asarray(produced[key], dtype=np.float64)
                                        - reference_predictions[index][key]))))
        stack_checks[unit] = {"source_animals": len(source),
                              "stack_rows": int(np.vstack(stack_b).shape[0]),
                              "target_rows": int(block_target["indices"].size)}
    collector.compare("conditional_marginal_mean", marginal_worst, 0.0,
                      TOLERANCES["conditional_mean"])

    # ------------------------------------------------------------- step 6
    replay_rows = []
    mse_errors: list[str] = []
    for index in sorted(reference_predictions):
        prediction = reference_predictions[index]
        target = np.asarray(rows[index]["Y"], dtype=np.float64)
        weight = float(row_weights[index])
        entry = {"index": index, "weight": weight,
                 "animal": str(rows[index]["animal"]), "unit": str(rows[index]["unit"])}
        for model in ("P", "B", "Bd"):
            value = 0.5 * float(np.sum((target - prediction[f"m_{model}"]) ** 2))
            entry[f"mse_{model}"] = value
            produced = producer_rows[index][f"mse_{model}"]
            if produced is None or abs(value - float(produced)) > TOLERANCES["mse2"]:
                mse_errors.append(f"{model}:{index}")
        replay_rows.append(entry)
    collector.flag("mse2_replay", not mse_errors and len(replay_rows) == 1176,
                   detail={"rows": len(replay_rows), "failures": mse_errors[:5],
                           "max_mse_diff": TOLERANCES["mse2"]})
    contrasts = {}
    for name, left, right in (("delta_mean_vs_P", "mse_Bd", "mse_P"),
                              ("delta_mean_d_vs_B", "mse_Bd", "mse_B"),
                              ("delta_mean_B_vs_P", "mse_B", "mse_P")):
        value = math.fsum(entry["weight"] * (entry[left] - entry[right])
                          for entry in replay_rows)
        contrasts[name] = value
        collector.compare(f"contrast:{name}", value,
                          float(results["contrasts"][name]["value"]),
                          TOLERANCES["contrast"])
    means = {}
    for model in ("P", "B", "Bd"):
        values = np.array([entry[f"mse_{model}"] for entry in replay_rows])
        weights = np.array([entry["weight"] for entry in replay_rows])
        means[model] = float(np.sum(values * weights) / np.sum(weights))

    for scope in ("unit", "animal"):
        groups: dict[str, list[dict[str, Any]]] = {}
        for entry in replay_rows:
            groups.setdefault(entry[scope], []).append(entry)
        for name, items in groups.items():
            for model in ("P", "B", "Bd"):
                weights = np.array([entry["weight"] for entry in items])
                values = np.array([entry[f"mse_{model}"] for entry in items])
                mean = float(np.sum(values * weights) / np.sum(weights))
                if scope == "unit":
                    recorded_entry = producer_units[name]["mse"][model]
                    support = producer_units[name]["mse"][f"{model}_support"]
                else:
                    recorded_entry = results["animal_summary"][name]["models"][model]["mean"]
                    support = results["animal_summary"][name]["models"][model]
                collector.compare(f"summary_{scope}_{model}:{name}", mean, recorded_entry,
                                  TOLERANCES["summary_mean"])
                expected_rows = len(items)
                if (int(support["required_rows"]) != expected_rows
                        or int(support["valid_rows"]) != expected_rows
                        or int(support["missing_rows"]) != 0
                        or support["status"] != "full_support"):
                    collector.flag(f"summary_support:{scope}:{model}:{name}", False,
                                   detail={"support": dict(support),
                                           "expected_rows": expected_rows})

    extreme_rows = []
    for model in ("P", "B", "Bd"):
        pairs = sorted(replay_rows, key=lambda entry: entry[f"mse_{model}"])
        low, high = pairs[0], pairs[-1]
        extreme_rows.append({
            "model": model,
            "min_mse2": low[f"mse_{model}"], "min_index": low["index"],
            "min_contribution": low[f"mse_{model}"] * low["weight"],
            "max_mse2": high[f"mse_{model}"], "max_index": high["index"],
            "max_contribution": high[f"mse_{model}"] * high["weight"],
        })
    by_an: dict[str, Any] = {}
    for entry in replay_rows:
        anesthesia = "AN" + entry["unit"].split("|")[1]
        bucket = by_an.setdefault(anesthesia, {"rows": 0, "weight": 0.0,
                                               "mse_P": 0.0, "mse_B": 0.0, "mse_Bd": 0.0})
        bucket["rows"] += 1
        bucket["weight"] += entry["weight"]
        for model in ("P", "B", "Bd"):
            bucket[f"mse_{model}"] += entry["weight"] * entry[f"mse_{model}"]
    for bucket in by_an.values():
        total = bucket["weight"]
        for model in ("P", "B", "Bd"):
            bucket[f"mse_{model}"] /= total
    by_animal: dict[str, Any] = {}
    for entry in replay_rows:
        bucket = by_animal.setdefault(entry["animal"], {
            "rows": 0, "units": set(), "weight": 0.0,
            "mse_P": 0.0, "mse_B": 0.0, "mse_Bd": 0.0})
        bucket["rows"] += 1
        bucket["units"].add(entry["unit"])
        bucket["weight"] += entry["weight"]
        for model in ("P", "B", "Bd"):
            bucket[f"mse_{model}"] += entry["weight"] * entry[f"mse_{model}"]
    for bucket in by_animal.values():
        total = bucket["weight"]
        bucket["units"] = sorted(bucket["units"])
        for model in ("P", "B", "Bd"):
            bucket[f"mse_{model}"] /= total

    payload = {
        "schema": "toyoshima_residual_cards_gate2_mean_replay_v2",
        "created_utc": _utc_now(),
        "started_utc": started,
        "argv": list(sys.argv),
        "cwd": str(Path.cwd()),
        "status": "match" if not collector.failed else "mismatch",
        "exit_code": 0 if not collector.failed else 1,
        "independence": {
            "forbidden_imports": list(FORBIDDEN_PREFIXES),
            "shared_base_used": [
                "runner.load_dataset", "runner._fit_nuisance", "runner._block",
                "runner._fit_job", "data.job_key", "data.animal_an_groups",
                "background.prefix_background"],
            "independent_pieces": [
                "row weights and published-row/ledger checks",
                "cache and anchor identity", "conditional P density and mean",
                "selection replay", "source-OOF stack and weights",
                "ridge via review/gate1_mean_ridge_reference.fit_reference",
                "MSE2, contrasts and descriptive summaries"],
            "note": "shares the frozen prior extraction/G base by design; not a "
                    "full-stack independence claim",
        },
        "identities": {
            "input_identity": input_identity,
            "code_identity": code_identity,
            "prior_results_sha256": _sha256(repo / "experiments"
                                            / "toyoshima_mode_transition_round"
                                            / "results.json"),
            "results_sha256": _sha256(root / "mean" / "results_mean.json"),
            "selection_sha256": _sha256(root / "mean" / "selection_mean.json"),
            "execution_receipt_sha256": (_sha256(root / "receipts" / "mean_execution.json")
                                         if (root / "receipts" / "mean_execution.json").is_file()
                                         else None),
            "production_sha256": {name: _sha256(root / name) for name in
                                  ("mean/model.py", "mean/run.py", "baseline.py",
                                   "runner.py") if (root / name).is_file()},
            "cache": {"root": str(new_cache.relative_to(repo)),
                      "payload_count": len(list(new_cache.rglob("*.json")))},
            "run_logs": {name: _sha256(root / "receipts" / name) for name in
                         ("mean_run.stdout.log", "mean_run.stderr.log", "mean_run.exit",
                          "mean_run.start_utc", "mean_run.end_utc")
                         if (root / "receipts" / name).is_file()},
        },
        "support": {"rows": len(rows), "weight_sum": float(row_weights.sum()),
                    "policies": len(policies), "folds": fold_count,
                    "candidate_payloads": payload_count,
                    "outer_units": stack_checks, "replayed_rows": len(replay_rows)},
        "tolerances": TOLERANCES,
        "checks": collector.checks,
        "worst_differences": collector.max_abs,
        "contrasts": contrasts,
        "recorded_contrasts": {name: results["contrasts"][name]["value"] for name in
                               ("delta_mean_vs_P", "delta_mean_d_vs_B",
                                "delta_mean_B_vs_P")},
        "fixed_weight_means": means,
        "descriptive": {"by_anesthesia": by_an, "by_animal": by_animal,
                        "extreme_finite_rows": extreme_rows},
        "note": "independent replay; no producer prediction/scoring/selection code used",
    }
    path = root / "review" / "gate2_mean_replay.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    print(json.dumps({"status": payload["status"], "receipt": str(path),
                      "failed_checks": len(collector.failed),
                      "worst": collector.max_abs}, sort_keys=True))
    return 0 if not collector.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
