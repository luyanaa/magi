from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")

import numpy as np

from experiments.toyoshima_residual_cards import baseline
from experiments.toyoshima_residual_cards.mean import model as mean_model
from experiments.toyoshima_residual_cards.mean import run as mean_run
from experiments.toyoshima_residual_cards.shape import model as shape_model
from experiments.toyoshima_residual_cards.shape import run as shape_run
from experiments.toyoshima_shape_generalization_round.matched_eta import matched_eta as matched
from experiments.toyoshima_mode_transition_round import runner as old_runner

REPO_ROOT = Path(__file__).resolve().parents[3]
NEW_ROOT = REPO_ROOT / "experiments" / "toyoshima_shape_generalization_round"
CARD_DIR = NEW_ROOT / "transport"
PROTOCOL_PATH = CARD_DIR / "protocol.json"
IMPLEMENTATION_RELEASE_PATH = CARD_DIR / "implementation_release_receipt.json"
FREEZE_PATH = NEW_ROOT / "freeze_manifest.json"
A_FITS_PATH = NEW_ROOT / "matched_eta" / "real_run" / "fits.json"
A_FITS_SHA256 = "d3e69cb0fe51ae62245f015ed73f1f860865afceff4f8583b0f1b9f334fe1e74"
FREEZE_SHA256 = "1ff276f6ed3cbce0ce459c8a004686fe2da7615728779113c9dbc8f04aab16bf"
PROTOCOL_SHA256 = "509ea3c9d55cc3bf4f061ed1006d55a116978521db58aed7591a2878db7319df"
GATE2_DISPOSITION_SHA256 = "0dc1902bfc1d6241c0da1f8f2ebefb3f3c1829509105d8f7e2cd763f59e32ec6"
GATE2_REPORT_SHA256 = "9d993c949c306f2f731cb501de8540b027a3263855cc026c01facde007ef37b5"
GATE2_EXECUTION_RECEIPT_SHA256 = "f39cd53cc6231d7ae83b7e76a66a0fb63a523e8f477f1d87b86180e6db32ac94"
EXPECTED_ANIMALS = 17
EXPECTED_UNITS = 19
EXPECTED_ROWS = 1176
EXPECTED_AN_UNITS = {"0": 11, "1": 8}
EXPECTED_AN_MASS = {"0": 10.0 / 17.0, "1": 7.0 / 17.0}


class TransportError(matched.ProducerError):
    pass


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    raise TypeError(f"unsupported JSON value {type(value).__name__}")


def _hash_json(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

def _cache_path_reference(path: Path, root: Path, mode: str) -> str:
    resolved = Path(path).resolve()
    if mode == "synthetic_only":
        return str(resolved.relative_to(Path(root).resolve()))
    return matched._relative(resolved)


def _float_array(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def _float_or_none(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _unit_groups(dataset: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    tables = dataset["tables"]
    groups: dict[str, dict[str, Any]] = {}
    for record in tables["supported"]:
        rid = str(record)
        animal = str(tables["animals"][rid])
        anesthesia = str(tables["anesthesia"][rid])
        unit = str(tables["unit_of"][rid])
        expected = f"{animal}|{anesthesia}"
        if unit != expected:
            raise TransportError("unit_identity_mismatch", "Record unit is not its physical-animal|AN identity", {"record_id": rid, "unit": unit, "expected": expected})
        if unit not in groups:
            groups[unit] = {"animal": animal, "anesthesia": anesthesia, "records": []}
        groups[unit]["records"].append(rid)
    for value in groups.values():
        value["records"] = sorted(value["records"])
    return dict(sorted(groups.items()))


def _target_rows_by_unit(dataset: Mapping[str, Any]) -> dict[str, list[int]]:
    output: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(dataset["rows"]):
        output[str(row["unit"])].append(index)
    return dict(sorted(output.items()))


def _source_pool(dataset: Mapping[str, Any], target_anesthesia: str,
                 physical_animal: str) -> tuple[str, tuple[str, ...], bool]:
    source_anesthesia = "1" if str(target_anesthesia) == "0" else "0"
    roster = baseline.an_universe(dataset["tables"], source_anesthesia)
    overlap = str(physical_animal) in roster
    pool = tuple(item for item in roster if item != str(physical_animal)) if overlap else tuple(roster)
    if overlap and str(physical_animal) in pool:
        raise TransportError("source_animal_exclusion_failed", "Overlapping physical target remained in its source pool", {"animal": str(physical_animal), "source_anesthesia": source_anesthesia})
    return source_anesthesia, pool, overlap


def _validate_cohort(dataset: Mapping[str, Any], *, synthetic: bool) -> dict[str, Any]:
    groups = _unit_groups(dataset)
    rows = dataset["rows"]
    animals = sorted({str(dataset["tables"]["animals"][rid]) for rid in dataset["tables"]["supported"]})
    units_by_an: Counter[str] = Counter(str(group["anesthesia"]) for group in groups.values())
    weights = dataset.get("target_row_weight") or {}
    mass_by_an = {an: math.fsum(float(weights[str(row["record_id"])]) for row in rows
                                if str(dataset["tables"]["anesthesia"][str(row["record_id"])]) == an)
                  for an in ("0", "1")}
    if not synthetic:
        if len(rows) != EXPECTED_ROWS or len(groups) != EXPECTED_UNITS or len(animals) != EXPECTED_ANIMALS:
            raise TransportError("processed_cohort_mismatch", "Processed cohort does not match the frozen 1176-row/19-unit/17-animal support", {"rows": len(rows), "units": len(groups), "animals": len(animals)})
        if dict(units_by_an) != EXPECTED_AN_UNITS:
            raise TransportError("processed_an_partition_mismatch", "Target units do not match the frozen AN partition", {"units_by_an": dict(units_by_an)})
        if any(abs(mass_by_an[an] - EXPECTED_AN_MASS[an]) > 1e-12 for an in ("0", "1")):
            raise TransportError("processed_weight_mass_mismatch", "Fixed original target weights do not match the frozen AN mass partition", {"mass_by_an": mass_by_an})
    if not rows or not groups:
        raise TransportError("empty_target_support", "The registered target support is empty")
    total_weight = math.fsum(float(weights[str(row["record_id"])]) for row in rows)
    if not math.isfinite(total_weight) or abs(total_weight - 1.0) > 1e-10:
        raise TransportError("target_weight_support_mismatch", "Original target weights must retain total mass one", {"weight_sum": total_weight})
    return {"row_count": len(rows), "unit_count": len(groups), "physical_animal_count": len(animals), "units_by_target_an": dict(sorted(units_by_an.items())), "weight_mass_by_target_an": mass_by_an, "weight_sum": total_weight}


class TransportPureCache:
    """Exact-job read-through cache: new root, old residual root, old mode root."""

    def __init__(self, root: Path, *, mode: str, allow_legacy: bool,
                 allowed_missing_keys: set[str] | None = None):
        self.root = Path(root).resolve()
        self.pure_root = self.root / "pure"
        self.mode = str(mode)
        self.allow_legacy = bool(allow_legacy)
        self.new = baseline.CompositeCache(root=self.pure_root, allow_legacy=False)
        self.residual = baseline.old_data.FitCache(NEW_ROOT.parent / "toyoshima_residual_cards" / "cache" / "fits")
        self.mode_cache = baseline.old_data.FitCache(NEW_ROOT.parent / "toyoshima_mode_transition_round" / "cache" / "fits")
        self.allowed_missing_keys = set(allowed_missing_keys or ())
        self.allowed_full_refit_keys: set[str] = set()
        self.accesses: list[dict[str, Any]] = []
        self.fresh_fits_this_process = 0
        self.cache_reuses_this_process = 0
        self.missing_keys: set[str] = set()

    def _eligible_old(self, job: Mapping[str, Any]) -> bool:
        return (self.allow_legacy
                and job.get("input_identity") == baseline.PURE_INPUT_IDENTITY
                and dict(job.get("code_identity") or {}) == dict(baseline.PURE_CODE_IDENTITY)
                and str(job.get("kind")) != "transport_full_source")

    def _source_path(self, job: Mapping[str, Any], source: str) -> Path:
        if source == "new":
            return self.new.path(job)
        if source == "old_residual":
            return self.residual.path(job)
        if source == "old_mode":
            return self.mode_cache.path(job)
        raise ValueError(source)

    def presence(self, job: Mapping[str, Any]) -> str:
        if self.new.path(job).is_file():
            return "new"
        if not self._eligible_old(job):
            return "missing"
        if self.residual.path(job).is_file():
            return "old_residual"
        if self.mode_cache.path(job).is_file():
            return "old_mode"
        return "missing"

    def allow_full_refit(self, job: Mapping[str, Any]) -> None:
        if str(job.get("kind")) != "transport_full_source":
            raise TransportError("full_refit_kind_mismatch", "Full-source final refit must use the distinct transport_full_source job kind", {"kind": job.get("kind")})
        self.allowed_full_refit_keys.add(str(job["key"]))

    def _verify_payload(self, job: Mapping[str, Any], payload: Mapping[str, Any], source: str) -> None:
        verify_source = "new" if source in {"new", "old_residual"} else "legacy"
        self.new._verify(job, payload, source=verify_source)
        problems = []
        if list(payload.get("pool_animals") or []) != list(job.get("pool_animals") or []):
            problems.append("pool_animals")
        if [str(item) for item in payload.get("source_records") or []] != [str(item) for item in job.get("source_records") or []]:
            problems.append("ordered_source_records")
        if source == "old_residual" and payload.get("schema") != baseline.CompositeCache.SCHEMA:
            problems.append("old_residual_schema")
        if source == "old_mode" and payload.get("schema") != baseline.CompositeCache.LEGACY_SCHEMA:
            problems.append("old_mode_schema")
        if str(job.get("model")) != "P":
            problems.append("unexpected_fit_family")
        elif str(payload.get("status")) == "ok":
            model_payload = payload.get("model")
            if not isinstance(model_payload, Mapping):
                problems.append("model_parameters")
            else:
                try:
                    model = baseline.old_density.ConditionalGMM.from_json_dict(model_payload)
                except baseline.old_density.DensityError:
                    problems.append("model_family_or_parameters")
                else:
                    if float(model.eta) != float(job.get("eta")):
                        problems.append("model_eta")
        if problems:
            raise TransportError("pure_cache_identity_mismatch", "Pure P cache payload differs from the exact frozen fit job", {"source": source, "key": job.get("key"), "problems": problems})

    def load(self, job: Mapping[str, Any]) -> dict[str, Any] | None:
        source = self.presence(job)
        payload: dict[str, Any] | None = None
        path: Path | None = None
        if source == "new":
            path = self.new.path(job)
            payload = baseline.old_data.read_json(path)
        elif source == "old_residual":
            path = self.residual.path(job)
            payload = self.residual.load(job)
        elif source == "old_mode":
            path = self.mode_cache.path(job)
            payload = self.mode_cache.load(job)
        if payload is not None:
            self._verify_payload(job, payload, source)
            self.cache_reuses_this_process += 1
            self.accesses.append({"job_key": str(job["key"]), "cache_source": source, "status": str(payload.get("status")), "kind": str(job.get("kind")), "anesthesia": str(job.get("anesthesia")), "pool_animals": list(job.get("pool_animals") or []), "model": str(job.get("model")), "rho": job.get("rho"), "eta": job.get("eta"), "cache_path": _cache_path_reference(path, self.root, self.mode), "cache_sha256": matched.sha256_file(path)})
            return payload
        key = str(job["key"])
        self.missing_keys.add(key)
        allowed = key in self.allowed_missing_keys or key in self.allowed_full_refit_keys
        if self.mode == "real_run" and not allowed:
            raise TransportError("unplanned_pure_cache_miss", "A required pure P cache cell is missing outside the frozen 456+2 fit plan", {"key": key, "kind": job.get("kind"), "anesthesia": job.get("anesthesia"), "pool_animals": list(job.get("pool_animals") or []), "model": job.get("model"), "rho": job.get("rho"), "eta": job.get("eta")})
        self.accesses.append({"job_key": key, "cache_source": "missing_fit_required", "status": "fit_required", "kind": str(job.get("kind")), "anesthesia": str(job.get("anesthesia")), "pool_animals": list(job.get("pool_animals") or []), "model": str(job.get("model")), "rho": job.get("rho"), "eta": job.get("eta")})
        return None

    def store(self, job: Mapping[str, Any], payload: Mapping[str, Any]) -> Path:
        key = str(job["key"])
        if self.mode == "real_run" and key not in self.allowed_missing_keys and key not in self.allowed_full_refit_keys:
            raise TransportError("unplanned_pure_fit_refused", "Refusing an unplanned pure P fit", {"key": key, "kind": job.get("kind")})
        if self.mode == "real_run":
            matched._assert_new_root_path(self.pure_root, "pure cache")
        else:
            matched._assert_not_old_root(self.pure_root)
        path = self.new.store(job, payload)
        self.fresh_fits_this_process += 1
        self.accesses.append({"job_key": key, "cache_source": "fresh_fit_this_process", "status": str(payload.get("status")), "kind": str(job.get("kind")), "anesthesia": str(job.get("anesthesia")), "pool_animals": list(job.get("pool_animals") or []), "model": str(job.get("model")), "rho": job.get("rho"), "eta": job.get("eta"), "cache_path": _cache_path_reference(path, self.root, self.mode), "cache_sha256": matched.sha256_file(path)})
        return path

    def plan_full_source_grid(self, dataset: Mapping[str, Any]) -> dict[str, Any]:
        counts: Counter[str] = Counter()
        missing_keys: set[str] = set()
        directed = 0
        for anesthesia in ("0", "1"):
            roster = baseline.an_universe(dataset["tables"], anesthesia)
            for validation in roster:
                q = tuple(animal for animal in roster if animal != validation)
                for cell in baseline.P_CELLS:
                    job = baseline.pool_job(dataset, anesthesia, q, cell)
                    counts[self.presence(job)] += 1
                    if self.presence(job) == "missing":
                        missing_keys.add(str(job["key"]))
                directed += len(baseline.P_CELLS)
        if self.mode == "real_run":
            if directed != 475:
                raise TransportError("full_source_grid_size_mismatch", "Full-source X0 selector requires 19 outer pools x 25 exact P cells", {"directed_cells": directed})
            if len(missing_keys) != 456:
                raise TransportError("full_source_missing_cell_plan_mismatch", "Observed full-source P-cache misses do not match the frozen 456-cell allowance", {"missing_unique_keys": len(missing_keys), "cache_presence": dict(counts)})
            if counts["old_residual"] + counts["old_mode"] != 19 or counts["new"] != 0:
                raise TransportError("full_source_cache_coverage_mismatch", "Full-source P grid cache coverage differs from the frozen 19 cached/456 missing plan", {"cache_presence": dict(counts)})
            self.allowed_missing_keys.update(missing_keys)
        return {"directed_cells": directed, "unique_missing_keys": len(missing_keys), "presence": dict(sorted(counts.items())), "allowed_missing_keys": sorted(missing_keys)}


class TransportPolicyMemo:
    def __init__(self, dataset: Mapping[str, Any], cache: TransportPureCache,
                 old_selection: Mapping[str, Any], *, mode: str,
                 synthetic_exact_sizes: Mapping[str, int] | None = None):
        self.dataset = dataset
        self.cache = cache
        self.mode = str(mode)
        self.items: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
        self.frozen = matched.FrozenPolicyMemo(dataset, old_selection["p_policies"], cache) if self.mode == "real_run" else None
        self.inner = mean_run.PolicyMemo(dataset, cache)
        self.synthetic_exact_sizes = dict(synthetic_exact_sizes or {})
        self.synthetic_fixture_count = 0

    def _full_source_policy(self, anesthesia: str, canonical: tuple[str, ...]) -> dict[str, Any]:
        folds: list[dict[str, Any]] = []
        scores: dict[tuple[float, float], list[float | None]] = {
            (float(rho), float(eta)): [] for model, rho, eta in baseline.P_CELLS if model == "P"
        }
        for validation in canonical:
            q = tuple(animal for animal in canonical if animal != validation)
            pool_result = baseline.fit_pool(self.dataset, anesthesia, q, self.cache, cells=baseline.P_CELLS)
            validation_scores = old_runner._validation_scores(
                self.dataset, str(anesthesia), str(validation), pool_result, baseline.BACKEND)
            fold_scores = validation_scores.get("P", {})
            for param in scores:
                scores[param].append(fold_scores.get(param))
            folds.append({
                "validation_animal": str(validation),
                "fit_animals": list(q),
                "fit_status": str(pool_result.get("status")),
                "fit_rows": int(pool_result.get("training_rows", 0) or 0),
                "fold_jobs_sha256": baseline.fold_jobs_sha256(self.dataset, anesthesia, q),
            })
        selected = old_runner._select_candidate(scores, "P", len(canonical))
        summary = old_runner._selection_summary("P", selected)
        record: dict[str, Any] = {
            "status": "ok", "anesthesia": str(anesthesia), "pool_animals": list(canonical),
            "pool_kind": "transport_full_source", "selector_code_sha256": matched.sha256_file(Path(__file__)),
            "folds": folds, "selection": summary, "selected": selected.get("selected"),
            "cell_scores": scores, "model": None, "model_params": None, "nuisance": None,
            "refit_status": None, "refit_job": None, "training_rows": 0, "errors": [],
            "full_source_selector_schema": "toyoshima_shape_generalization_transport_full_selector_v1",
        }
        identity_payload = {
            "schema": record["full_source_selector_schema"],
            "input_identity": self.dataset.get("input_identity"),
            "source_anesthesia": str(anesthesia), "ordered_pool_animals": list(canonical),
            "source_records": baseline.old_data.pool_records(self.dataset["tables"], str(anesthesia), list(canonical)),
            "folds": [{"validation_animal": item["validation_animal"], "fit_animals": item["fit_animals"], "fold_jobs_sha256": item["fold_jobs_sha256"], "fit_status": item["fit_status"]} for item in folds],
            "selection": summary, "selected": _jsonable(selected.get("selected")),
            "selector_code_sha256": record["selector_code_sha256"],
            "pure_fit_code_identity": dict(baseline.PURE_CODE_IDENTITY),
        }
        record["selector_identity_payload"] = identity_payload
        if selected.get("status") != "selected":
            record["status"] = str(selected.get("status") or "inner_cv_failure")
            record["errors"].append({"status": record["status"], "context": {"folds": len(canonical)}})
            record["policy_identity"] = _hash_json(identity_payload)
            return record
        rho, eta = (float(selected["selected"][0]), float(selected["selected"][1]))
        cell = ("P", rho, eta)
        job = baseline._job(self.dataset, "transport_full_source", anesthesia, canonical, cell)
        self.cache.allow_full_refit(job)
        refit = old_runner._fit_pool(
            self.dataset, str(anesthesia), canonical, baseline.BACKEND,
            cells=[cell], kind="transport_full_source", cache=self.cache)
        entry = refit.get("models", {}).get(cell)
        record["refit_job"] = job
        record["training_rows"] = int(refit.get("training_rows", 0) or 0)
        if entry is None or entry.get("status") != "ok":
            status = str((entry or {}).get("status") or refit.get("status") or "full_source_refit_unavailable")
            record["status"] = status
            record["refit_status"] = status
            record["errors"].append({"status": status, "context": {"selected_cell": [rho, eta], "job_key": job["key"]}})
            record["policy_identity"] = _hash_json(identity_payload)
            return record
        record["model"] = entry["model"]
        record["model_params"] = entry["model"].to_json_dict()
        record["nuisance"] = refit["nuisance_all"]
        record["refit_status"] = "ok"
        record["policy_identity"] = _hash_json(identity_payload)
        return record

    def _synthetic_fixture_policy(self, anesthesia: str,
                                  canonical: tuple[str, ...]) -> dict[str, Any]:
        cell = ("P", float(baseline.P_CELLS[0][1]), float(baseline.P_CELLS[0][2]))
        pool = baseline.fit_pool(self.dataset, anesthesia, canonical, self.cache, cells=[cell])
        entry = pool.get("models", {}).get(cell)
        records = baseline.old_data.pool_records(self.dataset["tables"], str(anesthesia), list(canonical))
        job = baseline.pool_job(self.dataset, anesthesia, canonical, cell)
        status = "ok" if entry is not None and entry.get("status") == "ok" else str((entry or {}).get("status") or pool.get("status") or "synthetic_fixture_unavailable")
        identity_payload = {"schema": "synthetic_only_fixed_cell_policy_fixture_v1", "input_identity": self.dataset.get("input_identity"), "anesthesia": str(anesthesia), "pool_animals": list(canonical), "source_records": records, "fixed_cell": [cell[0], cell[1], cell[2]], "refit_job_key": job["key"], "status": status}
        self.synthetic_fixture_count += 1
        return {
            "status": status, "anesthesia": str(anesthesia), "pool_animals": list(canonical),
            "pool_kind": baseline.pool_kind(self.dataset["tables"], anesthesia, canonical),
            "source_records": records, "folds": [], "selection": {"status": "synthetic_fixture_fixed_cell", "selected": {"rho": cell[1], "eta": cell[2]}},
            "cell_scores": {}, "selected": (cell[1], cell[2]),
            "model": entry["model"] if status == "ok" else None,
            "model_params": entry["model"].to_json_dict() if status == "ok" else None,
            "nuisance": pool.get("nuisance_all"), "refit_job": job, "refit_status": status,
            "training_rows": int(pool.get("training_rows", 0) or 0), "errors": list(pool.get("errors") or []),
            "policy_identity": _hash_json(identity_payload), "selector_entry": identity_payload,
            "selector_code_sha256": "synthetic-fixture-only",
        }

    def get(self, anesthesia: str, animals: Sequence[str]) -> dict[str, Any]:
        canonical = baseline.canonical_animals(self.dataset["tables"], anesthesia, list(animals))
        key = (str(anesthesia), canonical)
        if key in self.items:
            return self.items[key]
        roster = baseline.an_universe(self.dataset["tables"], str(anesthesia))
        if canonical == tuple(roster):
            policy = self._full_source_policy(str(anesthesia), canonical)
        elif self.mode == "real_run":
            if self.frozen is not None and key in self.frozen.entries:
                policy = self.frozen.get(str(anesthesia), canonical)
            else:
                policy = self.inner.get(str(anesthesia), canonical)
        elif len(canonical) >= int(self.synthetic_exact_sizes.get(str(anesthesia), len(roster) - 2)):
            policy = self.inner.get(str(anesthesia), canonical)
        else:
            policy = self._synthetic_fixture_policy(str(anesthesia), canonical)
        if str(policy.get("anesthesia")) != str(anesthesia) or tuple(policy.get("pool_animals") or ()) != canonical:
            raise TransportError("source_policy_pool_identity_mismatch", "Source policy does not match the exact requested source-AN pool", {"requested_anesthesia": str(anesthesia), "requested_pool": list(canonical), "policy_anesthesia": policy.get("anesthesia"), "policy_pool": policy.get("pool_animals")})
        if policy.get("status") == "ok":
            if policy.get("model_params") is None:
                policy["model_params"] = policy["model"].to_json_dict()
            policy["source_records"] = baseline.old_data.pool_records(self.dataset["tables"], str(anesthesia), list(canonical))
        self.items[key] = policy
        return policy


class ShapeFitMemo:
    def __init__(self, dataset: Mapping[str, Any], *, mode: str, cache_root: Path,
                 old_selection: Mapping[str, Any], matched_fits: Mapping[str, Any] | None = None):
        self.dataset = dataset
        self.mode = str(mode)
        self.cache_root = Path(cache_root).resolve() / "shape"
        self.old_index = {str(item["fit_identity"]): dict(item) for item in old_selection.get("shape_fits") or [] if item.get("fit_identity")}
        self.card_a_index: dict[str, dict[str, Any]] = {}
        for unit, entry in (matched_fits or {}).get("units", {}).items():
            for model_name, model_record in (entry.get("models") or {}).items():
                if model_name != "X1_matched_eta0" or not isinstance(model_record, Mapping):
                    continue
                identity = model_record.get("fit_identity")
                if identity:
                    self.card_a_index[str(identity)] = {**dict(model_record), "reuse_unit": str(unit), "reuse_model_name": model_name}
        self.items: dict[str, dict[str, Any]] = {}
        self.accesses: list[dict[str, Any]] = []
        self.fresh_fits_this_process = 0
        self.cache_reuses_this_process = 0
        self.reused_old_fit_count = 0
        self.reused_a_fit_count = 0

    def _path(self, identity: str) -> Path:
        return self.cache_root / identity[:2] / f"{identity}.json"

    def _verify_scaling(self, fit: Any, stack: Mapping[str, Any], arm: str,
                        identity: str) -> dict[str, Any]:
        expected = mean_model.WeightedStandardizer.fit(stack[arm], stack["w"])
        mean_diff = float(np.max(np.abs(np.asarray(fit.feature.mean) - np.asarray(expected.mean))))
        scale_diff = float(np.max(np.abs(np.asarray(fit.feature.scale) - np.asarray(expected.scale))))
        rms_diff = float(np.max(np.abs(np.asarray(fit.output_scale) - np.asarray(stack["rms"]))))
        if not np.allclose(fit.feature.mean, expected.mean, atol=1e-12, rtol=1e-12) or not np.allclose(fit.feature.scale, expected.scale, atol=1e-12, rtol=1e-12) or not np.allclose(fit.output_scale, stack["rms"], atol=1e-12, rtol=1e-12):
            raise TransportError("shape_scaler_or_rms_mismatch", "A reused/fitted shape model does not reproduce the frozen source scaler/RMS", {"fit_identity": identity, "arm": arm, "mean_max_abs": mean_diff, "scale_max_abs": scale_diff, "rms_max_abs": rms_diff})
        return {"status": "verified", "mean_max_abs": mean_diff, "scale_max_abs": scale_diff, "rms_max_abs": rms_diff}

    def get(self, anesthesia: str, pool: Sequence[str], arm: str, eta: float,
            stack: Mapping[str, Any], *, purpose: str) -> tuple[Any | None, dict[str, Any]]:
        identity, identity_payload = shape_run._shape_fit_identity(
            self.dataset, str(anesthesia), pool, str(arm), float(eta), stack)
        if identity in self.items:
            item = self.items[identity]
            return item.get("model"), dict(item)
        path = self._path(identity)
        if path.is_file():
            record = matched.read_json(path)
            if record.get("fit_identity") != identity or record.get("identity_payload") != identity_payload:
                raise TransportError("shape_cache_identity_mismatch", "New shape cache is not the exact requested fit", {"fit_identity": identity, "path": _cache_path_reference(path, self.cache_root.parent, self.mode)})
            status = str(record.get("status"))
            if status == "ok":
                model = shape_model.ShapeMixture.from_json_dict(record["parameters"])
                scaling = self._verify_scaling(model, stack, str(arm), identity)
            else:
                model, scaling = None, {"status": "unavailable"}
            item = {"fit_identity": identity, "identity_payload": identity_payload, "status": status, "model": model, "parameters": record.get("parameters"), "origin": "new_shape_cache", "cache_path": _cache_path_reference(path, self.cache_root.parent, self.mode), "scaling_verification": scaling, "purpose": purpose}
            self.cache_reuses_this_process += 1
            self.accesses.append({k: v for k, v in item.items() if k != "model"})
            self.items[identity] = item
            return model, dict(item)
        prior = self.old_index.get(identity)
        origin = None
        source_record: Mapping[str, Any] | None = None
        if prior is not None:
            if prior.get("identity_payload") != identity_payload:
                raise TransportError("old_shape_fit_identity_mismatch", "Pinned old shape fit identity payload differs", {"fit_identity": identity})
            source_record = prior
            origin = "old_shape_selection"
        elif str(arm) == "X1" and identity in self.card_a_index:
            candidate = self.card_a_index[identity]
            if candidate.get("identity_payload") != identity_payload:
                raise TransportError("matched_eta_shape_identity_mismatch", "Card A X1 matched-eta fit is not an exact source identity", {"fit_identity": identity, "reuse_unit": candidate.get("reuse_unit")})
            source_record = candidate
            origin = "matched_eta_X1_matched_eta0"
        if source_record is not None:
            params = source_record.get("parameters")
            if origin == "matched_eta_X1_matched_eta0":
                if source_record.get("failure") is not None or not isinstance(params, Mapping):
                    status = "matched_eta_shape_fit_unavailable"
                    model, scaling = None, {"status": "unavailable"}
                    failure = source_record.get("failure")
                else:
                    try:
                        model = shape_model.ShapeMixture.from_json_dict(params)
                    except (KeyError, TypeError, ValueError, shape_model.ShapeError) as error:
                        status = "matched_eta_shape_fit_unavailable"
                        model, scaling = None, {"status": "unavailable"}
                        failure = {
                            "status": str(getattr(error, "status", type(error).__name__)),
                            "context": dict(getattr(error, "context", {}) or {}),
                        }
                    else:
                        status = "ok"
                        failure = None
                        scaling = self._verify_scaling(model, stack, str(arm), identity)
            else:
                status = str(source_record.get("status"))
                if status != "ok" or not isinstance(params, Mapping):
                    model, scaling = None, {"status": "unavailable"}
                    failure = source_record.get("failure")
                else:
                    model = shape_model.ShapeMixture.from_json_dict(params)
                    scaling = self._verify_scaling(model, stack, str(arm), identity)
                    failure = None
            if model is None:
                item = {"fit_identity": identity, "identity_payload": identity_payload,
                        "status": status, "model": None, "parameters": None,
                        "origin": origin, "purpose": purpose, "failure": failure}
                self.items[identity] = item
                self.accesses.append({k: v for k, v in item.items() if k != "model"})
                return None, dict(item)
            if float(model.eta) != float(eta):
                raise TransportError("shape_fit_eta_mismatch", "Reused shape fit eta differs from its exact identity", {"fit_identity": identity, "expected_eta": eta, "actual_eta": model.eta})
            item = {"fit_identity": identity, "identity_payload": identity_payload, "status": "ok", "model": model, "parameters": dict(params), "origin": origin, "purpose": purpose, "scaling_verification": scaling}
            self.items[identity] = item
            self.accesses.append({k: v for k, v in item.items() if k != "model"})
            if origin == "old_shape_selection":
                self.reused_old_fit_count += 1
            else:
                self.reused_a_fit_count += 1
            return model, dict(item)
        if self.mode == "real_run" and purpose not in {"full_x0_cv", "full_final"}:
            raise TransportError("unplanned_shape_fit_missing", "A required frozen reduced/inner source shape identity is missing; typed refusal, no replacement fit", {"fit_identity": identity, "anesthesia": str(anesthesia), "pool_animals": list(pool), "arm": str(arm), "eta": float(eta), "purpose": purpose})
        if self.mode == "real_run":
            full = tuple(baseline.an_universe(self.dataset["tables"], str(anesthesia)))
            pool_tuple = tuple(str(item) for item in pool)
            allowed_cv = purpose == "full_x0_cv" and str(arm) == "X0" and len(pool_tuple) == len(full) - 1 and set(pool_tuple).issubset(set(full))
            allowed_final = purpose == "full_final" and pool_tuple == full and str(arm) in {"X0", "X1"}
            if not (allowed_cv or allowed_final):
                raise TransportError("unplanned_shape_fit_refused", "Only the 76 full-source X0 CV and four final full-source shape fits are allowed", {"fit_identity": identity, "pool_animals": list(pool_tuple), "arm": arm, "purpose": purpose})
        try:
            model = shape_model.fit_shape(stack[str(arm)], stack["e"], stack["w"], float(eta), stack["rms"])
            params = model.to_json_dict()
            status = "ok"
            failure = None
        except shape_run.EXPECTED_ERRORS as error:
            model = None
            params = None
            status = str(getattr(error, "status", type(error).__name__))
            failure = {"status": status, "context": dict(getattr(error, "context", {}) or {})}
        if model is not None:
            scaling = self._verify_scaling(model, stack, str(arm), identity)
        else:
            scaling = {"status": "unavailable"}
        item = {"fit_identity": identity, "identity_payload": identity_payload, "status": status, "model": model, "parameters": params, "origin": "fresh_fit_this_process", "purpose": purpose, "failure": failure, "scaling_verification": scaling}
        self.items[identity] = item
        self.fresh_fits_this_process += 1
        self.accesses.append({k: v for k, v in item.items() if k != "model"})
        if self.mode == "real_run":
            matched._assert_new_root_path(self.cache_root, "shape cache")
        else:
            matched._assert_not_old_root(self.cache_root)
        record = {"schema": "toyoshima_shape_generalization_transport_shape_cache_v1", "fit_identity": identity, "identity_payload": identity_payload, "fit_kind": str(purpose), "status": status, "failure": failure, "parameters": params}
        matched.write_json_exclusive(path, record)
        return model, dict(item)


def _stack_numeric_check(dataset: Mapping[str, Any], stack: Mapping[str, Any]) -> dict[str, Any]:
    if stack.get("status") != "ok":
        return {"status": str(stack.get("status") or "unavailable"), "reasons": list(stack.get("reasons") or [])}
    expected = shape_model.zero_centered_rms(stack["e"], stack["w"])
    max_diff = float(np.max(np.abs(np.asarray(stack["rms"]) - np.asarray(expected))))
    ordered_records = [record for animal in stack["animals"] for record in stack["animals"][animal]["source_records"]]
    if max_diff > 1e-12:
        raise TransportError("source_rms_reconstruction_mismatch", "Reconstructed source RMS differs from the frozen zero-centered definition", {"max_abs_difference": max_diff})
    return {"status": "verified", "rows": int(stack["rows"]), "normalized_weight_sum": float(stack["weight_sum"]), "unnormalized_weight_sum": float(stack["unnormalized_weight_sum"]), "ordered_source_records": ordered_records, "per_animal_raw_weight_sums": dict(stack["per_animal_raw_weight_sums"]), "rms": _jsonable(stack["rms"]), "rms_max_abs_difference": max_diff, "identity": str(stack["identity"]), "weight_formula": "1/(D_s*R_a*T_r)"}


def _select_source_eta(dataset: Mapping[str, Any], anesthesia: str,
                       pool: Sequence[str], memo: TransportPolicyMemo,
                       fit_memo: ShapeFitMemo, stack_memo: dict[tuple[str, tuple[str, ...]], dict[str, Any]]) -> dict[str, Any]:
    canonical = baseline.canonical_animals(dataset["tables"], anesthesia, list(pool))
    scores: dict[float, list[float | None]] = {float(eta): [] for eta in shape_model.ETA_GRID}
    fold_records: list[dict[str, Any]] = []
    for validation in canonical:
        q = tuple(animal for animal in canonical if animal != validation)
        stack_key = (str(anesthesia), q)
        stack = stack_memo.get(stack_key)
        if stack is None:
            stack = shape_run.build_pool_stack(dataset, str(anesthesia), q, memo)
            stack_memo[stack_key] = stack
        context = shape_run.validation_context(dataset, str(anesthesia), str(validation), q, memo)
        fold = {"validation_animal": str(validation), "fit_pool_animals": list(q), "stack_status": str(stack.get("status") or "unavailable"), "validation_status": str(context.get("status") or "ok"), "scores": {}}
        if stack.get("status") != "ok" or context.get("status"):
            status = str(context.get("status") or stack.get("status") or "source_validation_unavailable")
            for eta in scores:
                scores[eta].append(None)
                fold["scores"][str(eta)] = {"status": status, "nll2": None}
            fold_records.append(fold)
            continue
        feature = np.asarray(context["X0"], dtype=np.float64)
        errors = np.asarray(context["e"], dtype=np.float64)
        indices = np.asarray(context["indices"], dtype=np.int64)
        for eta in scores:
            fit, fit_record = fit_memo.get(str(anesthesia), q, "X0", eta, stack, purpose="full_x0_cv" if (len(canonical) == len(baseline.an_universe(dataset["tables"], str(anesthesia))) and len(q) == len(canonical) - 1) else "source_x0_cv")
            if fit is None:
                scores[eta].append(None)
                fold["scores"][str(eta)] = {"status": fit_record.get("status"), "fit_identity": fit_record.get("fit_identity"), "nll2": None}
                continue
            nll, statuses, failures = shape_run._score_rows(fit, feature, errors, indices, dataset)
            valid = all(status == "scored" and value is not None and math.isfinite(float(value)) for status, value in zip(statuses, nll)) and len(nll) == len(indices) and len(indices) > 0
            value = shape_run._record_equal_mean(np.asarray(nll, dtype=np.float64), indices, dataset["rows"]) if valid else None
            scores[eta].append(value)
            fold["scores"][str(eta)] = {"status": "scored" if value is not None else (failures[0]["status"] if failures else "incomplete_validation_cell"), "fit_identity": fit_record.get("fit_identity"), "nll2": value, "row_count": len(indices)}
        fold_records.append(fold)
    candidates = []
    valid_candidates: dict[float, float] = {}
    for eta in shape_model.ETA_GRID:
        eta = float(eta)
        values = scores[eta]
        complete = len(values) == len(canonical) and all(value is not None and math.isfinite(float(value)) for value in values)
        mean_value = math.fsum(float(value) for value in values) / len(values) if complete and values else None
        candidates.append({"eta": eta, "status": "available" if mean_value is not None else "candidate_unavailable_missing_fold", "mean_source_record_equal_nll2": mean_value, "by_validation_animal": [{"animal": fold["validation_animal"], "nll2": _float_or_none(value)} for fold, value in zip(fold_records, values)]})
        if mean_value is not None:
            valid_candidates[eta] = mean_value
    if not valid_candidates:
        return {"status": "source_x0_cv_unavailable", "selected_eta": None, "candidates": candidates, "folds": fold_records, "pool_animals": list(canonical)}
    selected_eta = min(valid_candidates, key=lambda eta: (valid_candidates[eta], -eta))
    return {"status": "selected", "selected_eta": float(selected_eta), "candidates": candidates, "folds": fold_records, "pool_animals": list(canonical), "tie_rule": "minimum complete mean source record-equal NLL2; tie to larger eta"}


def _weighted(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any]:
    total_mass = math.fsum(float(row["weight"]) for row in rows)
    missing = [int(row["row_index"]) for row in rows if row.get(field) is None]
    if not rows:
        return {"status": "empty_support", "value": None, "weight_sum": total_mass, "missing_row_count": 0}
    if missing:
        return {"status": "support_unavailable_no_renormalization", "value": None, "weight_sum": total_mass, "missing_row_count": len(missing), "missing_row_indices": missing}
    value = math.fsum(float(row["weight"]) * float(row[field]) for row in rows)
    return {"status": "available", "value": value, "weight_sum": total_mass, "missing_row_count": 0}


def _empty_target_slots(dataset: Mapping[str, Any], unit: str,
                        unit_info: Mapping[str, Any],
                        pool_context: Mapping[str, Any], status: str,
                        reason: Any = None) -> list[dict[str, Any]]:
    rows = dataset["rows"]
    weights = dataset["target_row_weight"]
    source_anesthesia = str(pool_context["source_anesthesia"])
    pool_animals = list(pool_context["pool_animals"])
    policy = pool_context["policy"]
    output = []
    for index in _target_rows_by_unit(dataset).get(unit, []):
        row = rows[index]
        target_status = str(row.get("target_status") or "")
        raw_y = row.get("Y")
        try:
            y_array = np.asarray(raw_y, dtype=np.float64)
        except (TypeError, ValueError):
            y_array = np.asarray([], dtype=np.float64)
        label_available = target_status == str(baseline.old_data.STATUS_OBSERVED) and y_array.shape == (2,) and bool(np.isfinite(y_array).all())
        output.append({
            "row_index": int(index), "record_id": str(row["record_id"]),
            "animal": str(unit_info["animal"]), "target_anesthesia": str(unit_info["anesthesia"]),
            "source_anesthesia": source_anesthesia, "unit": unit,
            "weight": float(weights[str(row["record_id"])]),
            "label_status": "observed" if label_available else "missing_label",
            "Y": y_array.tolist() if label_available else None,
            "forecast_status": str(status), "forecast_failure": _jsonable(reason),
            "mP_source": None, "error": None, "X0": None, "X1": None,
            "eta_shape_X0": pool_context.get("eta_shape"),
            "eta_shape_X1": pool_context.get("eta_shape"),
            "eta_P": None if policy.get("selected") is None else float(policy["selected"][1]),
            "rho_P": None if policy.get("selected") is None else float(policy["selected"][0]),
            "nll2_X0": None, "nll2_status_X0": str(status),
            "nll2_X1": None, "nll2_status_X1": str(status),
            "source_pool_animals": pool_animals,
            "source_policy_identity": policy.get("policy_identity"),
        })
    return output


def _target_unit_prediction(dataset: Mapping[str, Any], unit: str,
                            unit_info: Mapping[str, Any], pool_context: Mapping[str, Any]) -> list[dict[str, Any]]:
    policy = pool_context["policy"]
    if policy.get("status") != "ok":
        return _empty_target_slots(dataset, unit, unit_info, pool_context, "source_policy_unavailable", str(policy.get("status")))
    expected_errors = tuple(shape_run.EXPECTED_ERRORS) + (mean_run.MeanError,)
    try:
        entry = baseline.predict_rows(dataset, str(unit_info["anesthesia"]), str(unit_info["animal"]), policy)
    except expected_errors as error:
        return _empty_target_slots(dataset, unit, unit_info, pool_context, str(getattr(error, "status", type(error).__name__)), dict(getattr(error, "context", {}) or {}))
    indices = np.asarray(entry["indices"], dtype=np.int64)
    x0, x1 = shape_run.row_features(dataset, indices, entry["X_b"], entry["d"])
    errors = np.asarray(entry["Y"], dtype=np.float64) - np.asarray(entry["full_mean"], dtype=np.float64)
    target_available = np.asarray(entry["target_available"], dtype=bool)
    arm_values: dict[str, tuple[list[float | None], list[str]]] = {}
    for arm in ("X0", "X1"):
        fit = pool_context.get("models", {}).get(arm)
        if fit is None:
            arm_values[arm] = ([None] * len(indices), [str(pool_context.get("fit_status", {}).get(arm, "shape_model_unavailable"))] * len(indices))
            continue
        feature = x0 if arm == "X0" else x1
        positions = [position for position in range(len(indices)) if target_available[position] and np.isfinite(entry["Y"][position]).all() and np.isfinite(feature[position]).all() and np.isfinite(errors[position]).all()]
        values, statuses, _failures = shape_run._score_rows(fit, feature, errors, indices, dataset, positions=positions)
        for position in range(len(indices)):
            if not target_available[position] or not np.isfinite(entry["Y"][position]).all():
                statuses[position] = "missing_label"
                values[position] = None
        arm_values[arm] = (values, statuses)
    by_index = {int(index): position for position, index in enumerate(indices)}
    rows: list[dict[str, Any]] = []
    global_rows = dataset["rows"]
    target_weight = dataset["target_row_weight"]
    for index in _target_rows_by_unit(dataset).get(unit, []):
        row = global_rows[index]
        position = by_index.get(index)
        forecast_status = "missing_prefix" if position is None else "forecasted"
        raw_label = np.asarray(row.get("Y"), dtype=np.float64)
        label_available = str(row.get("target_status") or "") == str(baseline.old_data.STATUS_OBSERVED) and raw_label.shape == (2,) and bool(np.isfinite(raw_label).all())
        if position is not None:
            label_available = bool(target_available[position]) and np.isfinite(entry["Y"][position]).all()
            y = [float(item) for item in entry["Y"][position]] if label_available else None
        else:
            y = raw_label.tolist() if label_available else None
        mean = None if position is None else [float(item) for item in entry["full_mean"][position]]
        x0_value = None if position is None else np.asarray(x0[position], dtype=np.float64).tolist()
        x1_value = None if position is None else np.asarray(x1[position], dtype=np.float64).tolist()
        error_value = None if y is None or mean is None else (np.asarray(y, dtype=np.float64) - np.asarray(mean, dtype=np.float64)).tolist()
        row_out = {
            "row_index": int(index), "record_id": str(row["record_id"]), "animal": str(unit_info["animal"]), "target_anesthesia": str(unit_info["anesthesia"]), "source_anesthesia": str(pool_context["source_anesthesia"]), "unit": unit,
            "weight": float(target_weight[str(row["record_id"])]), "label_status": "observed" if label_available else "missing_label", "Y": y, "forecast_status": forecast_status,
            "mP_source": mean, "error": error_value, "X0": x0_value, "X1": x1_value,
            "eta_shape_X0": pool_context.get("eta_shape"), "eta_shape_X1": pool_context.get("eta_shape"),
            "eta_P": None if policy.get("selected") is None else float(policy["selected"][1]), "rho_P": None if policy.get("selected") is None else float(policy["selected"][0]),
            "nll2_X0": arm_values["X0"][0][position] if position is not None else None,
            "nll2_status_X0": arm_values["X0"][1][position] if position is not None else "missing_prefix",
            "nll2_X1": arm_values["X1"][0][position] if position is not None else None,
            "nll2_status_X1": arm_values["X1"][1][position] if position is not None else "missing_prefix",
            "source_pool_animals": list(pool_context["pool_animals"]), "source_policy_identity": policy.get("policy_identity"),
        }
        rows.append(row_out)
    return rows


def _build_results(dataset: Mapping[str, Any], rows: list[dict[str, Any]],
                   support: Mapping[str, Any], source_pools: Mapping[str, Mapping[str, Any]],
                   failures: list[dict[str, Any]]) -> dict[str, Any]:
    by_an: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_unit: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_direction: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_an[str(row["target_anesthesia"])].append(row)
        by_unit[str(row["unit"])].append(row)
        direction = f"{row['source_anesthesia']}->{row['target_anesthesia']}"
        by_direction[direction].append(row)

    def summarize_subset(values: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any]:
        aggregate = _weighted(values, field)
        mass = float(aggregate["weight_sum"])
        contribution = aggregate["value"]
        normalized = None if contribution is None or mass <= 0.0 else float(contribution) / mass
        return {
            "status": aggregate["status"],
            "registered_original_weight_mass": mass,
            "original_weight_contribution": contribution,
            "within_subset_original_weighted_mean": normalized,
            "missing_row_count": int(aggregate["missing_row_count"]),
            "missing_row_indices": list(aggregate.get("missing_row_indices") or []),
        }

    def summarize_pair(values: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        x0 = summarize_subset(values, "nll2_X0")
        x1 = summarize_subset(values, "nll2_X1")
        complete = x0["original_weight_contribution"] is not None and x1["original_weight_contribution"] is not None
        mass = float(x0["registered_original_weight_mass"])
        contribution = (float(x1["original_weight_contribution"]) - float(x0["original_weight_contribution"])) if complete else None
        normalized = None if contribution is None or mass <= 0.0 else contribution / mass
        return {
            "registered_original_weight_mass": mass,
            "nll2_X0": x0,
            "nll2_X1": x1,
            "delta_X1_minus_X0": {
                "status": "available" if normalized is not None else "support_unavailable_no_renormalization",
                "original_weight_contribution": contribution,
                "within_subset_original_weighted_mean": normalized,
                "registered_original_weight_mass": mass,
            },
        }

    global_scores = summarize_pair(rows)
    primary = global_scores["delta_X1_minus_X0"]["original_weight_contribution"]
    mse_rows = []
    for row in rows:
        if row.get("Y") is None or row.get("mP_source") is None:
            mse_rows.append({**row, "mse2": None})
        else:
            diff = np.asarray(row["Y"], dtype=np.float64) - np.asarray(row["mP_source"], dtype=np.float64)
            mse_rows.append({**row, "mse2": float(0.5 * np.dot(diff, diff))})
    mse = summarize_subset(mse_rows, "mse2")
    directions = {
        key: {"row_count": len(value), **summarize_pair(value)}
        for key, value in sorted(by_direction.items())
    }
    anesthesia_partition = {
        an: {"unit_count": len({row["unit"] for row in value}), "row_count": len(value), **summarize_pair(value)}
        for an, value in sorted(by_an.items())
    }
    unit_partition = {
        unit: {
            "animal": value[0]["animal"], "target_anesthesia": value[0]["target_anesthesia"],
            "source_anesthesia": value[0]["source_anesthesia"], "row_count": len(value),
            **summarize_pair(value),
        }
        for unit, value in sorted(by_unit.items())
    }
    complete = (primary is not None and len(rows) == int(support["row_count"])
                and all(row.get("forecast_status") == "forecasted" for row in rows))
    return {
        "schema": "toyoshima_shape_generalization_transport_results_v1",
        "status": "scored" if complete else "support_unavailable",
        "artifact_mode": "synthetic_only" if str(dataset.get("artifact_mode")) == "synthetic_only" else "real_run",
        "claim_boundary": "Finite zero-target-domain-fit transport comparison at the current processed-analysis stage only; no universal law identification or scientific PASS.",
        "estimand": "fixed-support original-weighted NLL2(X1)-NLL2(X0) under a shared source-fitted Ppolicy(S) mean and source-only eta_shape0(S)",
        "support": dict(support),
        "row_count": len(rows),
        "source_pool_count": len(source_pools),
        "global_original_weighted_scores": global_scores,
        "primary_delta_X1_minus_X0": {
            "status": "available" if primary is not None else "support_unavailable_no_renormalization",
            "value": primary, "weight_sum": math.fsum(float(row["weight"]) for row in rows),
            "weight_semantics": "unmodified global original weights; total registered mass must remain one",
        },
        "transported_P_MSE2_diagnostic": mse,
        "directions_source_to_target": directions,
        "target_anesthesia_partition": anesthesia_partition,
        "target_unit_partition": unit_partition,
        "failures": failures,
        "rows": rows,
    }


def _policy_record(dataset: Mapping[str, Any], policy: Mapping[str, Any], *, fixture: bool = False) -> dict[str, Any]:
    record = shape_run._policy_lineage(dataset, policy)
    record["selected_model_parameters"] = _jsonable(policy.get("model_params"))
    nuisance = policy.get("nuisance")
    record["source_nuisance_parameters"] = nuisance.to_json_dict() if nuisance is not None and hasattr(nuisance, "to_json_dict") else None
    record["synthetic_fixture_policy"] = bool(fixture)
    return record


def _shape_model_record(item: Mapping[str, Any]) -> dict[str, Any]:
    return {key: _jsonable(value) for key, value in item.items() if key != "model"}


def run_transport(dataset: Mapping[str, Any], *, output_dir: Path,
                  cache_dir: Path, mode: str, old_selection: Mapping[str, Any],
                  matched_fits: Mapping[str, Any] | None = None,
                  synthetic_exact_sizes: Mapping[str, int] | None = None,
                  write_outputs: bool = True) -> dict[str, Any]:
    artifact_mode = str(mode)
    if artifact_mode not in {"real_run", "synthetic_only"}:
        raise TransportError("invalid_artifact_mode", "Unknown transport artifact mode", {"mode": mode})
    support = _validate_cohort(dataset, synthetic=artifact_mode == "synthetic_only")
    cache = TransportPureCache(cache_dir, mode=artifact_mode, allow_legacy=artifact_mode == "real_run")
    cache_plan = cache.plan_full_source_grid(dataset) if artifact_mode == "real_run" else {"status": "synthetic_cache_isolated", "directed_cells": 475}
    memo = TransportPolicyMemo(dataset, cache, old_selection, mode=artifact_mode, synthetic_exact_sizes=synthetic_exact_sizes)
    fit_memo = ShapeFitMemo(dataset, mode=artifact_mode, cache_root=cache_dir, old_selection=old_selection, matched_fits=matched_fits)
    groups = _unit_groups(dataset)
    target_indices = _target_rows_by_unit(dataset)
    source_pool_contexts: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    shape_stack_memo: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    source_pool_summaries: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    for unit, unit_info in groups.items():
        source_anesthesia, pool, overlap = _source_pool(dataset, str(unit_info["anesthesia"]), str(unit_info["animal"]))
        pool_key = (source_anesthesia, pool)
        if pool_key not in source_pool_contexts:
            policy = memo.get(source_anesthesia, pool)
            source_context: dict[str, Any] = {"source_anesthesia": source_anesthesia, "pool_animals": list(pool), "overlap_animal_excluded": bool(overlap), "policy": policy, "status": str(policy.get("status"))}
            if policy.get("status") == "ok":
                stack = shape_stack_memo.get(pool_key)
                if stack is None:
                    stack = shape_run.build_pool_stack(dataset, source_anesthesia, pool, memo)
                    shape_stack_memo[pool_key] = stack
                source_context["stack"] = stack
                source_context["stack_check"] = _stack_numeric_check(dataset, stack)
                if stack.get("status") == "ok":
                    selection = _select_source_eta(dataset, source_anesthesia, pool, memo, fit_memo, shape_stack_memo)
                    source_context["shape_selector"] = selection
                    source_context["eta_shape"] = selection.get("selected_eta")
                    source_context["models"] = {}
                    source_context["model_records"] = {}
                    source_context["fit_status"] = {}
                    if selection.get("status") == "selected":
                        for arm in ("X0", "X1"):
                            fit, record = fit_memo.get(source_anesthesia, pool, arm, float(selection["selected_eta"]), stack, purpose="full_final" if tuple(pool) == tuple(baseline.an_universe(dataset["tables"], source_anesthesia)) else "reduced_final")
                            source_context["models"][arm] = fit
                            source_context["model_records"][arm] = record
                            source_context["fit_status"][arm] = str(record.get("status"))
                    else:
                        source_context["fit_status"] = {"X0": "source_x0_cv_unavailable", "X1": "source_x0_cv_unavailable"}
                else:
                    source_context["shape_selector"] = {"status": "source_stack_unavailable", "selected_eta": None, "reasons": list(stack.get("reasons") or [])}
                    source_context["eta_shape"] = None
                    source_context["models"] = {}
                    source_context["model_records"] = {}
                    source_context["fit_status"] = {"X0": "source_stack_unavailable", "X1": "source_stack_unavailable"}
            else:
                source_context["shape_selector"] = {"status": "source_policy_unavailable", "selected_eta": None}
                source_context["eta_shape"] = None
                source_context["models"] = {}
                source_context["model_records"] = {}
                source_context["fit_status"] = {"X0": "source_policy_unavailable", "X1": "source_policy_unavailable"}
            source_pool_contexts[pool_key] = source_context
            pool_id = _hash_json({"source_anesthesia": source_anesthesia, "pool_animals": list(pool)})
            source_pool_summaries[pool_id] = {
                "pool_id": pool_id, "source_anesthesia": source_anesthesia, "pool_animals": list(pool), "source_records": baseline.old_data.pool_records(dataset["tables"], source_anesthesia, list(pool)), "overlap_physical_target_excluded": bool(overlap),
                "policy_status": str(policy.get("status")), "policy_identity": policy.get("policy_identity"), "selected_P": None if policy.get("selected") is None else {"rho": float(policy["selected"][0]), "eta_P": float(policy["selected"][1])},
                "eta_shape0": source_context.get("eta_shape"), "shape_selector": source_context.get("shape_selector"), "source_stack": source_context.get("stack_check"), "models": {arm: _shape_model_record(item) for arm, item in (source_context.get("model_records") or {}).items()},
            }
        elif overlap and str(unit_info["animal"]) not in source_pool_contexts[pool_key]["pool_animals"]:
            source_pool_contexts[pool_key]["overlap_animal_excluded"] = True
        context = source_pool_contexts[pool_key]
        if context.get("status") != "ok":
            failures.append({"unit": unit, "stage": "source_policy", "status": context.get("status")})
        elif context.get("stack", {}).get("status") != "ok":
            failures.append({"unit": unit, "stage": "source_stack", "status": context.get("stack", {}).get("status"), "reasons": context.get("stack", {}).get("reasons")})
        elif context.get("eta_shape") is None:
            failures.append({"unit": unit, "stage": "source_x0_eta_selection", "status": context.get("shape_selector", {}).get("status")})
        else:
            for arm in ("X0", "X1"):
                if context.get("models", {}).get(arm) is None:
                    failures.append({"unit": unit, "stage": f"shape_{arm}", "status": context.get("fit_status", {}).get(arm)})
    row_outputs: list[dict[str, Any]] = []
    for unit, unit_info in groups.items():
        source_anesthesia, pool, _overlap = _source_pool(dataset, str(unit_info["anesthesia"]), str(unit_info["animal"]))
        context = source_pool_contexts[(source_anesthesia, pool)]
        predicted = _target_unit_prediction(dataset, unit, unit_info, context)
        unavailable = [row for row in predicted if row.get("forecast_status") != "forecasted"]
        if unavailable:
            failures.append({"unit": unit, "stage": "target_forecast", "status": str(unavailable[0].get("forecast_status")), "unavailable_row_count": len(unavailable), "row_indices": [int(row["row_index"]) for row in unavailable], "reason": unavailable[0].get("forecast_failure")})
        row_outputs.extend(predicted)
    row_outputs.sort(key=lambda item: int(item.get("row_index", 10**18)))
    # A typed target failure keeps every original row slot; no support is reweighted.
    if len(row_outputs) != support["row_count"]:
        raise TransportError("target_row_slots_incomplete", "Producer did not retain exactly one output slot per registered target row", {"expected": support["row_count"], "actual": len(row_outputs)})
    results = _build_results(dataset, row_outputs, support, source_pool_summaries, failures)
    policies = []
    for (anesthesia, pool), policy in sorted(memo.items.items(), key=lambda item: (item[0][0], item[0][1])):
        policies.append(_policy_record(dataset, policy, fixture=policy.get("selector_entry", {}).get("schema") == "synthetic_only_fixed_cell_policy_fixture_v1"))
    stack_entries = []
    stack_arrays: dict[str, list[np.ndarray]] = {"X0": [], "X1": [], "e": [], "w": []}
    stack_pool_index: list[np.ndarray] = []
    stack_row_count = 0
    for stack_key, stack in sorted(shape_stack_memo.items(), key=lambda item: (item[0][0], item[0][1])):
        if stack.get("status") != "ok":
            stack_entries.append({"source_anesthesia": stack_key[0], "pool_animals": list(stack_key[1]), "status": str(stack.get("status")), "reasons": list(stack.get("reasons") or [])})
            continue
        pool_idx = len(stack_entries)
        for field in ("X0", "X1", "e", "w"):
            stack_arrays[field].append(np.asarray(stack[field], dtype=np.float64))
        stack_pool_index.append(np.full(int(stack["rows"]), pool_idx, dtype=np.int32))
        stack_row_count += int(stack["rows"])
        stack_entries.append({"source_anesthesia": stack_key[0], "pool_animals": list(stack_key[1]), "status": "ok", "identity": str(stack["identity"]), "rows": int(stack["rows"]), "weight_sum": float(stack["weight_sum"]), "unnormalized_weight_sum": float(stack["unnormalized_weight_sum"]), "rms": _jsonable(stack["rms"]), "animals": _jsonable(stack["animals"]), "ordered_source_records": [rid for animal in stack["animals"] for rid in stack["animals"][animal]["source_records"]]})
    def concatenate(name: str, width: int | None = None) -> np.ndarray:
        if not stack_arrays[name]:
            return np.empty((0, width or 0), dtype=np.float64)
        return np.concatenate(stack_arrays[name], axis=0)
    numerics = {
        "target_row_index": np.asarray([int(row["row_index"]) for row in row_outputs], dtype=np.int64),
        "target_weight": np.asarray([float(row["weight"]) for row in row_outputs], dtype=np.float64),
        "target_Y": np.asarray([[np.nan, np.nan] if row.get("Y") is None else row["Y"] for row in row_outputs], dtype=np.float64),
        "target_mP_source": np.asarray([[np.nan, np.nan] if row.get("mP_source") is None else row["mP_source"] for row in row_outputs], dtype=np.float64),
        "target_error": np.asarray([[np.nan, np.nan] if row.get("error") is None else row["error"] for row in row_outputs], dtype=np.float64),
        "target_X0": np.asarray([[np.nan] * 8 if row.get("X0") is None else row["X0"] for row in row_outputs], dtype=np.float64),
        "target_X1": np.asarray([[np.nan] * 10 if row.get("X1") is None else row["X1"] for row in row_outputs], dtype=np.float64),
        "target_nll2_X0": np.asarray([np.nan if row.get("nll2_X0") is None else float(row["nll2_X0"]) for row in row_outputs], dtype=np.float64),
        "target_nll2_X1": np.asarray([np.nan if row.get("nll2_X1") is None else float(row["nll2_X1"]) for row in row_outputs], dtype=np.float64),
        "target_available": np.asarray([row.get("label_status") == "observed" for row in row_outputs], dtype=np.bool_),
        "stack_X0": concatenate("X0", 8), "stack_X1": concatenate("X1", 10), "stack_error": concatenate("e", 2), "stack_weight": concatenate("w"),
        "stack_pool_index": np.concatenate(stack_pool_index) if stack_pool_index else np.empty((0,), dtype=np.int32),
    }
    fits = {
        "schema": "toyoshima_shape_generalization_transport_fits_v1", "artifact_mode": artifact_mode,
        "input_identity": dataset.get("input_identity"), "producer_code_sha256": matched.sha256_file(Path(__file__)), "entrypoint_code_sha256": matched.sha256_file(NEW_ROOT / "runner.py"),
        "protocol_sha256": matched.sha256_file(PROTOCOL_PATH), "freeze_manifest_sha256": matched.sha256_file(FREEZE_PATH), "source_anesthesia_rule": "sourceAN=1-targetAN; S=sourceRoster minus physical h iff h is in sourceRoster; never compare record_id to h",
        "source_policy_count": len(policies), "source_policies": policies,
        "source_pool_count": len(source_pool_summaries), "source_pools": list(source_pool_summaries.values()),
        "source_stack_count": len(stack_entries), "source_stacks": stack_entries,
        "shape_fit_count": len(fit_memo.accesses), "shape_fits": [_shape_model_record(item) for item in fit_memo.accesses],
        "shape_fit_counts": {"fresh_fits_this_process": fit_memo.fresh_fits_this_process, "cache_reuses_this_process": fit_memo.cache_reuses_this_process, "reused_old_shape_fits": fit_memo.reused_old_fit_count, "reused_matched_eta_shape_fits": fit_memo.reused_a_fit_count},
        "pure_cache_plan": cache_plan, "pure_cache_access_count": len(cache.accesses), "pure_cache_unique_job_count": len({item["job_key"] for item in cache.accesses}), "pure_cache_accesses": cache.accesses,
        "pure_fit_counts": {"fresh_fits_this_process": cache.fresh_fits_this_process, "cache_reuses_this_process": cache.cache_reuses_this_process, "unique_missing_job_keys": len(cache.missing_keys), "synthetic_fixture_policy_count": memo.synthetic_fixture_count},
        "source_weight_formula": "1/(D_s*R_a*T_r), normalized once over source stack; target weights remain the original registered 1/(17*U_a*R_u*T_r)",
        "selection_contract": "Ppolicy source-only nested LOAO; source X0 eta CV over the inherited five eta grid, complete candidate cells only, tie to larger eta; X1 shares selected X0 eta; no target-domain fit or selection",
    }
    if write_outputs:
        output_dir = Path(output_dir).resolve()
        if artifact_mode == "real_run":
            output_dir = matched._assert_new_root_path(output_dir, "transport output")
        else:
            output_dir = matched._assert_not_old_root(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        results_path = output_dir / "results.json"
        fits_path = output_dir / "fits.json"
        numerics_path = output_dir / "numerics.npz"
        matched.write_json_exclusive(results_path, _jsonable(results))
        matched.write_json_exclusive(fits_path, _jsonable(fits))
        with numerics_path.open("xb") as handle:
            np.savez_compressed(handle, **numerics)
            handle.flush()
            os.fsync(handle.fileno())
        manifest = {
            "schema": "toyoshima_shape_generalization_transport_artifact_manifest_v1", "artifact_mode": artifact_mode,
            "files": {name: {"path": name, "sha256": matched.sha256_file(output_dir / name), "bytes": int((output_dir / name).stat().st_size)} for name in ("results.json", "fits.json", "numerics.npz")},
        }
        matched.write_json_exclusive(output_dir / "artifact_manifest.json", manifest)
    return {"results": results, "fits": fits, "numerics": numerics, "state": {"source_pool_contexts": source_pool_contexts, "source_pool_summaries": source_pool_summaries, "policy_memo": memo, "shape_fit_memo": fit_memo, "shape_stack_memo": shape_stack_memo, "groups": groups, "support": support, "cache": cache}}


def _read_pinned_old_selection(dataset: Mapping[str, Any]) -> dict[str, Any]:
    protocol = matched.read_json(PROTOCOL_PATH)
    lineage = protocol["lineage_and_frozen_contract"]
    relative_path = str(lineage["prior_shape_selection"])
    expected_sha256 = str(lineage["prior_shape_selection_sha256"])
    path = REPO_ROOT / relative_path
    actual = matched.sha256_file(path)
    if actual != expected_sha256:
        raise TransportError("old_selection_pin_mismatch", "Pinned old selection artifact hash differs", {"path": relative_path, "expected": expected_sha256, "actual": actual})
    selection = matched.read_json(path)
    if selection.get("input_identity") != dataset.get("input_identity"):
        raise TransportError("old_selection_input_mismatch", "Pinned old shape selection uses a different input identity")
    return selection


def _read_card_a_fits() -> dict[str, Any]:
    actual = matched.sha256_file(A_FITS_PATH)
    if actual != A_FITS_SHA256:
        raise TransportError("matched_eta_fit_bundle_mismatch", "Card A fits bundle differs from the Gate2 accepted source", {"expected": A_FITS_SHA256, "actual": actual, "path": matched._relative(A_FITS_PATH)})
    return matched.read_json(A_FITS_PATH)


def _verify_implementation_release() -> dict[str, Any]:
    frozen = matched.verify_frozen_dependencies()
    actual_protocol = matched.sha256_file(PROTOCOL_PATH)
    actual_freeze = matched.sha256_file(FREEZE_PATH)
    actual_disposition = matched.sha256_file(NEW_ROOT / "review" / "gate2_main_disposition.json")
    actual_report = matched.sha256_file(NEW_ROOT / "review" / "matched_eta_gate2_report_attempt3.json")
    actual_gate2 = matched.sha256_file(NEW_ROOT / "review" / "matched_eta_gate2_execution_receipt.json")
    if actual_protocol != PROTOCOL_SHA256 or actual_freeze != FREEZE_SHA256:
        raise TransportError("transport_design_pin_mismatch", "Frozen B protocol or freeze manifest hash differs")
    if actual_disposition != GATE2_DISPOSITION_SHA256 or actual_report != GATE2_REPORT_SHA256 or actual_gate2 != GATE2_EXECUTION_RECEIPT_SHA256:
        raise TransportError("gate2_provenance_pin_mismatch", "Accepted A Gate2 provenance differs from the implementation release")
    receipt = matched.read_json(IMPLEMENTATION_RELEASE_PATH)
    if receipt.get("schema") != "toyoshima_shape_generalization_transport_implementation_release_v1" or receipt.get("card") != "transport" or receipt.get("human_approval_claimed") is not False:
        raise TransportError("implementation_release_invalid", "B implementation release receipt is not the exact Main authorization record")
    if receipt.get("status") != "IMPLEMENTATION_AND_SYNTHETIC_SMOKE_AUTHORIZED":
        raise TransportError("implementation_release_status_invalid", "B implementation release does not authorize implementation/synthetic-only work", {"status": receipt.get("status")})
    expected_fields = {"protocol_sha256": PROTOCOL_SHA256, "freeze_manifest_sha256": FREEZE_SHA256, "main_disposition_sha256": GATE2_DISPOSITION_SHA256, "gate2_report_sha256": GATE2_REPORT_SHA256, "gate2_execution_receipt_sha256": GATE2_EXECUTION_RECEIPT_SHA256}
    mismatches = {key: {"expected": expected, "actual": receipt.get(key)} for key, expected in expected_fields.items() if receipt.get(key) != expected}
    if mismatches:
        raise TransportError("implementation_release_binding_mismatch", "B implementation receipt binding differs from accepted Gate2 provenance", {"mismatches": mismatches})
    return {"frozen_dependencies": frozen, "protocol_sha256": actual_protocol, "freeze_manifest_sha256": actual_freeze, "main_disposition_sha256": actual_disposition, "gate2_report_sha256": actual_report, "gate2_execution_receipt_sha256": actual_gate2, "implementation_release_sha256": matched.sha256_file(IMPLEMENTATION_RELEASE_PATH)}


def _verify_real_release(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise TransportError("real_release_missing", "Card B real execution requires a separate Main real-release receipt", {"path": str(path)})
    release = matched.read_json(path)
    expected = {
        "schema": "toyoshima_shape_generalization_real_release_v1",
        "card": "transport",
        "status": "REAL_EXECUTION_AUTHORIZED",
        "scope": "transport_real_cohort_fit_prediction_and_score",
        "protocol_sha256": PROTOCOL_SHA256,
        "freeze_manifest_sha256": FREEZE_SHA256,
        "implementation_release_sha256": matched.sha256_file(IMPLEMENTATION_RELEASE_PATH),
        "main_disposition_sha256": GATE2_DISPOSITION_SHA256,
        "human_approval_claimed": False,
    }
    mismatches = {key: {"expected": value, "actual": release.get(key)} for key, value in expected.items() if release.get(key) != value}
    if mismatches:
        raise TransportError("real_release_binding_mismatch", "Card B real release does not bind this frozen implementation and accepted A Gate2 provenance", {"mismatches": mismatches})
    return {"path": matched._relative(path), "sha256": matched.sha256_file(path), "release": release}


def run_real(*, output_dir: Path, cache_dir: Path, release_path: Path) -> dict[str, Any]:
    release_info = _verify_real_release(release_path)
    verified = _verify_implementation_release()
    output_dir, cache_dir = matched._validate_real_paths(output_dir, cache_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dataset = baseline.load_dataset()
    dataset["artifact_mode"] = "real_run"
    support = _validate_cohort(dataset, synthetic=False)
    old_selection = _read_pinned_old_selection(dataset)
    matched_fits = _read_card_a_fits()
    result = run_transport(dataset, output_dir=output_dir, cache_dir=cache_dir, mode="real_run", old_selection=old_selection, matched_fits=matched_fits)
    # The real-output directory is created before the computation only after every authorization and path check.
    # run_transport writes create-only files and never overwrites an existing output.
    receipt = {
        "schema": "toyoshima_shape_generalization_transport_execution_receipt_v1", "card": "transport", "status": result["results"]["status"], "release_receipt": release_info,
        "implementation_release_sha256": verified["implementation_release_sha256"], "protocol_sha256": verified["protocol_sha256"], "freeze_manifest_sha256": verified["freeze_manifest_sha256"], "input_identity": dataset.get("input_identity"), "support": support,
        "output_dir": matched._relative(output_dir), "cache_dir": matched._relative(cache_dir), "results_sha256": matched.sha256_file(output_dir / "results.json"), "fits_sha256": matched.sha256_file(output_dir / "fits.json"), "numerics_sha256": matched.sha256_file(output_dir / "numerics.npz"),
    }
    matched.write_json_exclusive(output_dir / "execution_receipt.json", receipt)
    return {"status": result["results"]["status"], "output_dir": matched._relative(output_dir), "receipt": receipt}


def run_synthetic_smoke() -> dict[str, Any]:
    from experiments.toyoshima_shape_generalization_round.transport.synthetic import run_synthetic_smoke
    return run_synthetic_smoke()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="toyoshima-shape-transport")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--real-run", action="store_true")
    mode.add_argument("--synthetic-smoke", action="store_true")
    mode.add_argument("--synthetic-child", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--release-receipt", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.synthetic_smoke:
            output = run_synthetic_smoke()
        elif args.synthetic_child:
            from experiments.toyoshima_shape_generalization_round.transport.synthetic import run_synthetic_child
            if args.output_dir is None or args.cache_dir is None:
                raise TransportError("synthetic_paths_required", "Synthetic child requires isolated output/cache paths")
            output = run_synthetic_child(args.output_dir, args.cache_dir)
        else:
            if args.output_dir is None or args.cache_dir is None or args.release_receipt is None:
                raise TransportError("real_paths_and_release_required", "Real execution requires output, cache, and a separate Main release receipt")
            output = run_real(output_dir=args.output_dir, cache_dir=args.cache_dir, release_path=args.release_receipt)
        print(json.dumps(_jsonable(output), sort_keys=True))
        return 0
    except TransportError as error:
        print(json.dumps({"status": error.status, "message": str(error), "context": error.context}, sort_keys=True), file=sys.stderr)
        return 2
    except matched.ProducerError as error:
        print(json.dumps({"status": error.status, "message": str(error), "context": error.context}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
