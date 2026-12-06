"""Frozen-source matched-eta residual-shape analysis (Card A only).

This module intentionally imports the numerical builders and K2 model from the
read-only residual-card tree. Real execution is separately gated by a Main
release receipt; ``--synthetic-smoke`` never loads a real input payload.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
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
from experiments.toyoshima_residual_cards.mean import run as mean_run
from experiments.toyoshima_residual_cards.mean import model as mean_model
from experiments.toyoshima_residual_cards.shape import model as shape_model
from experiments.toyoshima_residual_cards.shape import run as shape_run

REPO_ROOT = Path(__file__).resolve().parents[3]
NEW_ROOT = REPO_ROOT / "experiments" / "toyoshima_shape_generalization_round"
CARD_DIR = NEW_ROOT / "matched_eta"
FREEZE_MANIFEST = NEW_ROOT / "freeze_manifest.json"
PROTOCOL = CARD_DIR / "protocol.json"
RESULTS = CARD_DIR / "results.json"
SELECTION = CARD_DIR / "selection_shape.json"
FREEZE_SHA256 = "1ff276f6ed3cbce0ce459c8a004686fe2da7615728779113c9dbc8f04aab16bf"
MAIN_DISPOSITION_SHA256 = "6455ee02136efa2fb70107d05f6ee2dc3601779bbce79e2ac35152df508047b9"
FROZEN_CARD_FILES = {
    "matched_eta/EXPERIMENT_CARD.zh-CN.md": "ff7e54fe6e704fbb71c17aea37ac84548e63903bf14b63f48bee285c0407fca0",
    "matched_eta/protocol.json": "d89154ec1b4d929a25b0e742f0379bdc58a18486fc41c8146910de055e8c9863",
    "transport/EXPERIMENT_CARD.zh-CN.md": "d655fec954e4b02890716e57d71a81f2c7083ea39f189656d7fd5fb747ed7f80",
    "transport/protocol.json": "509ea3c9d55cc3bf4f061ed1006d55a116978521db58aed7591a2878db7319df",
}


class ProducerError(RuntimeError):
    """Typed refusal for a violated frozen-design or execution boundary."""

    def __init__(self, status: str, message: str, context: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.status = status
        self.context = dict(context or {})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ProducerError("invalid_json_artifact", "Expected a JSON object", {"path": str(path)})
    return value
def _assert_not_old_root(path: Path) -> Path:
    resolved = Path(path).resolve()
    for root in (
        REPO_ROOT / "experiments" / "toyoshima_residual_cards",
        REPO_ROOT / "experiments" / "toyoshima_mode_transition_round",
    ):
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            continue
        raise ProducerError("read_only_old_root", "Writes under completed old experiment roots are prohibited", {"path": str(resolved), "old_root": str(root.resolve())})
    return resolved


def _assert_new_root_path(path: Path, label: str) -> Path:
    resolved = _assert_not_old_root(path)
    try:
        relative = resolved.relative_to(NEW_ROOT.resolve())
    except ValueError as error:
        raise ProducerError("real_write_path_outside_new_root", "Real output/cache paths must resolve under the new experiment root", {"label": label, "path": str(resolved)}) from error
    if relative.parts and relative.parts[0] in {"review", "receipts"}:
        raise ProducerError("protected_new_root_path", "Oracle-owned review and receipt paths are not producer output locations", {"label": label, "path": str(resolved)})
    return resolved


def _validate_real_paths(output_dir: Path, cache_dir: Path) -> tuple[Path, Path]:
    output = _assert_new_root_path(output_dir, "output")
    cache = _assert_new_root_path(cache_dir, "cache")
    if output.exists():
        raise ProducerError("real_output_exists", "Refusing to rerun over an existing final output directory", {"path": str(output)})
    if cache.exists() and not cache.is_dir():
        raise ProducerError("real_cache_not_directory", "Real cache path exists but is not a directory", {"path": str(cache)})
    if output == cache or output.is_relative_to(cache) or cache.is_relative_to(output):
        raise ProducerError("real_output_cache_overlap", "Final output and cache directories must not overlap", {"output": str(output), "cache": str(cache)})
    return output, cache




def write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path = _assert_not_old_root(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    try:
        with path.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as error:
        raise ProducerError("unexpected_existing_output", "Refusing to overwrite an existing artifact", {"path": str(path)}) from error


def _relative(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(Path(path))
def _cache_reference(path: Path, artifact_mode: str, shape_cache_root: Path) -> str:
    resolved = Path(path).resolve()
    if artifact_mode == "synthetic_only":
        try:
            return str(resolved.relative_to(Path(shape_cache_root).resolve().parent))
        except ValueError:
            return str(resolved)
    return _relative(resolved)


def verify_frozen_dependencies() -> dict[str, Any]:
    """Verify the freeze and all inherited numerical-code/data-selector pins."""
    if sha256_file(FREEZE_MANIFEST) != FREEZE_SHA256:
        raise ProducerError("freeze_manifest_mismatch", "Freeze manifest changed")
    for rel, expected in FROZEN_CARD_FILES.items():
        actual = sha256_file(NEW_ROOT / rel)
        if actual != expected:
            raise ProducerError("frozen_card_mismatch", "A frozen design file changed", {"path": rel, "expected": expected, "actual": actual})
    protocol = read_json(PROTOCOL)
    contract = protocol["pinned_inherited_contract"]
    pins: list[tuple[str, str]] = []
    for key in ("old_shape_protocol", "old_shape_card", "old_shape_model", "old_shape_run", "old_results", "old_selection", "source_plan"):
        entry = contract[key]
        pins.append((str(entry["path"]), str(entry["sha256"])))
    for path, expected in contract["pure_P_fit_code_sha256"].items():
        pins.append((f"experiments/toyoshima_mode_transition_round/{path}", str(expected)))
    for entry in contract["shared_dependency_hashes"].values():
        pins.append((str(entry["path"]), str(entry["sha256"])))
    problems = []
    for rel, expected in pins:
        actual = sha256_file(REPO_ROOT / rel)
        if actual != expected:
            problems.append({"path": rel, "expected": expected, "actual": actual})
    if problems:
        raise ProducerError("numerical_dependency_mismatch", "A pinned numerical dependency changed", {"problems": problems})
    return {"freeze_manifest_sha256": FREEZE_SHA256, "new_cards": dict(FROZEN_CARD_FILES), "old_dependency_pins": len(pins)}


def _valid_eta_selector(unit: str, entry: Mapping[str, Any]) -> tuple[float, float]:
    try:
        eta0_rec = entry["eta"]["X0"]
        eta1_rec = entry["eta"]["X1"]
        eta0 = float(eta0_rec["eta"])
        eta1 = float(eta1_rec["eta"])
        candidates = eta0_rec["candidates"]
    except (KeyError, TypeError, ValueError) as error:
        raise ProducerError("source_eta_missing", "Pinned source selector metadata is incomplete", {"unit": unit}) from error
    grid = tuple(float(value) for value in shape_model.ETA_GRID)
    if eta0 not in grid or eta1 not in grid:
        raise ProducerError("source_eta_invalid", "Pinned eta is outside the inherited grid", {"unit": unit, "eta0": eta0, "eta1": eta1})
    finite = []
    for key, score in candidates.items():
        try:
            candidate_eta = float(str(key).split("=", 1)[1])
            candidate_score = float(score)
        except (ValueError, TypeError, IndexError):
            continue
        if candidate_eta in grid and math.isfinite(candidate_score):
            finite.append((candidate_score, -candidate_eta, candidate_eta))
    if not finite:
        raise ProducerError("source_eta_candidates_missing", "No finite source-only X0 selector cells", {"unit": unit})
    selected_by_scores = min(finite)[2]
    if eta0 != selected_by_scores:
        raise ProducerError("source_eta_selection_mismatch", "Pinned X0 eta disagrees with its recorded source-only scores", {"unit": unit, "recorded": eta0, "recomputed_from_metadata": selected_by_scores})
    if not math.isfinite(float(eta0_rec.get("score", float("nan")))):
        raise ProducerError("source_eta_score_missing", "Selected source-only X0 score is unavailable", {"unit": unit})
    return eta0, eta1


class ReadOnlyPureCache:
    """Read only exact legacy P jobs; a missing/mismatched cell never refits."""

    def __init__(self, new_shadow_root: Path):
        self.verifier = baseline.CompositeCache(root=new_shadow_root, allow_legacy=True)
        self.legacy = baseline.old_data.FitCache(baseline.LEGACY_ROOT)
        self.accesses: dict[str, dict[str, Any]] = {}

    def load(self, job: Mapping[str, Any]) -> dict[str, Any]:
        if not self.verifier.legacy_eligible(job):
            raise ProducerError("pure_cache_identity_mismatch", "P job is not eligible for the pinned pure cache", {"key": job.get("key")})
        path = Path(self.legacy.path(job))
        if not path.is_file():
            raise ProducerError("pure_cache_missing", "Required frozen P cache cell is absent; fitting/fallback is prohibited", {"key": job.get("key"), "path": _relative(path)})
        payload = self.legacy.load(job)
        if payload is None:
            raise ProducerError("pure_cache_missing", "Required frozen P cache cell is absent", {"key": job.get("key"), "path": _relative(path)})
        self.verifier._verify(job, payload, source="legacy")
        self.accesses[str(job["key"])] = {
            "path": _relative(path), "sha256": sha256_file(path), "job_key": str(job["key"]),
            "anesthesia": str(job["anesthesia"]), "pool_animals": list(job["pool_animals"]),
            "source_records": list(job["source_records"]), "rho": job["rho"], "eta": job["eta"],
            "model": job["model"], "status": str(payload.get("status")),
        }
        return payload

    def store(self, job: Mapping[str, Any], payload: Mapping[str, Any]) -> None:
        raise ProducerError("pure_cache_write_prohibited", "Card A cannot write or refit pure P cells", {"key": job.get("key")})


class FrozenPolicyMemo:
    """Rehydrate prior source P policies from the pinned selector, no reselection."""

    def __init__(self, dataset: Mapping[str, Any], policies: Sequence[Mapping[str, Any]], cache: ReadOnlyPureCache):
        self.dataset = dataset
        self.cache = cache
        self.items: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
        self.entries: dict[tuple[str, tuple[str, ...]], Mapping[str, Any]] = {}
        for item in policies:
            key = (str(item.get("anesthesia")), tuple(str(value) for value in item.get("pool_animals") or []))
            if key in self.entries:
                raise ProducerError("duplicate_source_policy", "Pinned source selector has duplicate P policies", {"key": [key[0], list(key[1])]})
            self.entries[key] = item

    def get(self, anesthesia: str, animals: Sequence[str]) -> dict[str, Any]:
        canonical = baseline.canonical_animals(self.dataset["tables"], anesthesia, animals)
        key = (str(anesthesia), canonical)
        if key in self.items:
            return self.items[key]
        item = self.entries.get(key)
        if item is None:
            raise ProducerError("source_policy_missing", "Required frozen Ppolicy entry is absent", {"anesthesia": key[0], "pool_animals": list(canonical)})
        if item.get("status") != "ok" or item.get("input_identity") != self.dataset.get("input_identity"):
            raise ProducerError("source_policy_identity_mismatch", "Pinned source P policy is not an available exact-input policy", {"anesthesia": key[0], "pool_animals": list(canonical), "status": item.get("status")})
        if dict(item.get("pure_fit_code_identity") or {}) != dict(baseline.PURE_CODE_IDENTITY):
            raise ProducerError("source_policy_code_mismatch", "P policy numerical-code identity differs from the frozen code", {"pool_animals": list(canonical)})
        records = baseline.old_data.pool_records(self.dataset["tables"], str(anesthesia), canonical)
        if list(item.get("source_records") or []) != records:
            raise ProducerError("source_policy_records_mismatch", "P policy source-record order differs", {"pool_animals": list(canonical)})
        selected = item.get("selected") or {}
        rho, eta = float(selected["rho"]), float(selected["eta"])
        job = baseline.pool_job(self.dataset, anesthesia, canonical, ("P", rho, eta))
        refit = item.get("refit") or {}
        if refit.get("key") != job["key"] or list(refit.get("source_records") or []) != records or refit.get("status") != "ok":
            raise ProducerError("source_policy_refit_mismatch", "Pinned P policy refit does not match its exact pure-cache job", {"pool_animals": list(canonical), "expected_key": job["key"], "recorded_key": refit.get("key")})
        folds = [{
            "validation_animal": str(fold["validation_animal"]),
            "fit_animals": list(fold.get("fit_pool_animals") or []),
            "fit_status": str(fold.get("fit_status")),
            "fit_rows": int(fold.get("fit_rows", 0)),
            "fold_jobs_sha256": str(fold.get("fold_jobs_sha256")),
        } for fold in item.get("folds") or []]
        identity_record = {
            "anesthesia": str(anesthesia), "pool_animals": list(canonical),
            "pool_kind": item.get("pool_kind"), "folds": folds,
            "selection": item.get("selection"), "selected": (rho, eta),
            "refit_job": job, "status": str(item.get("status")),
        }
        if baseline.policy_identity(identity_record) != item.get("policy_identity"):
            raise ProducerError("source_policy_identity_mismatch", "P policy identity does not reproduce from its pinned selector entry", {"pool_animals": list(canonical)})
        pure = self.cache.load(job)
        if pure.get("status") != "ok" or not isinstance(pure.get("model"), Mapping):
            raise ProducerError("source_policy_refit_unavailable", "Selected frozen P cache cell is not a successful model", {"key": job["key"], "status": pure.get("status")})
        model = baseline.old_density.ConditionalGMM.from_json_dict(pure["model"])
        nuisance, _weights = baseline.old_runner._fit_nuisance(
            baseline.old_background, self.dataset, records)
        policy = {
            "status": "ok", "anesthesia": str(anesthesia), "pool_animals": list(canonical),
            "pool_kind": item.get("pool_kind"), "source_records": records,
            "folds": folds, "selection": item.get("selection"),
            "selected": (rho, eta), "model": model, "model_params": pure["model"],
            "nuisance": nuisance, "refit_job": job, "refit_status": "ok",
            "training_rows": int(refit.get("training_rows", 0)),
            "policy_identity": str(item["policy_identity"]),
            "selector_entry": item,
        }
        self.items[key] = policy
        return policy


class ExcludingMemo:
    """Per-unit guard that makes the outer target exclusion observable."""

    def __init__(self, memo: Any, dataset: Mapping[str, Any], anesthesia: str, target: str):
        self.memo, self.dataset = memo, dataset
        self.anesthesia, self.target = str(anesthesia), str(target)
        self.used: list[dict[str, Any]] = []

    def get(self, anesthesia: str, animals: Sequence[str]) -> dict[str, Any]:
        canonical = baseline.canonical_animals(self.dataset["tables"], anesthesia, animals)
        if str(anesthesia) != self.anesthesia or self.target in canonical:
            raise ProducerError("source_target_leakage", "Target animal entered a source P policy", {"target": self.target, "policy_pool": list(canonical)})
        policy = self.memo.get(anesthesia, canonical)
        self.used.append({"anesthesia": str(anesthesia), "pool_animals": list(canonical), "policy_identity": policy.get("policy_identity")})
        return policy


def _load_outer_fit(fit_index: Mapping[str, Mapping[str, Any]], identity: str, payload: Mapping[str, Any], unit: str, arm: str) -> Any:
    item = fit_index.get(identity)
    if item is None or item.get("fit_kind") != "outer_selected" or item.get("status") != "ok":
        raise ProducerError("prior_outer_shape_fit_missing", "Required old outer shape fit is absent from the pinned selection artifact", {"unit": unit, "arm": arm, "fit_identity": identity})
    if item.get("identity_payload") != dict(payload):
        raise ProducerError("prior_outer_shape_identity_mismatch", "Old outer shape fit identity payload differs", {"unit": unit, "arm": arm, "fit_identity": identity})
    params = item.get("parameters")
    if not isinstance(params, Mapping):
        raise ProducerError("prior_outer_shape_parameters_missing", "Old outer shape fit has no serialized parameters", {"unit": unit, "arm": arm})
    model = shape_model.ShapeMixture.from_json_dict(params)
    if float(model.eta) != float(payload["eta"]):
        raise ProducerError("prior_outer_shape_eta_mismatch", "Old outer shape parameter eta differs from its identity", {"unit": unit, "arm": arm})
    return model
def _load_prior_outer_fit(fit_index: Mapping[str, Mapping[str, Any]], identity: str, unit: str, arm: str, input_identity: str) -> tuple[Any, dict[str, Any]]:
    item = fit_index.get(identity)
    if item is None or not isinstance(item.get("identity_payload"), Mapping):
        raise ProducerError("prior_outer_shape_fit_missing", "Required old outer shape fit identity is absent", {"unit": unit, "arm": arm, "fit_identity": identity})
    payload = dict(item["identity_payload"])
    computed = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    if computed != identity or payload.get("input_identity") != input_identity or payload.get("arm") != arm:
        raise ProducerError("prior_outer_shape_identity_mismatch", "Old outer fit identity is invalid or belongs to another input/arm", {"unit": unit, "arm": arm, "fit_identity": identity, "computed": computed})
    return _load_outer_fit(fit_index, identity, payload, unit, arm), payload


def _verify_source_numerics(unit: str, dataset: Mapping[str, Any], indices: Sequence[int], stack: Mapping[str, Any], x0_fit: Any, x0_payload: Mapping[str, Any], x1_fit: Any, x1_payload: Mapping[str, Any]) -> dict[str, Any]:
    ordered_records = list(dict.fromkeys(str(dataset["rows"][int(index)]["record_id"]) for index in indices))
    if ordered_records != list(x0_payload.get("ordered_source_records") or []) or ordered_records != list(x1_payload.get("ordered_source_records") or []):
        raise ProducerError("source_stack_record_order_mismatch", "Reconstructed source record order differs from the pinned outer fits", {"unit": unit, "actual": ordered_records, "X0_expected": x0_payload.get("ordered_source_records"), "X1_expected": x1_payload.get("ordered_source_records")})
    expected_rms = np.asarray(shape_model.zero_centered_rms(stack["e"], stack["w"]), dtype=np.float64)
    actual_rms = np.asarray(stack["rms"], dtype=np.float64)
    if not np.allclose(actual_rms, expected_rms, atol=1e-12, rtol=1e-12):
        raise ProducerError("source_stack_rms_mismatch", "Reconstructed source RMS differs from the frozen zero-centered definition", {"unit": unit})
    scaler_differences = {}
    for arm, fit in (("X0", x0_fit), ("X1", x1_fit)):
        expected = mean_model.WeightedStandardizer.fit(stack[arm], stack["w"])
        mean_difference = float(np.max(np.abs(np.asarray(fit.feature.mean) - expected.mean)))
        scale_difference = float(np.max(np.abs(np.asarray(fit.feature.scale) - expected.scale)))
        output_difference = float(np.max(np.abs(np.asarray(fit.output_scale) - actual_rms)))
        scaler_differences[arm] = {"mean_max_abs": mean_difference, "scale_max_abs": scale_difference, "output_scale_max_abs": output_difference}
        if not (np.allclose(fit.feature.mean, expected.mean, atol=1e-12, rtol=1e-12)
                and np.allclose(fit.feature.scale, expected.scale, atol=1e-12, rtol=1e-12)
                and np.allclose(fit.output_scale, actual_rms, atol=1e-12, rtol=1e-12)):
            raise ProducerError("source_stack_scaler_mismatch", "Reconstructed source RMS/scalers differ from the frozen old model", {"unit": unit, "arm": arm, "differences": scaler_differences[arm]})
    return {"status": "verified", "ordered_source_records": ordered_records, "rms_max_abs_difference": float(np.max(np.abs(actual_rms - expected_rms))), "scalers": scaler_differences}




def _fit_index(selection: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    fits = selection.get("shape_fits")
    if not isinstance(fits, list):
        raise ProducerError("prior_shape_fits_missing", "Pinned shape selector artifact has no shape_fits list")
    index: dict[str, Mapping[str, Any]] = {}
    for fit in fits:
        key = str(fit.get("fit_identity"))
        if key in index:
            raise ProducerError("duplicate_shape_fit_identity", "Pinned shape fit identity is duplicated", {"fit_identity": key})
        index[key] = fit
    return index


def _row_key(dataset: Mapping[str, Any], index: int) -> dict[str, Any]:
    row = dataset["rows"][index]
    unit = str(row["unit"])
    return {
        "index": int(index), "record_id": str(row["record_id"]),
        "animal": str(row["animal"]), "anesthesia": unit.rsplit("|", 1)[-1],
        "unit": unit,
        "origin": int(row["current"]), "current": int(row["current"]),
        "target": int(row["target"]),
    }


def _safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _unit_indices(dataset: Mapping[str, Any], anesthesia: str, target: str) -> list[int]:
    records = baseline.old_data.pool_records(dataset["tables"], anesthesia, [target])
    return sorted(index for record in records for index in dataset["rows_by_record"].get(record, []))


def _source_row_indices(dataset: Mapping[str, Any], anesthesia: str, pool: Sequence[str]) -> list[int]:
    indices: list[int] = []
    for animal in pool:
        for record in baseline.old_data.pool_records(dataset["tables"], anesthesia, [animal]):
            indices.extend(index for index in dataset["rows_by_record"].get(record, [])
                           if dataset["rows"][index]["prefix_status"] == baseline.old_data.STATUS_OBSERVED)
    return indices


def _scoreable(entry: Mapping[str, Any]) -> np.ndarray:
    return (np.asarray(entry["target_available"], dtype=bool)
            & np.isfinite(np.asarray(entry["Y"], dtype=np.float64)).all(axis=1)
            & np.isfinite(np.asarray(entry["full_mean"], dtype=np.float64)).all(axis=1))


def _target_policy_real(dataset: Mapping[str, Any], anesthesia: str, target: str, prior: Mapping[str, Any]) -> dict[str, Any]:
    base = mean_run.outer_baseline(dataset, anesthesia, target, prior)
    return {
        "status": "ok", "anesthesia": str(anesthesia), "pool_animals": list(base["source_animals"]),
        "source_records": list(base["source_records"]), "selected": (float(base["rho"]), float(base["eta"])),
        "model": base["model"], "model_params": base["model_params"],
        "nuisance": base["nuisance"], "policy_identity": base["identity"],
        "refit_job": {"key": base["job_key"]}, "anchor": base,
    }


def _target_row_templates(dataset: Mapping[str, Any], unit: str, indices: Sequence[int]) -> dict[int, dict[str, Any]]:
    result = {}
    for index in indices:
        source = dataset["rows"][int(index)]
        weight = float(dataset["target_row_weight"][str(source["record_id"])])
        result[int(index)] = {
            **_row_key(dataset, int(index)), "weight": weight,
            "Y": [_safe_float(v) for v in np.asarray(source["Y"], dtype=np.float64)],
            "m_P": None, "error": None,
            "status": str(source["prefix_status"]),
            "nll_X0": None, "nll_X0_status": "not_scored",
            "nll_matched_X0": None, "nll_matched_X0_status": "not_scored",
            "nll_old_X1": None, "nll_old_X1_status": "not_scored",
            "nll_matched_X1": None, "nll_matched_X1_status": "not_scored",
            "old_nll_X0": None, "old_nll_X0_status": None,
            "old_nll_X1": None, "old_nll_X1_status": None,
            "source_stack_identity_sha256": None,
            "_Y_array": np.asarray(source["Y"], dtype=np.float64),
            "_mP_array": np.full(2, np.nan, dtype=np.float64),
            "_error_array": np.full(2, np.nan, dtype=np.float64),
            "_X0_array": np.full(8, np.nan, dtype=np.float64),
            "_X1_array": np.full(10, np.nan, dtype=np.float64),
            "_available": False,
        }
    return result


def _score_one(fit: Any, x: np.ndarray, e: np.ndarray) -> float | None:
    value = np.asarray(fit.nll(x.reshape(1, -1), e.reshape(1, -1)), dtype=np.float64).reshape(-1)
    if value.size != 1 or not math.isfinite(float(value[0])):
        return None
    return float(value[0])


def _weighted_loss(rows: Sequence[Mapping[str, Any]], field: str, expected_weight: float) -> dict[str, Any]:
    missing = [int(row["index"]) for row in rows if row.get(field) is None or not math.isfinite(float(row[field]))]
    total_weight = math.fsum(float(row["weight"]) for row in rows)
    if abs(total_weight - expected_weight) > 1e-12:
        return {"status": "target_weight_sum_mismatch", "value": None, "missing_rows": missing, "weight_sum": total_weight}
    if missing:
        return {"status": "incomplete_registered_support", "value": None, "missing_rows": missing, "weight_sum": total_weight}
    value = math.fsum(float(row["weight"]) * float(row[field]) for row in rows)
    return {"status": "available", "value": value, "missing_rows": [], "weight_sum": total_weight}


def _contrast(rows: Sequence[Mapping[str, Any]], expected_weight: float) -> dict[str, Any]:
    delta_rows = []
    missing = []
    for row in rows:
        left, right = row.get("nll_X0"), row.get("nll_matched_X1")
        if left is None or right is None:
            missing.append(int(row["index"]))
        else:
            delta_rows.append({"index": row["index"], "weight": row["weight"], "value": float(right) - float(left)})
    weight_sum = math.fsum(float(row["weight"]) for row in rows)
    if abs(weight_sum - expected_weight) > 1e-12:
        return {"status": "target_weight_sum_mismatch", "value": None, "missing_rows": missing, "weight_sum": weight_sum}
    if missing:
        return {"status": "incomplete_registered_support", "value": None, "missing_rows": missing, "weight_sum": weight_sum}
    return {"status": "available", "value": math.fsum(float(row["weight"]) * float(row["value"]) for row in delta_rows), "missing_rows": [], "weight_sum": weight_sum}


def _same_number(actual: Any, expected: Any, *, atol: float, rtol: float) -> bool:
    a, b = _safe_float(actual), _safe_float(expected)
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(a, b, abs_tol=atol, rel_tol=rtol)


def _verify_old_rows(unit: str, rows: Sequence[Mapping[str, Any]], old_unit: Mapping[str, Any]) -> dict[str, Any]:
    old_by_index = {int(item["index"]): item for item in old_unit.get("rows") or []}
    if len(old_by_index) != len(old_unit.get("rows") or []):
        raise ProducerError("prior_result_duplicate_rows", "Pinned prior unit has duplicate row indices", {"unit": unit})
    if {int(row["index"]) for row in rows} != set(old_by_index):
        raise ProducerError("prior_result_support_mismatch", "Current registered rows differ from the prior unit", {"unit": unit})
    max_mean = max_x0 = max_x1 = 0.0
    for row in rows:
        old = old_by_index[int(row["index"])]
        if not _same_number(row["weight"], old.get("weight"), atol=1e-15, rtol=0.0):
            raise ProducerError("prior_weight_mismatch", "Original fixed row weight changed", {"unit": unit, "index": row["index"]})
        for actual, expected in zip(row["Y"], old.get("Y") or []):
            if not _same_number(actual, expected, atol=0.0, rtol=0.0):
                raise ProducerError("prior_target_label_mismatch", "Current target label differs from the pinned prior result", {"unit": unit, "index": row["index"]})
        actual_mean = row.get("m_P")
        expected_mean = old.get("m_P")
        if actual_mean is not None and expected_mean is not None:
            difference = float(np.max(np.abs(np.asarray(actual_mean) - np.asarray(expected_mean))))
            max_mean = max(max_mean, difference)
            if not np.allclose(actual_mean, expected_mean, atol=1e-10, rtol=1e-10):
                raise ProducerError("original_mean_changed", "Recomputed full-P mean differs from frozen H_shape output", {"unit": unit, "index": row["index"], "max_abs_diff": difference})
        for field, actual in (("nll_X0", row.get("nll_X0")), ("nll_X1", row.get("nll_old_X1"))):
            expected = old.get(field)
            if not _same_number(actual, expected, atol=1e-9, rtol=1e-10):
                raise ProducerError("original_score_changed", "Recomputed original score differs from frozen H_shape output", {"unit": unit, "index": row["index"], "field": field, "actual": actual, "expected": expected})
            if field == "nll_X0" and actual is not None:
                max_x0 = max(max_x0, abs(float(actual) - float(expected)))
            if field == "nll_X1" and actual is not None:
                max_x1 = max(max_x1, abs(float(actual) - float(expected)))
        if row.get("nll_X0_status") != old.get("nll_X0_status"):
            raise ProducerError("original_score_status_changed", "Original X0 row status differs from the frozen result", {"unit": unit, "index": row["index"]})
        if row.get("nll_old_X1_status") != old.get("nll_X1_status"):
            raise ProducerError("original_score_status_changed", "Original X1 row status differs from the frozen result", {"unit": unit, "index": row["index"]})
    return {"status": "verified", "max_abs_mean_difference": max_mean, "max_abs_X0_score_difference": max_x0, "max_abs_old_X1_score_difference": max_x1, "rows": len(rows)}


def _policy_lineage(policy: Mapping[str, Any], dataset: Mapping[str, Any], cache_accesses: Mapping[str, Any], anesthesia: str) -> dict[str, Any]:
    pool = list(policy.get("pool_animals") or [])
    folds = []
    for fold in policy.get("folds") or []:
        fit_animals = list(fold.get("fit_animals") or [])
        candidate_jobs = []
        for cell in baseline.P_CELLS:
            job = baseline.pool_job(dataset, anesthesia, fit_animals, cell)
            access = cache_accesses.get(str(job["key"]))
            candidate_jobs.append({"job_key": job["key"], "cell": [job["model"], job["rho"], job["eta"]], "cache": access})
        folds.append({
            "validation_animal": str(fold.get("validation_animal")),
            "fit_animals": fit_animals,
            "fit_status": fold.get("fit_status"),
            "fit_rows": fold.get("fit_rows"),
            "fold_jobs_sha256": fold.get("fold_jobs_sha256"),
            "candidate_jobs": candidate_jobs,
        })
    refit_job = policy.get("refit_job") or {}
    refit_access = cache_accesses.get(str(refit_job.get("key")))
    nuisance = policy.get("nuisance")
    return {
        "status": policy.get("status"),
        "anesthesia": str(anesthesia), "pool_animals": pool,
        "source_records": list(policy.get("source_records") or []),
        "pool_kind": policy.get("pool_kind"),
        "policy_identity": policy.get("policy_identity"),
        "selector_entry": policy.get("selector_entry"),
        "selection": policy.get("selection"),
        "selected": {"rho": float(policy["selected"][0]), "eta": float(policy["selected"][1])},
        "folds": folds,
        "refit": {"job": dict(refit_job), "cache": refit_access, "status": policy.get("refit_status"), "training_rows": policy.get("training_rows")},
        "G_nuisance": nuisance.to_json_dict() if hasattr(nuisance, "to_json_dict") else None,
    }


def run_matched(
    *, dataset: Mapping[str, Any], old_results: Mapping[str, Any], old_selection: Mapping[str, Any],
    selector_path: str, selector_sha256: str, selection_path: str, selection_sha256: str,
    policy_memo: Any, target_policy_provider: Any, shape_cache_root: Path,
    artifact_mode: str, verify_prior_rows: bool = True,
    unit_filter: set[str] | None = None, require_full_support: bool = True,
    expected_weight_override: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    """Run the finite matched-eta policy with the frozen source builders/model."""
    units_meta = old_results.get("units")
    if not isinstance(units_meta, Mapping):
        raise ProducerError("prior_units_missing", "Pinned prior result has no unit selector map")
    fit_index = _fit_index(old_selection)
    shape_cache_root = Path(shape_cache_root)
    _assert_not_old_root(shape_cache_root)
    shape_cache_root.mkdir(parents=True, exist_ok=True)
    groups = baseline.old_data.animal_an_groups(dataset["tables"])
    registered_units = {f"{target}|{anesthesia}" for anesthesia, targets in groups.items() for target in targets}
    if unit_filter is not None and not set(unit_filter).issubset(registered_units):
        raise ProducerError("synthetic_unit_filter_unknown", "Requested synthetic unit filter is not in the registered cohort", {"unknown": sorted(set(unit_filter) - registered_units)})
    all_rows: list[dict[str, Any]] = []
    fit_units: dict[str, Any] = {}
    source_arrays: dict[str, np.ndarray] = {}
    target_array_rows: dict[int, dict[str, Any]] = {}
    verify_units: dict[str, Any] = {}
    eta0_required_x1_cells = 0
    fresh_x1_fits_this_process = 0
    existing_x1_cache_reuses = 0
    exact_reused_x1_fits = 0
    source_stack_failures: list[dict[str, Any]] = []
    new_x1_fit_failures: list[dict[str, Any]] = []
    for anesthesia in sorted(groups):
        for target in groups[anesthesia]:
            unit = f"{target}|{anesthesia}"
            if unit_filter is not None and unit not in unit_filter:
                continue
            old_unit = units_meta.get(unit)
            if old_unit is None:
                raise ProducerError("prior_unit_missing", "Pinned source selector lacks a required target unit", {"unit": unit})
            eta0, eta1 = _valid_eta_selector(unit, old_unit)
            source_pool = [animal for animal in groups[anesthesia] if animal != target]
            if target in source_pool:
                raise ProducerError("source_target_leakage", "Outer source pool contains its target", {"unit": unit})
            excluding_memo = ExcludingMemo(policy_memo, dataset, anesthesia, target)
            old_model_meta = old_unit.get("models") or {}
            x0_id = old_model_meta.get("X0", {}).get("fit_identity")
            x1_old_id = old_model_meta.get("X1", {}).get("fit_identity")
            if not isinstance(x0_id, str) or not isinstance(x1_old_id, str):
                raise ProducerError("prior_outer_shape_identity_missing", "Prior target unit has no frozen X0/X1 fit identities", {"unit": unit})
            stack_indices = _source_row_indices(dataset, anesthesia, source_pool)
            stack = shape_run.build_pool_stack(dataset, anesthesia, source_pool, excluding_memo)
            stack_failure = None
            stack_is_numeric = stack.get("status") == "ok"
            if stack_is_numeric:
                stack_is_numeric = all(
                    np.isfinite(np.asarray(stack[key], dtype=np.float64)).all()
                    for key in ("X0", "X1", "e", "w", "rms")
                ) and np.all(np.asarray(stack["w"], dtype=np.float64) > 0.0)
            if stack_is_numeric:
                if len(stack_indices) != int(stack["e"].shape[0]):
                    raise ProducerError("source_stack_row_order_mismatch", "Source stack row count differs from frozen ordered source rows", {"unit": unit, "rows": len(stack_indices), "stack_rows": int(stack["e"].shape[0])})
                computed_x0_id, x0_payload = shape_run._shape_fit_identity(dataset, anesthesia, source_pool, "X0", eta0, stack)
                computed_x1_id, x1_old_payload = shape_run._shape_fit_identity(dataset, anesthesia, source_pool, "X1", eta1, stack)
                x1_match_id, x1_match_payload = shape_run._shape_fit_identity(dataset, anesthesia, source_pool, "X1", eta0, stack)
                if x0_id != computed_x0_id:
                    raise ProducerError("prior_X0_identity_mismatch", "Frozen old X0 fit identity disagrees with recomputed source stack", {"unit": unit, "expected": computed_x0_id, "recorded": x0_id})
                if x1_old_id != computed_x1_id:
                    raise ProducerError("prior_X1_identity_mismatch", "Frozen old X1 fit identity disagrees with recomputed source stack", {"unit": unit, "expected": computed_x1_id, "recorded": x1_old_id})
                x0_fit = _load_outer_fit(fit_index, x0_id, x0_payload, unit, "X0")
                x1_old_fit = _load_outer_fit(fit_index, x1_old_id, x1_old_payload, unit, "X1")
                source_numeric_verification = _verify_source_numerics(unit, dataset, stack_indices, stack, x0_fit, x0_payload, x1_old_fit, x1_old_payload)
            else:
                stack_failure = {"status": str(stack.get("status") or "source_stack_nonfinite"), "reasons": stack.get("reasons") or []}
                stack = None
                x0_fit, x0_payload = _load_prior_outer_fit(fit_index, x0_id, unit, "X0", str(dataset.get("input_identity")))
                x1_old_fit, x1_old_payload = _load_prior_outer_fit(fit_index, x1_old_id, unit, "X1", str(dataset.get("input_identity")))
                x1_match_id, x1_match_payload = None, None
                source_numeric_verification = {"status": "unavailable", "reason": stack_failure}
            exact_reuse = eta0 == eta1
            matched_cache = None
            match_failure = None
            if not exact_reuse:
                eta0_required_x1_cells += 1
            if exact_reuse:
                if stack is None:
                    x1_match_fit = x1_old_fit
                    x1_match_id, x1_match_payload = x1_old_id, x1_old_payload
                else:
                    x1_match_fit = _load_outer_fit(fit_index, x1_match_id, x1_match_payload, unit, "X1")
                match_status = "reused_exact_identity"
                exact_reused_x1_fits += 1
            elif stack is None:
                x1_match_fit = None
                match_status = "source_stack_unavailable"
                match_failure = stack_failure
            else:
                cache_path = shape_cache_root / f"{x1_match_id}.json"
                if cache_path.is_file():
                    cached = read_json(cache_path)
                    if cached.get("schema") != "toyoshima_shape_generalization_matched_eta_fit_cache_v1" or cached.get("fit_identity") != x1_match_id or cached.get("identity_payload") != x1_match_payload or cached.get("eta") != eta0 or cached.get("arm") != "X1":
                        raise ProducerError("matched_shape_cache_identity_mismatch", "Existing new-root X1 fit cache does not match the exact source identity", {"unit": unit, "path": str(cache_path)})
                    x1_match_fit = shape_model.ShapeMixture.from_json_dict(cached["parameters"])
                    match_status = "reused_exact_new_cache"
                    existing_x1_cache_reuses += 1
                    matched_cache = {"path": _cache_reference(cache_path, artifact_mode, shape_cache_root), "sha256": sha256_file(cache_path)}
                else:
                    try:
                        x1_match_fit = shape_model.fit_shape(stack["X1"], stack["e"], stack["w"], eta0, stack["rms"])
                    except shape_run.EXPECTED_ERRORS as error:
                        x1_match_fit = None
                        match_status = "matched_X1_fit_unavailable"
                        match_failure = {"status": str(getattr(error, "status", type(error).__name__)), "context": dict(getattr(error, "context", {}) or {})}
                    if x1_match_fit is not None:
                        write_json_exclusive(cache_path, {
                            "schema": "toyoshima_shape_generalization_matched_eta_fit_cache_v1",
                            "fit_identity": x1_match_id, "identity_payload": x1_match_payload,
                            "arm": "X1", "eta": eta0, "parameters": x1_match_fit.to_json_dict(),
                        })
                        matched_cache = {"path": _cache_reference(cache_path, artifact_mode, shape_cache_root), "sha256": sha256_file(cache_path)}
                        match_status = "fit_new_eta0"
                        fresh_x1_fits_this_process += 1
            if stack_failure:
                source_stack_failures.append({"unit": unit, **stack_failure})
            if match_failure and stack_failure is None:
                new_x1_fit_failures.append({"unit": unit, **match_failure})
            target_policy = target_policy_provider(dataset, anesthesia, target)
            target_entry = baseline.predict_rows(dataset, anesthesia, target, target_policy)
            indices = _unit_indices(dataset, anesthesia, target)
            row_map = _target_row_templates(dataset, unit, indices)
            block_indices = np.asarray(target_entry["indices"], dtype=np.int64)
            means = np.asarray(target_entry["full_mean"], dtype=np.float64)
            labels = np.asarray(target_entry["Y"], dtype=np.float64)
            errors = labels - means
            x0_target, x1_target = shape_run.row_features(dataset, block_indices, target_entry["X_b"], target_entry["d"])
            scoreable = _scoreable(target_entry) & np.isfinite(errors).all(axis=1)
            positions = [int(value) for value in np.flatnonzero(scoreable)]
            old_x0_scores, old_x0_statuses, _ = shape_run._score_rows(x0_fit, x0_target, errors, block_indices, dataset, positions=positions)
            old_x1_scores, old_x1_statuses, _ = shape_run._score_rows(x1_old_fit, x1_target, errors, block_indices, dataset, positions=positions)
            if x1_match_fit is None:
                matched_x1_scores = [None] * len(block_indices)
                matched_x1_statuses = [match_status] * len(block_indices)
            else:
                matched_x1_scores, matched_x1_statuses, _ = shape_run._score_rows(x1_match_fit, x1_target, errors, block_indices, dataset, positions=positions)
            available = np.asarray(target_entry["target_available"], dtype=bool)
            finite_mean = np.isfinite(means).all(axis=1)
            finite_label = np.isfinite(labels).all(axis=1)
            finite_error = np.isfinite(errors).all(axis=1)
            for position, raw_index in enumerate(block_indices):
                index = int(raw_index)
                row = row_map[index]
                mean_value = means[position].copy()
                row["m_P"] = mean_value.tolist() if finite_mean[position] else None
                row["_mP_array"] = mean_value
                row["_available"] = bool(available[position])
                row["source_stack_identity_sha256"] = stack.get("identity") if stack is not None else None
                row["_Y_array"] = labels[position].copy()
                row["_error_array"] = errors[position].copy() if finite_error[position] else np.full(2, np.nan)
                row["_X0_array"] = x0_target[position].copy()
                row["_X1_array"] = x1_target[position].copy()
                if not available[position]:
                    status = "target_label_unavailable"
                elif not finite_mean[position]:
                    status = "nonfinite_prediction"
                elif not finite_label[position]:
                    status = "nonfinite_label"
                elif not finite_error[position]:
                    status = "nonfinite_score_input"
                else:
                    status = "scored"
                row["status"] = status
                row["nll_X0"] = old_x0_scores[position] if status == "scored" else None
                row["nll_X0_status"] = old_x0_statuses[position] if status == "scored" else status
                row["nll_matched_X0"] = row["nll_X0"]
                row["nll_matched_X0_status"] = row["nll_X0_status"]
                row["nll_old_X1"] = old_x1_scores[position] if status == "scored" else None
                row["nll_old_X1_status"] = old_x1_statuses[position] if status == "scored" else status
                row["nll_matched_X1"] = matched_x1_scores[position] if status == "scored" else None
                row["nll_matched_X1_status"] = matched_x1_statuses[position] if status == "scored" else status
            for index, row in row_map.items():
                if index not in set(block_indices.tolist()):
                    original = dataset["rows"][index]
                    row["status"] = str(original.get("prefix_status", "invalid_prefix"))
                    row["nll_X0_status"] = row["status"]
                    row["nll_matched_X0_status"] = row["status"]
                    row["nll_old_X1_status"] = row["status"]
                    row["nll_matched_X1_status"] = row["status"]
            unit_rows = [row_map[index] for index in sorted(row_map)]
            if verify_prior_rows:
                verify_units[unit] = _verify_old_rows(unit, unit_rows, old_unit)
            all_rows.extend(unit_rows)
            for row in unit_rows:
                target_array_rows[int(row["index"])] = row
            key_tag = hashlib.sha256(unit.encode("utf-8")).hexdigest()[:12]
            prefix = f"source_{key_tag}_"
            if stack is not None:
                for name in ("X0", "X1", "e", "w"):
                    source_arrays[prefix + name] = np.asarray(stack[name], dtype=np.float64)
                source_arrays[prefix + "w_normalized"] = np.asarray(stack["w"], dtype=np.float64)
                source_arrays[prefix + "w_raw"] = np.asarray(stack["w"], dtype=np.float64) * float(stack["unnormalized_weight_sum"])
            for arm, fit in (("X0", x0_fit), ("X1_old", x1_old_fit), ("X1_matched", x1_match_fit)):
                if fit is None:
                    continue
                payload = fit.to_json_dict()
                source_arrays[prefix + arm + "_feature_mean"] = np.asarray(payload["feature"]["mean"], dtype=np.float64)
                source_arrays[prefix + arm + "_feature_scale"] = np.asarray(payload["feature"]["scale"], dtype=np.float64)
                source_arrays[prefix + arm + "_output_scale"] = np.asarray(payload["output_scale"], dtype=np.float64)
            if stack is not None:
                source_arrays[prefix + "rms"] = np.asarray(stack["rms"], dtype=np.float64)
            target_anchor = target_policy.get("anchor") or {}
            target_cache_path = None
            target_cache_sha = None
            if target_anchor.get("cache_file"):
                target_cache_path = str(target_anchor["cache_file"])
                cache_path = REPO_ROOT / "experiments" / "toyoshima_mode_transition_round" / str(target_anchor["cache_file"])
                target_cache_sha = sha256_file(cache_path)
            elif target_anchor.get("synthetic_cache_path"):
                target_cache_path = str(target_anchor["synthetic_cache_path"])
                target_cache_sha = target_anchor.get("synthetic_cache_sha256")
            source_policy_records = []
            for use in excluding_memo.used:
                source_policy = policy_memo.items.get((use["anesthesia"], tuple(use["pool_animals"])))
                if source_policy is None:
                    raise ProducerError("source_policy_lineage_missing", "Used source policy was not retained in the memo", {"unit": unit, "pool": use["pool_animals"]})
                source_policy_records.append(_policy_lineage(source_policy, dataset, getattr(policy_memo, "cache", None).accesses if getattr(policy_memo, "cache", None) is not None and hasattr(policy_memo.cache, "accesses") else {}, anesthesia))
            fit_units[unit] = {
                "selector": {
                    "path": selector_path, "sha256": selector_sha256,
                    "selection_artifact_path": selection_path, "selection_artifact_sha256": selection_sha256,
                    "eta0_X0": eta0, "eta1_original_X1": eta1,
                    "unit_entry_identity": old_model_meta.get("X0", {}).get("fit_identity"),
                    "source_only_X0_candidates": old_unit["eta"]["X0"]["candidates"],
                },
                "source": {
                    "status": "available" if stack is not None else "unavailable",
                    "failure": stack_failure,
                    "ordered_animals": list(source_pool),
                    "ordered_records": [record for animal in source_pool for record in baseline.old_data.pool_records(dataset["tables"], anesthesia, [animal])],
                    "ordered_rows": [_row_key(dataset, index) for index in stack_indices],
                    "stack_identity": stack.get("identity") if stack is not None else None,
                    "rows": int(stack["rows"]) if stack is not None else len(stack_indices),
                    "weight_sum": float(stack["weight_sum"]) if stack is not None else None,
                    "unnormalized_weight_sum": float(stack["unnormalized_weight_sum"]) if stack is not None else None,
                    "per_animal_raw_weight_sums": stack.get("per_animal_raw_weight_sums") if stack is not None else None,
                    "rms": np.asarray(stack["rms"], dtype=np.float64).tolist() if stack is not None else None,
                    "numeric_verification": source_numeric_verification,
                    "oof_policy_uses": excluding_memo.used,
                    "source_policies": source_policy_records,
                    "target_excluded": target not in source_pool and all(target not in p["pool_animals"] for p in excluding_memo.used),
                    "numerics_prefix": prefix,
                },
                "target_P_anchor": {
                    "identity": target_policy.get("policy_identity"),
                    "source_animals": list(target_policy.get("pool_animals") or []),
                    "source_records": list(target_policy.get("source_records") or []),
                    "rho": float(target_policy["selected"][0]), "eta_P": float(target_policy["selected"][1]),
                    "job_key": (target_policy.get("refit_job") or {}).get("key"),
                    "cache_path": target_cache_path, "cache_sha256": target_cache_sha,
                    "model_parameters": target_policy["model"].to_json_dict(),
                    "G_nuisance": target_policy["nuisance"].to_json_dict(),
                },
                "models": {
                    "X0_eta0": {"fit_identity": x0_id, "identity_payload": x0_payload, "origin": "prior_outer_selected", "parameters": x0_fit.to_json_dict()},
                    "X1_original_eta1": {"fit_identity": x1_old_id, "identity_payload": x1_old_payload, "origin": "prior_outer_selected", "parameters": x1_old_fit.to_json_dict()},
                    "X1_matched_eta0": {
                        "fit_identity": x1_match_id, "identity_payload": x1_match_payload,
                        "origin": match_status, "cache": matched_cache,
                        "parameters": x1_match_fit.to_json_dict() if x1_match_fit is not None else None,
                        "failure": match_failure,
                    },
                },
            }
    all_rows.sort(key=lambda row: int(row["index"]))
    expected_weight = (
        float(expected_weight_override) if expected_weight_override is not None
        else math.fsum(float(dataset["target_row_weight"][str(row["record_id"])]) for row in dataset["rows"])
    )
    if require_full_support and (len(all_rows) != len(dataset["rows"]) or len(target_array_rows) != len(dataset["rows"])):
        raise ProducerError("registered_support_mismatch", "Target output does not cover all registered rows", {"registered": len(dataset["rows"]), "computed": len(all_rows)})
    target_arrays = {
        "target_indices": np.asarray([row["index"] for row in all_rows], dtype=np.int64),
        "target_Y": np.asarray([row["_Y_array"] for row in all_rows], dtype=np.float64),
        "target_mP": np.asarray([row["_mP_array"] for row in all_rows], dtype=np.float64),
        "target_errors": np.asarray([row["_error_array"] for row in all_rows], dtype=np.float64),
        "target_weights": np.asarray([row["weight"] for row in all_rows], dtype=np.float64),
        "target_X0": np.asarray([row["_X0_array"] for row in all_rows], dtype=np.float64),
        "target_X1": np.asarray([row["_X1_array"] for row in all_rows], dtype=np.float64),
        "target_available": np.asarray([row["_available"] for row in all_rows], dtype=np.bool_),
        "target_nll_X0": np.asarray([np.nan if row["nll_X0"] is None else row["nll_X0"] for row in all_rows], dtype=np.float64),
        "target_nll_matched_X0": np.asarray([np.nan if row["nll_matched_X0"] is None else row["nll_matched_X0"] for row in all_rows], dtype=np.float64),
        "target_nll_old_X1": np.asarray([np.nan if row["nll_old_X1"] is None else row["nll_old_X1"] for row in all_rows], dtype=np.float64),
        "target_nll_matched_X1": np.asarray([np.nan if row["nll_matched_X1"] is None else row["nll_matched_X1"] for row in all_rows], dtype=np.float64),
    }
    if source_arrays:
        for suffix, aggregate in (("_X0", "source_oof_X0"), ("_X1", "source_oof_X1"), ("_e", "source_oof_errors"), ("_w", "source_weights"), ("_w_raw", "source_weights_raw")):
            values = [source_arrays[key] for key in source_arrays if key.endswith(suffix)]
            if values:
                source_arrays[aggregate] = np.concatenate(values, axis=0)
        rms_values = [source_arrays[key] for key in source_arrays if key.endswith("_rms")]
        if rms_values:
            source_arrays["source_rms"] = np.stack(rms_values, axis=0)
    arrays = {**target_arrays, **source_arrays}
    old_loss_x0 = _weighted_loss(all_rows, "nll_X0", expected_weight)
    old_loss_x1 = _weighted_loss(all_rows, "nll_old_X1", expected_weight)
    matched_loss_x1 = _weighted_loss(all_rows, "nll_matched_X1", expected_weight)
    original_contrast = None
    if old_loss_x0["value"] is not None and old_loss_x1["value"] is not None:
        original_contrast = {"status": "available", "value": old_loss_x1["value"] - old_loss_x0["value"], "weight_sum": expected_weight}
    else:
        original_contrast = {"status": "incomplete_registered_support", "value": None, "weight_sum": expected_weight}
    primary = _contrast(all_rows, expected_weight)
    selector_increment = None
    decomposition_residual = None
    if original_contrast["value"] is not None and matched_loss_x1["value"] is not None and old_loss_x1["value"] is not None:
        selector_increment = old_loss_x1["value"] - matched_loss_x1["value"]
        decomposition_residual = original_contrast["value"] - (primary["value"] + selector_increment)
    public_rows = []
    for row in all_rows:
        public_rows.append({key: value for key, value in row.items() if not key.startswith("_")})
    results_payload = {
        "schema": "toyoshima_shape_generalization_matched_eta_results_v1",
        "artifact_mode": artifact_mode,
        "status": "scored" if primary["value"] is not None else "partial_support",
        "claim_boundary": "incremental d in centered-error shape with the exact original full-P mean; not d-free forecasting, history causality, conditional mutual information, or a pure covariance mechanism",
        "selector_artifact": {"path": selector_path, "sha256": selector_sha256, "selection_artifact_path": selection_path, "selection_artifact_sha256": selection_sha256},
        "processed_input_identity": dataset.get("input_identity"),
        "ordered_target_row_keys": [{key: row[key] for key in ("index", "record_id", "animal", "anesthesia", "unit", "current", "target")} for row in public_rows],
        "contrasts": {
            "delta_original": original_contrast,
            "delta_matched_eta": primary,
            "selector_policy_increment": {"value": selector_increment, "definition": "L(old X1 at eta1)-L(new X1 at eta0); finite selector-policy increment, not unique mechanistic attribution", "status": "available" if selector_increment is not None else "incomplete_registered_support"},
            "decomposition_residual": decomposition_residual,
            "identity": "Delta_original = Delta_matched + [L(old X1 eta1)-L(new X1 eta0)]",
        },
        "verification": {
            "prior_rows": verify_units,
            "eta0_required_X1_refit_cells": eta0_required_x1_cells,
            "fresh_X1_fits_this_process": fresh_x1_fits_this_process,
            "existing_X1_cache_reuses": existing_x1_cache_reuses,
            "exact_reused_X1_fits": exact_reused_x1_fits,
            "source_stack_failures": source_stack_failures,
            "new_X1_fit_failures": new_x1_fit_failures,
            "new_X0_fits": 0, "new_inner_eta_fits": 0, "new_pure_P_fits": 0,
        },
        "rows": public_rows,
        "artifact_manifest_path": "artifact_manifest.json",
    }
    fits_payload = {
        "schema": "toyoshima_shape_generalization_matched_eta_fits_v1",
        "artifact_mode": artifact_mode,
        "source_code": {
            "matched_eta": {"path": _relative(Path(__file__)), "sha256": sha256_file(Path(__file__))},
            "shape_run": {"path": str(shape_run.__file__), "sha256": sha256_file(Path(shape_run.__file__))},
            "shape_model": {"path": str(shape_model.__file__), "sha256": sha256_file(Path(shape_model.__file__))},
            "baseline": {"path": str(baseline.__file__), "sha256": sha256_file(Path(baseline.__file__))},
            "mean_run": {"path": str(mean_run.__file__), "sha256": sha256_file(Path(mean_run.__file__))},
        },
        "processed_input_identity": dataset.get("input_identity"),
        "source_pure_cache_accesses": getattr(getattr(policy_memo, "cache", None), "accesses", {}),
        "units": fit_units,
        "verification": {
            "eta0_required_X1_refit_cells": eta0_required_x1_cells,
            "fresh_X1_fits_this_process": fresh_x1_fits_this_process,
            "existing_X1_cache_reuses": existing_x1_cache_reuses,
            "exact_reused_X1_fits": exact_reused_x1_fits,
            "source_stack_failures": source_stack_failures,
            "new_X1_fit_failures": new_x1_fit_failures,
            "new_X0_fits": 0, "new_inner_eta_fits": 0, "new_pure_P_fits": 0,
        },
        "producer_code_identity": {
            "matched_eta": {"path": _relative(Path(__file__)), "sha256": sha256_file(Path(__file__))},
            "synthetic_harness": {
                "path": _relative(Path(__file__).with_name("matched_eta_synthetic.py")),
                "sha256": sha256_file(Path(__file__).with_name("matched_eta_synthetic.py")),
            } if Path(__file__).with_name("matched_eta_synthetic.py").is_file() else None,
        },
        "imported_numerical_dependencies": {
            "baseline": {"path": str(baseline.__file__), "sha256": sha256_file(Path(baseline.__file__))},
            "mean_model": {"path": str(mean_model.__file__), "sha256": sha256_file(Path(mean_model.__file__))},
            "mean_run": {"path": str(mean_run.__file__), "sha256": sha256_file(Path(mean_run.__file__))},
            "shape_model": {"path": str(shape_model.__file__), "sha256": sha256_file(Path(shape_model.__file__))},
            "shape_run": {"path": str(shape_run.__file__), "sha256": sha256_file(Path(shape_run.__file__))},
        },
    }
    return results_payload, fits_payload, arrays


def write_bundle(output_dir: Path, results_payload: Mapping[str, Any], fits_payload: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir = _assert_not_old_root(output_dir)
    if output_dir.exists():
        if not output_dir.is_dir() or any(output_dir.iterdir()):
            raise ProducerError("unexpected_existing_output", "Refusing to overwrite an existing output directory", {"path": str(output_dir)})
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
    results_path = output_dir / "results.json"
    fits_path = output_dir / "fits.json"
    numerics_path = output_dir / "numerics.npz"
    manifest_path = output_dir / "artifact_manifest.json"
    write_json_exclusive(fits_path, fits_payload)
    with numerics_path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    write_json_exclusive(results_path, results_payload)
    array_manifest = {key: {"shape": list(np.asarray(value).shape), "dtype": str(np.asarray(value).dtype)} for key, value in arrays.items()}
    manifest = {
        "schema": "toyoshima_shape_generalization_matched_eta_artifact_manifest_v1",
        "status": "complete", "artifact_mode": results_payload["artifact_mode"],
        "files": {path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size} for path in (results_path, fits_path, numerics_path)},
        "arrays": array_manifest,
    }
    write_json_exclusive(manifest_path, manifest)
    return manifest


def validate_real_release(path: Path | None) -> dict[str, Any]:
    if path is None or not Path(path).is_file():
        raise ProducerError("real_release_required", "A separate Main real-execution release receipt is required before any real data load")
    receipt = read_json(Path(path))
    protocol_sha = sha256_file(PROTOCOL)
    required = {
        "schema": "toyoshima_shape_generalization_real_release_v1",
        "card": "matched_eta",
        "status": "REAL_EXECUTION_AUTHORIZED",
        "protocol_sha256": protocol_sha,
        "freeze_manifest_sha256": FREEZE_SHA256,
        "main_disposition_sha256": MAIN_DISPOSITION_SHA256,
        "scope": "matched_eta_real_cohort_fit_prediction_and_score",
    }
    mismatches = {key: {"required": expected, "actual": receipt.get(key)} for key, expected in required.items() if receipt.get(key) != expected}
    if mismatches:
        raise ProducerError("real_release_receipt_mismatch", "Main real-release receipt is not valid for this frozen Card A", {"path": str(path), "mismatches": mismatches})
    return {"path": _relative(Path(path)), "sha256": sha256_file(Path(path)), "receipt": receipt}


def load_real_inputs(release: Mapping[str, Any], cache_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], FrozenPolicyMemo, Any, str, str]:
    pins = verify_frozen_dependencies()
    protocol = read_json(PROTOCOL)
    baseline.verify_pure_identity()
    prior = shape_run.prior_results()
    fingerprints = shape_run.design_fingerprints()
    # The frozen loader hashes its named inputs before constructing arrays.
    dataset = baseline.load_dataset()
    if dataset.get("input_identity") != protocol["pinned_inherited_contract"]["processed_input_identity"]:
        raise ProducerError("processed_input_identity_mismatch", "Loaded processed cohort differs from the frozen input identity")
    old_result_pin = protocol["pinned_inherited_contract"]["old_results"]
    old_selection_pin = protocol["pinned_inherited_contract"]["old_selection"]
    old_results_path = REPO_ROOT / old_result_pin["path"]
    old_selection_path = REPO_ROOT / old_selection_pin["path"]
    if sha256_file(old_results_path) != old_result_pin["sha256"] or sha256_file(old_selection_path) != old_selection_pin["sha256"]:
        raise ProducerError("prior_selector_hash_mismatch", "Pinned selector/result artifact changed")
    old_results, old_selection = read_json(old_results_path), read_json(old_selection_path)
    if old_results.get("input_identity") != dataset.get("input_identity") or old_selection.get("input_identity") != dataset.get("input_identity"):
        raise ProducerError("prior_selector_input_mismatch", "Pinned old selectors do not match the processed input")
    cache = ReadOnlyPureCache(Path(cache_dir) / "pure-read-only-shadow")
    memo = FrozenPolicyMemo(dataset, old_selection.get("p_policies") or [], cache)
    return dataset, old_results, old_selection, memo, prior, _relative(old_results_path), _relative(old_selection_path)


def run_real(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir) if args.output_dir else CARD_DIR / "real_run"
    cache_dir = Path(args.cache_dir) if args.cache_dir else CARD_DIR / "cache"
    output_dir, cache_dir = _validate_real_paths(output_dir, cache_dir)
    release = validate_real_release(args.release_receipt)
    verify_frozen_dependencies()
    dataset, old_results, old_selection, memo, prior, result_path, selection_path = load_real_inputs(release, cache_dir)
    result_sha = sha256_file(REPO_ROOT / result_path)
    selection_sha = sha256_file(REPO_ROOT / selection_path)
    provider = lambda ds, anesthesia, target: _target_policy_real(ds, anesthesia, target, prior)
    results_payload, fits_payload, arrays = run_matched(
        dataset=dataset, old_results=old_results, old_selection=old_selection,
        selector_path=result_path, selector_sha256=result_sha,
        selection_path=selection_path, selection_sha256=selection_sha,
        policy_memo=memo, target_policy_provider=provider,
        shape_cache_root=cache_dir / "shape", artifact_mode="real_run", verify_prior_rows=True)
    results_payload["real_release"] = release
    results_payload["dependency_verification"] = {"pins": verify_frozen_dependencies(), "old_shape_design": shape_run.design_fingerprints()}
    write_bundle(output_dir, results_payload, fits_payload, arrays)
    print(json.dumps({"status": results_payload["status"], "artifact_mode": "real_run", "output_dir": _relative(output_dir), "primary": results_payload["contrasts"]["delta_matched_eta"]}, sort_keys=True, allow_nan=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Frozen matched-eta Toyoshima residual-shape Card A")
    parser.add_argument("--synthetic-smoke", action="store_true", help="run the isolated full-CLI synthetic smoke")
    parser.add_argument("--synthetic-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--real-run", action="store_true", help="run only with an explicit Main release receipt")
    parser.add_argument("--release-receipt", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.synthetic_smoke:
            from experiments.toyoshima_shape_generalization_round.matched_eta_synthetic import run_smoke
            return run_smoke()
        if args.synthetic_child:
            from experiments.toyoshima_shape_generalization_round.matched_eta_synthetic import run_child
            if args.output_dir is None or args.cache_dir is None:
                raise ProducerError("synthetic_output_required", "Synthetic child needs isolated output and cache roots")
            return run_child(args.output_dir, args.cache_dir)
        if args.real_run:
            return run_real(args)
        parser.error("choose --synthetic-smoke or --real-run")
    except ProducerError as error:
        print(json.dumps({"status": error.status, "message": str(error), "context": error.context}, sort_keys=True, allow_nan=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
