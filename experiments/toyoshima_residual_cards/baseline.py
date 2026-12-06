"""Fixed shared baseline P-policy layer for the residual cards.

This module owns only pieces that the frozen prior experiment already fixes:
dataset acquisition, pure ``P`` grid cells on the immutable cohort, the whole
``Ppolicy(Q)`` (leave-one-animal-out selection over the 25 ``(rho, eta)`` cells
plus a refit at the selected cell), fully out-of-fold baseline predictions that
require ``Ppolicy(Q - a)`` for every source animal ``a``, and the composite cache
boundary that reads the prior cache read-only but writes only this root.

No residual family, no held-out scoring and no card-level aggregation lives
here: those belong to the two experiment cards and are decided separately.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_key, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from experiments.toyoshima_mode_transition_round import background as old_background
from experiments.toyoshima_mode_transition_round import data as old_data
from experiments.toyoshima_mode_transition_round import density as old_density
from experiments.toyoshima_mode_transition_round import runner as old_runner

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE_ROOT = HERE / "cache" / "fits"
RECEIPTS = HERE / "receipts"
LEGACY_ROOT = ROOT / "experiments" / "toyoshima_mode_transition_round" / "cache" / "fits"

BACKEND = (old_background, old_density)

# Identities of the immutable prior experiment.  A pure P cell is numerically
# determined by (source pool, model, rho, eta, input bytes, fitting code), so a
# job rebuilt with these identities carries exactly the prior experiment's key.
PURE_INPUT_IDENTITY = "b6d5cfe7cd179c25a65746dd6fbe93e17bca0da408d8371c2dc0329e592a9536"
PURE_CODE_IDENTITY = {
    "background.py": "7cf640fc5ef6894a34a20277ddc1eebc2f984d40397e79ad43f6b9ad21a02d56",
    "data.py": "f69988f42bbdfcd7b5d9b6cd1024acd383816e97c94bca9526189b5d4a33b10e",
    "density.py": "000807d2e705fa69031d9ecf6be071b47a923820cc0432c287f137e7ac1a01c4",
    "runner.py": "b8eacb63d0c1273921465a5552cfdde69c7139db90507def3fe0ad87760f69c8",
}

# Frozen P grid in the prior experiment's order: rho-major, eta-minor.
P_CELLS: tuple[tuple[str, float, float], ...] = tuple(
    ("P", float(rho), float(eta))
    for rho in old_data.RHO_GRID
    for eta in old_data.ETA_GRID
)

# A whole baseline policy needs leave-one-animal-out selection, so it needs at
# least four source animals; each inner fit then still has three animals, which
# leaves at least two donors for the own-animal-excluded G cross-fit.
BASE_POLICY_MIN_ANIMALS = 4
INNER_FIT_MIN_ANIMALS = 3


class BaselineError(RuntimeError):
    """A shared-layer contract violation with a machine-readable status."""

    def __init__(self, message: str, *, status: str, context: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.status = str(status)
        self.context = dict(context or {})


# ---------------------------------------------------------------------------
# Dataset and identity guards
# ---------------------------------------------------------------------------


def verify_pure_identity(dataset: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Confirm the live fitting code and (optionally) the dataset identity pins.

    Pure P cells are only interchangeable with the prior cache while both the
    four fitting sources and the verified input bytes are unchanged.  A
    mismatch is reported, never repaired.
    """
    live = old_data.code_identity()
    if dict(live) != dict(PURE_CODE_IDENTITY):
        raise BaselineError(
            "frozen fitting code changed; prior pure-fit keys no longer apply",
            status="pure_code_identity_mismatch",
            context={"expected": dict(PURE_CODE_IDENTITY), "actual": dict(live)},
        )
    if dataset is not None:
        actual = dataset.get("input_identity")
        if actual != PURE_INPUT_IDENTITY:
            raise BaselineError(
                "dataset input identity does not match the frozen experiment",
                status="pure_input_identity_mismatch",
                context={"expected": PURE_INPUT_IDENTITY, "actual": actual},
            )
    return dict(live)


def load_dataset() -> dict[str, Any]:
    """Load the verified in-memory dataset through the frozen loader.

    ``runner.load_dataset`` only verifies the design, hashes the inputs and
    builds the geometry/rows; it writes no receipt, cache or feature file.
    """
    dataset = old_runner.load_dataset()
    verify_pure_identity(dataset)
    return dataset


def an_universe(tables: Mapping[str, Any], anesthesia: str) -> list[str]:
    groups = old_data.animal_an_groups(tables)
    if str(anesthesia) not in groups:
        raise BaselineError(
            "unknown anesthesia stratum",
            status="unknown_anesthesia_stratum",
            context={"anesthesia": str(anesthesia), "strata": sorted(groups)},
        )
    return list(groups[str(anesthesia)])


def canonical_animals(
    tables: Mapping[str, Any],
    anesthesia: str,
    animals: Iterable[str],
) -> tuple[str, ...]:
    """Order pool animals by the frozen stratum roster, never by input order."""
    wanted = {str(animal) for animal in animals}
    universe = an_universe(tables, anesthesia)
    unknown = sorted(wanted - set(universe))
    if unknown:
        raise BaselineError(
            "pool animal outside the anesthesia stratum",
            status="pool_animal_outside_stratum",
            context={"anesthesia": str(anesthesia), "unknown": unknown},
        )
    return tuple(animal for animal in universe if animal in wanted)


def pool_kind(tables: Mapping[str, Any], anesthesia: str, animals: Sequence[str]) -> str:
    """``outer`` for a stratum minus one animal, ``inner`` for every smaller pool."""
    universe = an_universe(tables, anesthesia)
    size = len(canonical_animals(tables, anesthesia, animals))
    if size <= 0 or size >= len(universe):
        raise BaselineError(
            "baseline pool must be a proper subset of its stratum",
            status="invalid_baseline_pool",
            context={"anesthesia": str(anesthesia), "pool_size": size,
                     "stratum_size": len(universe)},
        )
    return "outer" if size == len(universe) - 1 else "inner"


# ---------------------------------------------------------------------------
# Pure P cells through the frozen pool fitter
# ---------------------------------------------------------------------------


def pool_job(
    dataset: Mapping[str, Any],
    anesthesia: str,
    animals: Sequence[str],
    cell: tuple[str, float | None, float],
) -> dict[str, Any]:
    """Rebuild the prior experiment's job (and therefore cache key) for a cell."""
    canonical = canonical_animals(dataset["tables"], anesthesia, animals)
    kind = pool_kind(dataset["tables"], anesthesia, canonical)
    return _job(dataset, kind, anesthesia, canonical, cell)


@functools.lru_cache(maxsize=1)
def _code_identity() -> dict[str, str]:
    """Fitting-code identity, hashed once per process (the tree is immutable)."""
    return dict(old_data.code_identity())


def _job(
    dataset: Mapping[str, Any],
    kind: str,
    anesthesia: str,
    canonical: Sequence[str],
    cell: tuple[str, float | None, float],
) -> dict[str, Any]:
    """The frozen ``_fit_job`` construction with a once-per-process code hash."""
    model, rho, eta = cell
    job = {
        "kind": kind,
        "anesthesia": str(anesthesia),
        "pool_animals": list(canonical),
        "source_records": old_data.pool_records(
            dataset["tables"], str(anesthesia), list(canonical)),
        "model": model,
        "rho": None if rho is None else float(rho),
        "eta": None if eta is None else float(eta),
        "input_identity": dataset.get("input_identity"),
        "code_identity": dict(_code_identity()),
    }
    job["key"] = old_data.job_key(job)
    return job


def fold_jobs_sha256(
    dataset: Mapping[str, Any],
    anesthesia: str,
    animals: Sequence[str],
) -> str:
    keys = [
        pool_job(dataset, anesthesia, animals, cell)["key"]
        for cell in P_CELLS
    ]
    return hashlib.sha256(
        json.dumps(keys, sort_keys=True).encode("utf-8")
    ).hexdigest()


def fit_pool(
    dataset: Mapping[str, Any],
    anesthesia: str,
    animals: Sequence[str],
    cache: Any = None,
    *,
    cells: Sequence[tuple[str, float | None, float]] | None = None,
) -> dict[str, Any]:
    """Fit the requested pure P cells for one source pool.

    The frozen ``_fit_pool`` performs the own-animal-excluded G cross-fit, so the
    training features never use a record of the row's own animal.
    """
    canonical = canonical_animals(dataset["tables"], anesthesia, animals)
    if len(canonical) < INNER_FIT_MIN_ANIMALS:
        raise BaselineError(
            "inner fit pool needs at least three animals",
            status="inner_fit_pool_too_small",
            context={"anesthesia": str(anesthesia), "pool_animals": list(canonical)},
        )
    kind = pool_kind(dataset["tables"], anesthesia, canonical)
    requested = list(P_CELLS if cells is None else cells)
    return old_runner._fit_pool(
        dataset, str(anesthesia), canonical, BACKEND,
        cells=requested, kind=kind, cache=cache,
    )


# ---------------------------------------------------------------------------
# Whole Ppolicy(Q)
# ---------------------------------------------------------------------------


def select(
    dataset: Mapping[str, Any],
    anesthesia: str,
    animals: Sequence[str],
    cache: Any = None,
) -> dict[str, Any]:
    """Fit ``Ppolicy(Q)``: inner animal-wise CV over 25 cells, then one refit.

    The inner selection refuses to average a failed fold: a candidate cell is
    usable only when every validation animal produced a finite score.  The tie
    rule (larger ``eta``, then larger ``rho``) and the record-equal aggregation
    are the frozen ones.
    """
    canonical = canonical_animals(dataset["tables"], anesthesia, animals)
    if len(canonical) < BASE_POLICY_MIN_ANIMALS:
        raise BaselineError(
            "baseline policy pool needs at least four animals",
            status="baseline_pool_too_small",
            context={"anesthesia": str(anesthesia), "pool_animals": list(canonical)},
        )
    kind = pool_kind(dataset["tables"], anesthesia, canonical)
    folds: list[dict[str, Any]] = []
    scores: dict[tuple[float, float], list[float | None]] = {}
    for validation in canonical:
        fit_animals = tuple(animal for animal in canonical if animal != validation)
        pool_result = fit_pool(dataset, anesthesia, fit_animals, cache)
        validation_scores = old_runner._validation_scores(
            dataset, str(anesthesia), validation, pool_result, BACKEND)
        for param, value in validation_scores.get("P", {}).items():
            scores.setdefault(param, []).append(value)
        folds.append({
            "validation_animal": validation,
            "fit_animals": list(fit_animals),
            "fit_status": str(pool_result["status"]),
            "fit_rows": int(pool_result.get("training_rows", 0) or 0),
            "fold_jobs_sha256": fold_jobs_sha256(
                dataset, anesthesia, fit_animals),
        })

    selection = old_runner._select_candidate(scores, "P", len(canonical))
    summary = old_runner._selection_summary("P", selection)
    record: dict[str, Any] = {
        "status": "ok",
        "anesthesia": str(anesthesia),
        "pool_animals": list(canonical),
        "pool_kind": kind,
        "selector_code_sha256": selector_code_sha256(),
        "folds": folds,
        "selection": summary,
        "selected": selection.get("selected"),
        "cell_scores": scores,
        "model": None,
        "nuisance": None,
        "refit_status": None,
        "refit_job": None,
        "training_rows": 0,
        "errors": [],
    }
    if selection["status"] != "selected":
        record["status"] = str(selection["status"])
        record["errors"].append({"status": str(selection["status"]),
                                 "context": {"folds": len(canonical)}})
        record["policy_identity"] = policy_identity(record)
        return record

    rho, eta = selection["selected"]
    cell = ("P", float(rho), float(eta))
    refit = fit_pool(dataset, anesthesia, canonical, cache, cells=[cell])
    entry = refit["models"].get(cell)
    record["refit_job"] = pool_job(dataset, anesthesia, canonical, cell)
    record["training_rows"] = int(refit.get("training_rows", 0) or 0)
    if entry is None:
        status = str(refit.get("status") or "refit_pool_failed")
        record["status"] = status
        record["refit_status"] = status
        record["errors"].extend(
            dict(item) for item in (refit.get("errors") or []))
        if not record["errors"]:
            record["errors"].append({"status": status,
                                     "context": {"cell": list(cell)}})
        record["policy_identity"] = policy_identity(record)
        return record
    if entry.get("status") != "ok":
        status = str(entry["status"])
        record["status"] = status
        record["refit_status"] = status
        record["errors"].append({
            "status": status,
            "context": entry.get("error") or {"cell": list(cell)},
        })
        record["policy_identity"] = policy_identity(record)
        return record

    record["model"] = entry["model"]
    record["nuisance"] = refit.get("nuisance_all")
    record["refit_status"] = "ok"
    record["policy_identity"] = policy_identity(record)
    return record


@functools.lru_cache(maxsize=1)
def selector_code_sha256() -> str:
    """Hash of this selector/combination module, kept out of pure-fit keys.

    Pure P cells stay identified by the frozen fitting code only; the new
    policy/selection layer records its own hash in the selection artifacts.
    """
    return old_data.sha256_file(Path(__file__))


def policy_identity(record: Mapping[str, Any]) -> str:
    """Deterministic identity over everything the fitted policy depends on."""
    selected = record.get("selected")
    payload = {
        "input_identity": PURE_INPUT_IDENTITY,
        "code_identity": dict(sorted(PURE_CODE_IDENTITY.items())),
        "selector_code_sha256": selector_code_sha256(),
        "base_policy_min_animals": BASE_POLICY_MIN_ANIMALS,
        "inner_fit_min_animals": INNER_FIT_MIN_ANIMALS,
        "anes": str(record.get("anesthesia")),
        "pool_animals": list(record.get("pool_animals") or []),
        "pool_kind": record.get("pool_kind"),
        "folds": [
            {"validation_animal": fold["validation_animal"],
             "fit_animals": list(fold["fit_animals"]),
             "fit_status": fold["fit_status"]}
            for fold in record.get("folds", [])
        ],
        "selection": record.get("selection"),
        "selected": None if selected is None else [float(selected[0]), float(selected[1])],
        "refit_key": (record.get("refit_job") or {}).get("key"),
        "status": record.get("status"),
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Fully out-of-fold baseline predictions
# ---------------------------------------------------------------------------


def predict_rows(
    dataset: Mapping[str, Any],
    anesthesia: str,
    animal: str,
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Predict every origin of one animal whose own input prefix is observable.

    A later unusable window invalidates only the origins whose prefix consumes
    it; earlier origins keep their forecasts, and an unavailable future label
    only marks that row as unscorable. The features come from the policy's
    official nuisance (fitted on the policy pool), so this is out-of-fold when
    ``animal`` is absent from that pool.
    """
    tables = dataset["tables"]
    records = old_data.pool_records(tables, str(anesthesia), [animal])
    if not records:
        raise BaselineError(
            "no source record for the predicted animal",
            status="no_rows_for_animal",
            context={"animal": animal, "anesthesia": str(anesthesia)},
        )
    required_rows = sum(
        len(dataset["rows_by_record"].get(record, [])) for record in records)
    block = old_runner._block(dataset, records, policy["nuisance"], old_background)
    invalid = [dict(row) for row in (block.get("invalid_rows") or [])]
    if block.get("status") != old_data.STATUS_OBSERVED:
        raise BaselineError(
            "prediction block has no observable origin",
            status=str(block.get("status")),
            context={"animal": animal, "required_rows": required_rows,
                     "invalid_rows": len(invalid)},
        )
    indices = np.asarray(block["indices"], dtype=np.int64)
    if indices.size == 0:
        raise BaselineError(
            "prediction block has no observable origin",
            status=str(block.get("status")),
            context={"animal": animal, "required_rows": required_rows,
                     "invalid_rows": len(invalid)},
        )
    rho = float(policy["selected"][0])
    X_b = np.asarray(block["X_b"], dtype=np.float64)
    Y = np.asarray(block["Y"], dtype=np.float64)
    d = np.asarray(block["d"], dtype=np.float64)
    g = np.asarray(block["g"], dtype=np.float64)
    full_mean = np.asarray(
        policy["model"].conditional(X_b, shift=g + rho * d).mean,
        dtype=np.float64,
    )
    if not np.isfinite(full_mean).all():
        raise BaselineError(
            "non-finite baseline forecast",
            status="nonfinite_forecast",
            context={"animal": animal, "rows": int(indices.size)},
        )
    return {
        "status": "ok",
        "animal": str(animal),
        "record_ids": list(records),
        "indices": indices,
        "required_rows": int(required_rows),
        "missing_rows": int(required_rows - indices.size),
        "invalid_rows": invalid,
        "X_b": X_b,
        "Y": Y,
        "d": d,
        "g": g,
        "rho": rho,
        "full_mean": full_mean,
        "target_available": np.asarray(block["target_available"], dtype=bool),
    }


def row_support_problem(entry: Mapping[str, Any]) -> dict[str, Any] | None:
    """Why a prediction block is unusable as a complete training stack.

    A complete source stack needs every registered row of the animal with an
    observable own prefix and an available label; a partial stack must never be
    fitted.
    """
    if entry.get("invalid_rows"):
        first = entry["invalid_rows"][0]
        return {"status": str(first.get("reason", "invalid_prefix")),
                "invalid_rows": len(entry["invalid_rows"]),
                "records": sorted({str(row.get("record_id")) for row in entry["invalid_rows"]})}
    if int(entry["indices"].size) != int(entry["required_rows"]):
        return {"status": "partial_source_rows",
                "required_rows": int(entry["required_rows"]),
                "usable_rows": int(entry["indices"].size)}
    unavailable = int((~np.asarray(entry["target_available"], dtype=bool)).sum())
    if unavailable:
        return {"status": old_data.STATUS_NONFINITE_WINDOW,
                "unavailable_labels": unavailable}
    return None


def oof_baseline(
    dataset: Mapping[str, Any],
    anesthesia: str,
    animals: Sequence[str],
    cache: Any = None,
) -> dict[str, Any]:
    """Baseline predictions whose model never saw the predicted animal.

    For every animal ``a`` in the pool the whole ``Ppolicy(Q - a)`` is refitted,
    including its own hyperparameter selection, so neither the coefficients nor
    the chosen ``(rho, eta)`` reuse information from ``a``.
    """
    canonical = canonical_animals(dataset["tables"], anesthesia, animals)
    if len(canonical) - 1 < BASE_POLICY_MIN_ANIMALS:
        raise BaselineError(
            "out-of-fold baselines need at least five animals in the pool",
            status="oof_pool_too_small",
            context={"anesthesia": str(anesthesia), "pool_animals": list(canonical)},
        )
    entries: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    parts: list[dict[str, np.ndarray]] = []
    expected_errors = (
        BaselineError,
        old_density.DensityError,
        old_background.BackgroundError,
        np.linalg.LinAlgError,
        FloatingPointError,
    )
    for animal in canonical:
        policy_animals = [item for item in canonical if item != animal]
        policy = select(dataset, anesthesia, policy_animals, cache)
        if policy["status"] != "ok":
            failures.append({
                "animal": animal,
                "stage": "baseline_policy",
                "status": str(policy["status"]),
                "policy_identity": policy["policy_identity"],
                "errors": list(policy["errors"]),
            })
            continue
        if animal in policy["pool_animals"]:
            raise BaselineError(
                "baseline pool contains the predicted animal",
                status="oof_leak",
                context={"animal": animal, "pool_animals": policy["pool_animals"]},
            )
        try:
            predicted = predict_rows(dataset, anesthesia, animal, policy)
        except expected_errors as error:
            failures.append({
                "animal": animal,
                "stage": "forecast",
                "status": str(getattr(error, "status", type(error).__name__)),
                "context": dict(getattr(error, "context", {}) or {}),
                "policy_identity": policy["policy_identity"],
            })
            continue
        entry = dict(predicted)
        entry.update({
            "baseline_pool_animals": list(policy["pool_animals"]),
            "baseline_selected": {
                "rho": float(policy["selected"][0]),
                "eta": float(policy["selected"][1]),
            },
            "baseline_refit_job_key": policy["refit_job"]["key"],
            "policy_identity": policy["policy_identity"],
        })
        problem = row_support_problem(entry)
        if problem is not None:
            failures.append({
                "animal": animal,
                "stage": "source_rows",
                "policy_identity": policy["policy_identity"],
                **problem,
            })
        entries[animal] = entry
        parts.append({
            name: entry[name]
            for name in ("indices", "X_b", "Y", "d", "g", "full_mean",
                         "target_available")
        })
        parts[-1]["rho"] = np.full(
            int(entry["indices"].size), float(entry["rho"]), dtype=np.float64)

    # A training stack is usable only when every planned source animal has all
    # of its registered rows with observable prefixes and available labels.
    complete = len(entries) == len(canonical) and not failures
    merged = _concat_parts(parts) if complete else None
    return {
        "status": "ok" if complete else "incomplete",
        "anesthesia": str(anesthesia),
        "pool_animals": list(canonical),
        "complete": complete,
        "usable_for_training": complete,
        "animals": entries,
        "failures": failures,
        "rows": merged,
        "identity": oof_identity(canonical, anesthesia, entries, failures),
    }


def _concat_parts(parts: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    names = ("indices", "X_b", "Y", "d", "g", "rho", "full_mean", "target_available")
    if not parts:
        empty: dict[str, np.ndarray] = {
            name: np.zeros((0,), dtype=np.float64) for name in names
        }
        empty["indices"] = np.zeros((0,), dtype=np.int64)
        empty["target_available"] = np.zeros((0,), dtype=bool)
        for name in ("X_b", "Y", "d", "g", "full_mean"):
            empty[name] = np.zeros((0, 2), dtype=np.float64)
        return empty
    return {name: np.concatenate([part[name] for part in parts], axis=0)
            for name in names}


def oof_identity(
    animals: Sequence[str],
    anesthesia: str,
    entries: Mapping[str, Mapping[str, Any]],
    failures: Sequence[Mapping[str, Any]],
) -> str:
    payload = {
        "input_identity": PURE_INPUT_IDENTITY,
        "code_identity": dict(sorted(PURE_CODE_IDENTITY.items())),
        "selector_code_sha256": selector_code_sha256(),
        "base_policy_min_animals": BASE_POLICY_MIN_ANIMALS,
        "anesthesia": str(anesthesia),
        "pool_animals": list(animals),
        "policies": {
            animal: {
                "policy_identity": entry["policy_identity"],
                "refit_job_key": entry["baseline_refit_job_key"],
                "selected": entry["baseline_selected"],
            }
            for animal, entry in entries.items()
        },
        "failures": [
            {"animal": item["animal"], "status": item["status"],
             "policy_identity": item["policy_identity"]}
            for item in failures
        ],
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Composite cache: new root writable, prior cache read-only
# ---------------------------------------------------------------------------


class CompositeCache:
    """Fit cache that writes only this root and reads the prior cache read-only.

    Pure P cells are numerically fixed by the frozen fitting code and the
    verified inputs, so a job rebuilt with the pinned identities may legitimately
    reuse a prior payload.  Every payload is checked against the job before use,
    and nothing is ever written under the prior root.
    """

    SCHEMA = "toyoshima_residual_cards_fit_cache_v1"
    LEGACY_SCHEMA = "toyoshima_mode_transition_round_fit_cache_v1"

    def __init__(
        self,
        root: Path | None = None,
        legacy_root: Path | None = None,
        *,
        allow_legacy: bool = True,
    ):
        self.root = Path(root) if root is not None else CACHE_ROOT
        self.legacy_root = Path(legacy_root) if legacy_root is not None else LEGACY_ROOT
        self.allow_legacy = bool(allow_legacy)
        self.stats = {"new": 0, "legacy": 0, "miss": 0, "stored": 0}
        self._legacy: Any = None

    # -- paths ------------------------------------------------------------
    def path(self, job: Mapping[str, Any]) -> Path:
        key = str(job["key"])
        return self.root / f"AN{job['anesthesia']}" / key[:2] / f"{key}.json"

    def _legacy_cache(self) -> Any:
        if self._legacy is None:
            self._legacy = old_data.FitCache(self.legacy_root)
        return self._legacy

    def legacy_eligible(self, job: Mapping[str, Any]) -> bool:
        return (
            self.allow_legacy
            and job.get("input_identity") == PURE_INPUT_IDENTITY
            and dict(job.get("code_identity") or {}) == PURE_CODE_IDENTITY
        )

    # -- load / store -----------------------------------------------------
    def load(self, job: Mapping[str, Any]) -> dict[str, Any] | None:
        path = self.path(job)
        if path.is_file():
            payload = old_data.read_json(path)
            self._verify(job, payload, source="new")
            self.stats["new"] += 1
            return payload
        if self.legacy_eligible(job):
            payload = self._legacy_cache().load(job)
            if payload is not None:
                self._verify(job, payload, source="legacy")
                self.stats["legacy"] += 1
                return payload
        self.stats["miss"] += 1
        return None

    def store(self, job: Mapping[str, Any], payload: Mapping[str, Any]) -> Path:
        path = self.path(job)
        if path.is_file():
            existing = old_data.read_json(path)
            self._verify(job, existing, source="new")
            return path
        record = {
            "schema": self.SCHEMA,
            "key": job["key"],
            "model": job["model"],
            "anesthesia": job["anesthesia"],
            "pool_animals": list(job["pool_animals"]),
            "source_records": [str(item) for item in job["source_records"]],
            "pool_kind": job.get("kind"),
            "rho": job["rho"],
            "eta": job["eta"],
            "input_identity": job["input_identity"],
            "code_identity": dict(job["code_identity"]),
            **dict(payload),
        }
        # Only this root is ever written; the prior root stays read-only.
        if self.root == self.legacy_root or self.root.is_relative_to(self.legacy_root):
            raise BaselineError(
                "refusing to write inside the prior experiment cache",
                status="legacy_write_refused",
                context={"root": str(self.root)},
            )
        self.stats["stored"] += 1
        old_data.write_create_only(path, record)
        return path

    def presence(self, job: Mapping[str, Any]) -> str:
        """Where a cell already exists, without reading any payload."""
        if self.path(job).is_file():
            return "new"
        if self.legacy_eligible(job) and Path(
                self._legacy_cache().path(job)).is_file():
            return "legacy"
        return "missing"

    def _verify(self, job: Mapping[str, Any], payload: Mapping[str, Any], *, source: str) -> None:
        problems: list[str] = []
        if payload.get("key") != job.get("key"):
            problems.append("key")
        if str(payload.get("anesthesia")) != str(job.get("anesthesia")):
            problems.append("anesthesia")
        if payload.get("rho") != job.get("rho") or payload.get("eta") != job.get("eta"):
            problems.append("cell")
        if payload.get("input_identity") != job.get("input_identity"):
            problems.append("input_identity")
        if dict(payload.get("code_identity") or {}) != dict(job.get("code_identity") or {}):
            problems.append("code_identity")
        if [str(item) for item in payload.get("source_records") or []] != [
            str(item) for item in job.get("source_records") or []
        ]:
            problems.append("source_records")
        if source == "legacy" and payload.get("schema") != self.LEGACY_SCHEMA:
            problems.append("legacy_schema")
        if source == "new" and payload.get("schema") != self.SCHEMA:
            problems.append("new_schema")
        if problems:
            raise BaselineError(
                f"cache payload does not match the job ({source})",
                status="cache_identity_mismatch",
                context={"problems": problems, "key": job.get("key"), "source": source},
            )


# ---------------------------------------------------------------------------
# Coverage plan (no fitting)
# ---------------------------------------------------------------------------


def residual_pools(tables: Mapping[str, Any]) -> dict[str, Any]:
    """The prior experiment's pool structure, reused as the residual pool grid."""
    return {
        "calibration": old_data.two_held_out_pools(tables),
        "outer": old_data.outer_pools(tables),
    }


def baseline_coverage(
    dataset: Mapping[str, Any],
    cache: Any = None,
) -> dict[str, Any]:
    """Enumerate the pure P cells the OOF baseline layer would need.

    Covers the selection rule of the shared layer only: for every residual
    pool, each source animal's baseline needs ``Ppolicy(pool - animal)``, whose
    inner CV reaches two smaller levels, and the pool's own evaluation baseline
    needs a third.  No fit is performed; the result is a coverage plan, not a
    promise about a card's demand.
    """
    tables = dataset["tables"]
    pools = residual_pools(tables)
    wanted: dict[str, dict[str, Any]] = {}

    def note(anesthesia: str, animals: Sequence[str], role: str) -> None:
        canonical = canonical_animals(tables, anesthesia, animals)
        if len(canonical) < INNER_FIT_MIN_ANIMALS:
            return
        kind = pool_kind(tables, anesthesia, canonical)
        for cell in P_CELLS:
            job = _job(dataset, kind, anesthesia, canonical, cell)
            entry = wanted.get(job["key"])
            if entry is None:
                wanted[job["key"]] = {
                    "anesthesia": str(anesthesia),
                    "pool_animals": list(canonical),
                    "pool_size": len(canonical),
                    "pool_kind": kind,
                    "rho": float(cell[1]),
                    "eta": float(cell[2]),
                    "roles": [role],
                }
            elif role not in entry["roles"]:
                entry["roles"].append(role)

    for pool in pools["calibration"]:
        anesthesia = pool["anesthesia"]
        source = canonical_animals(tables, anesthesia, pool["pool_animals"])
        # Training residuals: each source animal needs its own excluded policy.
        for animal in source:
            policy_pool = [item for item in source if item != animal]
            for validation in policy_pool:
                note(anesthesia, [item for item in policy_pool if item != validation],
                     "calibration_train_cv")
            note(anesthesia, policy_pool, "calibration_train_refit")
        # Held-out rows of this pool use the pool's own policy.
        for validation in source:
            note(anesthesia, [item for item in source if item != validation],
                 "calibration_validation_cv")
        note(anesthesia, source, "calibration_validation_refit")

    for pool in pools["outer"]:
        anesthesia = pool["anesthesia"]
        target = str(pool["target_animal"])
        universe = an_universe(tables, anesthesia)
        source = [item for item in universe if item != target]
        for animal in source:
            policy_pool = [item for item in source if item != animal]
            for validation in policy_pool:
                note(anesthesia, [item for item in policy_pool if item != validation],
                     "outer_train_cv")
            note(anesthesia, policy_pool, "outer_train_refit")
        for validation in source:
            note(anesthesia, [item for item in source if item != validation],
                 "outer_target_cv")
        note(anesthesia, source, "outer_target_refit")

    by_size: dict[str, int] = {}
    roles: dict[str, int] = {}
    present_new = 0
    present_legacy = 0
    for key, entry in wanted.items():
        by_size[str(entry["pool_size"])] = by_size.get(str(entry["pool_size"]), 0) + 1
        for role in entry["roles"]:
            roles[role] = roles.get(role, 0) + 1
        job = {
            "key": key,
            "anesthesia": entry["anesthesia"],
            "model": "P",
            "rho": entry["rho"],
            "eta": entry["eta"],
            "input_identity": PURE_INPUT_IDENTITY,
            "code_identity": dict(PURE_CODE_IDENTITY),
        }
        if cache is not None and Path(cache.path(job)).is_file():
            present_new += 1
        elif cache is not None and cache.legacy_eligible(job) and Path(
            cache._legacy_cache().path(job)).is_file():
            present_legacy += 1

    keys = sorted(wanted)
    return {
        "status": "planned",
        "grid_cells": len(keys),
        "grid_cell_keys_sha256": hashlib.sha256(
            json.dumps(keys, sort_keys=True).encode("utf-8")).hexdigest(),
        "by_pool_size": dict(sorted(by_size.items(), key=lambda item: int(item[0]))),
        "by_role": dict(sorted(roles.items())),
        "cached_new": present_new,
        "cached_legacy": present_legacy,
        "missing": (len(keys) - present_new - present_legacy) if cache is not None else None,
        "note": (
            "Coverage of the shared OOF baseline layer over the prior 83+19 pool "
            "structure; actual card demand depends on the designer's fixed/CV "
            "lambda structure. No fit was performed."
        ),
    }
