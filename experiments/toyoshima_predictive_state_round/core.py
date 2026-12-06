"""Shared primitives for the toyoshima predictive-state round.

Numerical helpers used by the three card-specific pipelines in run.py:
source-weighted column-scaled ridge, within-C shape features, and
standardized-state affine ridge/rollout.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from experiments.toyoshima_state_sufficiency import state_core as frozen_core

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

PROTOCOL_REL = "experiments/toyoshima_predictive_state_round/protocol.json"
HISTORY_RESULTS_REL = "experiments/toyoshima_history_ablation/results.json"
SS_RESULTS_REL = "experiments/toyoshima_state_sufficiency/results.json"
PLAN_REL = "experiments/toyoshima_state_sufficiency/source_plan.json"
CURRENT_QUADRATIC_RESULTS_REL = "experiments/toyoshima_current_quadratic/results.json"

LAMBDA_GRID: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
CARD1_MODELS = ("B1", "BH", "BQ")
MODEL_CONTINUOUS = {
    "B1": ("psi_C",),
    "BH": ("psi_C", "psi_H"),
    "BQ": ("psi_C", "psi_C_sq"),
    "C_plus": ("psi_C", "z_cos", "z_sin"),
    "C_plus_H": ("psi_C", "z_cos", "z_sin", "psi_H"),
}


class RoundError(RuntimeError):
    pass


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def project_path(relative: str | Path) -> Path:
    path = Path(relative)
    return path if path.is_absolute() else ROOT / path


def fraction_text(value: Fraction | None) -> str | None:
    return None if value is None else f"{value.numerator}/{value.denominator}"


def verify_protocol_pins(protocol: Mapping[str, Any]) -> dict[str, str]:
    checked: dict[str, str] = {}
    for name, entry in protocol["pinned_inputs"].items():
        path = project_path(str(entry["path"]))
        actual = sha256_file(path)
        if actual != str(entry["sha256"]):
            raise RoundError(f"pinned input hash mismatch: {name} {path} {actual}")
        checked[name] = actual
    return checked


# ---------------------------------------------------------------- features

@dataclass(frozen=True)
class Episode:
    episode_id: str
    animal: str
    AN: int
    neuron: str
    record_id: str
    anchor_index: int
    target_unit_id: str | None
    status: str
    sign_C: int | None
    psi_C: float | None
    psi_H: float | None
    psi_F: float | None


def build_episodes(snapshot: Mapping[str, Any]) -> dict[str, Episode]:
    blocks = {str(row["block_id"]): row for row in snapshot["block_rows"]}
    episodes: dict[str, Episode] = {}
    for row in snapshot["episode_rows"]:
        refs = row["block_refs"]
        values: dict[str, tuple[float | None, int | None]] = {}
        for name in ("C", "H", "F"):
            block = blocks.get(str(refs[name]))
            if block is None or block.get("status") != "supported":
                values[name] = (None, None)
            else:
                values[name] = (float(block["psi"]), int(block["sign"]))
        supported = all(values[name][0] is not None for name in ("C", "H", "F"))
        psi_c, sign_c = values["C"]
        episodes[str(row["episode_id"])] = Episode(
            episode_id=str(row["episode_id"]),
            animal=str(row["animal"]),
            AN=int(row["AN"]),
            neuron=str(row["neuron"]),
            record_id=str(row["record_id"]),
            anchor_index=int(row["anchor_index"]),
            target_unit_id=None if row.get("target_unit_id") is None else str(row["target_unit_id"]),
            status="supported" if supported else str(row.get("target_status") or "unsupported_episode"),
            sign_C=sign_c if supported else None,
            psi_C=float(psi_c) if supported else None,
            psi_H=float(values["H"][0]) if supported else None,
            psi_F=float(values["F"][0]) if supported else None,
        )
    return episodes


# ------------------------------------------------------------------ folds

@dataclass(frozen=True)
class SourceRow:
    episode_id: str
    animal: str
    record_id: str
    anchor_index: int
    weight: Fraction


@dataclass(frozen=True)
class Fold:
    target_unit_id: str
    animal: str
    AN: int
    neuron: str
    donors: tuple[str, ...]
    rows: tuple[SourceRow, ...]
    categories: tuple[int, ...]
    old_status: str
    expected_record_ids: tuple[str, ...]


def _record_anchor_counts(plan: Mapping[str, Any]) -> dict[str, int]:
    return {str(row["sample_id"]): int(row["anchor_count"]) for row in plan["records"]}


def _expected_records(plan: Mapping[str, Any], animal: str, anesthesia: int) -> tuple[str, ...]:
    key = f"{animal}|{anesthesia}"
    return tuple(str(value) for value in plan["cohort"]["expected_record_repeats_by_animal_an"][key])


def build_folds(
    snapshot: Mapping[str, Any],
    plan: Mapping[str, Any],
    episodes: Mapping[str, Episode],
) -> list[Fold]:
    unit_status = {str(row["target_unit_id"]): str(row["status"]) for row in snapshot["unit_rows"]}
    unit_records = {str(row["target_unit_id"]): tuple(str(v) for v in row["expected_record_ids"]) for row in snapshot["unit_rows"]}
    anchor_counts = _record_anchor_counts(plan)
    folds: list[Fold] = []
    for entry in snapshot["source_fold_rows"]:
        rows: list[SourceRow] = []
        for item in entry["source_episode_weights"]:
            rows.append(
                SourceRow(
                    episode_id=str(item["episode_id"]),
                    animal=str(item["animal"]),
                    record_id=str(item["record_id"]),
                    anchor_index=int(item["anchor_index"]),
                    weight=Fraction(str(item["weight_exact"])),
                )
            )
        if not rows:
            raise RoundError(f"empty source fold: {entry['target_unit_id']}")
        if sum((row.weight for row in rows), Fraction(0)) != 1:
            raise RoundError(f"source weights do not sum to one: {entry['target_unit_id']}")
        donors = tuple(sorted({row.animal for row in rows}, key=lambda value: int(value)))
        if tuple(sorted((str(v) for v in entry["eligible_donor_animals"]), key=lambda value: int(value))) != donors:
            raise RoundError(f"donor membership disagrees with cached weights: {entry['target_unit_id']}")
        categories = tuple(sorted({int(episodes[row.episode_id].sign_C) for row in rows}))
        for row in rows:
            if episodes[row.episode_id].status != "supported":
                raise RoundError(f"source row lacks supported C/H/F state: {row.episode_id}")
        # Verify the cached exact weights against the frozen hierarchy function.
        expected = frozen_core.hierarchical_source_weights(
            [{"animal": row.animal, "record_id": row.record_id} for row in rows],
            donors,
            {donor: _expected_records(plan, donor, int(entry["AN"])) for donor in donors},
            anchor_counts,
        )
        if tuple(row.weight for row in rows) != expected:
            raise RoundError(f"cached source weights disagree with hierarchy: {entry['target_unit_id']}")
        unit_id = str(entry["target_unit_id"])
        target_animal = str(entry["target_animal"])
        all_target_records = tuple(
            str(record["sample_id"]) for record in plan["records"] if str(record["animal"]) == target_animal
        )
        if tuple(str(value) for value in entry["heldout_record_ids_all_AN"]) != all_target_records:
            raise RoundError(f"held-out record set disagrees with target animal: {unit_id}")
        if target_animal in donors:
            raise RoundError(f"target animal appears among donors: {unit_id}")
        if len(categories) != 2:
            raise RoundError(f"source fold does not carry both s_C categories: {unit_id} {categories}")
        folds.append(
            Fold(
                target_unit_id=unit_id,
                animal=str(entry["target_animal"]),
                AN=int(entry["AN"]),
                neuron=str(entry["neuron"]),
                donors=donors,
                rows=tuple(rows),
                categories=categories,
                old_status=unit_status[unit_id],
                expected_record_ids=unit_records[unit_id],
            )
        )
    if len(folds) != 76:
        raise RoundError(f"expected 76 folds, found {len(folds)}")
    return folds


def target_membership(
    fold: Fold,
    episodes: Mapping[str, Episode],
    anchor_counts: Mapping[str, int],
) -> tuple[tuple[str, Fraction], ...]:
    records = fold.expected_record_ids
    keys = [
        (record, anchor)
        for record in records
        for anchor in range(int(anchor_counts[record]))
    ]
    weights = frozen_core.hierarchical_target_weights(
        [{"record_id": record} for record, _ in keys],
        records,
        anchor_counts,
    )
    membership: list[tuple[str, Fraction]] = []
    for (record, anchor), weight in zip(keys, weights):
        episode_id = f"record={record}|anchor={anchor}|neuron={fold.neuron}"
        episode = episodes.get(episode_id)
        if episode is None:
            raise RoundError(f"missing expected target episode: {episode_id}")
        if episode.target_unit_id is not None and episode.target_unit_id != fold.target_unit_id:
            raise RoundError(f"target episode belongs to another unit: {episode_id}")
        membership.append((episode_id, weight))
    if sum((weight for _, weight in membership), Fraction(0)) != 1:
        raise RoundError(f"target weights do not sum to one: {fold.target_unit_id}")
    return tuple(membership)


# ------------------------------------------------------------------ ridge

@dataclass(frozen=True)
class RidgeFit:
    status: str
    model: str
    lam: float
    n_rows: int
    categories: tuple[int, ...]
    column_names: tuple[str, ...]
    column_norms: tuple[float, ...]
    scale: tuple[float, ...]
    beta_scaled: tuple[float, ...] | None
    beta_raw: tuple[float, ...] | None
    rank: int | None
    zero_norm_columns: tuple[str, ...]


def _raw_vector(model: str, sign: int, values: Mapping[str, float], categories: Sequence[int]) -> tuple[tuple[float, ...], tuple[str, ...], tuple[int, ...]]:
    continuous = MODEL_CONTINUOUS[model]
    onehot = tuple(1.0 if sign == category else 0.0 for category in categories)
    computed: list[float] = []
    for name in continuous:
        computed.append(float(values["psi_C"]) ** 2 if name == "psi_C_sq" else float(values[name]))
    names = tuple(f"onehot_s_C={int(category):+d}" for category in categories) + tuple(continuous)
    penalized = tuple(range(len(categories), len(names)))
    return onehot + tuple(computed), names, penalized


def fit_ridge(
    model: str,
    rows: Sequence[Mapping[str, Any]],
    categories: Sequence[int],
    weights: Sequence[Fraction],
    lam: float,
) -> RidgeFit:
    cats = tuple(int(value) for value in categories)
    if not rows:
        return RidgeFit("no_source_rows", model, lam, 0, cats, tuple(), tuple(), tuple(), None, None, None, tuple())
    if len(rows) != len(weights):
        raise RoundError("ridge rows and weights differ in length")
    x_rows: list[tuple[float, ...]] = []
    names: tuple[str, ...] = tuple()
    penalized: tuple[int, ...] = tuple()
    for row in rows:
        vector, names, penalized = _raw_vector(model, int(row["sign_C"]), row, cats)
        x_rows.append(vector)
    x = np.asarray(x_rows, dtype=np.float64)
    y = np.asarray([float(row["psi_F"]) for row in rows], dtype=np.float64)
    w = np.asarray([float(value) for value in weights], dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(w).all() or np.any(w <= 0):
        return RidgeFit("nonfinite_or_nonpositive_input", model, lam, len(rows), cats, names, tuple(), tuple(), None, None, None, tuple())
    norms = np.sqrt(np.sum(w[:, None] * x * x, axis=0, dtype=np.float64))
    scale = np.ones_like(norms)
    for index in penalized:
        if norms[index] > 0:
            scale[index] = norms[index]
    scaled = x / scale
    keep = [index for index in range(len(names)) if not (index in penalized and norms[index] == 0.0)]
    penalty = np.array([scale[index] for index in keep if index in penalized], dtype=np.float64)
    sqrt_w = np.sqrt(w)
    design = np.vstack(
        [
            scaled[:, keep] * sqrt_w[:, None],
            np.sqrt(float(lam)) * np.eye(len(keep))[[index in penalized for index in keep]],
        ]
    )
    response = np.concatenate([y * sqrt_w, np.zeros(len(penalty), dtype=np.float64)])
    try:
        solution, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    except np.linalg.LinAlgError:
        return RidgeFit("svd_failure", model, lam, len(rows), cats, names, tuple(float(v) for v in norms), tuple(float(v) for v in scale), None, None, None, tuple())
    beta_scaled = np.zeros(len(names), dtype=np.float64)
    beta_scaled[keep] = solution
    beta_raw = beta_scaled / scale
    zero_norm = tuple(names[index] for index in range(len(names)) if index in penalized and norms[index] == 0.0)
    status = "ok" if int(rank) == len(keep) and np.isfinite(beta_scaled).all() else "rank_deficient"
    return RidgeFit(
        status=status,
        model=model,
        lam=float(lam),
        n_rows=len(rows),
        categories=cats,
        column_names=names,
        column_norms=tuple(float(v) for v in norms),
        scale=tuple(float(v) for v in scale),
        beta_scaled=tuple(float(v) for v in beta_scaled),
        beta_raw=tuple(float(v) for v in beta_raw),
        rank=int(rank),
        zero_norm_columns=zero_norm,
    )


def predict_row(fit: RidgeFit, sign: int, values: Mapping[str, float]) -> dict[str, Any]:
    if fit.status != "ok" or fit.beta_scaled is None:
        return {"status": fit.status, "prediction": None, "contributions": None}
    if int(sign) not in fit.categories:
        return {"status": "unseen_source_category", "prediction": None, "contributions": None}
    vector, names, penalized = _raw_vector(fit.model, int(sign), values, fit.categories)
    contribution = np.asarray(vector, dtype=np.float64) / np.asarray(fit.scale, dtype=np.float64) * np.asarray(fit.beta_scaled, dtype=np.float64)
    prediction = float(np.sum(contribution, dtype=np.float64))
    if not math.isfinite(prediction):
        return {"status": "nonfinite_prediction", "prediction": None, "contributions": None}
    return {
        "status": "supported",
        "prediction": prediction,
        "contributions": {name: float(value) for name, value in zip(names, contribution)},
    }


# --------------------------------------------------------------- selection

def _subset(rows: Sequence[SourceRow], donors: Sequence[str]) -> list[SourceRow]:
    allowed = set(donors)
    return [row for row in rows if row.animal in allowed]


def _weights_for(rows: Sequence[SourceRow], anchor_counts: Mapping[str, int]) -> list[Fraction]:
    donors = sorted({row.animal for row in rows}, key=lambda value: int(value))
    return list(
        frozen_core.hierarchical_source_weights(
            [{"animal": row.animal, "record_id": row.record_id} for row in rows],
            donors,
            {
                donor: tuple(sorted({row.record_id for row in rows if row.animal == donor}))
                for donor in donors
            },
            anchor_counts,
        )
    )


def c_shape_state(
    series: Sequence[float],
    cycle_bounds: Sequence[Sequence[int]],
    s2_exact: str | None,
    rms_rtol: float = 1e-9,
) -> dict[str, Any]:
    """Card 2 within-C shape features z_cos/z_sin from one three-cycle C block.

    Only frames inside the exact C bounds are read.  g_cos/g_sin are projected
    on the affine span {1,t} using centered t (same span), residualized, scaled
    to unit mean square inside C, correlated with the same-block Y affine
    residual r_t, and divided by the cached exact block RMS.
    """
    if s2_exact is None:
        return {"status": "missing_s2_exact", "z_cos": None, "z_sin": None, "rms2_float": None, "s2_float": None, "rms_abs_diff": None}
    bounds = tuple((int(pair[0]), int(pair[1])) for pair in cycle_bounds)
    if len(bounds) != 3 or any(upper <= lower for lower, upper in bounds) or any(bounds[index][1] != bounds[index + 1][0] for index in range(2)):
        return {"status": "invalid_geometry", "z_cos": None, "z_sin": None, "rms2_float": None, "s2_float": None, "rms_abs_diff": None}
    first, last = bounds[0][0], bounds[-1][1]
    if first < 0 or last > len(series):
        return {"status": "bounds_outside_series", "z_cos": None, "z_sin": None, "rms2_float": None, "s2_float": None, "rms_abs_diff": None}
    values = np.asarray(series[first:last], dtype=np.float64)
    n = values.size
    if n != last - first or not np.isfinite(values).all():
        return {"status": "nonfinite_frame", "z_cos": None, "z_sin": None, "rms2_float": None, "s2_float": None, "rms_abs_diff": None}
    s2 = float(Fraction(str(s2_exact)))
    if not math.isfinite(s2) or s2 <= 0:
        return {"status": "zero_or_invalid_s2", "z_cos": None, "z_sin": None, "rms2_float": None, "s2_float": s2 if math.isfinite(s2) else None, "rms_abs_diff": None}
    t = np.arange(first, last, dtype=np.float64)
    centered = t - float(t.mean())
    design = np.column_stack([np.ones(n, dtype=np.float64), centered])
    phase = np.empty(n, dtype=np.float64)
    for lower, upper in bounds:
        phase[lower - first : upper - first] = (np.arange(lower, upper, dtype=np.float64) - lower + 0.5) / (upper - lower)
    g_cos = np.cos(2.0 * math.pi * phase)
    g_sin = np.sin(2.0 * math.pi * phase)
    residuals = []
    for g in (g_cos, g_sin):
        coefficients, _, _, _ = np.linalg.lstsq(design, g, rcond=None)
        q = g - design @ coefficients
        mean_square = float(np.mean(q * q))
        if not math.isfinite(mean_square) or mean_square <= 0:
            return {"status": "degenerate_phase_basis", "z_cos": None, "z_sin": None, "rms2_float": None, "s2_float": s2, "rms_abs_diff": None}
        residuals.append(q / math.sqrt(mean_square))
    coefficients, _, _, _ = np.linalg.lstsq(design, values, rcond=None)
    r = values - design @ coefficients
    rms2 = float(np.mean(r * r))
    difference = abs(rms2 - s2)
    if not math.isfinite(rms2) or difference > rms_rtol * max(1.0, abs(s2)):
        return {"status": "cached_s2_mismatch", "z_cos": None, "z_sin": None, "rms2_float": rms2, "s2_float": s2, "rms_abs_diff": difference}
    denominator = math.sqrt(s2)
    z_cos = float(np.mean(residuals[0] * r) / denominator)
    z_sin = float(np.mean(residuals[1] * r) / denominator)
    if not math.isfinite(z_cos) or not math.isfinite(z_sin):
        return {"status": "nonfinite_feature", "z_cos": None, "z_sin": None, "rms2_float": rms2, "s2_float": s2, "rms_abs_diff": difference}
    return {"status": "supported", "z_cos": z_cos, "z_sin": z_sin, "rms2_float": rms2, "s2_float": s2, "rms_abs_diff": difference}


def weighted_state_moments(
    samples: Sequence[Sequence[float]],
    weights: Sequence[float],
) -> dict[str, Any]:
    """Weighted population moments (ddof=0) for distinct source state blocks."""
    if len(samples) == 0:
        return {"status": "no_source_blocks", "mean": None, "scale": None, "n_blocks": 0}
    raw = np.asarray(samples, dtype=np.float64)
    w = np.asarray([float(value) for value in weights], dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 3 or w.shape != (raw.shape[0],) or not np.isfinite(raw).all() or not np.isfinite(w).all() or np.any(w <= 0):
        return {"status": "invalid_moment_input", "mean": None, "scale": None, "n_blocks": int(raw.shape[0]) if raw.ndim else 0}
    total = float(np.sum(w))
    mean = np.sum(raw * w[:, None], axis=0) / total
    identical = np.all(raw == raw[0], axis=0)
    variance = np.sum(w[:, None] * (raw - mean) ** 2, axis=0) / total
    if not np.isfinite(mean).all() or not np.isfinite(variance).all() or np.any(identical) or np.any(variance <= 0):
        return {"status": "zero_or_invalid_scale", "mean": None if not np.isfinite(mean).all() else tuple(float(v) for v in mean), "scale": None, "n_blocks": int(raw.shape[0])}
    return {
        "status": "ok",
        "mean": tuple(float(v) for v in mean),
        "scale": tuple(float(v) for v in np.sqrt(variance)),
        "n_blocks": int(raw.shape[0]),
    }


def fit_affine_ridge(
    x_rows: Sequence[Sequence[float]],
    y_rows: Sequence[Sequence[float]],
    weights: Sequence[float],
    lam: float,
) -> dict[str, Any]:
    """Fit Y = b + A X in standardized coordinates.

    Penalty is lambda*||A||_F^2; b is unpenalized. No feature-L2 scaling is
    applied here. Returned A is 3x3 with the row-vector convention
    prediction = b + z @ A.T.
    """
    x = np.asarray(x_rows, dtype=np.float64)
    y = np.asarray(y_rows, dtype=np.float64)
    w = np.asarray([float(value) for value in weights], dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or y.shape != (x.shape[0], 3) or w.shape != (x.shape[0],):
        return {"status": "invalid_affine_input", "lambda": float(lam), "n_rows": int(x.shape[0]) if x.ndim else 0, "b": None, "A": None, "rank": None}
    if x.shape[0] == 0 or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(w).all() or np.any(w <= 0):
        return {"status": "nonfinite_or_empty_affine_input", "lambda": float(lam), "n_rows": int(x.shape[0]), "b": None, "A": None, "rank": None}
    design = np.column_stack([np.ones(x.shape[0], dtype=np.float64), x])
    sqrt_w = np.sqrt(w)
    penalty = np.zeros((3, 4), dtype=np.float64)
    penalty[:, 1:] = np.eye(3, dtype=np.float64)
    augmented_design = np.vstack([design * sqrt_w[:, None], math.sqrt(float(lam)) * penalty])
    augmented_response = np.vstack([y * sqrt_w[:, None], np.zeros((3, 3), dtype=np.float64)])
    try:
        solution, _, _, _ = np.linalg.lstsq(augmented_design, augmented_response, rcond=None)
        rank = int(np.linalg.matrix_rank(augmented_design))
    except np.linalg.LinAlgError:
        return {"status": "svd_failure", "lambda": float(lam), "n_rows": int(x.shape[0]), "b": None, "A": None, "rank": None}
    if rank != 4 or not np.isfinite(solution).all():
        return {"status": "rank_deficient", "lambda": float(lam), "n_rows": int(x.shape[0]), "b": None, "A": None, "rank": rank}
    b = solution[0]
    a_matrix = solution[1:].T
    return {
        "status": "ok",
        "lambda": float(lam),
        "n_rows": int(x.shape[0]),
        "b": tuple(float(v) for v in b),
        "A": tuple(tuple(float(v) for v in row) for row in a_matrix),
        "B": tuple(tuple(float(v) for v in row) for row in solution),
        "rank": rank,
    }


def affine_predict(fit: Mapping[str, Any], z: Sequence[float]) -> tuple[float, float, float] | None:
    if fit.get("status") != "ok" or fit.get("b") is None or fit.get("A") is None:
        return None
    b = np.asarray(fit["b"], dtype=np.float64)
    a_matrix = np.asarray(fit["A"], dtype=np.float64)
    value = b + a_matrix @ np.asarray(z, dtype=np.float64)
    if not np.isfinite(value).all():
        return None
    return tuple(float(v) for v in value)


def affine_rollout(fit: Mapping[str, Any], z: Sequence[float]) -> tuple[float, float, float] | None:
    """T(T(z)) = b + A b + A^2 z, using z coordinates directly (no renorm)."""
    first = affine_predict(fit, z)
    if first is None:
        return None
    return affine_predict(fit, first)


def choose_lambda(mean_loss: Mapping[str, float | None]) -> tuple[float | None, float | None]:
    defined = {key: float(value) for key, value in mean_loss.items() if value is not None}
    if len(defined) != len(LAMBDA_GRID):
        return None, None
    best = min(defined.values())
    selected = max(lam for lam in LAMBDA_GRID if defined[repr(lam)] == best)
    return float(selected), float(best)


def select_lambda(
    fold: Fold,
    episodes: Mapping[str, Episode],
    anchor_counts: Mapping[str, int],
) -> dict[str, Any]:
    per_animal_rows: dict[str, list[SourceRow]] = {donor: [] for donor in fold.donors}
    for row in fold.rows:
        per_animal_rows[row.animal].append(row)
    animal_losses: dict[str, dict[str, float | None]] = {donor: {} for donor in fold.donors}
    unsupported: list[dict[str, Any]] = []
    for validation in fold.donors:
        training = [donor for donor in fold.donors if donor != validation]
        train_rows = _subset(fold.rows, training)
        train_weights = _weights_for(train_rows, anchor_counts)
        categories = tuple(sorted({int(episodes[row.episode_id].sign_C) for row in train_rows}))
        validation_rows = per_animal_rows[validation]
        validation_weights = _weights_for(validation_rows, anchor_counts)
        for lam in LAMBDA_GRID:
            fit = fit_ridge(
                "B1",
                [{"sign_C": episodes[row.episode_id].sign_C, "psi_C": episodes[row.episode_id].psi_C, "psi_H": episodes[row.episode_id].psi_H, "psi_F": episodes[row.episode_id].psi_F} for row in train_rows],
                categories,
                train_weights,
                lam,
            )
            key = repr(lam)
            if fit.status != "ok":
                animal_losses[validation][key] = None
                unsupported.append({"animal": validation, "lambda": lam, "reason": fit.status})
                continue
            total = 0.0
            failed = None
            for row, weight in zip(validation_rows, validation_weights):
                episode = episodes[row.episode_id]
                predicted = predict_row(fit, int(episode.sign_C), {"psi_C": episode.psi_C, "psi_H": episode.psi_H, "psi_F": episode.psi_F})
                if predicted["status"] != "supported":
                    failed = predicted["status"]
                    break
                total += float(weight) * (float(episode.psi_F) - float(predicted["prediction"])) ** 2
            if failed is not None:
                animal_losses[validation][key] = None
                unsupported.append({"animal": validation, "lambda": lam, "reason": failed})
            else:
                animal_losses[validation][key] = float(total)
    mean_loss: dict[str, float | None] = {}
    for lam in LAMBDA_GRID:
        key = repr(lam)
        values = [animal_losses[donor][key] for donor in fold.donors]
        mean_loss[key] = None if any(value is None for value in values) else float(sum(values) / len(values))
    selected, best = choose_lambda(mean_loss)
    if selected is None or best is None:
        return {
            "status": "tuning_unsupported",
            "animal_losses": animal_losses,
            "mean_loss": mean_loss,
            "selected_lambda": None,
            "selected_cv_loss": None,
            "unsupported": unsupported,
        }
    return {
        "status": "selected",
        "animal_losses": animal_losses,
        "mean_loss": mean_loss,
        "selected_lambda": selected,
        "selected_cv_loss": best,
        "unsupported": unsupported,
    }


# --------------------------------------------------------------- aggregate

def weighted_loss(
    parts: Sequence[tuple[str, Fraction]],
    losses: Mapping[str, float | None],
) -> dict[str, Any]:
    total = 0.0
    for episode_id, weight in parts:
        value = losses.get(episode_id)
        if value is None or not math.isfinite(float(value)):
            return {"status": "undefined_episode", "loss": None, "episode_id": episode_id}
        total += float(weight) * float(value)
    return {"status": "complete", "loss": float(total)}


def weighted_mean(
    parts: Sequence[tuple[str, Fraction]],
    values: Mapping[str, float | None],
) -> float | None:
    total = 0.0
    for key, weight in parts:
        value = values.get(key)
        if value is None or not math.isfinite(float(value)):
            return None
        total += float(weight) * float(value)
    return float(total)


def unit_animal_summary(
    unit_rows: Sequence[Mapping[str, Any]],
    field: str,
) -> dict[str, Any]:
    """Mean over available units within AN, then equal ANs within animal."""
    by_animal: dict[str, dict[int, list[float]]] = {}
    for row in unit_rows:
        value = row.get(field)
        if value is None:
            continue
        by_animal.setdefault(str(row["animal"]), {}).setdefault(int(row["AN"]), []).append(float(value))
    animal_values: dict[str, float] = {}
    for animal, by_an in by_animal.items():
        an_means = [sum(values) / len(values) for values in by_an.values() if values]
        if an_means:
            animal_values[animal] = float(sum(an_means) / len(an_means))
    return animal_values


def summarize_values(values: Mapping[str, float]) -> dict[str, Any]:
    ordered = sorted(values.values())
    if not ordered:
        return {"mean": None, "median": None, "negative": 0, "zero": 0, "positive": 0, "animals": 0}
    median = (ordered[len(ordered) // 2] if len(ordered) % 2 else (ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2]) / 2.0)
    return {
        "mean": float(sum(ordered) / len(ordered)),
        "median": float(median),
        "negative": int(sum(value < 0 for value in ordered)),
        "zero": int(sum(value == 0 for value in ordered)),
        "positive": int(sum(value > 0 for value in ordered)),
        "animals": len(ordered),
    }


def stratum_summary(unit_rows: Sequence[Mapping[str, Any]], field: str) -> list[dict[str, Any]]:
    strata: dict[tuple[int, str], list[Mapping[str, Any]]] = {}
    for row in unit_rows:
        strata.setdefault((int(row["AN"]), str(row["neuron"])), []).append(row)
    output: list[dict[str, Any]] = []
    for (anesthesia, neuron), rows in sorted(strata.items()):
        values = [float(row[field]) for row in rows if row.get(field) is not None]
        output.append(
            {
                "AN": anesthesia,
                "neuron": neuron,
                "expected_units": len(rows),
                "scored_units": len(values),
                "mean": float(sum(values) / len(values)) if values else None,
                "negative_units": int(sum(value < 0 for value in values)),
                "positive_units": int(sum(value > 0 for value in values)),
            }
        )
    return output
