"""Support-stability diagnostics for the frozen Toyoshima B0/B1/BH/BQ snapshot.

Producer side of the frozen study contract: copies stored four-model values and
derives only the declared risks, Spearman rho, and fixed-fit leave-one profile.
No fit, prediction, refit, or score recomputation happens here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shlex
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_RESULT = "toyoshima_support_stability_results_v1"
SCHEMA_RECEIPT = "toyoshima_support_stability_run_receipt_v1"
SCHEMA_PROTOCOL = "toyoshima_support_stability_protocol_v1"
SCHEMA_MANIFEST = "toyoshima_support_stability_input_plan_v1"
SNAPSHOT_SCHEMA = "toyoshima_current_quadratic_results_v1"

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "input_plan.json"
DEFAULT_PROTOCOL = HERE / "protocol.json"
DEFAULT_RESULTS = HERE / "results.json"
DEFAULT_RECEIPT = HERE / "run_receipt.json"

MODEL_NAMES = ("B0", "B1", "BH", "BQ")
LANES = (
    ("H_noP", "B1_target_leverage"),
    ("H_noP", "same_sign_C_outside_mass"),
    ("H_vs_Q", "BQ_target_leverage"),
    ("H_vs_Q", "same_sign_C_outside_mass"),
)
RISK_NAMES = ("B1_target_leverage", "BQ_target_leverage", "same_sign_C_outside_mass")
STATUS_SCORED = "scored"
STATUS_UNSUPPORTED = "unsupported_target_unit"
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


class ContractError(ValueError):
    """Frozen input or declared invariant is violated."""


@dataclass(frozen=True)
class Risk:
    exact: Fraction | None
    reason: str | None = None

    @property
    def value(self) -> float | None:
        return None if self.exact is None else float(self.exact)

    def as_json(self) -> dict[str, Any]:
        return {
            "exact": None if self.exact is None else str(self.exact),
            "value": self.value,
            "reason": self.reason,
        }


def _reject_constant(token: str) -> Any:
    raise ContractError(f"non-strict JSON constant {token!r}")


def _object_without_duplicates(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_strict_json(path: Path, role: str) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ContractError(f"{role}: cannot read {path}: {exc}") from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_object_without_duplicates,
            parse_constant=_reject_constant,
        )
    except ContractError:
        raise
    except ValueError as exc:
        raise ContractError(f"{role}: invalid JSON in {path}: {exc}") from exc


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ContractError(f"cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def _path(value: str) -> Path:
    raw = Path(value)
    return raw if raw.is_absolute() else Path.cwd() / raw


def _mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{context}: expected object")
    return value


def _sequence(value: Any, context: str) -> Sequence[Any]:
    if not isinstance(value, list):
        raise ContractError(f"{context}: expected list")
    return value


def _fraction(value: Any, context: str) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise ContractError(f"{context}: boolean is not a fraction")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except ValueError as exc:
            raise ContractError(f"{context}: invalid fraction {value!r}") from exc
    raise ContractError(f"{context}: invalid fraction {value!r}")


def _finite_float(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{context}: expected finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ContractError(f"{context}: non-finite number {value!r}")
    return number


def _stored_float_exact(value: Any, context: str) -> Fraction:
    return Fraction.from_float(_finite_float(value, context))


def exact_leverage_risk(episodes: Sequence[Mapping[str, Any]], model: str) -> Risk:
    """Exact target-weight aggregate of stored binary64 leverage."""
    if not episodes:
        return Risk(None, "no_target_episodes")
    weights: list[Fraction] = []
    terms: list[Fraction] = []
    for episode in episodes:
        episode_id = episode.get("episode_id", "<unknown>")
        weight = _fraction(episode.get("target_weight_exact"), f"{episode_id}.target_weight_exact")
        if weight <= 0:
            raise ContractError(f"{episode_id}: target weight must be positive")
        weights.append(weight)
        entry = episode.get("models", {}).get(model)
        if not isinstance(entry, Mapping):
            return Risk(None, f"missing_{model}_model_entry")
        stored = entry.get("weighted_leverage")
        if stored is None:
            return Risk(None, f"missing_{model}_leverage")
        try:
            exact_h = _stored_float_exact(stored, f"{episode_id}.models.{model}.weighted_leverage")
        except ContractError:
            return Risk(None, f"nonfinite_or_invalid_{model}_leverage")
        terms.append(weight * exact_h)
    if sum(weights, Fraction(0)) != 1:
        raise ContractError("target weights for a unit must sum exactly to one")
    return Risk(sum(terms, Fraction(0)))


def exact_outside_mass(
    source_values_by_sign: Mapping[int, Sequence[float]],
    target_values: Sequence[tuple[int, float, str | int | Fraction]],
) -> Risk:
    """Exact target-weight mass strictly outside same-sign source C intervals."""
    if not target_values:
        return Risk(None, "no_target_episodes")
    intervals: dict[int, tuple[float, float]] = {}
    for sign, values in source_values_by_sign.items():
        if not values:
            continue
        checked = [_finite_float(value, f"source sign {sign} psi_C") for value in values]
        intervals[sign] = (min(checked), max(checked))
    if not intervals:
        return Risk(None, "missing_source_sign_intervals")

    weights: list[Fraction] = []
    outside: list[Fraction] = []
    for sign, psi_value, weight_value in target_values:
        if isinstance(sign, bool) or not isinstance(sign, int):
            return Risk(None, "missing_target_C_sign")
        if sign not in intervals:
            return Risk(None, "missing_same_sign_source_interval")
        try:
            psi = _finite_float(psi_value, f"target sign {sign} psi_C")
        except ContractError:
            return Risk(None, "missing_target_C_psi")
        weight = _fraction(weight_value, "target_weight_exact")
        if weight <= 0:
            raise ContractError("target weight must be positive")
        weights.append(weight)
        lower, upper = intervals[sign]
        outside.append(weight if psi < lower or psi > upper else Fraction(0))
    if sum(weights, Fraction(0)) != 1:
        raise ContractError("target weights for a unit must sum exactly to one")
    return Risk(sum(outside, Fraction(0)))


def _average_ranks(values: Sequence[Fraction | float]) -> list[Fraction]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [Fraction(0)] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        current = values[order[start]]
        while stop < len(order) and values[order[stop]] == current:
            stop += 1
        average = Fraction(start + 1 + stop, 2)
        for position in order[start:stop]:
            ranks[position] = average
        start = stop
    return ranks


def spearman_rho(
    risk_values: Sequence[Fraction | float], contrast_values: Sequence[float]
) -> tuple[float | None, list[str]]:
    if len(risk_values) != len(contrast_values):
        raise ContractError("Spearman inputs must have equal lengths")
    count = len(risk_values)
    reasons: list[str] = []
    if count < 3:
        reasons.append("prespecified_min_pairs_n_lt_3")
    if len(set(risk_values)) < 2:
        reasons.append("constant_risk")
    if len(set(contrast_values)) < 2:
        reasons.append("constant_contrast")
    if reasons:
        return None, reasons

    x_ranks = _average_ranks(risk_values)
    y_ranks = _average_ranks(contrast_values)
    mean_x = sum(x_ranks, Fraction(0)) / count
    mean_y = sum(y_ranks, Fraction(0)) / count
    dx = [rank - mean_x for rank in x_ranks]
    dy = [rank - mean_y for rank in y_ranks]
    covariance = sum((x * y for x, y in zip(dx, dy)), Fraction(0))
    if covariance == 0:
        return 0.0, []
    sum_x2 = sum((x * x for x in dx), Fraction(0))
    sum_y2 = sum((y * y for y in dy), Fraction(0))
    magnitude = math.sqrt(float(covariance * covariance / (sum_x2 * sum_y2)))
    return math.copysign(magnitude, float(covariance)), []


def _sign_counts(values: Sequence[float]) -> dict[str, int]:
    return {
        "negative": sum(value < 0 for value in values),
        "zero": sum(value == 0 for value in values),
        "positive": sum(value > 0 for value in values),
    }


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return math.fsum((ordered[middle - 1], ordered[middle])) / 2.0


def summarize_contrast(units: Sequence[Mapping[str, Any]], contrast: str) -> dict[str, Any]:
    scored: list[tuple[Mapping[str, Any], float]] = []
    unscored: list[Mapping[str, Any]] = []
    for unit in units:
        if unit.get("status") != STATUS_SCORED:
            unscored.append(unit)
            continue
        value = _finite_float(
            (unit.get("contrasts") or {}).get(contrast),
            f"{unit.get('target_unit_id')}.{contrast}",
        )
        scored.append((unit, value))
    scored.sort(key=lambda pair: pair[0]["target_unit_id"])
    unscored.sort(key=lambda unit: unit["target_unit_id"])
    values = [value for _, value in scored]
    count = len(values)

    loo_rows: list[dict[str, Any]] = []
    if count >= 2:
        for index, (unit, _) in enumerate(scored):
            remaining = values[:index] + values[index + 1:]
            loo_rows.append(
                {
                    "target_unit_id": unit["target_unit_id"],
                    "animal": unit["animal"],
                    "mean": math.fsum(remaining) / (count - 1),
                    "reason": None,
                }
            )
        loo_means = [row["mean"] for row in loo_rows]
        loo_range: dict[str, float] | None = {"min": min(loo_means), "max": max(loo_means)}
        loo_signs: dict[str, int] | None = _sign_counts(loo_means)
        loo_reason: str | None = None
    else:
        for unit, _ in scored:
            loo_rows.append(
                {
                    "target_unit_id": unit["target_unit_id"],
                    "animal": unit["animal"],
                    "mean": None,
                    "reason": "fewer_than_two_scored_units",
                }
            )
        loo_range = None
        loo_signs = None
        loo_reason = "fewer_than_two_scored_units"
    for unit in unscored:
        loo_rows.append(
            {
                "target_unit_id": unit["target_unit_id"],
                "animal": unit.get("animal"),
                "mean": None,
                "reason": str(unit.get("status", STATUS_UNSUPPORTED)),
            }
        )
    loo_rows.sort(key=lambda row: row["target_unit_id"])

    return {
        "scored_units": count,
        "unsupported_units": len(unscored),
        "full_mean": None if not values else math.fsum(values) / count,
        "median": _median(values),
        "sign_counts": None if not values else _sign_counts(values),
        "loo_by_omitted_unit": loo_rows,
        "loo_mean_range": loo_range,
        "loo_mean_sign_counts": loo_signs,
        "loo_reason": loo_reason,
    }


def summarize_association(
    units: Sequence[Mapping[str, Any]],
    risks_by_unit: Mapping[str, Mapping[str, Risk]],
    contrast: str,
    risk_name: str,
) -> dict[str, Any]:
    paired_risks: list[Fraction] = []
    paired_contrasts: list[float] = []
    for unit in units:
        if unit.get("status") != STATUS_SCORED:
            continue
        risk = risks_by_unit[unit["target_unit_id"]][risk_name]
        if risk.exact is None:
            continue
        value = _finite_float(
            (unit.get("contrasts") or {}).get(contrast),
            f"{unit['target_unit_id']}.{contrast}",
        )
        paired_risks.append(risk.exact)
        paired_contrasts.append(value)
    rho, reasons = spearman_rho(paired_risks, paired_contrasts)
    return {
        "contrast": contrast,
        "risk": risk_name,
        "n_pairs": len(paired_risks),
        "rho": rho,
        "null_reasons": reasons,
    }


def _c_block(
    episode: Mapping[str, Any], block_by_id: Mapping[str, Mapping[str, Any]]
) -> Mapping[str, Any] | None:
    block_id = (episode.get("block_refs") or {}).get("C")
    if not isinstance(block_id, str):
        return None
    block = block_by_id.get(block_id)
    if block is None or block.get("status") != "supported":
        return None
    if block.get("psi") is None or block.get("sign") is None:
        return None
    return block


def _target_episodes_by_unit(
    episodes: Sequence[Mapping[str, Any]],
) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for episode in episodes:
        grouped.setdefault(episode["target_unit_id"], []).append(episode)
    return grouped


def _source_intervals(
    fold: Mapping[str, Any],
    episode_by_id: Mapping[str, Mapping[str, Any]],
    block_by_id: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[int, tuple[float, float]], dict[int, Fraction], dict[int, list[str]]] | None:
    values_by_sign: dict[int, list[float]] = {}
    mass_by_sign: dict[int, Fraction] = {}
    ids_by_sign: dict[int, list[str]] = {}
    for source in fold["source_episode_weights"]:
        episode_id = source.get("episode_id")
        episode = episode_by_id.get(episode_id)
        if episode is None:
            raise ContractError(f"missing source episode {episode_id!r}")
        block = _c_block(episode, block_by_id)
        if block is None:
            return None
        sign = block["sign"]
        if isinstance(sign, bool) or not isinstance(sign, int):
            return None
        psi = _finite_float(block["psi"], f"{episode_id}.C.psi_C")
        weight = _fraction(source.get("weight_exact"), f"{episode_id}.weight_exact")
        values_by_sign.setdefault(sign, []).append(psi)
        mass_by_sign[sign] = mass_by_sign.get(sign, Fraction(0)) + weight
        ids_by_sign.setdefault(sign, []).append(episode_id)
    intervals = {sign: (min(values), max(values)) for sign, values in values_by_sign.items()}
    return intervals, mass_by_sign, ids_by_sign


def _unit_risks(
    unit: Mapping[str, Any],
    target_episodes: Sequence[Mapping[str, Any]],
    fold: Mapping[str, Any] | None,
    episode_by_id: Mapping[str, Mapping[str, Any]],
    block_by_id: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Risk], tuple[dict[int, tuple[float, float]], dict[int, Fraction], dict[int, list[str]]] | None]:
    unit_id = unit["target_unit_id"]
    if unit.get("status") != STATUS_SCORED:
        reason = str(unit.get("status", STATUS_UNSUPPORTED))
        return ({name: Risk(None, reason) for name in RISK_NAMES}, None)
    if fold is None:
        raise ContractError(f"missing source fold for scored unit {unit_id}")
    if len(target_episodes) != unit.get("scored_episode_count"):
        raise ContractError(f"scored episode count mismatch for {unit_id}")
    if any(episode.get("target_status") != STATUS_SCORED for episode in target_episodes):
        raise ContractError(f"scored unit has an unscored target episode: {unit_id}")

    risks = {
        "B1_target_leverage": exact_leverage_risk(target_episodes, "B1"),
        "BQ_target_leverage": exact_leverage_risk(target_episodes, "BQ"),
    }
    source = _source_intervals(fold, episode_by_id, block_by_id)
    if source is None:
        risks["same_sign_C_outside_mass"] = Risk(None, "missing_source_C_feature")
        return risks, None
    intervals, _, _ = source

    target_values: list[tuple[int, float, Fraction]] = []
    for episode in target_episodes:
        block = _c_block(episode, block_by_id)
        if block is None:
            risks["same_sign_C_outside_mass"] = Risk(None, "missing_target_C_feature")
            return risks, source
        target_values.append(
            (block["sign"], block["psi"], _fraction(episode["target_weight_exact"], "target_weight_exact"))
        )
    risks["same_sign_C_outside_mass"] = exact_outside_mass(
        {sign: [bounds[0], bounds[1]] for sign, bounds in intervals.items()},
        target_values,
    )
    return risks, source


def _episode_detail_rows(
    episodes: Sequence[Mapping[str, Any]],
    episodes_by_unit: Mapping[str, list[Mapping[str, Any]]],
    source_by_unit: Mapping[str, tuple[dict[int, tuple[float, float]], dict[int, Fraction], dict[int, list[str]]] | None],
    block_by_id: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode in sorted(episodes, key=lambda row: row["episode_id"]):
        unit_id = episode["target_unit_id"]
        block = _c_block(episode, block_by_id)
        source = source_by_unit.get(unit_id)
        intervals = None if source is None else source[0]
        outside: bool | None = None
        if block is not None and intervals is not None:
            bounds = intervals.get(block["sign"])
            if bounds is not None:
                psi = _finite_float(block["psi"], "target psi_C")
                outside = psi < bounds[0] or psi > bounds[1]
        contributions: dict[str, str | None] = {}
        stored: dict[str, float | None] = {}
        for model in ("B1", "BQ"):
            entry = (episode.get("models") or {}).get(model)
            value = None if not isinstance(entry, Mapping) else entry.get("weighted_leverage")
            stored[model] = value
            contribution = None
            if value is not None:
                try:
                    exact_h = _stored_float_exact(value, "stored h")
                    contribution = str(_fraction(episode.get("target_weight_exact"), "target weight") * exact_h)
                except ContractError:
                    contribution = None
            contributions[model] = contribution
        rows.append(
            {
                "episode_id": episode["episode_id"],
                "target_unit_id": unit_id,
                "animal": episode.get("animal"),
                "AN": episode.get("AN"),
                "neuron": episode.get("neuron"),
                "record_id": episode.get("record_id"),
                "anchor_index": episode.get("anchor_index"),
                "target_status": episode.get("target_status"),
                "target_weight_exact": episode.get("target_weight_exact"),
                "c_block_id": None if block is None else block["block_id"],
                "c_sign": None if block is None else block["sign"],
                "c_psi": None if block is None else block["psi"],
                "stored_weighted_leverage": stored,
                "exact_contribution": contributions,
                "outside_source_interval": outside,
            }
        )
    return rows


def _source_interval_rows(
    units: Sequence[Mapping[str, Any]],
    source_by_unit: Mapping[str, tuple[dict[int, tuple[float, float]], dict[int, Fraction], dict[int, list[str]]] | None],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for unit in units:
        source = source_by_unit.get(unit["target_unit_id"])
        if source is None:
            continue
        intervals, mass_by_sign, ids_by_sign = source
        for sign in sorted(intervals):
            lower, upper = intervals[sign]
            rows.append(
                {
                    "target_unit_id": unit["target_unit_id"],
                    "sign": sign,
                    "min": lower,
                    "max": upper,
                    "source_episode_count": len(ids_by_sign[sign]),
                    "source_weight_mass_exact": str(mass_by_sign[sign]),
                    "source_episode_ids": sorted(ids_by_sign[sign]),
                }
            )
    return rows


def _index(rows: Sequence[Mapping[str, Any]], key: str, context: str) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value:
            raise ContractError(f"{context}: missing string {key}")
        if value in indexed:
            raise ContractError(f"{context}: duplicate {key} {value!r}")
        indexed[value] = row
    return indexed


def _status_counts(rows: Sequence[Mapping[str, Any]], key: str, context: str) -> dict[str, int]:
    counts: dict[str, int] = {STATUS_SCORED: 0, STATUS_UNSUPPORTED: 0}
    for row in rows:
        status = row.get(key)
        if status not in counts:
            raise ContractError(f"{context}: unexpected status {status!r}")
        counts[status] += 1
    return counts


def validate_snapshot(payload: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    if payload.get("schema") != SNAPSHOT_SCHEMA or payload.get("phase") != "full":
        raise ContractError("snapshot schema/phase is not the frozen full result snapshot")
    for key in ("block_rows", "episode_rows", "source_fold_rows", "record_rows", "unit_rows", "stratum_rows"):
        if not isinstance(payload.get(key), list):
            raise ContractError(f"snapshot missing list {key}")

    expected = _mapping(manifest.get("expected_structure"), "manifest.expected_structure")
    row_counts = _mapping(expected.get("row_counts"), "manifest.expected_structure.row_counts")
    for key, count in row_counts.items():
        if len(payload[key]) != count:
            raise ContractError(f"{key}: expected {count} rows, found {len(payload[key])}")
    units = payload["unit_rows"]
    unit_counts = _mapping(expected.get("units"), "manifest.units")
    actual_units = _status_counts(units, "status", "unit_rows")
    if actual_units[STATUS_SCORED] != unit_counts.get("scored") or actual_units[STATUS_UNSUPPORTED] != unit_counts.get("unsupported"):
        raise ContractError("unit scored/unsupported counts do not match the frozen manifest")
    if len(units) != unit_counts.get("total"):
        raise ContractError("unit total does not match the frozen manifest")
    records = payload["record_rows"]
    record_counts = _mapping(expected.get("records"), "manifest.records")
    actual_records = _status_counts(records, "status", "record_rows")
    if actual_records[STATUS_SCORED] != record_counts.get("scored") or actual_records[STATUS_UNSUPPORTED] != record_counts.get("unsupported"):
        raise ContractError("record scored/unsupported counts do not match the frozen manifest")
    episodes = payload["episode_rows"]
    episode_counts = _mapping(expected.get("episodes"), "manifest.episodes")
    actual_episodes = _status_counts(episodes, "target_status", "episode_rows")
    if actual_episodes[STATUS_SCORED] != episode_counts.get("scored") or actual_episodes[STATUS_UNSUPPORTED] != episode_counts.get("unsupported"):
        raise ContractError("episode scored/unsupported counts do not match the frozen manifest")
    strata = payload["stratum_rows"]
    strata_expected = _mapping(expected.get("strata"), "manifest.strata")
    if len(strata) != strata_expected.get("count"):
        raise ContractError("stratum count does not match the frozen manifest")
    declared_expected = _mapping(strata_expected.get("expected_units"), "manifest.strata.expected_units")
    actual_expected = {row["stratum_id"]: row["expected_units"] for row in strata}
    if actual_expected != dict(declared_expected):
        raise ContractError("stratum expected unit counts do not match the frozen manifest")

    unit_ids = _index(units, "target_unit_id", "unit_rows")
    episode_by_id = _index(episodes, "episode_id", "episode_rows")
    block_by_id = _index(payload["block_rows"], "block_id", "block_rows")
    folds = _index(payload["source_fold_rows"], "target_unit_id", "source_fold_rows")

    if set(folds) - set(unit_ids):
        raise ContractError("source fold target units are not declared units")
    stratum_keys = {(row["AN"], row["neuron"]) for row in strata}
    for unit in units:
        if (unit.get("AN"), unit.get("neuron")) not in stratum_keys:
            raise ContractError(f"unit {unit['target_unit_id']} has no stratum row")
        if unit.get("status") == STATUS_SCORED and unit["target_unit_id"] not in folds:
            raise ContractError(f"scored unit {unit['target_unit_id']} has no source fold")

    grouped = _target_episodes_by_unit(episodes)
    for unit in units:
        unit_id = unit["target_unit_id"]
        rows = grouped.get(unit_id, [])
        weights = [_fraction(row.get("target_weight_exact"), f"{row['episode_id']}.target_weight_exact") for row in rows]
        if not weights or sum(weights, Fraction(0)) != 1:
            raise ContractError(f"target weights for {unit_id} do not sum exactly to one")
        if unit.get("status") == STATUS_SCORED:
            if len(rows) != unit.get("scored_episode_count"):
                raise ContractError(f"scored episode count mismatch for {unit_id}")
            if any(row.get("target_status") != STATUS_SCORED for row in rows):
                raise ContractError(f"scored unit {unit_id} has an unscored episode")
    for fold in payload["source_fold_rows"]:
        source_weights = [
            _fraction(row.get("weight_exact"), f"{row.get('episode_id')}.weight_exact")
            for row in fold.get("source_episode_weights", [])
        ]
        if not source_weights or sum(source_weights, Fraction(0)) != 1:
            raise ContractError(f"source weights for {fold['target_unit_id']} do not sum exactly to one")
        for row in fold.get("source_episode_weights", []):
            if row.get("episode_id") not in episode_by_id:
                raise ContractError(f"source fold references missing episode {row.get('episode_id')!r}")

    declared_models = list(manifest.get("model_names", []))
    if declared_models != list(MODEL_NAMES):
        raise ContractError(f"manifest model_names must be {list(MODEL_NAMES)}")


def verify_pins(protocol_path: Path, protocol: Mapping[str, Any], manifest_path: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    if protocol.get("schema") != SCHEMA_PROTOCOL:
        raise ContractError("protocol schema mismatch")
    if manifest.get("schema") != SCHEMA_MANIFEST or manifest.get("status") != "FROZEN":
        raise ContractError("input plan is not the frozen runtime manifest")
    artifacts = _mapping(protocol.get("canonical_artifacts"), "protocol.canonical_artifacts")

    manifest_pin = _mapping(artifacts.get("input_plan"), "protocol.input_plan")
    actual_manifest_sha = sha256_file(manifest_path)
    if manifest_pin.get("sha256") != actual_manifest_sha:
        raise ContractError("input_plan SHA-256 does not match the frozen protocol pin")
    card_pin = _mapping(artifacts.get("card"), "protocol.card")
    card_path = _path(str(card_pin["path"]))
    if sha256_file(card_path) != card_pin.get("sha256"):
        raise ContractError("CARD SHA-256 does not match the frozen protocol pin")

    source_pin = _mapping(artifacts.get("source_snapshot"), "protocol.source_snapshot")
    direct = _mapping(manifest.get("direct_runtime_input"), "manifest.direct_runtime_input")
    source_path = _path(str(direct["path"]))
    if source_path.resolve() != _path(str(source_pin["path"])).resolve():
        raise ContractError("manifest source path disagrees with the frozen protocol")
    source_size = source_path.stat().st_size
    if source_size != source_pin.get("size_bytes"):
        raise ContractError("source snapshot size does not match the frozen protocol")
    source_sha = sha256_file(source_path)
    if source_sha != source_pin.get("sha256") or source_sha != direct.get("sha256"):
        raise ContractError("source snapshot SHA-256 does not match the frozen pins")

    provenance_pins = []
    for pin in _sequence(artifacts.get("provenance_inputs"), "protocol.provenance_inputs"):
        pin = _mapping(pin, "protocol.provenance_inputs[]")
        path = _path(str(pin["path"]))
        actual = sha256_file(path)
        if actual != pin.get("sha256"):
            raise ContractError(f"provenance SHA-256 mismatch for {pin['path']}")
        provenance_pins.append({"role": pin.get("role"), "path": pin["path"], "sha256": actual})

    return {
        "protocol": {"path": str(protocol_path), "sha256": sha256_file(protocol_path)},
        "card": {"path": card_pin["path"], "sha256": card_pin["sha256"]},
        "input_plan": {"path": str(manifest_path), "sha256": actual_manifest_sha},
        "source_snapshot": {"path": source_pin["path"], "sha256": source_sha, "size_bytes": source_size},
        "provenance_inputs": provenance_pins,
    }


def build_result(payload: Mapping[str, Any], manifest: Mapping[str, Any], pins: Mapping[str, Any]) -> dict[str, Any]:
    units = payload["unit_rows"]
    episodes = payload["episode_rows"]
    strata = payload["stratum_rows"]
    episode_by_id = _index(episodes, "episode_id", "episode_rows")
    block_by_id = _index(payload["block_rows"], "block_id", "block_rows")
    fold_by_unit = _index(payload["source_fold_rows"], "target_unit_id", "source_fold_rows")
    episodes_by_unit = _target_episodes_by_unit(episodes)

    risk_by_unit: dict[str, dict[str, Risk]] = {}
    source_by_unit: dict[str, Any] = {}
    risk_rows: list[dict[str, Any]] = []
    for unit in sorted(units, key=lambda row: row["target_unit_id"]):
        unit_id = unit["target_unit_id"]
        target_episodes = [
            episode for episode in episodes_by_unit.get(unit_id, []) if episode.get("target_status") == STATUS_SCORED
        ]
        risks, source = _unit_risks(
            unit,
            target_episodes,
            fold_by_unit.get(unit_id),
            episode_by_id,
            block_by_id,
        )
        risk_by_unit[unit_id] = risks
        source_by_unit[unit_id] = source
        contrasts = unit.get("contrasts") or {}
        risk_rows.append(
            {
                "target_unit_id": unit_id,
                "animal": unit.get("animal"),
                "AN": unit.get("AN"),
                "neuron": unit.get("neuron"),
                "status": unit.get("status"),
                "losses": unit.get("losses"),
                "contrasts": {
                    "H_noP": contrasts.get("H_noP"),
                    "H_vs_Q": contrasts.get("H_vs_Q"),
                },
                "risks": {name: risk.as_json() for name, risk in risks.items()},
            }
        )

    stratum_rows: list[dict[str, Any]] = []
    for stratum in sorted(strata, key=lambda row: row["stratum_id"]):
        member_units = [
            unit
            for unit in units
            if unit.get("AN") == stratum.get("AN") and unit.get("neuron") == stratum.get("neuron")
        ]
        expected_members = stratum.get("expected_units")
        if expected_members != len(member_units):
            raise ContractError(f"stratum {stratum['stratum_id']} membership count mismatch")
        contrasts = {
            contrast: summarize_contrast(member_units, contrast)
            for contrast in ("H_noP", "H_vs_Q")
        }
        correlations = [
            summarize_association(member_units, risk_by_unit, contrast, risk_name)
            for contrast, risk_name in LANES
        ]
        secondary = stratum.get("secondary_mean_contrast") or {}
        stratum_rows.append(
            {
                "stratum_id": stratum["stratum_id"],
                "expected_units": expected_members,
                "scored_units": sum(unit.get("status") == STATUS_SCORED for unit in member_units),
                "unsupported_units": sum(unit.get("status") != STATUS_SCORED for unit in member_units),
                "mean_loss": stratum.get("mean_loss"),
                "BH_minus_B0_mean": secondary.get("BH_minus_B0"),
                "contrasts": contrasts,
                "correlations": correlations,
            }
        )

    return {
        "schema": SCHEMA_RESULT,
        "snapshot_schema": payload["schema"],
        "phase": payload["phase"],
        "provenance": dict(pins),
        "row_counts": {key: len(payload[key]) for key in (
            "block_rows", "episode_rows", "source_fold_rows", "record_rows", "unit_rows", "stratum_rows"
        )},
        "unit_risks": risk_rows,
        "strata": stratum_rows,
        "episode_risk_rows": _episode_detail_rows(episodes, episodes_by_unit, source_by_unit, block_by_id),
        "source_interval_rows": _source_interval_rows(units, source_by_unit),
    }


def canonical_bytes(result: Mapping[str, Any]) -> bytes:
    return (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _write_create_only(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise ContractError(f"refusing to overwrite existing output {path}") from exc


def _summary(status: str, output: Path, digest: str, counts: Mapping[str, int]) -> str:
    return json.dumps(
        {"schema": SCHEMA_RESULT, "status": status, "output": str(output), "output_sha256": digest, "row_counts": dict(counts)},
        sort_keys=True,
    )


def _code_hashes() -> dict[str, str]:
    module = Path(__file__).resolve()
    try:
        key = str(module.relative_to(Path.cwd().resolve()))
    except ValueError:
        key = str(module)
    return {key: sha256_file(module)}


def _receipt(
    pins: Mapping[str, Any],
    output: Path,
    output_sha: str,
    result: Mapping[str, Any],
    stdout_line: str,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA_RECEIPT,
        "phase": result["phase"],
        "status": "CREATE_ONLY_WRITTEN",
        "create_only": True,
        "module_command": " ".join(shlex.quote(part) for part in sys.argv),
        "module_argv": list(sys.argv),
        "module_command_note": "module argv only; the full python invocation and environment are recorded by external run evidence",
        "cwd": str(Path.cwd()),
        "runtime": {
            "python": platform.python_version(),
            "thread_environment": {name: os.environ.get(name) for name in ("PYTHONDONTWRITEBYTECODE",) + THREAD_ENV},
        },
        "inputs": dict(pins),
        "code_sha256": _code_hashes(),
        "output": str(output),
        "output_sha256": output_sha,
        "row_counts": result["row_counts"],
        "stdout_line": stdout_line,
        "signal_values_read": False,
        "old_study_files_modified": False,
    }


def _require_single_thread_environment() -> None:
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise ContractError("PYTHONDONTWRITEBYTECODE must be 1")
    bad = [name for name in THREAD_ENV if os.environ.get(name) != "1"]
    if bad:
        raise ContractError(f"thread environment must set each of {list(THREAD_ENV)} to 1")


def _load(manifest_path: Path, protocol_path: Path) -> tuple[Mapping[str, Any], Mapping[str, Any], dict[str, Any], Mapping[str, Any]]:
    protocol = _mapping(load_strict_json(protocol_path, "protocol"), "protocol")
    manifest = _mapping(load_strict_json(manifest_path, "input plan"), "input plan")
    pins = verify_pins(protocol_path, protocol, manifest_path, manifest)
    source_path = _path(str(pins["source_snapshot"]["path"]))
    payload = _mapping(load_strict_json(source_path, "source snapshot"), "source snapshot")
    validate_snapshot(payload, manifest)
    return protocol, manifest, pins, payload


def _verify_existing(result: Mapping[str, Any], verify_path: Path) -> str:
    if not verify_path.is_file():
        raise ContractError(f"no existing result at {verify_path}; pass --write or --output to create it")
    existing = load_strict_json(verify_path, "existing result")
    if existing != result:
        raise ContractError(f"existing result at {verify_path} does not match a fresh frozen reproduction")
    return sha256_file(verify_path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Support-stability producer (read-only verify by default)")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--output")
    parser.add_argument("--receipt")
    parser.add_argument("--verify")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)

    if args.output and args.write:
        parser.error("pass either --output or --write, not both")
    if args.verify and (args.output or args.write):
        parser.error("pass --verify only in read-only mode")
    write_mode = bool(args.output or args.write)

    output_path = Path(args.output) if args.output else DEFAULT_RESULTS
    receipt_path = Path(args.receipt) if args.receipt else (output_path.parent / "run_receipt.json")
    verify_path = Path(args.verify) if args.verify else DEFAULT_RESULTS

    try:
        if write_mode:
            for path in (output_path, receipt_path):
                if path.exists():
                    raise ContractError(f"refusing to overwrite existing output {path}")
        _require_single_thread_environment()
        manifest_path = Path(args.manifest)
        protocol_path = Path(args.protocol)
        _, manifest, pins, payload = _load(manifest_path, protocol_path)
        result = build_result(payload, manifest, pins)
        data = canonical_bytes(result)
        digest = sha256_bytes(data)
        if write_mode:
            _write_create_only(output_path, data)
            line = _summary("WROTE", output_path, digest, result["row_counts"])
            receipt = _receipt(pins, output_path, digest, result, line)
            _write_create_only(receipt_path, (json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"))
            print(line)
        else:
            existing_digest = _verify_existing(result, verify_path)
            print(_summary("VERIFIED", verify_path, existing_digest, result["row_counts"]))
    except ContractError as exc:
        print(f"support_stability: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
