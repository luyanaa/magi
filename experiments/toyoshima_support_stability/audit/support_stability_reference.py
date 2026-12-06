from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

FLOAT_ABS_TOLERANCE = 1e-12
FLOAT_REL_TOLERANCE = 1e-12


class AuditInputError(ValueError):
    """The pinned snapshot violates a declared structural invariant."""

class AuditMismatchError(AuditInputError):
    """The independently derived unit/stratum outputs differ from production."""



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


def _fraction(value: str | int | Fraction, context: str) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise AuditInputError(f"{context}: expected an exact fraction string or integer")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise AuditInputError(f"{context}: invalid fraction {value!r}") from exc


def _finite_float(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AuditInputError(f"{context}: expected a stored numeric value")
    result = float(value)
    if not math.isfinite(result):
        raise AuditInputError(f"{context}: expected a finite value")
    return result


def _stored_float_fraction(value: Any, context: str) -> Fraction:
    return Fraction.from_float(_finite_float(value, context))


def _unique_index(rows: Iterable[Mapping[str, Any]], key: str, context: str) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value:
            raise AuditInputError(f"{context}: missing string {key}")
        if value in indexed:
            raise AuditInputError(f"{context}: duplicate {key} {value!r}")
        indexed[value] = row
    return indexed


def _group_target_records(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, list[tuple[Mapping[str, Any], Fraction]]]:
    grouped: dict[str, list[tuple[Mapping[str, Any], Fraction]]] = defaultdict(list)
    anchors_by_record: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        record_id = row.get("record_id")
        anchor = row.get("anchor_index")
        if not isinstance(record_id, str) or not record_id:
            raise AuditInputError("target episode is missing record_id")
        if isinstance(anchor, bool) or not isinstance(anchor, int):
            raise AuditInputError(f"{row.get('episode_id')}: invalid anchor_index")
        if anchor in anchors_by_record[record_id]:
            raise AuditInputError(f"duplicate target anchor {anchor} in record {record_id}")
        anchors_by_record[record_id].add(anchor)
        weight = _fraction(row.get("target_weight_exact"), f"{row.get('episode_id')}.target_weight_exact")
        if weight <= 0:
            raise AuditInputError(f"{row.get('episode_id')}: target weight must be positive")
        grouped[record_id].append((row, weight))
    if not grouped:
        return {}
    record_count = len(grouped)
    for record_id, record_rows in grouped.items():
        expected = Fraction(1, record_count * len(record_rows))
        if any(weight != expected for _, weight in record_rows):
            raise AuditInputError(f"target weights do not encode equal-record/equal-anchor weighting in record {record_id}")
    return grouped


def aggregate_stored_leverage(
    episodes: Sequence[Mapping[str, Any]], model: str
) -> Risk:
    """Rebuild equal-record means from exact binary64 leverage values."""
    if not episodes:
        return Risk(None, "no_target_episodes")
    grouped = _group_target_records(episodes)
    record_means: list[Fraction] = []
    for record_rows in grouped.values():
        anchor_values: list[Fraction] = []
        for episode, _ in record_rows:
            episode_id = episode.get("episode_id", "<unknown>")
            model_row = episode.get("models", {}).get(model)
            if not isinstance(model_row, Mapping):
                return Risk(None, f"missing_{model}_model_entry")
            h = model_row.get("weighted_leverage")
            if h is None:
                return Risk(None, f"missing_{model}_leverage")
            try:
                anchor_values.append(
                    _stored_float_fraction(h, f"{episode_id}.models.{model}.weighted_leverage")
                )
            except AuditInputError:
                return Risk(None, f"nonfinite_or_invalid_{model}_leverage")
        record_means.append(sum(anchor_values, Fraction(0)) / len(anchor_values))
    return Risk(sum(record_means, Fraction(0)) / len(record_means))


def outside_source_interval_mass(
    source_values_by_sign: Mapping[int, Sequence[float]],
    target_values: Sequence[tuple[str, int, int, float, str | int | Fraction]],
) -> Risk:
    """Rebuild same-sign C-outside mass by per-record anchor means."""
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

    rows: list[dict[str, Any]] = []
    for record_id, anchor, sign, psi_value, weight in target_values:
        rows.append({
            "record_id": record_id,
            "anchor_index": anchor,
            "target_weight_exact": weight,
            "sign": sign,
            "psi_C": psi_value,
        })
    grouped = _group_target_records(rows)
    record_outside_mass: list[Fraction] = []
    for record_id, record_rows in grouped.items():
        anchor_count = len(record_rows)
        outside_count = 0
        for row, _ in record_rows:
            sign = row["sign"]
            if isinstance(sign, bool) or not isinstance(sign, int):
                return Risk(None, "missing_target_C_sign")
            if sign not in intervals:
                return Risk(None, "missing_same_sign_source_interval")
            try:
                psi = _finite_float(row["psi_C"], f"target record {record_id} psi_C")
            except AuditInputError:
                return Risk(None, "missing_target_C_psi")
            lower, upper = intervals[sign]
            outside_count += psi < lower or psi > upper
        record_outside_mass.append(Fraction(outside_count, anchor_count))
    return Risk(sum(record_outside_mass, Fraction(0)) / len(record_outside_mass))




def _average_ranks(values: Sequence[Fraction | float]) -> list[Fraction]:
    ranks: list[Fraction] = []
    for value in values:
        less = sum(other < value for other in values)
        tied = sum(other == value for other in values)
        ranks.append(Fraction(1 + less) + Fraction(tied - 1, 2))
    return ranks


def spearman_rho(
    risk_values: Sequence[Fraction | float], contrast_values: Sequence[float]
) -> tuple[float | None, list[str]]:
    """Spearman rho via exact comparison-count ranks and raw rank moments."""
    if len(risk_values) != len(contrast_values):
        raise AuditInputError("Spearman inputs must have equal lengths")
    n = len(risk_values)
    reasons: list[str] = []
    if n < 3:
        reasons.append("prespecified_min_pairs_n_lt_3")
    if len(set(risk_values)) < 2:
        reasons.append("constant_risk")
    if len(set(contrast_values)) < 2:
        reasons.append("constant_contrast")
    if reasons:
        return None, reasons

    x_ranks = _average_ranks(risk_values)
    y_ranks = _average_ranks(contrast_values)
    sum_x = sum(x_ranks, Fraction(0))
    sum_y = sum(y_ranks, Fraction(0))
    numerator = n * sum(
        (x * y for x, y in zip(x_ranks, y_ranks)), Fraction(0)
    ) - sum_x * sum_y
    denominator_x = n * sum((x * x for x in x_ranks), Fraction(0)) - sum_x * sum_x
    denominator_y = n * sum((y * y for y in y_ranks), Fraction(0)) - sum_y * sum_y
    if numerator == 0:
        return 0.0, []
    squared_rho = numerator * numerator / (denominator_x * denominator_y)
    magnitude = math.sqrt(float(squared_rho))
    return math.copysign(magnitude, float(numerator)), []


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
        if unit.get("status") != "scored":
            unscored.append(unit)
            continue
        value = _finite_float(unit.get("contrasts", {}).get(contrast), f"{unit.get('target_unit_id')}.{contrast}")
        scored.append((unit, value))
    scored.sort(key=lambda pair: pair[0].get("target_unit_id", ""))
    unscored.sort(key=lambda unit: unit.get("target_unit_id", ""))
    values = [value for _, value in scored]
    exact_values = [Fraction.from_float(value) for value in values]
    exact_total = sum(exact_values, Fraction(0))
    n = len(values)
    loo_rows: list[dict[str, Any]] = []
    if n >= 2:
        for (unit, _), exact_value in zip(scored, exact_values):
            loo_rows.append({
                "target_unit_id": unit["target_unit_id"],
                "animal": unit["animal"],
                "mean": float((exact_total - exact_value) / (n - 1)),
                "reason": None,
            })
        loo_means = [row["mean"] for row in loo_rows]
        loo_signs: dict[str, int] | None = _sign_counts(loo_means)
        loo_range: dict[str, float] | None = {"min": min(loo_means), "max": max(loo_means)}
        loo_reason = None
    else:
        for unit, _ in scored:
            loo_rows.append({
                "target_unit_id": unit["target_unit_id"],
                "animal": unit["animal"],
                "mean": None,
                "reason": "fewer_than_two_scored_units",
            })
        loo_signs = None
        loo_range = None
        loo_reason = "fewer_than_two_scored_units"
    for unit in unscored:
        loo_rows.append({
            "target_unit_id": unit["target_unit_id"],
            "animal": unit.get("animal"),
            "mean": None,
            "reason": str(unit.get("status", "unsupported_target_unit")),
        })
    loo_rows.sort(key=lambda row: row["target_unit_id"])

    return {
        "scored_units": n,
        "unsupported_units": len(unscored),
        "full_mean": None if not values else float(exact_total / n),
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
        if unit.get("status") != "scored":
            continue
        risk = risks_by_unit[unit["target_unit_id"]][risk_name]
        if risk.exact is None:
            continue
        value = _finite_float(unit.get("contrasts", {}).get(contrast), f"{unit['target_unit_id']}.{contrast}")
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


def _feature_for_episode(
    episode: Mapping[str, Any], block_by_id: Mapping[str, Mapping[str, Any]]
) -> tuple[int, float] | None:
    c_id = episode.get("block_refs", {}).get("C")
    block = block_by_id.get(c_id)
    if not isinstance(block, Mapping) or block.get("status") != "supported":
        return None
    sign = block.get("sign")
    psi = block.get("psi")
    if isinstance(sign, bool) or not isinstance(sign, int):
        return None
    try:
        value = _finite_float(psi, f"{c_id}.psi")
    except AuditInputError:
        return None
    return sign, value


def _target_episodes_by_unit(
    units: Sequence[Mapping[str, Any]], episodes: Sequence[Mapping[str, Any]]
) -> dict[str, list[Mapping[str, Any]]]:
    known_units = {unit["target_unit_id"] for unit in units}
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for episode in episodes:
        unit_id = episode.get("target_unit_id")
        if unit_id not in known_units:
            raise AuditInputError(f"episode references unknown target unit {unit_id!r}")
        grouped[unit_id].append(episode)
    return grouped


def _risk_for_unit(
    unit: Mapping[str, Any],
    target_episodes: Sequence[Mapping[str, Any]],
    fold: Mapping[str, Any] | None,
    episode_by_id: Mapping[str, Mapping[str, Any]],
    block_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Risk]:
    if unit.get("status") != "scored":
        reason = str(unit.get("status", "unsupported_target_unit"))
        return {
            "B1_target_leverage": Risk(None, reason),
            "BQ_target_leverage": Risk(None, reason),
            "same_sign_C_outside_mass": Risk(None, reason),
        }
    if fold is None:
        raise AuditInputError(f"missing source fold for scored unit {unit['target_unit_id']}")
    if len(target_episodes) != unit.get("scored_episode_count"):
        raise AuditInputError(f"scored episode count mismatch for {unit['target_unit_id']}")
    expected_records = set(unit.get("expected_record_ids", []))
    target_records = {row.get("record_id") for row in target_episodes}
    if target_records != expected_records:
        raise AuditInputError(f"target record membership mismatch for {unit['target_unit_id']}")
    if any(row.get("target_status") != "scored" for row in target_episodes):
        raise AuditInputError(f"scored unit has an unscored target episode: {unit['target_unit_id']}")

    risks = {
        "B1_target_leverage": aggregate_stored_leverage(target_episodes, "B1"),
        "BQ_target_leverage": aggregate_stored_leverage(target_episodes, "BQ"),
    }
    source_values_by_sign: dict[int, list[float]] = defaultdict(list)
    for source in fold.get("source_episode_weights", []):
        episode_id = source.get("episode_id")
        source_episode = episode_by_id.get(episode_id)
        if source_episode is None:
            raise AuditInputError(f"missing source episode {episode_id!r}")
        feature = _feature_for_episode(source_episode, block_by_id)
        if feature is None:
            risks["same_sign_C_outside_mass"] = Risk(None, "missing_source_C_feature")
            break
        sign, psi = feature
        source_values_by_sign[sign].append(psi)
    else:
        target_features: list[tuple[str, int, int, float, str | int | Fraction]] = []
        for target in target_episodes:
            feature = _feature_for_episode(target, block_by_id)
            if feature is None:
                risks["same_sign_C_outside_mass"] = Risk(None, "missing_target_C_feature")
                break
            sign, psi = feature
            target_features.append((
                target.get("record_id"),
                target.get("anchor_index"),
                sign,
                psi,
                target.get("target_weight_exact"),
            ))
        else:
            risks["same_sign_C_outside_mass"] = outside_source_interval_mass(
                source_values_by_sign, target_features
            )
    return risks


def _source_support_details(
    fold: Mapping[str, Any],
    episode_by_id: Mapping[str, Mapping[str, Any]],
    block_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    values_by_sign: dict[int, list[float]] = defaultdict(list)
    mass_by_sign: dict[int, Fraction] = defaultdict(Fraction)
    ids_by_sign: dict[int, list[str]] = defaultdict(list)
    for source in fold["source_episode_weights"]:
        episode_id = source["episode_id"]
        feature = _feature_for_episode(episode_by_id[episode_id], block_by_id)
        if feature is None:
            return None
        sign, psi = feature
        values_by_sign[sign].append(psi)
        mass_by_sign[sign] += _fraction(source["weight_exact"], f"{episode_id}.weight_exact")
        ids_by_sign[sign].append(episode_id)
    if not values_by_sign:
        return None
    return {
        "intervals": {
            sign: (min(values), max(values))
            for sign, values in values_by_sign.items()
        },
        "weight_mass_by_sign": dict(mass_by_sign),
        "episode_ids_by_sign": dict(ids_by_sign),
    }


def _episode_detail_rows(
    episodes: Sequence[Mapping[str, Any]],
    source_by_unit: Mapping[str, Mapping[str, Any] | None],
    block_by_id: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode in sorted(episodes, key=lambda row: row["episode_id"]):
        unit_id = episode["target_unit_id"]
        feature = _feature_for_episode(episode, block_by_id)
        support = source_by_unit.get(unit_id)
        outside: bool | None = None
        if feature is not None and support is not None:
            sign, psi = feature
            bounds = support["intervals"].get(sign)
            if bounds is not None:
                outside = psi < bounds[0] or psi > bounds[1]
        c_id = (episode.get("block_refs") or {}).get("C")
        stored: dict[str, float | None] = {}
        contributions: dict[str, str | None] = {}
        for model in ("B1", "BQ"):
            entry = (episode.get("models") or {}).get(model)
            value = entry.get("weighted_leverage") if isinstance(entry, Mapping) else None
            stored[model] = value
            contribution: str | None = None
            if value is not None:
                try:
                    contribution = str(
                        _fraction(episode.get("target_weight_exact"), "target_weight_exact")
                        * _stored_float_fraction(value, f"{episode['episode_id']}.{model}.weighted_leverage")
                    )
                except AuditInputError:
                    contribution = None
            contributions[model] = contribution
        rows.append({
            "episode_id": episode["episode_id"],
            "target_unit_id": unit_id,
            "animal": episode.get("animal"),
            "AN": episode.get("AN"),
            "neuron": episode.get("neuron"),
            "record_id": episode.get("record_id"),
            "anchor_index": episode.get("anchor_index"),
            "target_status": episode.get("target_status"),
            "target_weight_exact": episode.get("target_weight_exact"),
            "c_block_id": c_id if feature is not None else None,
            "c_sign": None if feature is None else feature[0],
            "c_psi": None if feature is None else feature[1],
            "stored_weighted_leverage": stored,
            "exact_contribution": contributions,
            "outside_source_interval": outside,
        })
    return rows


def _source_interval_rows(
    units: Sequence[Mapping[str, Any]],
    source_by_unit: Mapping[str, Mapping[str, Any] | None],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for unit in sorted(units, key=lambda row: row["target_unit_id"]):
        support = source_by_unit.get(unit["target_unit_id"])
        if support is None:
            continue
        for sign in sorted(support["intervals"]):
            lower, upper = support["intervals"][sign]
            ids = sorted(support["episode_ids_by_sign"][sign])
            rows.append({
                "target_unit_id": unit["target_unit_id"],
                "sign": sign,
                "min": lower,
                "max": upper,
                "source_episode_count": len(ids),
                "source_weight_mass_exact": str(support["weight_mass_by_sign"][sign]),
                "source_episode_ids": ids,
            })
    return rows


def _validate_payload_structure(
    payload: Mapping[str, Any],
) -> tuple[
    dict[str, Mapping[str, Any]],
    dict[str, Mapping[str, Any]],
    dict[str, Mapping[str, Any]],
    dict[str, Mapping[str, Any]],
    dict[str, list[Mapping[str, Any]]],
]:
    if not isinstance(payload, Mapping):
        raise AuditInputError("snapshot payload must be an object")
    if payload.get("schema") != "toyoshima_current_quadratic_results_v1" or payload.get("phase") != "full":
        raise AuditInputError("expected a full current-quadratic result snapshot")
    rows_by_name: dict[str, list[Mapping[str, Any]]] = {}
    for name in ("block_rows", "episode_rows", "source_fold_rows", "record_rows", "unit_rows", "stratum_rows"):
        rows = payload.get(name)
        if not isinstance(rows, list):
            raise AuditInputError(f"{name} must be an array")
        rows_by_name[name] = rows

    units = rows_by_name["unit_rows"]
    unit_by_id = _unique_index(units, "target_unit_id", "unit_rows")
    episode_by_id = _unique_index(rows_by_name["episode_rows"], "episode_id", "episode_rows")
    block_by_id = _unique_index(rows_by_name["block_rows"], "block_id", "block_rows")
    fold_by_unit = _unique_index(rows_by_name["source_fold_rows"], "target_unit_id", "source_fold_rows")
    record_rows = rows_by_name["record_rows"]
    _unique_index(record_rows, "record_neuron_id", "record_rows")
    record_slots = {
        (row.get("record_id"), row.get("AN"), row.get("neuron"))
        for row in record_rows
    }
    strata_by_id = _unique_index(rows_by_name["stratum_rows"], "stratum_id", "stratum_rows")
    if set(fold_by_unit) != set(unit_by_id):
        raise AuditInputError("source folds must cover exactly the declared target units")
    target_by_unit = _target_episodes_by_unit(units, rows_by_name["episode_rows"])

    for unit_id, unit in unit_by_id.items():
        target_rows = target_by_unit.get(unit_id, [])
        if not target_rows:
            raise AuditInputError(f"missing target episodes for {unit_id}")
        _group_target_records(target_rows)
        expected_records = unit.get("expected_record_ids")
        target_record_ids = {row.get("record_id") for row in target_rows}
        if (
            not isinstance(expected_records, list)
            or len(expected_records) != len(set(expected_records))
            or set(expected_records) != target_record_ids
        ):
            raise AuditInputError(f"target record membership mismatch for {unit_id}")
        status = unit.get("status")
        if status not in ("scored", "unsupported_target_unit"):
            raise AuditInputError(f"unsupported unit status for {unit_id}: {status!r}")
        for row in target_rows:
            if (
                row.get("animal") != unit.get("animal")
                or row.get("AN") != unit.get("AN")
                or row.get("neuron") != unit.get("neuron")
                or (row.get("record_id"), row.get("AN"), row.get("neuron")) not in record_slots
            ):
                raise AuditInputError(f"target episode identity/record mismatch for {unit_id}")
            if row.get("target_status") != status:
                raise AuditInputError(f"target episode status does not match unit status for {unit_id}")
        scored_count = len(target_rows) if status == "scored" else 0
        if unit.get("scored_episode_count") != scored_count:
            raise AuditInputError(f"scored episode count mismatch for {unit_id}")

    for fold in fold_by_unit.values():
        target_unit = unit_by_id[fold["target_unit_id"]]
        source_rows = fold.get("source_episode_weights")
        if not isinstance(source_rows, list) or not source_rows:
            raise AuditInputError(f"source weights are missing for {fold['target_unit_id']}")
        source_ids: set[str] = set()
        source_weights: list[Fraction] = []
        for source in source_rows:
            episode_id = source.get("episode_id")
            if not isinstance(episode_id, str) or episode_id in source_ids:
                raise AuditInputError(f"missing or duplicate source episode in {fold['target_unit_id']}")
            source_ids.add(episode_id)
            source_episode = episode_by_id.get(episode_id)
            if source_episode is None:
                raise AuditInputError(f"source fold references missing episode {episode_id!r}")
            if (
                source_episode.get("animal") == target_unit.get("animal")
                or source_episode.get("AN") != target_unit.get("AN")
                or source_episode.get("neuron") != target_unit.get("neuron")
            ):
                raise AuditInputError(
                    f"source episode violates whole-animal/AN/neuron membership for {fold['target_unit_id']}"
                )
            weight = _fraction(source.get("weight_exact"), f"{episode_id}.weight_exact")
            if weight <= 0:
                raise AuditInputError(f"source weight must be positive for {episode_id}")
            source_weights.append(weight)
        if sum(source_weights, Fraction(0)) != 1:
            raise AuditInputError(f"source weights for {fold['target_unit_id']} do not sum exactly to one")

    stratum_pairs: set[tuple[Any, Any]] = set()
    covered_units: set[str] = set()
    for stratum in strata_by_id.values():
        pair = (stratum.get("AN"), stratum.get("neuron"))
        if pair in stratum_pairs:
            raise AuditInputError(f"duplicate AN/neuron stratum {pair!r}")
        stratum_pairs.add(pair)
        members = [
            unit for unit in units
            if unit.get("AN") == pair[0] and unit.get("neuron") == pair[1]
        ]
        if stratum.get("expected_units") != len(members):
            raise AuditInputError(f"expected unit count mismatch for stratum {stratum.get('stratum_id')}")
        covered_units.update(unit["target_unit_id"] for unit in members)
    if covered_units != set(unit_by_id):
        raise AuditInputError("strata must cover every target unit exactly once")
    return unit_by_id, episode_by_id, block_by_id, fold_by_unit, target_by_unit


def _validate_pinned_snapshot_counts(
    payload: Mapping[str, Any], expected: Mapping[str, Any]
) -> None:
    row_counts = expected.get("row_counts")
    if not isinstance(row_counts, Mapping):
        raise AuditInputError("pinned input plan has no expected row counts")
    for name, count in row_counts.items():
        if len(payload[name]) != count:
            raise AuditInputError(f"pinned {name} count mismatch: expected {count}, got {len(payload[name])}")
    for row_name, status_key in (
        ("unit_rows", "units"),
        ("record_rows", "records"),
        ("episode_rows", "episodes"),
    ):
        declaration = expected.get(status_key)
        if not isinstance(declaration, Mapping):
            raise AuditInputError(f"pinned input plan has no {status_key} counts")
        status_field = "target_status" if row_name == "episode_rows" else "status"
        counts = {
            "scored": sum(row.get(status_field) == "scored" for row in payload[row_name]),
            "unsupported": sum(row.get(status_field) == "unsupported_target_unit" for row in payload[row_name]),
            "total": len(payload[row_name]),
        }
        for key, value in counts.items():
            if declaration.get(key) != value:
                raise AuditInputError(
                    f"pinned {status_key}.{key} mismatch: expected {declaration.get(key)}, got {value}"
                )
    strata = expected.get("strata")
    if not isinstance(strata, Mapping) or strata.get("count") != len(payload["stratum_rows"]):
        raise AuditInputError("pinned stratum count mismatch")
    expected_units = strata.get("expected_units")
    actual_units = {row["stratum_id"]: row.get("expected_units") for row in payload["stratum_rows"]}
    if not isinstance(expected_units, Mapping) or actual_units != expected_units:
        raise AuditInputError("pinned per-stratum expected-unit counts mismatch")


def analyze_snapshot(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Build an independent risk/summary reference from a structurally valid snapshot."""
    unit_by_id, episode_by_id, block_by_id, fold_by_unit, target_by_unit = _validate_payload_structure(payload)
    units = payload["unit_rows"]
    strata = payload["stratum_rows"]

    risk_rows: list[dict[str, Any]] = []
    risk_by_unit: dict[str, dict[str, Risk]] = {}
    source_by_unit: dict[str, Mapping[str, Any] | None] = {}
    for unit_id, unit in unit_by_id.items():
        source_by_unit[unit_id] = (
            _source_support_details(fold_by_unit[unit_id], episode_by_id, block_by_id)
            if unit.get("status") == "scored" else None
        )
        risks = _risk_for_unit(
            unit,
            target_by_unit[unit_id],
            fold_by_unit[unit_id],
            episode_by_id,
            block_by_id,
        )
        risk_by_unit[unit_id] = risks
        contrasts = unit.get("contrasts") or {}
        risk_rows.append({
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
        })
    risk_rows.sort(key=lambda row: row["target_unit_id"])

    lane_definitions = (
        ("H_noP", "B1_target_leverage"),
        ("H_noP", "same_sign_C_outside_mass"),
        ("H_vs_Q", "BQ_target_leverage"),
        ("H_vs_Q", "same_sign_C_outside_mass"),
    )
    stratum_rows: list[dict[str, Any]] = []
    for stratum in strata:
        stratum_id = stratum["stratum_id"]
        member_units = [
            unit for unit in units
            if unit.get("AN") == stratum.get("AN") and unit.get("neuron") == stratum.get("neuron")
        ]
        contrasts = {
            contrast: summarize_contrast(member_units, contrast)
            for contrast in ("H_noP", "H_vs_Q")
        }
        correlations = [
            summarize_association(member_units, risk_by_unit, contrast, risk_name)
            for contrast, risk_name in lane_definitions
        ]
        stratum_rows.append({
            "stratum_id": stratum_id,
            "expected_units": stratum.get("expected_units"),
            "scored_units": sum(unit.get("status") == "scored" for unit in member_units),
            "unsupported_units": sum(unit.get("status") != "scored" for unit in member_units),
            "mean_loss": stratum.get("mean_loss"),
            "BH_minus_B0_mean": (stratum.get("secondary_mean_contrast") or {}).get("BH_minus_B0"),
            "contrasts": contrasts,
            "correlations": correlations,
        })
    stratum_rows.sort(key=lambda row: row["stratum_id"])
    row_counts = {
        name: len(payload[name])
        for name in (
            "block_rows",
            "episode_rows",
            "source_fold_rows",
            "record_rows",
            "unit_rows",
            "stratum_rows",
        )
    }
    return {
        "schema": "toyoshima_support_stability_independent_reference_v1",
        "snapshot_schema": payload["schema"],
        "phase": payload["phase"],
        "row_counts": row_counts,
        "unit_risks": risk_rows,
        "strata": stratum_rows,
        "episode_risk_rows": _episode_detail_rows(
            payload["episode_rows"], source_by_unit, block_by_id
        ),
        "source_interval_rows": _source_interval_rows(units, source_by_unit),
    }
def _first_difference(expected: Any, actual: Any, path: str) -> str | None:
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        if set(expected) != set(actual):
            missing = sorted(set(expected) - set(actual), key=str)
            extra = sorted(set(actual) - set(expected), key=str)
            return f"{path} keys differ (missing={missing!r}, extra={extra!r})"
        for key in sorted(expected, key=str):
            difference = _first_difference(expected[key], actual[key], f"{path}.{key}")
            if difference is not None:
                return difference
        return None
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return f"{path} length differs ({len(expected)} != {len(actual)})"
        for index, (left, right) in enumerate(zip(expected, actual)):
            difference = _first_difference(left, right, f"{path}[{index}]")
            if difference is not None:
                return difference
        return None
    if isinstance(expected, int) and not isinstance(expected, bool):
        if not isinstance(actual, int) or isinstance(actual, bool) or expected != actual:
            return f"{path} differs ({expected!r} != {actual!r})"
        return None
    if isinstance(actual, int) and not isinstance(actual, bool):
        return f"{path} differs ({expected!r} != {actual!r})"
    numeric_types = (int, float)
    if (
        isinstance(expected, numeric_types)
        and not isinstance(expected, bool)
        and isinstance(actual, numeric_types)
        and not isinstance(actual, bool)
    ):
        if math.isclose(
            float(expected),
            float(actual),
            rel_tol=FLOAT_REL_TOLERANCE,
            abs_tol=FLOAT_ABS_TOLERANCE,
        ):
            return None
    return None if expected == actual else f"{path} differs ({expected!r} != {actual!r})"


def _result_rows(
    result: Mapping[str, Any], collection: str, key_names: tuple[str, ...]
) -> dict[tuple[Any, ...], Mapping[str, Any]]:
    rows = result.get(collection)
    if not isinstance(rows, list):
        raise AuditMismatchError(f"{collection} must be an array")
    indexed: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise AuditMismatchError(f"{collection} contains a non-object row")
        key = tuple(row.get(name) for name in key_names)
        if any(
            isinstance(value, bool) or not isinstance(value, (str, int))
            for value in key
        ) or key in indexed:
            raise AuditMismatchError(f"{collection} has missing or duplicate key {key_names!r}")
        indexed[key] = row
    return indexed


def compare_producer_payload(
    reference: Mapping[str, Any], producer: Mapping[str, Any]
) -> dict[str, int]:
    """Compare all independent detail and summary rows; ignore root schema metadata."""
    if not isinstance(reference, Mapping) or not isinstance(producer, Mapping):
        raise AuditMismatchError("reference and producer results must be objects")
    reference_counts = reference.get("row_counts")
    producer_counts = producer.get("row_counts")
    if not isinstance(reference_counts, Mapping) or not isinstance(producer_counts, Mapping):
        raise AuditMismatchError("row_counts must be an object in both results")
    if set(reference_counts) != set(producer_counts):
        raise AuditMismatchError("row_counts keys differ")
    for name, count in reference_counts.items():
        producer_count = producer_counts[name]
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or isinstance(producer_count, bool)
            or not isinstance(producer_count, int)
            or count != producer_count
        ):
            raise AuditMismatchError(
                f"row_counts.{name} differs ({count!r} != {producer_count!r})"
            )
    compared = {"row_count_fields": len(reference_counts)}
    for collection, key_names in (
        ("unit_risks", ("target_unit_id",)),
        ("strata", ("stratum_id",)),
        ("episode_risk_rows", ("episode_id",)),
        ("source_interval_rows", ("target_unit_id", "sign")),
    ):
        expected_rows = _result_rows(reference, collection, key_names)
        actual_rows = _result_rows(producer, collection, key_names)
        if set(expected_rows) != set(actual_rows):
            missing = sorted(set(expected_rows) - set(actual_rows), key=repr)
            extra = sorted(set(actual_rows) - set(expected_rows), key=repr)
            raise AuditMismatchError(
                f"{collection} identifiers differ (missing={missing!r}, extra={extra!r})"
            )
        for row_id in sorted(expected_rows, key=repr):
            difference = _first_difference(
                expected_rows[row_id],
                actual_rows[row_id],
                f"{collection}[{row_id!r}]",
            )
            if difference is not None:
                raise AuditMismatchError(difference)
        compared[collection] = len(expected_rows)
    return compared




def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        raise AuditInputError(f"pinned paths must be repository-relative: {path_value}")
    return Path.cwd() / path


def _verify_pin(path_value: str, sha256: str, role: str) -> Path:
    path = _repo_path(path_value)
    if not path.is_file():
        raise AuditInputError(f"missing pinned {role}: {path_value}")
    actual = _sha256(path)
    if actual != sha256:
        raise AuditInputError(f"SHA-256 mismatch for {role}: expected {sha256}, got {actual}")
    return path


def run_pinned_reference(
    manifest_path: Path,
    output_path: Path,
    producer_result_path: Path | None = None,
) -> dict[str, int] | None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "FROZEN":
        raise AuditInputError("input plan is not frozen")
    protocol_path = _repo_path(manifest["scientific_contract"]["protocol_path"])
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    card_pin = protocol["canonical_artifacts"]["card"]
    input_pin = protocol["canonical_artifacts"]["input_plan"]
    _verify_pin(card_pin["path"], card_pin["sha256"], "scientific card")
    _verify_pin(input_pin["path"], input_pin["sha256"], "input plan")
    if _sha256(manifest_path) != input_pin["sha256"]:
        raise AuditInputError("the supplied input plan is not the protocol-pinned input plan")

    source_pin = manifest["direct_runtime_input"]
    snapshot_path = _verify_pin(source_pin["path"], source_pin["sha256"], source_pin["role"])
    if snapshot_path.stat().st_size != source_pin["size_bytes"]:
        raise AuditInputError("source snapshot size does not match the frozen input plan")
    for receipt in manifest.get("provenance_inputs", []):
        _verify_pin(receipt["path"], receipt["sha256"], receipt["role"])

    payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    _validate_pinned_snapshot_counts(payload, manifest["expected_structure"])
    reference = analyze_snapshot(payload)
    reference["provenance"] = {
        "input_plan_sha256": input_pin["sha256"],
        "source_snapshot_sha256": source_pin["sha256"],
    }
    compared = None
    if producer_result_path is not None:
        producer = json.loads(producer_result_path.read_text(encoding="utf-8"))
        compared = compare_producer_payload(reference, producer)
    output_path = output_path if output_path.is_absolute() else Path.cwd() / output_path
    if not output_path.parent.is_dir():
        raise AuditInputError(f"output directory does not exist: {output_path.parent}")
    encoded = json.dumps(reference, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with output_path.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    return compared


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create-only independent support-stability reference")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("experiments/toyoshima_support_stability/input_plan.json"),
    )
    parser.add_argument("--producer-result", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        compared = run_pinned_reference(args.manifest, args.output, args.producer_result)
        if compared is not None:
            print("MATCHED " + json.dumps(compared, sort_keys=True))
    except (AuditInputError, OSError, json.JSONDecodeError) as exc:
        parser.exit(2, f"support-stability reference failed closed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
