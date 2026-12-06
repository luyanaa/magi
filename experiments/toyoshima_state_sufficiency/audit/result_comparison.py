"""Independent comparison of producer rows to the exact/float64 reference."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import math
from statistics import median
from typing import Any, Iterable, Mapping, Sequence

from experiments.toyoshima_state_sufficiency.audit.independent_adapter import (
    AuditBundle,
    HELPER_REFERENCE_PINS,
    PROTOCOL_SHA256,
    STUDY,
)
from experiments.toyoshima_state_sufficiency.audit.independent_math import (
    BlockReason,
    BlockStatus,
    WeightedOLSReason,
    WeightedOLSStatus,
)
from experiments.toyoshima_state_sufficiency.audit.reference_pipeline import (
    MODEL_NAMES,
    BlockRow,
    EpisodeRow,
    ReferencePipelineResult,
    SourceFoldRow,
    UnitLossRow,
)

ATOL = 1e-10
RTOL = 1e-10
SMOKE_TARGET_ANIMALS = ("1", "15", "17", "23")
FEATURES = ("psi_C", "psi_P", "psi_H", "psi_F")
DELTA_FIELDS = {"C": "delta_C", "P": "delta_P", "H": "delta_H"}


class ResultMismatch(AssertionError):
    def __init__(self, errors: Sequence[str]):
        self.errors = tuple(errors)
        super().__init__("independent producer/reference comparison failed:\n- " + "\n- ".join(self.errors))


@dataclass(frozen=True)
class ComparisonReport:
    phase: str
    checked_rows: Mapping[str, int]
    mismatch_count: int
    numeric_tolerance: Mapping[str, float]
    minimum_nonzero_abs_stored_delta: Mapping[str, Mapping[str, float | None]]
    status: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "checked_rows": dict(self.checked_rows),
            "mismatch_count": self.mismatch_count,
            "numeric_tolerance": dict(self.numeric_tolerance),
            "minimum_nonzero_abs_stored_delta": {
                stratum: dict(values)
                for stratum, values in self.minimum_nonzero_abs_stored_delta.items()
            },
            "status": self.status,
        }


def fraction_text(value: Fraction | None) -> str | None:
    if value is None:
        return None
    return f"{value.numerator}/{value.denominator}"


def unit_id(animal: str, an: int | str, neuron: str) -> str:
    return f"animal={animal}|AN={an}|neuron={neuron}"


def episode_id(record_id: str, anchor_index: int, neuron: str) -> str:
    return f"record={record_id}|anchor={anchor_index}|neuron={neuron}"


def block_id(record_id: str, neuron: str, block: str, anchor_index: int | None) -> str:
    if block == "P":
        return f"record={record_id}|neuron={neuron}|block=P"
    return f"record={record_id}|anchor={anchor_index}|neuron={neuron}|block={block}"


class _Check:
    def __init__(self) -> None:
        self.errors: list[str] = []

    def exact(self, path: str, actual: Any, expected: Any) -> None:
        if actual != expected:
            self.errors.append(f"{path}: got {actual!r}, expected exactly {expected!r}")

    def number(self, path: str, actual: Any, expected: Any) -> None:
        if expected is None:
            self.exact(path, actual, None)
            return
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            self.errors.append(f"{path}: got nonnumeric {actual!r}, expected {expected!r}")
            return
        observed = float(actual)
        reference = float(expected)
        if not math.isfinite(observed) or not math.isfinite(reference):
            self.exact(path, observed, reference)
        elif not math.isclose(observed, reference, rel_tol=RTOL, abs_tol=ATOL):
            self.errors.append(
                f"{path}: got {observed:.17g}, expected {reference:.17g} "
                f"(atol={ATOL:g}, rtol={RTOL:g})"
            )

    def numbers(self, path: str, actual: Any, expected: Any) -> None:
        if expected is None:
            self.exact(path, actual, None)
            return
        if not isinstance(actual, (list, tuple)):
            self.errors.append(f"{path}: expected numeric sequence, got {actual!r}")
            return
        self.exact(f"{path}.length", len(actual), len(expected))
        for index, (got, want) in enumerate(zip(actual, expected)):
            self.number(f"{path}[{index}]", got, want)


def _index_rows(
    checker: _Check,
    rows: Sequence[Mapping[str, Any]],
    key_fn: Any,
    expected_keys: Iterable[Any],
    name: str,
) -> dict[Any, Mapping[str, Any]]:
    indexed: dict[Any, Mapping[str, Any]] = {}
    for row in rows:
        key = key_fn(row)
        if key in indexed:
            checker.errors.append(f"{name}: duplicate row key {key!r}")
        else:
            indexed[key] = row
    expected = set(expected_keys)
    observed = set(indexed)
    if expected != observed:
        checker.errors.append(
            f"{name}: membership differs; missing={sorted(expected - observed, key=repr)!r}, "
            f"extra={sorted(observed - expected, key=repr)!r}"
        )
    return indexed


def _status_for_block(row: BlockRow) -> str:
    if row.measurement is None:
        return "missing_label"
    measurement = row.measurement
    if measurement.status is BlockStatus.SUPPORTED:
        return "supported"
    if measurement.reason is BlockReason.NONFINITE_BLOCK_FRAME:
        return "nonfinite_frame"
    if measurement.reason is BlockReason.ZERO_SCALE:
        return "zero_scale"
    if measurement.reason is BlockReason.NONFINITE_STATE_CONVERSION:
        return "nonfinite_state_conversion"
    return "invalid_geometry"


def _expected_geometry_interval(block: str, anchor: int | None) -> tuple[int, int]:
    if block == "P":
        return (0, 3)
    if anchor is None:
        raise ValueError(f"non-prefix block {block} requires an anchor")
    starts = {"H": 4, "C": 7, "F": 10}
    start = starts[block] + anchor
    return (start, start + 3)


def _compare_blocks(check: _Check, result: ReferencePipelineResult, producer: Mapping[str, Any]) -> int:
    ref_rows = result.block_rows
    actual_rows = producer.get("block_rows", [])
    keys = [(row.record_id, row.literal_label, row.block, row.anchor_index) for row in ref_rows]
    indexed = _index_rows(
        check,
        actual_rows,
        lambda row: (str(row.get("record_id")), str(row.get("neuron")), row.get("block"), row.get("anchor_index")),
        keys,
        "block_rows",
    )
    for ref in ref_rows:
        key = (ref.record_id, ref.literal_label, ref.block, ref.anchor_index)
        actual = indexed.get(key)
        if actual is None:
            continue
        path = f"block_rows[{key!r}]"
        expected_id = block_id(ref.record_id, ref.literal_label, ref.block, ref.anchor_index)
        check.exact(f"{path}.block_id", actual.get("block_id"), expected_id)
        check.exact(f"{path}.animal", actual.get("animal"), ref.animal)
        check.exact(f"{path}.AN", actual.get("AN"), int(ref.an))
        interval = _expected_geometry_interval(ref.block, ref.anchor_index)
        check.exact(f"{path}.cycle_interval", actual.get("cycle_interval"), list(interval))
        check.exact(f"{path}.cycle_frame_bounds", actual.get("cycle_frame_bounds"), [list(x) for x in ref.cycle_frame_bounds])
        check.exact(f"{path}.frame_bounds", actual.get("frame_bounds"), list(ref.frame_bounds))
        centers = tuple(Fraction(start + stop - 1, 2) for start, stop in ref.cycle_frame_bounds)
        coefficients = (centers[2] - centers[1], centers[0] - centers[2], centers[1] - centers[0])
        check.exact(f"{path}.cycle_centers_exact", actual.get("cycle_centers_exact"), [fraction_text(x) for x in centers])
        check.exact(f"{path}.contrast_coefficients_exact", actual.get("contrast_coefficients_exact"), [fraction_text(x) for x in coefficients])
        check.exact(f"{path}.finite_counts_by_cycle", actual.get("finite_counts_by_cycle"), None if ref.finite_counts_by_cycle is None else list(ref.finite_counts_by_cycle))
        check.exact(f"{path}.status", actual.get("status"), _status_for_block(ref))
        measurement = ref.measurement
        check.exact(f"{path}.cycle_means_exact", actual.get("cycle_means_exact"), None if measurement is None or measurement.cycle_means is None else [fraction_text(x) for x in measurement.cycle_means])
        check.exact(f"{path}.U_tilde_exact", actual.get("U_tilde_exact"), None if measurement is None else fraction_text(measurement.U_tilde))
        check.exact(f"{path}.s2_exact", actual.get("s2_exact"), None if measurement is None else fraction_text(measurement.s2))
        check.number(f"{path}.psi", actual.get("psi"), None if measurement is None or measurement.psi is None else float(measurement.psi))
        check.exact(f"{path}.sign", actual.get("sign"), None if measurement is None else measurement.sign)
        pair = None if measurement is None or measurement.signature is None else [measurement.signature[0], fraction_text(measurement.signature[1])]
        check.exact(f"{path}.exact_constant_pair", actual.get("exact_constant_pair"), pair)
    return len(ref_rows)


def _compare_episodes(
    check: _Check,
    result: ReferencePipelineResult,
    producer: Mapping[str, Any],
    units: Mapping[str, Mapping[str, Any]],
    folds: Mapping[tuple[str, int | str, str], SourceFoldRow],
    phase: str,
    requested_animals: set[str],
) -> int:
    ref_rows = result.episode_rows
    actual_rows = producer.get("episode_rows", [])
    keys = [(row.record_id, row.literal_label, row.anchor_index) for row in ref_rows]
    indexed = _index_rows(
        check,
        actual_rows,
        lambda row: (str(row.get("record_id")), str(row.get("neuron")), row.get("anchor_index")),
        keys,
        "episode_rows",
    )
    for ref in ref_rows:
        key = (ref.record_id, ref.literal_label, ref.anchor_index)
        actual = indexed.get(key)
        if actual is None:
            continue
        row_path = f"episode_rows[{key!r}]"
        expected_unit = unit_id(ref.animal, ref.an, ref.literal_label)
        check.exact(f"{row_path}.episode_id", actual.get("episode_id"), episode_id(ref.record_id, ref.anchor_index, ref.literal_label))
        check.exact(f"{row_path}.target_unit_id", actual.get("target_unit_id"), expected_unit)
        check.exact(f"{row_path}.animal", actual.get("animal"), ref.animal)
        check.exact(f"{row_path}.AN", actual.get("AN"), int(ref.an))
        check.exact(f"{row_path}.block_refs", actual.get("block_refs"), {
            name: block_id(ref.record_id, ref.literal_label, name, None if name == "P" else ref.anchor_index)
            for name in ("P", "H", "C", "F")
        })
        check.exact(f"{row_path}.target_weight_exact", actual.get("target_weight_exact"), fraction_text(ref.target_weight_exact))
        fold = folds[(ref.animal, ref.an, ref.literal_label)]
        unit_row = units[expected_unit]
        requested = ref.animal in requested_animals
        should_score = requested and fold.common_domain and ref.common_domain
        expected_target_status = "not_requested_smoke" if phase == "smoke" and not requested else unit_row.get("status")
        check.exact(f"{row_path}.target_status", actual.get("target_status"), expected_target_status)

        expected_flags: dict[str, bool] | None = None
        if requested:
            source_ranges = fold.target_range_diagnostics
            if ref.status == "supported" and fold.source_status == "source_ready":
                expected_flags = {}
                values = {"psi_C": ref.psi_C, "psi_P": ref.psi_P, "psi_H": ref.psi_H, "psi_F": ref.psi_F}
                for feature in FEATURES:
                    bounds = source_ranges[feature].source_range
                    value = values[feature]
                    expected_flags[feature] = bool(bounds is not None and value is not None and (float(value) < bounds[0] or float(value) > bounds[1]))
        check.exact(f"{row_path}.target_extrapolation_diagnostics", actual.get("target_extrapolation_diagnostics"), expected_flags)
        pair = None
        if should_score and ref.response_signature is not None:
            pair = [ref.response_signature[0], fraction_text(ref.response_signature[1])]
        check.exact(f"{row_path}.psi_F_exact_constant_pair", actual.get("psi_F_exact_constant_pair"), pair)
        model_rows = actual.get("models", {})
        for model in MODEL_NAMES:
            output = model_rows.get(model, {}) if isinstance(model_rows, Mapping) else {}
            if should_score:
                check.exact(f"{row_path}.{model}.status", output.get("status"), "scored")
                check.number(f"{row_path}.{model}.prediction", output.get("prediction"), ref.predictions[model])
                check.number(f"{row_path}.{model}.loss", output.get("loss"), ref.losses[model])
                check.number(f"{row_path}.{model}.weighted_leverage", output.get("weighted_leverage"), ref.weighted_leverage[model])
            else:
                check.exact(f"{row_path}.{model}.status", output.get("status"), expected_target_status)
                for field in ("prediction", "loss", "weighted_leverage"):
                    check.exact(f"{row_path}.{model}.{field}", output.get(field), None)
    return len(ref_rows)
def _fit_status(fit: Any, source_count: int) -> str:
    if source_count == 0:
        return "no_source_rows_or_columns"
    if fit.status == WeightedOLSStatus.FULL_RANK.value:
        return "full_rank"
    if fit.reason == WeightedOLSReason.SOURCE_ZERO_NORM.value:
        return "source_zero_norm"
    if fit.reason == WeightedOLSReason.RANK_DEFICIENT.value:
        return "rank_deficient"
    return fit.status


def _source_episode_id(record_id: str, anchor_index: int, neuron: str) -> str:
    return episode_id(record_id, anchor_index, neuron)


def _compare_source_folds(
    check: _Check,
    result: ReferencePipelineResult,
    producer: Mapping[str, Any],
    bundle: AuditBundle,
    phase: str,
    requested_animals: set[str],
) -> tuple[dict[tuple[str, int | str, str], SourceFoldRow], int]:
    ref_rows = result.source_fold_rows
    ref_by_key = {(row.target_animal, row.an, row.literal_label): row for row in ref_rows}
    actual_rows = producer.get("source_fold_rows", [])
    indexed = _index_rows(
        check,
        actual_rows,
        lambda row: (
            str(row.get("target_animal")),
            int(row.get("AN")),
            str(row.get("neuron")),
        ),
        ref_by_key,
        "source_fold_rows",
    )
    all_record_ids = [record.record_id for record in bundle.records]
    expected_pool = set(all_record_ids)
    metadata_by_id = {record.sample_id: record for record in bundle.metadata.records}

    for key, ref in ref_by_key.items():
        actual = indexed.get(key)
        if actual is None:
            continue
        target_animal, an, neuron = key
        path = f"source_fold_rows[{key!r}]"
        requested = target_animal in requested_animals
        check.exact(f"{path}.target_unit_id", actual.get("target_unit_id"), unit_id(target_animal, an, neuron))
        check.exact(f"{path}.requested", actual.get("requested"), requested)
        check.exact(f"{path}.source_pool_record_ids", set(map(str, actual.get("source_pool_record_ids", []))), expected_pool)
        heldout = {record.record_id for record in bundle.records if record.animal == target_animal}
        check.exact(f"{path}.heldout_record_ids_all_AN", set(map(str, actual.get("heldout_record_ids_all_AN", []))), heldout)

        if not requested:
            check.exact(f"{path}.eligible_donor_animals", actual.get("eligible_donor_animals"), [])
            check.exact(f"{path}.eligible_source_episode_count", actual.get("eligible_source_episode_count"), 0)
            check.exact(f"{path}.eligible_donor_count", actual.get("eligible_donor_count"), 0)
            check.exact(f"{path}.source_episode_weights", actual.get("source_episode_weights"), [])
            check.exact(f"{path}.category_support", actual.get("category_support"), [])
            check.exact(f"{path}.source_ranges", actual.get("source_ranges"), None)
            check.exact(f"{path}.target_ranges", actual.get("target_ranges"), None)
            for model in MODEL_NAMES:
                diagnostic = actual.get("fits", {}).get(model, {})
                check.exact(f"{path}.fits.{model}.status", diagnostic.get("status"), "not_requested_smoke")
                check.exact(f"{path}.fits.{model}.beta", diagnostic.get("beta"), None)
            continue

        expected_count = len(ref.source_episode_keys)
        check.exact(f"{path}.eligible_donor_animals", set(map(str, actual.get("eligible_donor_animals", []))), set(ref.eligible_donor_animals))
        check.exact(f"{path}.eligible_donor_count", actual.get("eligible_donor_count"), len(ref.eligible_donor_animals))
        check.exact(f"{path}.eligible_source_episode_count", actual.get("eligible_source_episode_count"), expected_count)
        check.exact(f"{path}.excluded_donor_ids", {
            str(item.get("animal")) for item in actual.get("excluded_donors", [])
        }, set(ref.excluded_donor_reasons))

        expected_weights = [
            {
                "episode_id": _source_episode_id(record_id, anchor_index, neuron),
                "record_id": record_id,
                "animal": metadata_by_id[record_id].animal,
                "anchor_index": anchor_index,
                "weight_exact": fraction_text(weight),
            }
            for (record_id, anchor_index), weight in zip(ref.source_episode_keys, ref.source_weight_exact)
        ]
        actual_weights = actual.get("source_episode_weights", [])
        check.exact(f"{path}.source_episode_weights.length", len(actual_weights), len(expected_weights))
        for index, expected_weight in enumerate(expected_weights):
            if index >= len(actual_weights):
                break
            actual_weight = actual_weights[index]
            for field, expected_value in expected_weight.items():
                check.exact(f"{path}.source_episode_weights[{index}].{field}", actual_weight.get(field), expected_value)
        check.exact(f"{path}.source_episode_weight_sum", sum(ref.source_weight_exact, Fraction()), Fraction(1))

        expected_status = (
            "unsupported_no_eligible_donor" if not ref.source_episode_keys else
            "fits_estimable" if all(fit.full_rank for fit in ref.models.values()) else
            "source_fit_undefined"
        )
        check.exact(f"{path}.status", actual.get("status"), expected_status)
        categories_actual = actual.get("category_support", [])
        check.exact(f"{path}.category_support.length", len(categories_actual), len(ref.category_support))
        for index, support in enumerate(ref.category_support):
            if index >= len(categories_actual):
                break
            actual_support = categories_actual[index]
            support_path = f"{path}.category_support[{index}]"
            check.exact(f"{support_path}.s_C", actual_support.get("s_C"), support.sign)
            check.exact(f"{support_path}.episode_rows", actual_support.get("episode_rows"), support.episode_count)
            check.exact(f"{support_path}.exact_weight_mass", actual_support.get("exact_weight_mass"), fraction_text(support.exact_weight))
            check.exact(f"{support_path}.contributing_donor_animals", set(map(str, actual_support.get("contributing_donor_animals", []))), set(support.donor_animals))
            check.exact(f"{support_path}.distinct_donor_animal_count", actual_support.get("distinct_donor_animal_count"), support.donor_count)

        for field in FEATURES:
            diagnostic = ref.target_range_diagnostics[field]
            expected_source = None if diagnostic.source_range is None else {
                "min": diagnostic.source_range[0],
                "max": diagnostic.source_range[1],
            }
            expected_target = None if diagnostic.target_range is None else {
                "min": diagnostic.target_range[0],
                "max": diagnostic.target_range[1],
            }
            actual_source_ranges = actual.get("source_ranges")
            source_range = None if not isinstance(actual_source_ranges, Mapping) else actual_source_ranges.get(field)
            if expected_source is None:
                check.exact(f"{path}.source_ranges.{field}", source_range, None)
            else:
                check.number(f"{path}.source_ranges.{field}.min", None if source_range is None else source_range.get("min"), expected_source["min"])
                check.number(f"{path}.source_ranges.{field}.max", None if source_range is None else source_range.get("max"), expected_source["max"])
            actual_target_ranges = actual.get("target_ranges")
            target_range = None if not isinstance(actual_target_ranges, Mapping) else actual_target_ranges.get(field)
            if expected_target is None:
                check.exact(f"{path}.target_ranges.{field}", target_range, None)
            else:
                check.number(f"{path}.target_ranges.{field}.min", None if target_range is None else target_range.get("min"), expected_target["min"])
                check.number(f"{path}.target_ranges.{field}.max", None if target_range is None else target_range.get("max"), expected_target["max"])

        fit_rows = actual.get("fits", {})
        for model in MODEL_NAMES:
            expected_fit = ref.models[model]
            actual_fit = fit_rows.get(model, {}) if isinstance(fit_rows, Mapping) else {}
            fit_path = f"{path}.fits.{model}"
            check.exact(f"{fit_path}.status", actual_fit.get("status"), _fit_status(expected_fit, expected_count))
            check.exact(f"{fit_path}.K", actual_fit.get("K"), len(ref.source_categories))
            check.exact(f"{fit_path}.n_rows", actual_fit.get("n_rows"), expected_fit.source_episode_count)
            check.exact(f"{fit_path}.p_columns", actual_fit.get("p_columns"), len(expected_fit.columns))
            check.exact(f"{fit_path}.rank", actual_fit.get("rank"), expected_fit.rank)
            check.exact(f"{fit_path}.nominal_df", actual_fit.get("nominal_df"), expected_fit.nominal_residual_df)
            check.exact(f"{fit_path}.column_names", actual_fit.get("column_names"), list(expected_fit.columns))
            check.exact(f"{fit_path}.beta_basis", actual_fit.get("beta_basis"), "original_unscaled_declared_columns")
            check.number(f"{fit_path}.tau", actual_fit.get("tau"), expected_fit.tau)
            sigma_max = None if not expected_fit.singular_values else expected_fit.singular_values[0]
            check.number(f"{fit_path}.sigma_max", actual_fit.get("sigma_max"), sigma_max)
            expected_scales = [] if expected_fit.column_scales is None else expected_fit.column_scales
            expected_singular = [] if expected_fit.singular_values is None else expected_fit.singular_values
            check.numbers(f"{fit_path}.source_column_norms", actual_fit.get("source_column_norms"), expected_scales)
            check.numbers(f"{fit_path}.singular_values", actual_fit.get("singular_values"), expected_singular)
            check.numbers(f"{fit_path}.beta", actual_fit.get("beta"), expected_fit.coefficients)

    return ref_by_key, len(ref_rows)
def _expected_unit_status(fold: SourceFoldRow) -> str:
    if not fold.source_episode_keys:
        return "unsupported_no_eligible_donor"
    if any(not fit.full_rank for fit in fold.models.values()):
        return "source_fit_undefined"
    if not fold.target_supported:
        return "unsupported_target_unit"
    if "unseen_source_sign_category" in fold.common_domain_reasons:
        return "undefined_source_sign_category"
    return "scored"


def _expected_record_ids(result: ReferencePipelineResult, key: tuple[str, int | str, str]) -> list[str]:
    animal, an, neuron = key
    return [
        row.record_id
        for row in result.record_rows
        if row.animal == animal and row.an == an and row.literal_label == neuron
    ]


def _compare_units_and_records(
    check: _Check,
    result: ReferencePipelineResult,
    producer: Mapping[str, Any],
    phase: str,
    requested_animals: set[str],
) -> tuple[dict[str, Mapping[str, Any]], int, int]:
    ref_units = {(row.animal, row.an, row.literal_label): row for row in result.unit_rows}
    unit_index = _index_rows(
        check,
        producer.get("unit_rows", []),
        lambda row: str(row.get("target_unit_id")),
        (unit_id(*key) for key in ref_units),
        "unit_rows",
    )
    fold_by_key = {(fold.target_animal, fold.an, fold.literal_label): fold for fold in result.source_fold_rows}
    for key, ref in ref_units.items():
        animal, an, neuron = key
        expected_id = unit_id(animal, an, neuron)
        actual = unit_index.get(expected_id)
        if actual is None:
            continue
        path = f"unit_rows[{expected_id!r}]"
        requested = animal in requested_animals
        should_score = requested and ref.common_domain
        expected_status = _expected_unit_status(fold_by_key[key]) if requested else "not_requested_smoke"
        check.exact(f"{path}.animal", actual.get("animal"), animal)
        check.exact(f"{path}.AN", actual.get("AN"), int(an))
        check.exact(f"{path}.neuron", actual.get("neuron"), neuron)
        check.exact(f"{path}.requested", actual.get("requested"), requested)
        check.exact(f"{path}.expected_record_ids", actual.get("expected_record_ids"), _expected_record_ids(result, key))
        check.exact(f"{path}.status", actual.get("status"), expected_status)
        check.exact(f"{path}.complete_estimable", actual.get("complete_estimable"), should_score)
        check.exact(f"{path}.scored_episode_count", actual.get("scored_episode_count"), ref.expected_anchors if should_score else 0)
        for model in MODEL_NAMES:
            check.number(f"{path}.losses.{model}", None if actual.get("losses") is None else actual["losses"].get(model), ref.losses[model] if should_score else None)
        for delta, field in DELTA_FIELDS.items():
            check.number(f"{path}.deltas.{field}", None if actual.get("deltas") is None else actual["deltas"].get(field), ref.paired_deltas[delta] if should_score else None)

    ref_records = {(row.record_id, row.literal_label): row for row in result.record_rows}
    record_index = _index_rows(
        check,
        producer.get("record_rows", []),
        lambda row: (str(row.get("record_id")), str(row.get("neuron"))),
        ref_records,
        "record_rows",
    )
    for key, ref in ref_records.items():
        record_id, neuron = key
        actual = record_index.get(key)
        if actual is None:
            continue
        path = f"record_rows[{key!r}]"
        unit_key = (ref.animal, ref.an, neuron)
        expected_id = unit_id(*unit_key)
        ref_unit = next(row for row in result.unit_rows if (row.animal, row.an, row.literal_label) == unit_key)
        requested = ref.animal in requested_animals
        should_score = requested and ref_unit.common_domain
        unit_actual = unit_index.get(expected_id, {})
        expected_status = "not_requested_smoke" if phase == "smoke" and not requested else (
            "scored" if should_score else unit_actual.get("status")
        )
        check.exact(f"{path}.record_neuron_id", actual.get("record_neuron_id"), f"record={record_id}|neuron={neuron}")
        check.exact(f"{path}.target_unit_id", actual.get("target_unit_id"), expected_id)
        check.exact(f"{path}.animal", actual.get("animal"), ref.animal)
        check.exact(f"{path}.AN", actual.get("AN"), int(ref.an))
        check.exact(f"{path}.expected_anchor_ids", actual.get("expected_anchor_ids"), [str(index) for index in range(ref.expected_anchors)])
        check.exact(f"{path}.status", actual.get("status"), expected_status)
        for model in MODEL_NAMES:
            check.number(f"{path}.losses.{model}", None if actual.get("losses") is None else actual["losses"].get(model), ref.losses[model] if should_score else None)
        expected_deltas = {
            "delta_C": None if ref.losses["B0"] is None or ref.losses["B1"] is None else ref.losses["B1"] - ref.losses["B0"],
            "delta_P": None if ref.losses["B1"] is None or ref.losses["B2"] is None else ref.losses["B2"] - ref.losses["B1"],
            "delta_H": None if ref.losses["B2"] is None or ref.losses["B3"] is None else ref.losses["B3"] - ref.losses["B2"],
        }
        for field, expected in expected_deltas.items():
            check.number(f"{path}.deltas.{field}", None if actual.get("deltas") is None else actual["deltas"].get(field), expected if should_score else None)
    return unit_index, len(producer.get("unit_rows", [])), len(producer.get("record_rows", []))
def _compare_strata(
    check: _Check,
    result: ReferencePipelineResult,
    producer: Mapping[str, Any],
    unit_index: Mapping[str, Mapping[str, Any]],
    phase: str,
    requested_animals: set[str],
) -> tuple[dict[str, dict[str, float | None]], int]:
    units_by_stratum: dict[tuple[int | str, str], list[UnitLossRow]] = defaultdict(list)
    for row in result.unit_rows:
        units_by_stratum[(row.an, row.literal_label)].append(row)
    episode_by_unit: dict[tuple[str, int | str, str], list[EpisodeRow]] = defaultdict(list)
    for episode in result.episode_rows:
        episode_by_unit[(episode.animal, episode.an, episode.literal_label)].append(episode)

    ref_strata = {(row.an, row.literal_label): row for row in result.stratum_rows}
    indexed = _index_rows(
        check,
        producer.get("stratum_rows", []),
        lambda row: (int(row.get("AN")), str(row.get("neuron"))),
        ref_strata,
        "stratum_rows",
    )
    minimum_nonzero: dict[str, dict[str, float | None]] = {}
    for (an, neuron), _ref_stratum in ref_strata.items():
        actual = indexed.get((an, neuron))
        if actual is None:
            continue
        path = f"stratum_rows[AN={an}|neuron={neuron}]"
        all_units = units_by_stratum[(an, neuron)]
        requested_units = [row for row in all_units if row.animal in requested_animals]
        complete_units = [row for row in requested_units if row.common_domain]
        check.exact(f"{path}.expected_units", actual.get("expected_units"), len(all_units))
        check.exact(f"{path}.requested_units", actual.get("requested_units"), len(requested_units))
        check.exact(f"{path}.unrequested_units", actual.get("unrequested_units"), len(all_units) - len(requested_units))
        check.exact(f"{path}.complete_estimable_units", actual.get("complete_estimable_units"), len(complete_units))
        if phase == "smoke" and len(requested_units) < len(all_units):
            expected_status = "partial_smoke" if complete_units else "partial_smoke_empty_common_domain"
        else:
            expected_status = "complete_domain" if complete_units else "empty_common_domain"
        check.exact(f"{path}.status", actual.get("status"), expected_status)
        if not complete_units:
            for field in (
                "primary_mean_delta",
                "delta_median",
                "delta_range",
                "delta_sign_counts",
                "psi_F_range",
                "psi_F_weighted_population_variance",
                "exact_constant_psi_F",
            ):
                check.exact(f"{path}.{field}", actual.get(field), None)
            minimum_nonzero[f"AN={an}|neuron={neuron}"] = {
                field: None for field in DELTA_FIELDS.values()
            }
            continue

        for delta, field in DELTA_FIELDS.items():
            values = [float(row.paired_deltas[delta]) for row in complete_units]
            check.number(
                f"{path}.primary_mean_delta.{field}",
                actual.get("primary_mean_delta", {}).get(field),
                math.fsum(values) / len(values),
            )
            check.number(
                f"{path}.delta_median.{field}",
                actual.get("delta_median", {}).get(field),
                float(median(values)),
            )
            actual_range = actual.get("delta_range", {}).get(field, {})
            check.number(f"{path}.delta_range.{field}.min", actual_range.get("min"), min(values))
            check.number(f"{path}.delta_range.{field}.max", actual_range.get("max"), max(values))

        # Exact sign partitions use stored producer deltas after their numeric checks above.
        stored_by_delta = {field: [] for field in DELTA_FIELDS.values()}
        for ref_unit in complete_units:
            stored = unit_index[unit_id(ref_unit.animal, ref_unit.an, ref_unit.literal_label)]["deltas"]
            for field in stored_by_delta:
                stored_by_delta[field].append(float(stored[field]))
        expected_counts: dict[str, dict[str, int]] = {}
        minima: dict[str, float | None] = {}
        for field, values in stored_by_delta.items():
            expected_counts[field] = {
                "negative": sum(value < 0 for value in values),
                "zero": sum(value == 0 for value in values),
                "positive": sum(value > 0 for value in values),
            }
            nonzero = [abs(value) for value in values if value != 0]
            minima[field] = min(nonzero) if nonzero else None
        check.exact(f"{path}.delta_sign_counts", actual.get("delta_sign_counts"), expected_counts)
        minimum_nonzero[f"AN={an}|neuron={neuron}"] = minima

        selected_unit_keys = {
            (row.animal, row.an, row.literal_label) for row in complete_units
        }
        selected_episodes = [
            episode
            for unit_key in selected_unit_keys
            for episode in episode_by_unit[unit_key]
        ]
        if not selected_episodes or any(
            episode.psi_F is None
            or episode.target_weight_exact is None
            or episode.response_signature is None
            for episode in selected_episodes
        ):
            check.errors.append(f"{path}: scored units lack complete independent target diagnostics")
            continue
        psi_values = [float(episode.psi_F) for episode in selected_episodes]
        episode_weights = [
            float(episode.target_weight_exact) / len(complete_units)
            for episode in selected_episodes
        ]
        total_weight = math.fsum(episode_weights)
        weighted_mean = math.fsum(
            weight * value for weight, value in zip(episode_weights, psi_values)
        ) / total_weight
        variance = math.fsum(
            weight * (value - weighted_mean) ** 2
            for weight, value in zip(episode_weights, psi_values)
        ) / total_weight
        check.number(f"{path}.psi_F_range.min", actual.get("psi_F_range", {}).get("min"), min(psi_values))
        check.number(f"{path}.psi_F_range.max", actual.get("psi_F_range", {}).get("max"), max(psi_values))
        check.number(f"{path}.psi_F_weighted_population_variance", actual.get("psi_F_weighted_population_variance"), variance)
        signatures = [episode.response_signature for episode in selected_episodes]
        constant = all(signature == signatures[0] for signature in signatures[1:])
        check.exact(f"{path}.exact_constant_psi_F", actual.get("exact_constant_psi_F"), constant)
    return minimum_nonzero, len(producer.get("stratum_rows", []))
def _compare_provenance(
    check: _Check,
    producer: Mapping[str, Any],
    bundle: AuditBundle,
    phase: str,
    expected_input_sha: str | None,
) -> set[str]:
    provenance = producer.get("provenance")
    if not isinstance(provenance, Mapping):
        check.errors.append("provenance must be an object")
        return set()
    expected_animals = (
        set(SMOKE_TARGET_ANIMALS)
        if phase == "smoke"
        else {record.animal for record in bundle.records}
    )
    actual_animals = set(map(str, provenance.get("phase_target_animals", [])))
    check.exact("provenance.phase_target_animals", actual_animals, expected_animals)
    check.exact("provenance.card_sha256", provenance.get("card_sha256"), bundle.protocol["canonical_artifacts"]["card"]["sha256"])
    check.exact("provenance.protocol_sha256", provenance.get("protocol_sha256"), PROTOCOL_SHA256)
    check.exact("provenance.source_plan_sha256", provenance.get("source_plan_sha256"), bundle.protocol["canonical_artifacts"]["metadata_source_plan"]["sha256"])
    check.exact("provenance.source_pool_record_ids", set(map(str, provenance.get("source_pool_record_ids", []))), {record.record_id for record in bundle.records})
    check.exact("provenance.smoke_source_pool_includes_all_20_records", provenance.get("smoke_source_pool_includes_all_20_records"), phase == "smoke")
    check.exact("provenance.no_causal_or_no_memory_inference", provenance.get("no_causal_or_no_memory_inference"), True)
    expected_output = (
        f"{STUDY}/smoke_results.json" if phase == "smoke" else f"{STUDY}/results.json"
    )
    check.exact("provenance.output_path", provenance.get("output_path"), expected_output)

    run_sha = provenance.get("run_receipt_sha256")
    if not isinstance(run_sha, str) or len(run_sha) != 64 or any(ch not in "0123456789abcdef" for ch in run_sha.lower()):
        check.errors.append(f"provenance.run_receipt_sha256 is not a SHA-256 value: {run_sha!r}")
    if expected_input_sha is not None:
        check.exact("provenance.run_receipt_sha256", run_sha, expected_input_sha.lower())

    expected_code = {
        "card": ("experiments/toyoshima_state_sufficiency/CARD.zh-CN.md", bundle.protocol["canonical_artifacts"]["card"]["sha256"]),
        "protocol": (f"{STUDY}/protocol.json", PROTOCOL_SHA256),
        "source_plan": (f"{STUDY}/source_plan.json", bundle.protocol["canonical_artifacts"]["metadata_source_plan"]["sha256"]),
        "runner": (f"{STUDY}/runner.py", bundle.producer_code_hashes[f"{STUDY}/runner.py"]),
        "state_core": (f"{STUDY}/state_core.py", bundle.producer_code_hashes[f"{STUDY}/state_core.py"]),
        "result_schema": (f"{STUDY}/result_schema.json", bundle.producer_code_hashes[f"{STUDY}/result_schema.json"]),
        "tests": (f"{STUDY}/test_state_sufficiency.py", bundle.producer_code_hashes[f"{STUDY}/test_state_sufficiency.py"]),
    }
    actual_code = provenance.get("code_hashes", {})
    for name, (path, digest) in expected_code.items():
        value = actual_code.get(name, {}) if isinstance(actual_code, Mapping) else {}
        check.exact(f"provenance.code_hashes.{name}.path", value.get("path"), path)
        check.exact(f"provenance.code_hashes.{name}.sha256", value.get("sha256"), digest)

    expected_sources = {
        (item["path"], item["sha256"])
        for item in bundle.protocol.get("source_dependencies", [])
    }
    actual_sources = {
        (str(item.get("path")), str(item.get("sha256")))
        for item in provenance.get("source_dependencies", [])
    }
    check.exact("provenance.source_dependencies", actual_sources, expected_sources)
    helper_pins = set(HELPER_REFERENCE_PINS.items())
    actual_helpers = {
        (str(item.get("path")), str(item.get("sha256")))
        for item in provenance.get("helper_references", [])
    }
    check.exact("provenance.helper_references", actual_helpers, helper_pins)
    return expected_animals


def compare_producer_result(
    reference: ReferencePipelineResult,
    producer: Mapping[str, Any],
    bundle: AuditBundle,
    phase: str,
    *,
    expected_input_sha: str | None = None,
) -> ComparisonReport:
    """Compare all fixed slots, fits, predictions, losses, weights, and summaries."""
    if phase not in {"smoke", "full"}:
        raise ValueError("phase must be smoke or full")
    check = _Check()
    check.exact("schema", producer.get("schema"), "toyoshima_state_sufficiency_result_v1")
    check.exact("phase", producer.get("phase"), phase)
    requested_animals = _compare_provenance(check, producer, bundle, phase, expected_input_sha)
    expected_counts = {
        "block_rows": 860,
        "episode_rows": 260,
        "source_fold_rows": 76,
        "record_rows": 80,
        "unit_rows": 76,
        "stratum_rows": 8,
    }
    for field, expected_count in expected_counts.items():
        rows = producer.get(field)
        check.exact(f"{field}.count", None if not isinstance(rows, list) else len(rows), expected_count)

    block_count = _compare_blocks(check, reference, producer)
    fold_by_key, fold_count = _compare_source_folds(
        check, reference, producer, bundle, phase, requested_animals
    )
    unit_index, unit_count, record_count = _compare_units_and_records(
        check, reference, producer, phase, requested_animals
    )
    episode_count = _compare_episodes(
        check,
        reference,
        producer,
        unit_index,
        fold_by_key,
        phase,
        requested_animals,
    )
    minimum_nonzero, stratum_count = _compare_strata(
        check, reference, producer, unit_index, phase, requested_animals
    )
    if check.errors:
        raise ResultMismatch(check.errors)
    return ComparisonReport(
        phase=phase,
        checked_rows={
            "block_rows": block_count,
            "episode_rows": episode_count,
            "source_fold_rows": fold_count,
            "record_rows": record_count,
            "unit_rows": unit_count,
            "stratum_rows": stratum_count,
        },
        mismatch_count=0,
        numeric_tolerance={"absolute": ATOL, "relative": RTOL},
        minimum_nonzero_abs_stored_delta=minimum_nonzero,
        status="INDEPENDENT_NUMERICAL_MATCH",
    )
