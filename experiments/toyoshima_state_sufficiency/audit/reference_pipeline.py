"""Independent, file-free synthetic reference pipeline for state sufficiency.

The public input contract is deliberately small: ``RecordSpec`` metadata,
record-keyed NumPy float32 arrays shaped ``(row, frame)``, and explicit
literal-label to zero-based array-row maps. No producer code, producer schema,
filesystem access, or signal-file loading is used here.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
import math
import operator
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from experiments.toyoshima_state_sufficiency.audit.independent_math import (
    BlockMeasurement,
    WeightedOLSStatus,
    fit_weighted_ols,
    measure_three_cycle_block,
)
from experiments.toyoshima_state_sufficiency.audit.independent_metadata import (
    BlockGeometry,
    RecordGeometry,
    build_record_geometry,
)

MODEL_NAMES = ("B0", "B1", "B2", "B3")
SIGN_ORDER = (-1, 0, 1)
DELTA_NAMES = ("C", "P", "H")


@dataclass(frozen=True)
class RecordSpec:
    """Metadata required to build geometry for one synthetic record."""

    record_id: str
    animal: str
    an: int | str
    frames: int
    first_frame: float
    half_period_frames: float


@dataclass(frozen=True)
class BlockRow:
    """One measured P/H/C/F block; a P row is shared by every record anchor."""

    record_id: str
    animal: str
    an: int | str
    literal_label: str
    block: str
    anchor_index: int | None
    frame_bounds: tuple[int, int]
    cycle_frame_bounds: tuple[tuple[int, int], ...]
    finite_counts_by_cycle: tuple[int, ...] | None
    status: str
    reason: str | None
    measurement: BlockMeasurement | None

    @property
    def supported(self) -> bool:
        return self.status == "supported"

    @property
    def psi(self) -> np.float64 | None:
        if self.measurement is None or not self.measurement.supported:
            return None
        return self.measurement.psi


@dataclass(frozen=True)
class EpisodeRow:
    """One record × anchor × literal-label target episode."""

    record_id: str
    animal: str
    an: int | str
    literal_label: str
    anchor_index: int
    block_statuses: Mapping[str, str]
    support_reasons: tuple[str, ...]
    psi_P: np.float64 | None
    psi_H: np.float64 | None
    psi_C: np.float64 | None
    psi_F: np.float64 | None
    current_sign: int | None
    response_signature: tuple[int, Fraction] | None
    status: str
    target_weight_exact: Fraction | None
    predictions: Mapping[str, float | None]
    weighted_leverage: Mapping[str, float | None]
    prediction_statuses: Mapping[str, str]
    losses: Mapping[str, float | None]
    common_domain: bool


@dataclass(frozen=True)
class ModelFit:
    """One source-only model fit and its explicit rank/support outcome."""

    name: str
    columns: tuple[str, ...]
    categories: tuple[int, ...]
    status: str
    reason: str | None
    rank: int | None
    column_scales: tuple[float, ...] | None
    tau: float | None
    singular_values: tuple[float, ...] | None
    coefficients: tuple[float, ...] | None
    nominal_residual_df: int | None
    source_episode_count: int
    target_query_count: int
    weighted_leverage: tuple[float, ...] | None

    @property
    def full_rank(self) -> bool:
        return self.status == WeightedOLSStatus.FULL_RANK.value



@dataclass(frozen=True)
class CategorySupport:
    """Eligible source episode support for one observed current-sign class."""

    sign: int
    episode_count: int
    exact_weight: Fraction
    donor_animals: tuple[str, ...]
    donor_count: int


@dataclass(frozen=True)
class RangeDiagnostic:
    """Source/target ranges and a diagnostic-only target extrapolation flag."""

    source_range: tuple[float, float] | None
    target_range: tuple[float, float] | None
    target_extrapolation: bool | None


@dataclass(frozen=True)
class SourceFoldRow:
    """Whole-animal-out source fit for one animal × AN × literal-label unit."""

    target_animal: str
    an: int | str
    literal_label: str
    expected_target_records: int
    expected_target_anchors: int
    target_supported: bool
    target_support_reasons: tuple[str, ...]
    eligible_donor_animals: tuple[str, ...]
    excluded_donor_reasons: Mapping[str, tuple[str, ...]]
    source_categories: tuple[int, ...]
    category_support: tuple[CategorySupport, ...]
    source_episode_keys: tuple[tuple[str, int], ...]
    source_weight_exact: tuple[Fraction, ...]
    source_weight_numerators: tuple[int, ...]
    source_weight_denominators: tuple[int, ...]
    source_weight_sum: Fraction
    target_range_diagnostics: Mapping[str, RangeDiagnostic]
    source_status: str
    models: Mapping[str, ModelFit]
    common_domain: bool
    common_domain_reasons: tuple[str, ...]


@dataclass(frozen=True)
class RecordLossRow:
    """Target anchor losses averaged within one record and literal-label unit."""

    record_id: str
    animal: str
    an: int | str
    literal_label: str
    expected_anchors: int
    supported_anchors: int
    record_weight: Fraction
    status: str
    losses: Mapping[str, float | None]


@dataclass(frozen=True)
class UnitLossRow:
    """Record-equal losses for one held-out animal × AN × literal-label unit."""

    animal: str
    an: int | str
    literal_label: str
    expected_records: int
    expected_anchors: int
    supported_anchors: int
    common_domain: bool
    common_domain_reasons: tuple[str, ...]
    losses: Mapping[str, float | None]
    paired_deltas: Mapping[str, float | None]


@dataclass(frozen=True)
class DeltaSummary:
    """Equal-unit paired B-model increment summary within one stratum."""

    mean: float | None
    median: float | None
    value_range: tuple[float, float] | None
    positive_count: int
    zero_count: int
    negative_count: int


@dataclass(frozen=True)
class StratumSummary:
    """AN × literal-label summary, with animal × AN units equally weighted."""

    an: int | str
    literal_label: str
    expected_units: int
    defined_units: int
    unsupported_units: int
    coverage: float
    psi_F_range: tuple[float, float] | None
    psi_F_target_weighted_population_variance: float | None
    exact_constant_psi_F: bool | None
    losses: Mapping[str, float | None]
    paired_deltas: Mapping[str, DeltaSummary]


@dataclass(frozen=True)
class ReferencePipelineResult:
    """Compact rows from the complete independent synthetic pipeline."""

    block_rows: tuple[BlockRow, ...]
    episode_rows: tuple[EpisodeRow, ...]
    source_fold_rows: tuple[SourceFoldRow, ...]
    record_rows: tuple[RecordLossRow, ...]
    unit_rows: tuple[UnitLossRow, ...]
    stratum_rows: tuple[StratumSummary, ...]


def _check_inputs(
    records: Sequence[RecordSpec],
    traces: Mapping[str, NDArray[np.float32]],
    label_rows: Mapping[str, Mapping[str, int]],
    literal_labels: Sequence[str],
) -> tuple[tuple[RecordSpec, ...], tuple[str, ...]]:
    ordered_records = tuple(records)
    if not ordered_records:
        raise ValueError("at least one record is required")
    record_ids = tuple(record.record_id for record in ordered_records)
    if any(not isinstance(record_id, str) or not record_id for record_id in record_ids):
        raise ValueError("record_id values must be nonempty strings")
    if len(set(record_ids)) != len(record_ids):
        raise ValueError("record_id values must be unique")
    for record in ordered_records:
        if not isinstance(record.animal, str) or not record.animal:
            raise ValueError("animal values must be nonempty strings")
        if isinstance(record.an, bool) or not isinstance(record.an, (int, str)):
            raise ValueError("AN values must be integers or strings, not booleans")

    labels = tuple(literal_labels)
    if not labels or any(not isinstance(label, str) or not label for label in labels):
        raise ValueError("literal_labels must contain nonempty strings")
    if len(set(labels)) != len(labels):
        raise ValueError("literal_labels must be unique")

    expected_ids = set(record_ids)
    if set(traces) != expected_ids or set(label_rows) != expected_ids:
        raise ValueError("traces and label_rows must each have exactly one entry per record")
    label_set = set(labels)
    for record in ordered_records:
        trace = traces[record.record_id]
        if not isinstance(trace, np.ndarray) or trace.ndim != 2 or trace.dtype != np.dtype(np.float32):
            raise TypeError("each synthetic trace must be a two-dimensional NumPy float32 array")
        if trace.shape[1] != record.frames:
            raise ValueError(f"trace frame count disagrees with metadata for {record.record_id}")
        rows = label_rows[record.record_id]
        if set(rows) - label_set:
            raise ValueError(f"row map for {record.record_id} contains an undeclared literal label")
        for label, row in rows.items():
            if not isinstance(label, str):
                raise ValueError("literal row-map keys must be strings")
            if isinstance(row, (bool, np.bool_)):
                raise ValueError("literal row indices must be zero-based integers")
            try:
                row_index = operator.index(row)
            except TypeError as exc:
                raise ValueError("literal row indices must be zero-based integers") from exc
            if row_index < 0 or row_index >= trace.shape[0]:
                raise ValueError(f"literal row index is out of bounds for {record.record_id}:{label}")
    return ordered_records, labels


def _block_row(
    record: RecordSpec,
    literal_label: str,
    block_name: str,
    anchor_index: int | None,
    block: BlockGeometry,
    trace: NDArray[np.float32] | None,
) -> BlockRow:
    if trace is None:
        return BlockRow(
            record_id=record.record_id,
            animal=record.animal,
            an=record.an,
            literal_label=literal_label,
            block=block_name,
            anchor_index=anchor_index,
            frame_bounds=block.frame_bounds,
            cycle_frame_bounds=block.cycle_frame_bounds,
            finite_counts_by_cycle=None,
            status="missing_label",
            reason="missing_label",
            measurement=None,
        )
    finite_counts = tuple(
        int(np.count_nonzero(np.isfinite(trace[start:stop])))
        for start, stop in block.cycle_frame_bounds
    )
    measurement = measure_three_cycle_block(trace, block.cycle_frame_bounds)
    return BlockRow(
        record_id=record.record_id,
        animal=record.animal,
        an=record.an,
        literal_label=literal_label,
        block=block_name,
        anchor_index=anchor_index,
        frame_bounds=block.frame_bounds,
        cycle_frame_bounds=block.cycle_frame_bounds,
        finite_counts_by_cycle=finite_counts,
        status="supported" if measurement.supported else "unsupported",
        reason=None if measurement.reason is None else measurement.reason.value,
        measurement=measurement,
    )


def _empty_episode(
    record: RecordSpec,
    literal_label: str,
    anchor_index: int,
    blocks: Mapping[str, BlockRow],
) -> EpisodeRow:
    reasons = tuple(
        f"{block}:{row.reason}"
        for block, row in blocks.items()
        if not row.supported
    )
    supported = not reasons
    measurements = {
        name: row.measurement if row.supported else None
        for name, row in blocks.items()
    }
    c_measurement = measurements["C"]
    f_measurement = measurements["F"]
    return EpisodeRow(
        record_id=record.record_id,
        animal=record.animal,
        an=record.an,
        literal_label=literal_label,
        anchor_index=anchor_index,
        block_statuses={name: row.status for name, row in blocks.items()},
        support_reasons=reasons,
        psi_P=measurements["P"].psi if measurements["P"] is not None else None,
        psi_H=measurements["H"].psi if measurements["H"] is not None else None,
        psi_C=c_measurement.psi if c_measurement is not None else None,
        psi_F=f_measurement.psi if f_measurement is not None else None,
        current_sign=c_measurement.sign if c_measurement is not None else None,
        response_signature=f_measurement.signature if f_measurement is not None else None,
        status="supported" if supported else "unsupported",
        target_weight_exact=None,
        predictions={model: None for model in MODEL_NAMES},
        weighted_leverage={model: None for model in MODEL_NAMES},
        prediction_statuses={model: "not_fitted" for model in MODEL_NAMES},
        losses={model: None for model in MODEL_NAMES},
        common_domain=False,
    )


def _episode_design(
    episodes: Sequence[EpisodeRow],
    categories: tuple[int, ...],
    model: str,
) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    extra_columns = {"B0": 0, "B1": 1, "B2": 2, "B3": 3}[model]
    columns = tuple(f"onehot_s_C={category:+d}" for category in categories) + (
        ("psi_C", "psi_P", "psi_H")[:extra_columns]
    )
    category_column = {category: index for index, category in enumerate(categories)}
    design = np.zeros((len(episodes), len(columns)), dtype=np.float64)
    for row_index, episode in enumerate(episodes):
        if episode.current_sign not in category_column:
            raise ValueError("design episode has an unsupported or unseen current sign")
        design[row_index, category_column[episode.current_sign]] = 1.0
        extra_values = (episode.psi_C, episode.psi_P, episode.psi_H)[:extra_columns]
        if any(value is None for value in extra_values):
            raise ValueError("design episode lacks a supported predictor")
        if extra_columns:
            design[row_index, len(categories) :] = np.asarray(extra_values, dtype=np.float64)
    return design, columns


def _model_fit(
    name: str,
    categories: tuple[int, ...],
    source_episodes: Sequence[EpisodeRow],
    source_weights: Sequence[Fraction],
    target_episodes: Sequence[EpisodeRow],
) -> tuple[ModelFit, tuple[float, ...], tuple[float, ...]]:
    source_design, columns = _episode_design(source_episodes, categories, name)
    target_design, _ = _episode_design(target_episodes, categories, name)
    source_y = np.fromiter((float(episode.psi_F) for episode in source_episodes), dtype=np.float64)
    weights = np.fromiter((float(weight) for weight in source_weights), dtype=np.float64)
    result = fit_weighted_ols(source_design, source_y, weights, target_design)
    model = ModelFit(
        name=name,
        columns=columns,
        categories=categories,
        status=result.status.value,
        reason=None if result.reason is None else result.reason.value,
        rank=result.rank,
        column_scales=tuple(float(value) for value in result.column_scales),
        tau=result.tau,
        singular_values=(
            None if result.singular_values is None else tuple(float(value) for value in result.singular_values)
        ),
        coefficients=(None if result.coefficients is None else tuple(float(value) for value in result.coefficients)),
        nominal_residual_df=(
            None if result.rank is None else len(source_episodes) - result.rank
        ),
        source_episode_count=len(source_episodes),
        target_query_count=len(target_episodes),
        weighted_leverage=None,
    )
    predictions = (
        () if result.predictions is None else tuple(float(value) for value in result.predictions)
    )
    leverages = (
        () if result.leverage is None else tuple(float(value) for value in result.leverage)
    )
    return model, predictions, leverages


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def _delta(losses: Mapping[str, float | None]) -> dict[str, float | None]:
    return {
        "C": None if losses["B0"] is None or losses["B1"] is None else losses["B1"] - losses["B0"],
        "P": None if losses["B1"] is None or losses["B2"] is None else losses["B2"] - losses["B1"],
        "H": None if losses["B2"] is None or losses["B3"] is None else losses["B3"] - losses["B2"],
    }


def _summarize_deltas(values: Sequence[float]) -> DeltaSummary:
    if not values:
        return DeltaSummary(None, None, None, 0, 0, 0)
    positive = sum(value > 0 for value in values)
    negative = sum(value < 0 for value in values)
    zero = len(values) - positive - negative
    return DeltaSummary(
        mean=_mean(values),
        median=float(np.median(np.asarray(values, dtype=np.float64))),
        value_range=(min(values), max(values)),
        positive_count=positive,
        zero_count=zero,
        negative_count=negative,
    )


def run_reference_pipeline(
    records: Sequence[RecordSpec],
    traces: Mapping[str, NDArray[np.float32]],
    label_rows: Mapping[str, Mapping[str, int]],
    literal_labels: Sequence[str],
) -> ReferencePipelineResult:
    """Run the independent reference pipeline on explicitly supplied arrays.

    ``traces[record_id]`` must be a ``(row, frame)`` float32 array. Each
    ``label_rows[record_id]`` maps literal labels to zero-based row indices;
    omitting a declared label represents an absent literal label. No arrays are
    loaded, coerced, imputed, or taken from producer outputs.
    """

    ordered_records, labels = _check_inputs(records, traces, label_rows, literal_labels)
    specs = {record.record_id: record for record in ordered_records}
    geometries: dict[str, RecordGeometry] = {
        record.record_id: build_record_geometry(
            record.frames, record.first_frame, record.half_period_frames
        )
        for record in ordered_records
    }

    block_rows: list[BlockRow] = []
    block_index: dict[tuple[str, str, str, int | None], BlockRow] = {}
    episode_index: dict[tuple[str, str, int], EpisodeRow] = {}
    records_by_unit: dict[tuple[str, int | str, str], list[RecordSpec]] = defaultdict(list)
    records_by_stratum: dict[tuple[int | str, str], list[tuple[str, int | str, str]]] = defaultdict(list)
    for record in ordered_records:
        for label in labels:
            unit_key = (record.animal, record.an, label)
            records_by_unit[unit_key].append(record)
            stratum_key = (record.an, label)
            if unit_key not in records_by_stratum[stratum_key]:
                records_by_stratum[stratum_key].append(unit_key)

            trace_row = label_rows[record.record_id].get(label)
            trace = None if trace_row is None else traces[record.record_id][operator.index(trace_row)]
            geometry = geometries[record.record_id]
            p_row = _block_row(record, label, "P", None, geometry.P, trace)
            block_rows.append(p_row)
            block_index[(record.record_id, label, "P", None)] = p_row
            for anchor in geometry.anchors:
                for name, block in (("H", anchor.H), ("C", anchor.C), ("F", anchor.F)):
                    row = _block_row(record, label, name, anchor.anchor_index, block, trace)
                    block_rows.append(row)
                    block_index[(record.record_id, label, name, anchor.anchor_index)] = row
                blocks = {
                    "P": p_row,
                    "H": block_index[(record.record_id, label, "H", anchor.anchor_index)],
                    "C": block_index[(record.record_id, label, "C", anchor.anchor_index)],
                    "F": block_index[(record.record_id, label, "F", anchor.anchor_index)],
                }
                episode_index[(record.record_id, label, anchor.anchor_index)] = _empty_episode(
                    record,
                    label,
                    anchor.anchor_index,
                    blocks,
                )

    # Compute exact target weights from complete expected unit membership.
    # Target weights are defined from the complete expected record membership,
    # including episodes whose measured support is undefined.
    for key, episode in tuple(episode_index.items()):
        unit_key = (episode.animal, episode.an, episode.literal_label)
        record_count = len(records_by_unit[unit_key])
        anchor_count = geometries[episode.record_id].anchor_count
        episode_index[key] = replace(
            episode,
            target_weight_exact=(Fraction(1, record_count * anchor_count) if anchor_count else None),
        )

    episode_by_record_label: dict[tuple[str, str], list[EpisodeRow]] = defaultdict(list)
    for episode in episode_index.values():
        episode_by_record_label[(episode.record_id, episode.literal_label)].append(episode)
    for episodes in episode_by_record_label.values():
        episodes.sort(key=lambda episode: episode.anchor_index)

    fold_rows: list[SourceFoldRow] = []
    episode_outputs: dict[
        tuple[str, str, int],
        tuple[
            dict[str, float | None],
            dict[str, str],
            dict[str, float | None],
            dict[str, float | None],
            bool,
        ],
    ] = {}
    fold_by_unit: dict[tuple[str, int | str, str], SourceFoldRow] = {}

    for unit_key, target_records in records_by_unit.items():
        target_animal, an, label = unit_key
        target_episodes = [
            episode
            for record in target_records
            for episode in episode_by_record_label[(record.record_id, label)]
        ]
        expected_target_anchors = sum(geometries[record.record_id].anchor_count for record in target_records)
        target_reasons: list[str] = []
        for record in target_records:
            anchor_count = geometries[record.record_id].anchor_count
            if anchor_count == 0:
                target_reasons.append(f"no_anchors:{record.record_id}")
            for episode in episode_by_record_label[(record.record_id, label)]:
                target_reasons.extend(
                    f"{record.record_id}:anchor={episode.anchor_index}:{reason}"
                    for reason in episode.support_reasons
                )
        target_supported = bool(target_episodes) and len(target_records) > 0 and not target_reasons

        candidate_animals: list[str] = []
        source_records_by_animal: dict[str, list[RecordSpec]] = defaultdict(list)
        for record in ordered_records:
            if record.an == an and record.animal != target_animal:
                source_records_by_animal[record.animal].append(record)
                if record.animal not in candidate_animals:
                    candidate_animals.append(record.animal)

        eligible_animals: list[str] = []
        excluded_reasons: dict[str, tuple[str, ...]] = {}
        for donor in candidate_animals:
            donor_reasons: list[str] = []
            for record in source_records_by_animal[donor]:
                if geometries[record.record_id].anchor_count == 0:
                    donor_reasons.append(f"no_anchors:{record.record_id}")
                for episode in episode_by_record_label[(record.record_id, label)]:
                    donor_reasons.extend(
                        f"{record.record_id}:anchor={episode.anchor_index}:{reason}"
                        for reason in episode.support_reasons
                    )
            if donor_reasons:
                excluded_reasons[donor] = tuple(donor_reasons)
            else:
                eligible_animals.append(donor)

        donor_count = len(eligible_animals)
        source_episodes: list[EpisodeRow] = []
        source_weights: list[Fraction] = []
        for donor in eligible_animals:
            donor_records = source_records_by_animal[donor]
            record_count = len(donor_records)
            for record in donor_records:
                anchor_count = geometries[record.record_id].anchor_count
                for episode in episode_by_record_label[(record.record_id, label)]:
                    source_episodes.append(episode)
                    source_weights.append(Fraction(1, donor_count * record_count * anchor_count))

        source_categories = tuple(
            category
            for category in SIGN_ORDER
            if any(episode.current_sign == category for episode in source_episodes)
        )
        source_episode_keys = tuple((episode.record_id, episode.anchor_index) for episode in source_episodes)
        query_episodes = [
            episode
            for episode in target_episodes
            if episode.status == "supported" and episode.current_sign in source_categories
        ]

        model_fits: dict[str, ModelFit] = {}
        model_predictions: dict[str, tuple[float, ...]] = {}
        model_leverages: dict[str, tuple[float, ...]] = {}
        for model_name in MODEL_NAMES:
            if not source_episodes:
                model_fits[model_name] = ModelFit(
                    name=model_name,
                    columns=(),
                    categories=source_categories,
                    status=WeightedOLSStatus.UNDEFINED.value,
                    reason="no_eligible_source_animals",
                    rank=None,
                    column_scales=None,
                    tau=None,
                    singular_values=None,
                    coefficients=None,
                    nominal_residual_df=None,
                    source_episode_count=0,
                    target_query_count=0,
                    weighted_leverage=None,
                )
                model_predictions[model_name] = ()
                model_leverages[model_name] = ()
            else:
                fit, predictions, leverages = _model_fit(
                    model_name,
                    source_categories,
                    source_episodes,
                    source_weights,
                    query_episodes,
                )
                model_fits[model_name] = fit
                model_predictions[model_name] = predictions
                model_leverages[model_name] = leverages


        common_reasons: list[str] = []
        if not target_supported:
            common_reasons.append("target_support_incomplete")
        if not source_episodes:
            common_reasons.append("no_eligible_source_animals")
        if any(
            episode.status == "supported" and episode.current_sign not in source_categories
            for episode in target_episodes
        ):
            common_reasons.append("unseen_source_sign_category")
        for model_name in MODEL_NAMES:
            fit = model_fits[model_name]
            if not fit.full_rank:
                reason = fit.reason or "undefined"
                common_reasons.append(f"{model_name}:{reason}")
        common_domain = not common_reasons
        for model_name in MODEL_NAMES:
            fit = model_fits[model_name]
            model_fits[model_name] = replace(
                fit,
                weighted_leverage=(
                    model_leverages[model_name]
                    if common_domain and fit.full_rank
                    else None
                ),
            )

        query_positions = {
            (episode.record_id, episode.anchor_index): index
            for index, episode in enumerate(query_episodes)
        }
        for episode in target_episodes:
            key = (episode.record_id, label, episode.anchor_index)
            predictions: dict[str, float | None] = {model: None for model in MODEL_NAMES}
            weighted_leverage: dict[str, float | None] = {model: None for model in MODEL_NAMES}
            statuses: dict[str, str] = {}
            losses: dict[str, float | None] = {model: None for model in MODEL_NAMES}
            for model_name in MODEL_NAMES:
                fit = model_fits[model_name]
                if episode.status != "supported":
                    statuses[model_name] = "undefined_support"
                elif not source_episodes:
                    statuses[model_name] = "undefined_no_eligible_source_animals"
                elif episode.current_sign not in source_categories:
                    statuses[model_name] = "undefined_source_sign_category"
                elif not common_domain:
                    statuses[model_name] = (
                        f"undefined_{fit.reason or fit.status}"
                        if not fit.full_rank
                        else "undefined_common_domain"
                    )
                else:
                    prediction_index = query_positions[(episode.record_id, episode.anchor_index)]
                    predictions[model_name] = model_predictions[model_name][prediction_index]
                    fit_leverage = fit.weighted_leverage
                    if fit_leverage is None:
                        raise RuntimeError("common domain model is missing query leverage")
                    weighted_leverage[model_name] = fit_leverage[prediction_index]
                    statuses[model_name] = "predicted"
                    residual = float(episode.psi_F) - predictions[model_name]
                    losses[model_name] = residual * residual
            episode_outputs[key] = (
                predictions,
                statuses,
                losses,
                weighted_leverage,
                common_domain,
            )

        category_support: list[CategorySupport] = []
        for category in source_categories:
            category_indexes = [
                index for index, episode in enumerate(source_episodes)
                if episode.current_sign == category
            ]
            category_donors = tuple(
                donor
                for donor in eligible_animals
                if any(
                    episode.animal == donor and episode.current_sign == category
                    for episode in source_episodes
                )
            )
            category_support.append(
                CategorySupport(
                    sign=category,
                    episode_count=len(category_indexes),
                    exact_weight=sum(
                        (source_weights[index] for index in category_indexes),
                        Fraction(),
                    ),
                    donor_animals=category_donors,
                    donor_count=len(category_donors),
                )
            )

        target_range_diagnostics: dict[str, RangeDiagnostic] = {}
        for predictor_name in ("psi_C", "psi_P", "psi_H", "psi_F"):
            source_values = [
                float(getattr(episode, predictor_name)) for episode in source_episodes
            ]
            target_values = (
                [float(getattr(episode, predictor_name)) for episode in target_episodes]
                if target_supported
                else []
            )
            source_range = (
                (min(source_values), max(source_values)) if source_values else None
            )
            target_range = (
                (min(target_values), max(target_values)) if target_values else None
            )
            extrapolation = None
            if source_range is not None and target_range is not None:
                extrapolation = any(
                    value < source_range[0] or value > source_range[1]
                    for value in target_values
                )
            target_range_diagnostics[predictor_name] = RangeDiagnostic(
                source_range=source_range,
                target_range=target_range,
                target_extrapolation=extrapolation,
            )

        fold = SourceFoldRow(
            target_animal=target_animal,
            an=an,
            literal_label=label,
            expected_target_records=len(target_records),
            expected_target_anchors=expected_target_anchors,
            target_supported=target_supported,
            target_support_reasons=tuple(target_reasons),
            eligible_donor_animals=tuple(eligible_animals),
            excluded_donor_reasons=excluded_reasons,
            source_categories=source_categories,
            category_support=tuple(category_support),
            source_episode_keys=source_episode_keys,
            source_weight_exact=tuple(source_weights),
            source_weight_numerators=tuple(weight.numerator for weight in source_weights),
            source_weight_denominators=tuple(weight.denominator for weight in source_weights),
            source_weight_sum=sum(source_weights, Fraction()),
            target_range_diagnostics=target_range_diagnostics,
            source_status="source_ready" if source_episodes else "no_eligible_source_animals",
            models=model_fits,
            common_domain=common_domain,
            common_domain_reasons=tuple(common_reasons),
        )
        fold_rows.append(fold)
        fold_by_unit[unit_key] = fold

    episode_rows_list: list[EpisodeRow] = []
    empty_episode_output = (
        {model: None for model in MODEL_NAMES},
        {model: "not_fitted" for model in MODEL_NAMES},
        {model: None for model in MODEL_NAMES},
        {model: None for model in MODEL_NAMES},
        False,
    )
    for episode in episode_index.values():
        key = (episode.record_id, episode.literal_label, episode.anchor_index)
        predictions, statuses, losses, leverage, common_domain = episode_outputs.get(
            key, empty_episode_output
        )
        episode_rows_list.append(
            replace(
                episode,
                predictions=predictions,
                prediction_statuses=statuses,
                losses=losses,
                weighted_leverage=leverage,
                common_domain=common_domain,
            )
        )
    episode_rows = tuple(episode_rows_list)
    episode_lookup = {
        (episode.record_id, episode.literal_label, episode.anchor_index): episode
        for episode in episode_rows
    }

    record_rows: list[RecordLossRow] = []
    record_losses_by_unit: dict[tuple[str, int | str, str], list[tuple[str, dict[str, float | None]]]] = defaultdict(list)
    for record in ordered_records:
        geometry = geometries[record.record_id]
        for label in labels:
            unit_key = (record.animal, record.an, label)
            episodes = episode_by_record_label[(record.record_id, label)]
            supported_anchors = sum(episode.status == "supported" for episode in episodes)
            fold = fold_by_unit[unit_key]
            record_losses: dict[str, float | None] = {}
            for model_name in MODEL_NAMES:
                values = [episode_lookup[(record.record_id, label, episode.anchor_index)].losses[model_name]
                          for episode in episodes]
                record_losses[model_name] = (
                    _mean([float(value) for value in values])
                    if fold.common_domain and values and all(value is not None for value in values)
                    else None
                )
            row = RecordLossRow(
                record_id=record.record_id,
                animal=record.animal,
                an=record.an,
                literal_label=label,
                expected_anchors=geometry.anchor_count,
                supported_anchors=supported_anchors,
                record_weight=Fraction(1, len(records_by_unit[unit_key])),
                status="common_domain" if fold.common_domain else (
                    "supported_outside_common_domain" if supported_anchors == geometry.anchor_count else "unsupported"
                ),
                losses=record_losses,
            )
            record_rows.append(row)
            record_losses_by_unit[unit_key].append((record.record_id, record_losses))

    unit_rows: list[UnitLossRow] = []
    for unit_key, unit_records in records_by_unit.items():
        animal, an, label = unit_key
        fold = fold_by_unit[unit_key]
        expected_anchors = sum(geometries[record.record_id].anchor_count for record in unit_records)
        episodes = [
            episode_lookup[(record.record_id, label, episode.anchor_index)]
            for record in unit_records
            for episode in episode_by_record_label[(record.record_id, label)]
        ]
        supported_anchors = sum(episode.status == "supported" for episode in episodes)
        per_record = record_losses_by_unit[unit_key]
        losses = {
            model_name: (
                _mean([float(record_loss[model_name]) for _, record_loss in per_record])
                if fold.common_domain and per_record and all(record_loss[model_name] is not None for _, record_loss in per_record)
                else None
            )
            for model_name in MODEL_NAMES
        }
        row = UnitLossRow(
            animal=animal,
            an=an,
            literal_label=label,
            expected_records=len(unit_records),
            expected_anchors=expected_anchors,
            supported_anchors=supported_anchors,
            common_domain=fold.common_domain,
            common_domain_reasons=fold.common_domain_reasons,
            losses=losses,
            paired_deltas=_delta(losses),
        )
        unit_rows.append(row)

    stratum_rows: list[StratumSummary] = []
    unit_by_key = {
        (row.animal, row.an, row.literal_label): row
        for row in unit_rows
    }
    for stratum_key, unit_keys in records_by_stratum.items():
        an, label = stratum_key
        stratum_units = [unit_by_key[unit_key] for unit_key in unit_keys]
        defined = [row for row in stratum_units if row.common_domain]
        losses = {
            model_name: (
                _mean([float(row.losses[model_name]) for row in defined])
                if defined else None
            )
            for model_name in MODEL_NAMES
        }
        delta_summaries = {
            delta_name: _summarize_deltas(
                [float(row.paired_deltas[delta_name]) for row in defined]
            )
            for delta_name in DELTA_NAMES
        }
        common_unit_keys = {
            (row.animal, row.an, row.literal_label)
            for row in defined
        }
        common_episodes = [
            episode
            for episode in episode_rows
            if (episode.animal, episode.an, episode.literal_label) in common_unit_keys
        ]
        if not common_episodes:
            psi_F_range = None
            psi_F_target_weighted_population_variance = None
            exact_constant_psi_F = None
        else:
            if any(
                episode.psi_F is None
                or episode.response_signature is None
                or episode.target_weight_exact is None
                for episode in common_episodes
            ):
                raise RuntimeError("common stratum episode lacks a supported response or exact weight")
            exact_episode_weights = tuple(
                Fraction(1, len(defined)) * episode.target_weight_exact
                for episode in common_episodes
            )
            float_episode_weights = np.fromiter(
                (float(weight) for weight in exact_episode_weights),
                dtype=np.float64,
            )
            psi_f_values = np.fromiter(
                (float(episode.psi_F) for episode in common_episodes),
                dtype=np.float64,
            )
            total_weight = float(np.sum(float_episode_weights, dtype=np.float64))
            weighted_mean = float(np.dot(float_episode_weights, psi_f_values) / total_weight)
            psi_F_target_weighted_population_variance = float(
                np.dot(float_episode_weights, np.square(psi_f_values - weighted_mean))
                / total_weight
            )
            psi_F_range = (float(np.min(psi_f_values)), float(np.max(psi_f_values)))
            response_signatures = tuple(
                episode.response_signature for episode in common_episodes
            )
            exact_constant_psi_F = all(
                signature == response_signatures[0]
                for signature in response_signatures[1:]
            )
        stratum_rows.append(
            StratumSummary(
                an=an,
                literal_label=label,
                expected_units=len(stratum_units),
                defined_units=len(defined),
                unsupported_units=len(stratum_units) - len(defined),
                coverage=len(defined) / len(stratum_units),
                psi_F_range=psi_F_range,
                psi_F_target_weighted_population_variance=(
                    psi_F_target_weighted_population_variance
                ),
                exact_constant_psi_F=exact_constant_psi_F,
                losses=losses,
                paired_deltas=delta_summaries,
            )
        )

    return ReferencePipelineResult(
        block_rows=tuple(block_rows),
        episode_rows=episode_rows,
        source_fold_rows=tuple(fold_rows),
        record_rows=tuple(record_rows),
        unit_rows=tuple(unit_rows),
        stratum_rows=tuple(stratum_rows),
    )
