"""Pure exact-state and balanced-WLS primitives for the frozen study."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

LITERAL_NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
BLOCK_NAMES = ("P", "H", "C", "F")
MODEL_NAMES = ("B0", "B1", "B2", "B3")
_MODEL_CONTEXTS = {"B0": (), "B1": ("psi_C",), "B2": ("psi_C", "psi_P"), "B3": ("psi_C", "psi_P", "psi_H")}


@dataclass(frozen=True)
class ExactBlockState:
    status: str
    u_tilde: Fraction | None
    s2: Fraction | None
    psi: float | None
    sign: int | None
    cycle_means: tuple[Fraction, ...] | None
    cycle_centers: tuple[Fraction, ...]
    coefficients: tuple[Fraction, ...]
    finite_counts: tuple[int, ...]
    frame_count: int

    @property
    def exact_constant_pair(self) -> tuple[int, Fraction] | None:
        if self.status != "supported" or self.u_tilde is None or self.s2 is None or self.s2 <= 0 or self.sign is None:
            return None
        return self.sign, self.u_tilde * self.u_tilde / self.s2


@dataclass(frozen=True)
class WLSFit:
    status: str
    n_rows: int
    n_columns: int
    rank: int | None
    nominal_df: int | None
    tau: float | None
    sigma_max: float | None
    column_names: tuple[str, ...]
    column_norms: tuple[float | None, ...]
    singular_values: tuple[float, ...]
    beta: tuple[float, ...] | None
    _vt: np.ndarray | None = None
    _singular: np.ndarray | None = None
    _beta_scaled: tuple[float, ...] | None = None

def fraction_text(value: Fraction | None) -> str | None:
    if value is None:
        return None
    return f"{value.numerator}/{value.denominator}"


def exact_sign(value: Fraction) -> int:
    return 1 if value > 0 else (-1 if value < 0 else 0)


def cycle_boundary(first_frame: float, half_period_frames: float, k: int) -> int:
    """Use the pinned binary64 expression and Python floor convention."""
    return math.floor(float(first_frame) + 2 * int(k) * float(half_period_frames))


def cycle_center(bounds: tuple[int, int] | Sequence[int]) -> Fraction:
    lower, upper = int(bounds[0]), int(bounds[1])
    if upper <= lower:
        raise ValueError("cycle must have nonempty half-open frame support")
    return Fraction(lower + upper - 1, 2)


def contrast_coefficients(cycle_bounds: Sequence[Sequence[int]]) -> tuple[Fraction, Fraction, Fraction]:
    if len(cycle_bounds) != 3:
        raise ValueError("the frozen state map requires exactly three cycles")
    c1, c2, c3 = (cycle_center(bounds) for bounds in cycle_bounds)
    return c3 - c2, c1 - c3, c2 - c1


def exact_cycle_mean(values: Iterable[Any]) -> Fraction:
    total = Fraction(0)
    count = 0
    for value in values:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("cycle mean requires every stored value to be finite")
        total += Fraction.from_float(number)
        count += 1
    if count == 0:
        raise ValueError("cycle mean requires nonempty frame support")
    return total / count


def _exact_affine_residual_rms2(values: Sequence[Any], first_frame: int) -> Fraction:
    n = len(values)
    if n == 0:
        raise ValueError("local scale requires nonempty frame support")
    exact_values: list[Fraction] = []
    sum_y = Fraction(0)
    sum_xy = Fraction(0)
    for offset, value in enumerate(values):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("local scale requires every stored value to be finite")
        y = Fraction.from_float(number)
        t = first_frame + offset
        exact_values.append(y)
        sum_y += y
        sum_xy += t * y
    sum_x = n * first_frame + n * (n - 1) // 2
    sum_x2 = sum((first_frame + offset) ** 2 for offset in range(n))
    denominator = n * sum_x2 - sum_x * sum_x
    if denominator == 0:
        # For a single frame the affine fit is exact but there is no identifiable slope.
        # Canonical three-cycle windows are longer; reject malformed synthetic geometry.
        raise ValueError("local affine trend needs at least two distinct frame indices")
    slope = (n * sum_xy - sum_x * sum_y) / denominator
    intercept = (sum_y - slope * sum_x) / n
    residual_ss = sum((y - intercept - slope * (first_frame + offset)) ** 2 for offset, y in enumerate(exact_values))
    return residual_ss / n


def block_state(series: Sequence[Any], cycle_bounds: Sequence[Sequence[int]]) -> ExactBlockState:
    """Compute exact contrast and exact local affine-residual RMS² for one block."""
    if len(cycle_bounds) != 3:
        raise ValueError("the frozen state map requires exactly three cycle bounds")
    bounds = tuple((int(pair[0]), int(pair[1])) for pair in cycle_bounds)
    if any(upper <= lower for lower, upper in bounds):
        raise ValueError("cycle must have nonempty half-open frame support")
    if any(bounds[i][1] != bounds[i + 1][0] for i in range(2)):
        raise ValueError("three cycle bounds must be contiguous")
    first, last = bounds[0][0], bounds[-1][1]
    if first < 0 or last > len(series):
        raise ValueError("cycle bounds fall outside the supplied series")
    centers = tuple(cycle_center(pair) for pair in bounds)
    coeffs = contrast_coefficients(bounds)
    nframes = last - first
    finite_counts: list[int] = []
    all_finite = True
    for lower, upper in bounds:
        count = 0
        for idx in range(lower, upper):
            if math.isfinite(float(series[idx])):
                count += 1
        finite_counts.append(count)
        all_finite = all_finite and count == upper - lower
    if not all_finite:
        return ExactBlockState("nonfinite_frame", None, None, None, None, None, centers, coeffs, tuple(finite_counts), nframes)
    means = tuple(exact_cycle_mean(series[lower:upper]) for lower, upper in bounds)
    denominator = sum(abs(value) for value in coeffs)
    if denominator == 0:
        return ExactBlockState("invalid_geometry", None, None, None, None, means, centers, coeffs, tuple(finite_counts), nframes)
    u_tilde = sum(coeff * mean for coeff, mean in zip(coeffs, means)) / denominator
    s2 = _exact_affine_residual_rms2(series[first:last], first)
    sign = exact_sign(u_tilde)
    if s2 == 0:
        return ExactBlockState("zero_scale", u_tilde, s2, None, sign, means, centers, coeffs, tuple(finite_counts), nframes)
    psi = float(u_tilde) / math.sqrt(float(s2))
    if not math.isfinite(psi):
        return ExactBlockState("nonfinite_state_conversion", u_tilde, s2, None, sign, means, centers, coeffs, tuple(finite_counts), nframes)
    return ExactBlockState("supported", u_tilde, s2, psi, sign, means, centers, coeffs, tuple(finite_counts), nframes)




def holdout_record_ids(records: Sequence[Mapping[str, Any]], target_animal: str) -> tuple[str, ...]:
    """Return every target animal record, independent of its AN value."""
    return tuple(str(row["sample_id"]) for row in records if str(row["animal"]) == str(target_animal))


def hierarchical_source_weights(
    episodes: Sequence[Mapping[str, Any]],
    eligible_animals: Sequence[str],
    expected_records_by_animal: Mapping[str, Sequence[str]],
    anchor_counts_by_record: Mapping[str, int],
) -> tuple[Fraction, ...]:
    donors = tuple(sorted({str(value) for value in eligible_animals}))
    if not donors:
        return tuple()
    donor_set = set(donors)
    weights: list[Fraction] = []
    for episode in episodes:
        animal = str(episode["animal"])
        record = str(episode["record_id"])
        if animal not in donor_set:
            raise ValueError("source episode animal is not eligible")
        records = tuple(str(value) for value in expected_records_by_animal[animal])
        anchors = int(anchor_counts_by_record[record])
        if record not in records or not anchors:
            raise ValueError("source episode is outside its expected repeat/anchor set")
        weights.append(Fraction(1, len(donors) * len(records) * anchors))
    if sum(weights, Fraction(0)) != 1:
        raise ValueError("complete source episodes must carry exactly unit total weight")
    return tuple(weights)


def hierarchical_target_weights(
    episodes: Sequence[Mapping[str, Any]],
    expected_record_ids: Sequence[str],
    anchor_counts_by_record: Mapping[str, int],
) -> tuple[Fraction, ...]:
    records = tuple(str(value) for value in expected_record_ids)
    if not records:
        return tuple()
    weights: list[Fraction] = []
    for episode in episodes:
        record = str(episode["record_id"])
        anchors = int(anchor_counts_by_record[record])
        if record not in records or not anchors:
            raise ValueError("target episode is outside its expected repeat/anchor set")
        weights.append(Fraction(1, len(records) * anchors))
    return tuple(weights)


def model_columns(model: str, categories: Sequence[int]) -> tuple[str, ...]:
    if model not in _MODEL_CONTEXTS:
        raise ValueError(f"unknown model {model!r}")
    return tuple(f"onehot_s_C={int(category):+d}" for category in categories) + _MODEL_CONTEXTS[model]


def predictor_row(
    model: str,
    sign: int,
    psi_c: float,
    psi_p: float,
    psi_h: float,
    categories: Sequence[int],
) -> tuple[tuple[float, ...] | None, tuple[str, ...], str]:
    if model not in _MODEL_CONTEXTS:
        raise ValueError(f"unknown model {model!r}")
    category_values = tuple(int(value) for value in categories)
    if int(sign) not in category_values:
        return None, model_columns(model, category_values), "undefined_source_sign_category"
    scalars = {"psi_C": float(psi_c), "psi_P": float(psi_p), "psi_H": float(psi_h)}
    columns = model_columns(model, category_values)
    values = tuple(1.0 if int(sign) == category else 0.0 for category in category_values)
    values += tuple(scalars[name] for name in _MODEL_CONTEXTS[model])
    if not all(math.isfinite(value) for value in values):
        return None, columns, "nonfinite_predictor"
    return values, columns, "supported"


def fit_weighted_ols(
    x_rows: Sequence[Sequence[float]],
    y_values: Sequence[float],
    exact_weights: Sequence[Fraction],
    column_names: Sequence[str],
) -> WLSFit:
    """Balanced float64 WLS, source-only positive column L2 scaling, full rank only."""
    names = tuple(str(value) for value in column_names)
    n = len(x_rows)
    p = len(names)
    if len(y_values) != n or len(exact_weights) != n:
        raise ValueError("WLS inputs must have equal row counts")
    if n == 0 or p == 0:
        return WLSFit("no_source_rows_or_columns", n, p, None, None, None, None, names, tuple(), tuple(), None)
    x = np.asarray(x_rows, dtype=np.float64)
    y = np.asarray(y_values, dtype=np.float64)
    if x.shape != (n, p):
        raise ValueError("WLS design shape does not match rows and declared columns")
    weights = np.asarray([float(value) for value in exact_weights], dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
        return WLSFit("nonfinite_or_nonpositive_source_input", n, p, None, None, None, None, names, tuple(), tuple(), None)
    weighted_square = np.sum(weights[:, None] * x * x, axis=0, dtype=np.float64)
    norms_array = np.sqrt(weighted_square)
    norms = tuple(float(value) if math.isfinite(float(value)) else None for value in norms_array)
    if not np.isfinite(norms_array).all():
        return WLSFit("nonfinite_source_norm", n, p, None, None, None, None, names, norms, tuple(), None)
    zero_norm = norms_array == 0.0
    scaled = np.zeros_like(x)
    positive_norm = ~zero_norm
    scaled[:, positive_norm] = x[:, positive_norm] / norms_array[positive_norm]
    sqrt_weights = np.sqrt(weights)
    design = scaled * sqrt_weights[:, None]
    response = y * sqrt_weights
    try:
        u, singular, vt = np.linalg.svd(design, full_matrices=False)
    except np.linalg.LinAlgError:
        return WLSFit("svd_failure", n, p, None, None, None, None, names, norms, tuple(), None)
    sigma_max = float(singular[0]) if singular.size else 0.0
    tau = float(np.finfo(np.float64).eps * max(n, p) * sigma_max)
    rank = int(np.count_nonzero(singular > tau))
    singular_tuple = tuple(float(value) for value in singular)
    if np.any(zero_norm):
        return WLSFit("source_zero_norm", n, p, rank, n - rank, tau, sigma_max, names, norms, singular_tuple, None, vt, singular)
    if rank != p:
        return WLSFit("rank_deficient", n, p, rank, n - rank, tau, sigma_max, names, norms, singular_tuple, None, vt, singular)
    # This SVD solve is only reached after every declared column passed the frozen rank test.
    beta_scaled_array = vt.T @ ((u.T @ response) / singular)
    beta_array = beta_scaled_array / norms_array
    if not np.isfinite(beta_array).all() or not np.isfinite(beta_scaled_array).all():
        return WLSFit("nonfinite_coefficients", n, p, rank, n - rank, tau, sigma_max, names, norms, singular_tuple, None, vt, singular)
    return WLSFit("full_rank", n, p, rank, n - rank, tau, sigma_max, names, norms, singular_tuple, tuple(float(value) for value in beta_array), vt, singular, tuple(float(value) for value in beta_scaled_array))


def predict_and_leverage(fit: WLSFit, x_row: Sequence[float]) -> tuple[float | None, float | None, str]:
    if fit.status != "full_rank" or fit.beta is None or fit._beta_scaled is None or fit._vt is None or fit._singular is None:
        return None, None, fit.status
    row = np.asarray(x_row, dtype=np.float64)
    norms = np.asarray(fit.column_norms, dtype=np.float64)
    if row.shape != (fit.n_columns,) or not np.isfinite(row).all() or norms.shape != row.shape or np.any(norms <= 0):
        return None, None, "invalid_target_design"
    scaled = row / norms
    beta_scaled = np.asarray(fit._beta_scaled, dtype=np.float64)
    prediction = float(scaled @ beta_scaled)
    projections = fit._vt @ scaled
    leverage = float(np.sum((projections / fit._singular) ** 2, dtype=np.float64))
    if not math.isfinite(prediction) or not math.isfinite(leverage):
        return None, None, "nonfinite_prediction_or_leverage"
    return prediction, leverage, "supported"


def exact_constant_flag(exact_pairs: Sequence[tuple[int, Fraction] | None]) -> bool | None:
    if not exact_pairs or any(value is None for value in exact_pairs):
        return None
    first = exact_pairs[0]
    return all(value == first for value in exact_pairs[1:])


def aggregate_unit_losses(
    expected_record_ids: Sequence[str],
    expected_anchor_ids_by_record: Mapping[str, Sequence[str]],
    episode_losses: Mapping[tuple[str, str], Mapping[str, float] | None],
) -> dict[str, Any]:
    """Average anchors within each expected record, then records equally; require completeness."""
    records = tuple(str(value) for value in expected_record_ids)
    if not records:
        return {"status": "incomplete_expected_records", "losses": None, "reason": "no_expected_records"}
    record_losses: list[dict[str, float]] = []
    for record in records:
        anchors = tuple(str(value) for value in expected_anchor_ids_by_record.get(record, ()))
        if not anchors:
            return {"status": "incomplete_expected_anchors", "losses": None, "reason": f"no_expected_anchors:{record}"}
        model_totals = {model: 0.0 for model in MODEL_NAMES}
        for anchor in anchors:
            row = episode_losses.get((record, anchor))
            if row is None or any(model not in row or not math.isfinite(float(row[model])) for model in MODEL_NAMES):
                return {"status": "incomplete_expected_anchors", "losses": None, "reason": f"missing_or_undefined_episode:{record}:{anchor}"}
            for model in MODEL_NAMES:
                model_totals[model] += float(row[model]) / len(anchors)
        record_losses.append(model_totals)
    losses = {model: sum(row[model] for row in record_losses) / len(record_losses) for model in MODEL_NAMES}
    return {"status": "complete", "losses": losses, "record_losses": record_losses}
def aggregate_target_unit_losses(
    expected_record_ids: Sequence[str],
    expected_anchor_ids_by_record: Mapping[str, Sequence[str]],
    episode_losses: Mapping[tuple[str, str], Mapping[str, float] | None],
    exact_weights: Sequence[Fraction],
) -> dict[str, Any]:
    """Use the frozen exact anchor→record→unit weights for target MSE and retain record means."""
    nested = aggregate_unit_losses(expected_record_ids, expected_anchor_ids_by_record, episode_losses)
    if nested["status"] != "complete":
        return nested
    records = tuple(str(value) for value in expected_record_ids)
    episode_keys = tuple((record, str(anchor)) for record in records for anchor in expected_anchor_ids_by_record[record])
    weights = tuple(exact_weights)
    if any(not isinstance(weight, Fraction) for weight in weights):
        raise ValueError("target episode weights must be exact Fractions")
    if len(set(episode_keys)) != len(episode_keys) or set(episode_losses) != set(episode_keys) or len(weights) != len(episode_keys):
        raise ValueError("target episode losses and exact weights must match the complete expected membership")
    expected_weights = tuple(Fraction(1, len(records) * len(expected_anchor_ids_by_record[record])) for record, _ in episode_keys)
    if weights != expected_weights or sum(weights, Fraction(0)) != 1:
        raise ValueError("target exact weights must implement equal record then equal anchor weighting")
    weights_float = tuple(float(weight) for weight in weights)
    losses = {
        model: float(sum(weight * float(episode_losses[key][model]) for key, weight in zip(episode_keys, weights_float)))
        for model in MODEL_NAMES
    }
    return {"status": "complete", "losses": losses, "record_losses": nested["record_losses"]}




def unit_deltas(losses: Mapping[str, float]) -> dict[str, float]:
    return {"delta_C": float(losses["B1"]) - float(losses["B0"]), "delta_P": float(losses["B2"]) - float(losses["B1"]), "delta_H": float(losses["B3"]) - float(losses["B2"])}


def summarize_stratum(
    unit_rows: Sequence[Mapping[str, Any]],
    target_episodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize the common complete-estimable unit set; descriptive flags never gate it."""
    complete = [row for row in unit_rows if row.get("status") == "scored" and isinstance(row.get("losses"), Mapping)]
    expected = len(unit_rows)
    if not complete:
        return {
            "status": "empty_common_domain",
            "expected_units": expected,
            "complete_estimable_units": 0,
            "primary_mean_delta": None,
            "delta_median": None,
            "delta_range": None,
            "delta_sign_counts": None,
            "psi_F_range": None,
            "psi_F_weighted_population_variance": None,
            "exact_constant_psi_F": None,
        }
    delta_values = {name: [] for name in ("delta_C", "delta_P", "delta_H")}
    for row in complete:
        deltas = row.get("deltas") or unit_deltas(row["losses"])
        for name in delta_values:
            delta_values[name].append(float(deltas[name]))
    primary: dict[str, float] = {}
    medians: dict[str, float] = {}
    ranges: dict[str, dict[str, float]] = {}
    counts: dict[str, dict[str, int]] = {}
    for name, values in delta_values.items():
        primary[name] = float(sum(values) / len(values))
        medians[name] = float(np.median(np.asarray(values, dtype=np.float64)))
        ranges[name] = {"min": float(min(values)), "max": float(max(values))}
        counts[name] = {
            "negative": sum(value < 0 for value in values),
            "zero": sum(value == 0 for value in values),
            "positive": sum(value > 0 for value in values),
        }
    selected_ids = {str(row["target_unit_id"]) for row in complete}
    selected_episodes = [row for row in target_episodes if str(row.get("target_unit_id")) in selected_ids]
    if len(selected_episodes) == 0:
        raise ValueError("complete target units must have target episode diagnostics")
    if any(row.get("psi_F") is None or row.get("exact_pair") is None or not isinstance(row.get("weight"), Fraction) for row in selected_episodes):
        raise ValueError("complete target episodes must retain exact target values and weights")
    unit_weight_sums: dict[str, Fraction] = {}
    for row in selected_episodes:
        unit = str(row["target_unit_id"])
        unit_weight_sums[unit] = unit_weight_sums.get(unit, Fraction(0)) + row["weight"]
    if set(unit_weight_sums) != selected_ids or any(weight != 1 for weight in unit_weight_sums.values()):
        raise ValueError("each complete target unit must contribute exact unit target weight")
    usable = selected_episodes
    psi_values = np.asarray([float(row["psi_F"]) for row in usable], dtype=np.float64)
    if not np.isfinite(psi_values).all():
        raise ValueError("target psi_F diagnostics must be finite")
    n_units = len(unit_weight_sums)
    raw_weights = [row["weight"] for row in usable]
    weights = np.asarray([float(weight) / n_units for weight in raw_weights], dtype=np.float64)
    total_weight = float(np.sum(weights, dtype=np.float64))
    mean = float(np.sum(weights * psi_values, dtype=np.float64) / total_weight)
    psi_variance = float(np.sum(weights * (psi_values - mean) ** 2, dtype=np.float64) / total_weight)
    psi_range = {"min": float(np.min(psi_values)), "max": float(np.max(psi_values))}
    constant = exact_constant_flag([row["exact_pair"] for row in usable])
    return {
        "status": "complete_domain",
        "expected_units": expected,
        "complete_estimable_units": len(complete),
        "primary_mean_delta": primary,
        "delta_median": medians,
        "delta_range": ranges,
        "delta_sign_counts": counts,
        "psi_F_range": psi_range,
        "psi_F_weighted_population_variance": psi_variance,
        "exact_constant_psi_F": constant,
    }
