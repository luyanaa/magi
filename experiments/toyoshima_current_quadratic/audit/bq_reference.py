"""Independent BQ math primitives; no producer or historical scorer imports."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping, Sequence

import numpy as np

EPS64 = float(np.finfo(np.float64).eps)
SIGN_ORDER = (-1, 0, 1)


class ReferenceError(RuntimeError):
    """The frozen inputs or declared BQ basis are internally inconsistent."""


def as_fraction(value: object) -> Fraction:
    if not isinstance(value, str) or "/" not in value:
        raise ReferenceError(f"expected an exact Fraction string, got {value!r}")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ReferenceError(f"invalid exact Fraction string {value!r}") from exc


@dataclass(frozen=True)
class RestoredState:
    status: str
    psi: float | None
    sign: int | None
    u_tilde: Fraction | None
    s2: Fraction | None


def restore_state(block: Mapping[str, object]) -> RestoredState:
    status = str(block.get("status"))
    if status != "supported":
        return RestoredState(status, None, None, None, None)
    u_tilde = as_fraction(block.get("U_tilde_exact"))
    s2 = as_fraction(block.get("s2_exact"))
    if s2 <= 0:
        raise ReferenceError("supported block must have positive exact s2")
    expected_sign = 1 if u_tilde > 0 else (-1 if u_tilde < 0 else 0)
    stored_sign = block.get("sign")
    if isinstance(stored_sign, bool) or not isinstance(stored_sign, int) or stored_sign != expected_sign:
        raise ReferenceError("stored sign disagrees with exact U_tilde sign")
    stored_psi = block.get("psi")
    if isinstance(stored_psi, bool) or not isinstance(stored_psi, (int, float)):
        raise ReferenceError("supported block must retain a binary64 psi")
    psi = float(stored_psi)
    restored_psi = float(u_tilde) / math.sqrt(float(s2))
    if not math.isfinite(psi) or not math.isfinite(restored_psi) or psi != restored_psi:
        raise ReferenceError("stored binary64 psi disagrees with exact Fraction restoration")
    return RestoredState(status, psi, expected_sign, u_tilde, s2)


def bq_column_names(source_signs: Sequence[int]) -> tuple[str, ...]:
    categories = tuple(sorted(set(int(value) for value in source_signs)))
    if not categories or any(value not in SIGN_ORDER for value in categories):
        raise ReferenceError("BQ requires at least one observed sign in {-1, 0, +1}")
    return tuple(f"onehot_s_C={value:+d}" for value in categories) + ("psi_C", "psi_C_squared")


def bq_design_row(sign: int, stored_psi_c: float, source_signs: Sequence[int]) -> np.ndarray:
    categories = tuple(sorted(set(int(value) for value in source_signs)))
    if not categories or any(value not in SIGN_ORDER for value in categories):
        raise ReferenceError("BQ requires at least one observed sign in {-1, 0, +1}")
    if sign not in categories:
        raise ReferenceError(f"target sign {sign} is absent from source categories")
    c = np.float64(stored_psi_c)
    row = [float(sign == category) for category in categories]
    row.extend((float(c), float(c * c)))
    return np.asarray(row, dtype=np.float64)


@dataclass(frozen=True)
class QRFit:
    status: str
    n_rows: int
    p_columns: int
    rank: int | None
    nominal_df: int | None
    tau: float | None
    sigma_max: float | None
    column_names: tuple[str, ...]
    column_norms: tuple[float | None, ...]
    singular_values: tuple[float, ...]
    beta: tuple[float, ...] | None
    _r: np.ndarray | None = None


def fit_weighted_qr(
    x_rows: Sequence[Sequence[float]],
    y_values: Sequence[float],
    exact_weights: Sequence[Fraction],
    column_names: Sequence[str],
) -> QRFit:
    names = tuple(str(name) for name in column_names)
    n, p = len(x_rows), len(names)
    if len(y_values) != n or len(exact_weights) != n:
        raise ReferenceError("weighted fit inputs must have equal row counts")
    if n == 0 or p == 0:
        return QRFit("no_source_rows_or_columns", n, p, None, None, None, None, names, (), (), None)
    x = np.asarray(x_rows, dtype=np.float64)
    y = np.asarray(y_values, dtype=np.float64)
    weights = np.asarray([float(value) for value in exact_weights], dtype=np.float64)
    if x.shape != (n, p):
        raise ReferenceError("design shape does not match declared columns")
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(weights).all()) or np.any(weights <= 0.0):
        return QRFit("nonfinite_or_nonpositive_source_input", n, p, None, None, None, None, names, (), (), None)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        norms_array = np.sqrt(np.sum(weights[:, None] * x * x, axis=0, dtype=np.float64))
    norms = tuple(float(value) if math.isfinite(float(value)) else None for value in norms_array)
    if not np.isfinite(norms_array).all():
        return QRFit("nonfinite_source_norm", n, p, None, None, None, None, names, norms, (), None)
    zero_norm = norms_array == 0.0
    scaled = np.zeros_like(x)
    positive_norm = ~zero_norm
    scaled[:, positive_norm] = x[:, positive_norm] / norms_array[positive_norm]
    sqrt_weights = np.sqrt(weights)
    design = scaled * sqrt_weights[:, None]
    response = y * sqrt_weights
    try:
        singular = np.linalg.svd(design, compute_uv=False)
    except np.linalg.LinAlgError:
        return QRFit("svd_failure", n, p, None, None, None, None, names, norms, (), None)
    sigma_max = float(singular[0]) if singular.size else 0.0
    tau = float(EPS64 * max(n, p) * sigma_max)
    rank = int(np.count_nonzero(singular > tau))
    singular_values = tuple(float(value) for value in singular)
    nominal_df = n - rank
    if np.any(zero_norm):
        return QRFit("source_zero_norm", n, p, rank, nominal_df, tau, sigma_max, names, norms, singular_values, None)
    if rank != p:
        return QRFit("rank_deficient", n, p, rank, nominal_df, tau, sigma_max, names, norms, singular_values, None)
    try:
        q, r = np.linalg.qr(design, mode="reduced")
        beta_scaled = np.linalg.solve(r, q.T @ response)
    except np.linalg.LinAlgError:
        return QRFit("qr_failure", n, p, rank, nominal_df, tau, sigma_max, names, norms, singular_values, None)
    beta_array = beta_scaled / norms_array
    if not np.isfinite(beta_array).all() or not np.isfinite(beta_scaled).all():
        return QRFit("nonfinite_coefficients", n, p, rank, nominal_df, tau, sigma_max, names, norms, singular_values, None)
    return QRFit("full_rank", n, p, rank, nominal_df, tau, sigma_max, names, norms, singular_values, tuple(float(value) for value in beta_array), r)


@dataclass(frozen=True)
class PredictionDiagnostic:
    prediction: float | None
    prediction_status: str
    leverage: float | None
    leverage_status: str


def predict_and_diagnose(fit: QRFit, x_row: Sequence[float]) -> PredictionDiagnostic:
    row = np.asarray(x_row, dtype=np.float64)
    if row.shape != (fit.p_columns,) or not np.isfinite(row).all():
        return PredictionDiagnostic(None, "invalid_target_design", None, "invalid_target_design")
    if fit.status != "full_rank" or fit.beta is None:
        return PredictionDiagnostic(None, fit.status, None, "undefined_source_fit")
    with np.errstate(over="ignore", invalid="ignore"):
        prediction_value = float(row @ np.asarray(fit.beta, dtype=np.float64))
    prediction = prediction_value if math.isfinite(prediction_value) else None
    prediction_status = "supported" if prediction is not None else "nonfinite_prediction"
    if fit._r is None or any(value is None for value in fit.column_norms):
        return PredictionDiagnostic(prediction, prediction_status, None, "missing_qr_diagnostic")
    scaled_row = row / np.asarray(fit.column_norms, dtype=np.float64)
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            whitened = np.linalg.solve(fit._r.T, scaled_row)
            leverage_value = float(whitened @ whitened)
    except np.linalg.LinAlgError:
        return PredictionDiagnostic(prediction, prediction_status, None, "leverage_solve_failure")
    if not math.isfinite(leverage_value):
        return PredictionDiagnostic(prediction, prediction_status, None, "nonfinite_leverage")
    return PredictionDiagnostic(prediction, prediction_status, leverage_value, "supported")


def nested_source_weights(
    eligible_records_by_donor: Mapping[str, Sequence[tuple[str, int]]],
) -> tuple[tuple[str, str, int, Fraction], ...]:
    """Return exact donor/record/anchor weights after eligibility is already fixed."""
    donors = tuple(sorted((str(donor) for donor in eligible_records_by_donor), key=int))
    donor_count = len(donors)
    if donor_count == 0:
        return ()
    if len(set(donors)) != len(donors):
        raise ReferenceError("duplicate eligible donor identity")
    slots: list[tuple[str, str, int, Fraction]] = []
    for donor in donors:
        records = tuple((str(record), int(anchor_count)) for record, anchor_count in eligible_records_by_donor[donor])
        if not records or len({record for record, _ in records}) != len(records):
            raise ReferenceError(f"invalid expected records for donor {donor}")
        for record, anchor_count in records:
            if anchor_count <= 0:
                raise ReferenceError(f"record {record} must have positive expected anchor count")
            weight = Fraction(1, donor_count * len(records) * anchor_count)
            slots.extend((donor, record, anchor, weight) for anchor in range(anchor_count))
    return tuple(slots)
def common_domain(
    old_scored_ids: Sequence[str],
    fits_by_unit: Mapping[str, QRFit],
    canonical_predictions_by_unit: Mapping[str, Sequence[float | None]],
) -> tuple[str, ...]:
    """Intersect the frozen old score domain with BQ full-rank finite predictions."""
    kept = []
    for identifier in old_scored_ids:
        fit = fits_by_unit.get(identifier)
        predictions = canonical_predictions_by_unit.get(identifier)
        if fit is None or fit.status != "full_rank" or not predictions:
            continue
        if all(value is not None and math.isfinite(float(value)) for value in predictions):
            kept.append(str(identifier))
    return tuple(sorted(kept))
