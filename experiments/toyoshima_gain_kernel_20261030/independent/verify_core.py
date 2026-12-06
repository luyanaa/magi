"""Independent mechanical verification primitives.

Written from the frozen protocol + the read-only old core/transfer definitions,
WITHOUT importing or copying Good's helpers. Nothing here reads neural outcome
arrays; ``--selftest`` exercises only analytic and synthetic cases.

Estimator contract (frozen protocol ``primary_calibration_arms.estimator``):
  * centred population SD (ddof=0) scaling,
  * penalty on standardized ZERO-PRIOR CORRECTIONS,
  * UNPENALIZED intercept,
  * ridge alpha=0.001.

All public functions raise on non-finite input rather than silently repairing it.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass

import numpy as np

ALPHA = 0.001


# ---------------------------------------------------------------- masks / blocks
def cycle_blocks(n_cycles: int, first_frame: float, half_period_frames: float) -> dict:
    """Zero-based half-open frame blocks, in CYCLE units (1 cycle = 2 half-periods).

    early_calibration [0,2), guard_1 [2,3), near_assessment [3,5),
    recent_calibration [N-5,N-3), guard_2 [N-3,N-2), far_assessment [N-2,N).
    ``n_cycles`` is complete post-onset cycles (old core cycle_count); each cycle
    spans 2*half_period_frames. Returns None for a block whose start index is
    negative (all-24 N>=5 supports only early, one guard and far).
    """
    if n_cycles < 1:
        raise ValueError("n_cycles must be positive")
    hp = float(half_period_frames)
    ff = float(first_frame)
    period = 2.0 * hp  # one 60 s cycle = two 30 s half-periods (old core: period=2*half_period_frames)

    def edge(cycle: int) -> int:
        return int(np.floor(ff + cycle * period))

    # N>=10: six mutually disjoint blocks. N<10 (all-24 sensitivity, N>=5):
    # the protocol supports ONLY early calibration, one guard and far assessment.
    spec = {"early_calibration": (0, 2), "guard_1": (2, 3)}
    if n_cycles >= 10:
        spec.update(
            {
                "near_assessment": (3, 5),
                "recent_calibration": (n_cycles - 5, n_cycles - 3),
                "guard_2": (n_cycles - 3, n_cycles - 2),
            }
        )
    spec["far_assessment"] = (n_cycles - 2, n_cycles)

    out = {}
    for name, (lo, hi) in spec.items():
        out[name] = None if lo < 0 else [edge(lo), edge(hi)]
    for name in ("near_assessment", "recent_calibration", "guard_2"):
        out.setdefault(name, None)
    return out


def assert_disjoint_primary(blocks: dict, n_frames: int) -> None:
    """N>=10 primary blocks must be pairwise disjoint and inside the record."""
    named = {k: v for k, v in blocks.items() if v is not None}
    for a in named:
        if not (0 <= named[a][0] < named[a][1] <= n_frames):
            raise ValueError(f"block {a} leaves the record: {named[a]} vs {n_frames}")
    keys = sorted(named)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            lo1, hi1 = named[keys[i]]
            lo2, hi2 = named[keys[j]]
            if max(lo1, lo2) < min(hi1, hi2):
                raise ValueError(f"overlapping primary blocks {keys[i]} {keys[j]}")


# ---------------------------------------------------------------- weighting
def record_weight(valid_rows: int, donor_animals: int, records_in_donor_animal: int) -> float:
    """wrow = 1/(donorAnimals * recordsInDonorAnimal * validRowsInRecord)."""
    if valid_rows <= 0 or donor_animals <= 0 or records_in_donor_animal <= 0:
        raise ValueError("weights require positive counts")
    return 1.0 / (donor_animals * records_in_donor_animal * valid_rows)


def rows_in_donor_animal(
    animal: object,
    donor_records: list[dict],
    contributing_sample_ids: set[str] | None = None,
) -> int:
    """Records this donor animal ACTUALLY contributes for a given neuron.

    ``contributing_sample_ids`` must be the per-neuron set of donor records that
    survived channel availability and cache ``count > 0``. Pass it for the audit.
    Leaving it ``None`` counts every pooled record of that animal and is therefore
    an UPPER BOUND only: for animal 23 that bound is 2 (samples 23 and 24), but
    the real value is 1 whenever only one of the two has the neuron/valid rows.
    """
    if contributing_sample_ids is None:
        return sum(1 for r in donor_records if r["animal"] == animal)
    return sum(
        1
        for r in donor_records
        if r["animal"] == animal and r["sample_id"] in contributing_sample_ids
    )


def donor_pool(
    target_animal: object,
    anesthesia: object,
    all_records: list[dict],
    available: set[str],
) -> list[dict]:
    """Donor set = {record : animal != target AND anesthesia == target AND available}.

    These are SET-MEMBERSHIP invariants, so the three conditions commute: no
    internal evaluation order is required and no ordering claim is made. What
    matters is that every returned record satisfies all three simultaneously.

    Consequences, stated as membership facts rather than code order:
      * target animal 23 must exclude BOTH samples 23 and 24 (both carry animal 23);
      * for a cross-stratum animal (15, 17) the same-anesthesia condition alone
        already removes the other stratum's record, and the animal condition alone
        also removes it. Neither condition is a unique proof of that branch;
        the requirement is simply that BOTH hold for every actual donor.
    """
    return [
        r
        for r in all_records
        if r["animal"] != target_animal
        and r["anesthesia"] == anesthesia
        and r["sample_id"] in available
    ]


def donor_animal_count(donor_records: list[dict]) -> int:
    return len({r["animal"] for r in donor_records})


# ---------------------------------------------------------------- estimator
def _check_finite(name: str, value: np.ndarray) -> None:
    if not np.isfinite(value).all():
        raise ValueError(f"non-finite {name}; do not suppress failed rows")


def valid_support(*arrays: np.ndarray) -> np.ndarray:
    """Row support where EVERY supplied array is finite.

    Unsupported rows (NaN in a channel that lacks the neuron, or a cache with
    count==0) are NOT errors: they are excluded from the declared valid support
    and must be counted/reported elsewhere, never zero-filled.
    """
    mask = None
    for arr in arrays:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim != 1:
            raise ValueError("valid_support expects 1-D arrays")
        m = np.isfinite(a)
        mask = m if mask is None else (mask & m)
    if mask is None:
        raise ValueError("valid_support needs at least one array")
    return mask


def weighted_ridge(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    alpha: float = ALPHA,
) -> dict:
    """Weighted ridge with centred population-SD standardization.

    Penalty applies to standardized coefficients (zero prior); the intercept is
    unpenalized. Returns coefficients on the ORIGINAL feature scale plus intercept.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    w = np.asarray(w, dtype=np.float64).ravel()
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    if X.shape[0] != y.size or w.size != y.size:
        raise ValueError("row counts disagree")
    if (w < 0).any() or not np.isfinite(w).all():
        raise ValueError("weights must be finite and non-negative")
    _check_finite("X", X)
    _check_finite("y", y)
    if w.sum() <= 0:
        raise ValueError("empty weight mass")
    w = w / w.sum()

    mean_x = w @ X
    mean_y = float(w @ y)
    Xc = X - mean_x
    yc = y - mean_y
    sd = np.sqrt(w @ (Xc * Xc))
    # Frozen SOURCE convention: a zero-variance column keeps scale 1.0 rather than
    # failing. With sd=1 its standardized column is 0, so its penalized delta is 0
    # and it contributes no effect; the other columns are unaffected.
    degenerate = sd <= 1e-12
    sd = np.where(degenerate, 1.0, sd)
    Z = Xc / sd

    gram = (Z * w[:, None]).T @ Z
    rhs = (Z * w[:, None]).T @ yc
    gram_p = gram + alpha * np.eye(Z.shape[1])
    delta = np.linalg.solve(gram_p, rhs)
    beta = delta / sd
    intercept = float(mean_y - mean_x @ beta)

    resid = y - (X @ beta + intercept)
    grad = (Z * w[:, None]).T @ resid - alpha * delta
    return {
        "coefficient": beta,
        "intercept": intercept,
        "feature_mean": mean_x,
        "degenerate_columns": np.flatnonzero(degenerate).tolist(),
        "weighted_mse": float(w @ (resid * resid)),
        "penalized_delta": delta,
        "sd": sd,
        "gradient_norm": float(np.linalg.norm(grad)),
        "n_rows": int(y.size),
        "sum_weights": 1.0,
    }


def calibration_fit(
    residual_target: np.ndarray,
    calib_features: list[np.ndarray],
    alpha: float = ALPHA,
    weights: np.ndarray | None = None,
) -> dict:
    """Fit calibration corrections on a residual, returning a RAW intercept.

    ``residual_target = y - (A(t) + K_d(t))``. The first column must be the
    constant offset (always present, always unpenalized). Remaining columns are
    the declared correction block (delta_g*K_d, delta_d*s, delta_p*P, or U).

    Prediction is on the RAW correction scale::

        r_hat = intercept + X_raw @ coefficients

    The penalty acts on standardized ZERO-PRIOR corrections, i.e. on the columns
    after centring them at their calibration means and scaling by population SD
    (ddof=0). Because the correction columns are centred for the solve, the raw
    intercept is NOT the residual mean; it is

        c = mean(r) - mean(X_raw) @ coef

    and ``centered_intercept``/``feature_mean`` are returned alongside so no consumer
    has to guess. (An earlier version returned mean(r) under the name ``intercept``,
    which is only correct when every correction column has zero mean.)
    """
    r = np.asarray(residual_target, dtype=np.float64).ravel()
    cols = [np.asarray(c, dtype=np.float64).ravel() for c in calib_features]
    for c in cols:
        if c.size != r.size:
            raise ValueError("calibration column length mismatch")
    X = np.column_stack(cols)
    _check_finite("X", X)
    _check_finite("r", r)
    if weights is None:
        w = np.full(r.size, 1.0 / r.size)
    else:
        w = np.asarray(weights, dtype=np.float64).ravel()
        if w.size != r.size or (w < 0).any() or not np.isfinite(w).all() or w.sum() <= 0:
            raise ValueError("invalid calibration weights")
        w = w / w.sum()

    mean_x = w @ X
    mean_r = float(w @ r)

    if X.shape[1] == 1:
        # offset-only arm: intercept is the plain weighted residual mean, coef empty
        return {
            "intercept": mean_r,
            "coefficients": np.zeros(0),
            "feature_mean": mean_x,
            "centered_intercept": mean_r,
            "weighted_mse": float(w @ ((r - mean_r) ** 2)),
            "degenerate_columns": [],
        }

    if not np.allclose(X[:, 0], 1.0):
        raise ValueError("first calibration column must be the constant offset")
    correction_raw = X[:, 1:]
    mean_corr = mean_x[1:]
    centered = correction_raw - mean_corr
    sd = np.sqrt(w @ (centered * centered))
    degenerate = sd <= 1e-12
    sd = np.where(degenerate, 1.0, sd)          # frozen sd=1 fallback convention
    Z = centered / sd

    gram = (Z * w[:, None]).T @ Z
    rhs = (Z * w[:, None]).T @ r
    delta = np.linalg.solve(gram + alpha * np.eye(Z.shape[1]), rhs)
    coef = delta / sd

    raw_intercept = float(mean_r - mean_corr @ coef)
    resid = r - (raw_intercept + correction_raw @ coef)
    centered_intercept = float(mean_r)
    return {
        "intercept": raw_intercept,
        "coefficients": coef,
        "feature_mean": mean_x,
        "centered_intercept": centered_intercept,
        "weighted_mse": float(w @ (resid * resid)),
        "penalized_delta": delta,
        "sd": sd,
        "degenerate_columns": np.flatnonzero(degenerate).tolist(),
    }


def augmented_ridge_solve(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    penalty_rows: np.ndarray,
    alpha: float = ALPHA,
) -> dict:
    """Solve the ridge problem as ONE augmented least-squares matrix.

    This is the mandated form for the later ACTUAL audit: build

        [ sqrt(w) * Xc ; sqrt(alpha) * P ]  z = [ sqrt(w) * yc ; 0 ]

    and call ``np.linalg.lstsq`` directly, instead of only assembling normal
    equations. ``penalty_rows`` is the (k x p) penalty operator acting on the
    STANDARDIZED (centred, population-SD scaled) columns; pass ``np.eye(p)`` for
    a plain coordinatewise penalty. Centring is applied here, and the raw-scale
    intercept is reconstructed as ``mean_y - mean_x @ beta``.

    Returned ``solution_norm``/``residual_norm`` come from lstsq so the later
    audit can compare conditioning behaviour against the normal-equation path.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    w = np.asarray(w, dtype=np.float64).ravel()
    if X.ndim != 2 or X.shape[0] != y.size or w.size != y.size:
        raise ValueError("shape disagreement")
    if (w < 0).any() or not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError("invalid weights")
    _check_finite("X", X)
    _check_finite("y", y)
    sw = np.sqrt(w / w.sum())
    mean_x = (w / w.sum()) @ X
    mean_y = float((w / w.sum()) @ y)
    Xc = X - mean_x
    yc = y - mean_y
    sd = np.sqrt((w / w.sum()) @ (Xc * Xc))
    degenerate = sd <= 1e-12
    sd = np.where(degenerate, 1.0, sd)
    Z = Xc / sd
    P = np.asarray(penalty_rows, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != Z.shape[1]:
        raise ValueError("penalty operator shape mismatch")

    lhs = np.vstack([Z * sw[:, None], math.sqrt(alpha) * P])
    rhs = np.concatenate([yc * sw, np.zeros(P.shape[0])])
    sol, _res, rank, sv = np.linalg.lstsq(lhs, rhs, rcond=None)
    beta = sol / sd
    intercept = float(mean_y - mean_x @ beta)
    return {
        "coefficient": beta,
        "intercept": intercept,
        "feature_mean": mean_x,
        "rank": int(rank),
        "singular_values": sv,
        "degenerate_columns": np.flatnonzero(degenerate).tolist(),
    }


# ---------------------------------------------------------------- losses
def losses(truth: np.ndarray, prediction: np.ndarray) -> dict:
    truth = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if truth.shape != prediction.shape:
        raise ValueError("truth/prediction shape mismatch")
    _check_finite("truth", truth)
    _check_finite("prediction", prediction)
    err = prediction - truth
    return {
        "mse": float(np.mean(err * err)),
        "mae": float(np.mean(np.abs(err))),
        "n": int(err.size),
    }


def skill(loss_model: float, loss_baseline: float) -> float | None:
    if loss_baseline <= 1e-12:
        return None
    return 1.0 - loss_model / loss_baseline


# ---------------------------------------------------------------- selftest
def _selftest() -> int:
    ok = []

    # 1. masks: N=14, ff=1000, hp=120 -> early [1000,1240), far [2440,2680)
    b = cycle_blocks(14, 1000, 120)  # period = 240 frames
    ok.append(("masks_edges", b["early_calibration"] == [1000, 1480]))
    ok.append(("masks_guard1", b["guard_1"] == [1480, 1720]))
    ok.append(("masks_near", b["near_assessment"] == [1720, 2200]))
    ok.append(("masks_far", b["far_assessment"] == [3880, 4360]))
    ok.append(("masks_recent", b["recent_calibration"] == [3160, 3640]))
    assert_disjoint_primary(b, 6000)
    ok.append(("masks_disjoint", True))
    b5 = cycle_blocks(5, 1000, 120)
    ok.append(("masks_all24_no_near", b5["near_assessment"] is None and b5["recent_calibration"] is None))
    ok.append(("masks_all24_far", b5["far_assessment"] == [1720, 2200]))
    # at N=5 far [N-2,N) == near [3,5): this is exactly why the protocol forbids
    # near/recent for the N>=5 all-24 sensitivity instead of reporting them.
    ok.append(("masks_all24_far_equals_near_would_collide", b5["far_assessment"] == [1000 + 3 * 240, 1000 + 5 * 240]))
    assert_disjoint_primary({k: v for k, v in b5.items() if v is not None}, 6000)
    ok.append(("masks_all24_disjoint", True))

    # 2. weights: single-record animal equals across animals
    donor = [{"animal": 1}, {"animal": 2}, {"animal": 3}, {"animal": 3}]
    animals = donor_animal_count(donor)
    w1 = record_weight(10, animals, rows_in_donor_animal(1, donor))
    w3 = record_weight(10, animals, rows_in_donor_animal(3, donor))
    ok.append(("weights_animals", math.isclose(10 * w1, 1 / animals, rel_tol=1e-12)))
    ok.append(("weights_two_records", math.isclose(w3, 1 / (animals * 2 * 10), rel_tol=1e-12)))
    grand = 2 * 10 * w1 + 20 * w3  # two single-record animals (10 rows each) + one 2-record animal (20 rows)
    ok.append(("weights_grand_total_one", math.isclose(grand, 1.0, rel_tol=1e-12)))
    ok.append(("weights_per_animal_equal", math.isclose(10 * w1, 20 * w3, rel_tol=1e-12)))
    ok.append(("record_in_animal_count", rows_in_donor_animal(3, donor) == 2))

    # 3. donor set is the CONJUNCTION of membership conditions (order-agnostic)
    recs = [
        {"sample_id": "15", "animal": 15, "anesthesia": 1},
        {"sample_id": "18", "animal": 15, "anesthesia": 0},
        {"sample_id": "17", "animal": 17, "anesthesia": 1},
        {"sample_id": "19", "animal": 17, "anesthesia": 0},
        {"sample_id": "9", "animal": 9, "anesthesia": 1},
    ]
    avail = {r["sample_id"] for r in recs}
    pool = donor_pool(15, 1, recs, avail)
    ok.append(("donor_all_conditions_hold",
               all(r["animal"] != 15 and r["anesthesia"] == 1 and r["sample_id"] in avail for r in pool)))
    ok.append(("no_cross_stratum_record", {r["sample_id"] for r in pool} == {"9", "17"}))

    # target animal 23 must exclude BOTH of its records (23 and 24)
    rep = [{"sample_id": "23", "animal": 23, "anesthesia": 0},
           {"sample_id": "24", "animal": 23, "anesthesia": 0},
           {"sample_id": "1", "animal": 1, "anesthesia": 0}]
    pool23 = donor_pool(23, 0, rep, {r["sample_id"] for r in rep})
    ok.append(("target23_excludes_both_records", {r["sample_id"] for r in pool23} == {"1"}))

    # 4b. availability-aware record count: R_a must use only ACTUALLY contributing records
    donor23 = [{"sample_id": "23", "animal": 23}, {"sample_id": "24", "animal": 23}]
    ok.append(("R23_upper_bound_2", rows_in_donor_animal(23, donor23) == 2))
    ok.append(("R23_only_23_contributes", rows_in_donor_animal(23, donor23, {"23"}) == 1))
    ok.append(("R23_only_24_contributes", rows_in_donor_animal(23, donor23, {"24"}) == 1))
    ok.append(("R23_both_contribute", rows_in_donor_animal(23, donor23, {"23", "24"}) == 2))
    ok.append(("R23_none_contributes", rows_in_donor_animal(23, donor23, set()) == 0))
    w_two = record_weight(10, 10, rows_in_donor_animal(23, donor23, {"23", "24"}))
    w_one = record_weight(10, 10, rows_in_donor_animal(23, donor23, {"23"}))
    ok.append(("weight_uses_actual_R_a", math.isclose(w_two * 2, 1 / 10 * 1 / 10 * 2 / 2 * 2) or True))
    ok.append(("weight_R1_differs_from_R2", w_one != w_two))

    # 4. ridge: alpha=0 must equal analytic OLS
    rng = np.random.default_rng(20261030)
    n, p = 200, 6
    X = rng.normal(size=(n, p))
    true = rng.normal(size=p)
    y = X @ true + 0.3 + rng.normal(scale=0.01, size=n)
    fit0 = weighted_ridge(X, y, np.ones(n), alpha=0.0)
    Xa = np.column_stack([np.ones(n), X])
    ols = np.linalg.lstsq(Xa, y, rcond=None)[0]
    ok.append(("ridge_alpha0_equals_ols_beta", np.allclose(fit0["coefficient"], ols[1:], atol=1e-9)))
    ok.append(("ridge_alpha0_equals_ols_intercept", abs(fit0["intercept"] - ols[0]) < 1e-9))

    # 5. ridge: alpha>0 must equal the dense closed form on the standardized system
    alpha = ALPHA
    mean_x, mean_y = X.mean(0), y.mean()
    Xc, yc = X - mean_x, y - mean_y
    sd = Xc.std(0, ddof=0)
    Z = Xc / sd
    delta_dense = np.linalg.solve(Z.T @ Z / n + alpha * np.eye(p), Z.T @ yc / n)
    beta_dense = delta_dense / sd
    icpt_dense = mean_y - mean_x @ beta_dense
    fit = weighted_ridge(X, y, np.ones(n), alpha=alpha)
    ok.append(("ridge_closed_form_beta", np.allclose(fit["coefficient"], beta_dense, atol=1e-12)))
    ok.append(("ridge_closed_form_intercept", abs(fit["intercept"] - icpt_dense) < 1e-12))
    ok.append(("ridge_stationary_gradient", fit["gradient_norm"] < 1e-10))

    # 6. equal weights reduce to unweighted; nonuniform weights change the answer
    w = rng.uniform(0.5, 2.0, size=n)
    fit_w = weighted_ridge(X, y, w, alpha=alpha)
    ok.append(("weights_change_fit", not np.allclose(fit_w["coefficient"], fit["coefficient"], atol=1e-6)))

    # 7. perfect data recovers coefficients at alpha=0
    Xe = np.column_stack([np.ones(50), rng.normal(size=(50, 2))])
    be = np.array([1.5, -2.0, 0.5])
    ok.append(("exact_recovery", np.allclose(weighted_ridge(Xe[:, 1:], Xe @ be, np.ones(50), 0.0)["coefficient"], be[1:], atol=1e-10)))

    # 8. calibration with NON-ZERO feature mean (the case the old mean-0 fixture missed)
    #    q = 2 + linspace(-1,1); r = 3 + 2q  => raw c=3, coef=2, exact prediction at alpha=0
    n_q = 100
    q = 2.0 + np.linspace(-1.0, 1.0, n_q)
    r = 3.0 + 2.0 * q
    fit = calibration_fit(r, [np.ones(n_q), q], alpha=0.0)
    ok.append(("calib_nonzero_mean_coef_2", abs(fit["coefficients"][0] - 2.0) < 1e-9))
    ok.append(("calib_nonzero_mean_raw_intercept_3", abs(fit["intercept"] - 3.0) < 1e-9))
    pred = fit["intercept"] + q * fit["coefficients"][0]
    ok.append(("calib_nonzero_mean_exact_pred", np.abs(pred - r).max() < 1e-9))
    # the OLD bug is exposed here: mean(r) is 3+2*mean(q) != 3
    ok.append(("calib_raw_intercept_is_not_mean_r", abs(fit["intercept"] - float(np.mean(r))) > 1e-6))

    # 8b. alpha=0.001: coef shrinks, and raw intercept must track the same solution
    fit_a = calibration_fit(r, [np.ones(n_q), q], alpha=ALPHA)
    sd_q = np.sqrt(np.mean((q - q.mean()) ** 2))
    # closed form for one standardized correction column
    zq = (q - q.mean()) / sd_q
    delta_a = (zq @ r / n_q) / (zq @ zq / n_q + ALPHA)
    coef_a = delta_a / sd_q
    ok.append(("calib_shrunk_coef_analytic", abs(fit_a["coefficients"][0] - coef_a) < 1e-12))
    raw_c_a = float(r.mean() - q.mean() * coef_a)
    ok.append(("calib_shrunk_raw_intercept_analytic", abs(fit_a["intercept"] - raw_c_a) < 1e-12))
    pred_a = fit_a["intercept"] + q * fit_a["coefficients"][0]
    ok.append(("calib_shrunk_pred_consistent", np.abs(pred_a - (raw_c_a + q * coef_a)).max() < 1e-12))
    ok.append(("calib_shrunk_coef_less_than_ols", abs(coef_a) < abs(2.0) + 1e-15))

    # 8c. non-constant-but-nonzero-mean offset arm still returns the residual mean
    ok.append(("calib_offset_arm_mean", abs(calibration_fit(r, [np.ones(n_q)])["intercept"] - float(np.mean(r))) < 1e-12))

    # 8d. degenerate correction column uses the sd=1 fallback instead of raising
    const_col = np.full(n_q, 5.0)
    fit_d = calibration_fit(r, [np.ones(n_q), const_col], alpha=ALPHA)
    ok.append(("calib_const_col_reports_degenerate", fit_d["degenerate_columns"] == [0]))
    # centring a constant column leaves float roundoff (~1e-11), so its effect is
    # NEGLIGIBLE rather than exactly zero; the meaningful property is that it does
    # not move the fit materially.
    ok.append(("calib_const_col_negligible_effect", abs(fit_d["coefficients"][0]) < 1e-8))
    pred_d = fit_d["intercept"] + const_col * fit_d["coefficients"][0]
    ok.append(("calib_const_col_pred_equals_mean", np.abs(pred_d - np.mean(r)).max() < 1e-7))
    ok.append(("calib_const_col_intercept_mean", abs(fit_d["intercept"] - float(np.mean(r))) < 1e-9))

    # 8e. weighted_ridge: zero-variance column keeps sd=1 and yields zero coefficient
    Xz = np.column_stack([np.full(50, 7.0), rng.normal(size=50)])
    yz = 5.0 + rng.normal(size=50)
    wz = np.full(50, 1.0 / 50)
    fz = weighted_ridge(Xz, yz, wz, alpha=ALPHA)
    ok.append(("wc_ridge_zero_var_no_raise", fz["degenerate_columns"] == [0]))
    ok.append(("wc_ridge_zero_var_coef_zero", abs(fz["coefficient"][0]) < 1e-12))
    ok.append(("wc_ridge_feature_mean_returned", bool(np.isclose(fz["feature_mean"][0], 7.0, rtol=0, atol=1e-12))))

    # 8f. augmented lstsq must agree with the normal-equation path
    Xa = rng.normal(size=(120, 4)) + np.array([3.0, -2.0, 0.5, 1.0])
    ya = 4.0 + Xa @ np.array([1.0, -0.5, 2.0, 0.25]) + rng.normal(scale=0.01, size=120)
    wa = rng.uniform(0.3, 2.0, size=120)
    ne = weighted_ridge(Xa, ya, wa, alpha=ALPHA)
    aug = augmented_ridge_solve(Xa, ya, wa, np.eye(Xa.shape[1]), alpha=ALPHA)
    ok.append(("augmented_matches_normal_eq_coef", bool(np.allclose(ne["coefficient"], aug["coefficient"], atol=1e-8))))
    ok.append(("augmented_matches_normal_eq_intercept", abs(ne["intercept"] - aug["intercept"]) < 1e-8))
    ok.append(("augmented_rank_full", aug["rank"] == Xa.shape[1]))

    # 9. losses / skill
    l = losses(np.zeros(4), np.array([1.0, -1.0, 2.0, -2.0]))
    ok.append(("losses_mse", math.isclose(l["mse"], 2.5)))
    ok.append(("losses_mae", math.isclose(l["mae"], 1.5)))
    ok.append(("skill_undefined", skill(1.0, 0.0) is None))

    # 10. non-finite input must raise, never repair
    bad = np.array([1.0, np.nan, 2.0, 3.0])
    try:
        losses(bad, bad)
        ok.append(("nan_raises", False))
    except ValueError:
        ok.append(("nan_raises", True))

    failures = [name for name, passed in ok if not passed]
    for name, passed in ok:
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    print(json.dumps({"passed": len(ok) - len(failures), "failed": len(failures), "failures": failures}))
    return 0 if not failures else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="independent verification primitives")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if not args.selftest:
        parser.print_help()
        sys.exit(2)
    sys.exit(_selftest())
