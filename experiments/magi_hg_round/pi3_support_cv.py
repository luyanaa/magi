"""PI3-Support: time-purged, expanding-block validation for PI3 behavior arms.

This module is deliberately separate from the PI3 v1.1 runner.  It replaces
row-count fold boundaries with actual-time purging:

* Origins are chronological and must be supplied in nondecreasing order.
* The first chronological half (by origin row) is the initial training pool.
* The remainder is partitioned exactly into five contiguous validation blocks.
* Every fold trains only on origins strictly before its validation block that
  also satisfy ``origin + horizon_s <= first_validation_origin``.  The target
  window is half-open ``[origin + horizon_s - 1, origin + horizon_s)``, so
  equality is allowed and a target that reaches or crosses the first
  validation origin is purged.
* Empty or too-small support raises ``ValueError``.  Nothing is approximated
  from row counts, interpolated, or forward-filled.

The behavior entry point selects one of four feature families (``mean``,
``wheel_ar``, ``task``, ``wheel_task``) by fit-only purged CV.  It applies the
frozen PI3 penalty grid and never uses evaluation labels for selection.  The
The optional low-rank neural extension compares an exact-zero correction with a
ridge residual correction under the same purged folds, with a matched
37-second-upstream shift control built without wraparound.

The behavior and neural report dictionaries are JSON-able: only Python
``str``/``bool``/``int``/``float``/``None``, lists and dictionaries.  The
``folds`` API returns integer NumPy index arrays by design.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import pi3_ibl_assay as pi3

__all__ = ("folds", "behavior", "neural", "low_rank_columns")

FEATURE_WIDTH = 19
WHEEL_WIDTH = 16
TASK_WIDTH = 3
N_FOLDS = 5
ARMS = ("mean", "wheel_ar", "task", "wheel_task")
ARM_COLUMNS = {
    "wheel_ar": slice(0, WHEEL_WIDTH),
    "task": slice(WHEEL_WIDTH, FEATURE_WIDTH),
    "wheel_task": slice(0, FEATURE_WIDTH),
}
PENALTIES = pi3.PENALTIES
SHIFT_S = pi3.SHIFT_S
NEURAL_DIM = 2
REGION_COLUMNS = 2
NEURAL_WIDTH = 4
MIN_TRAIN_ROWS = 2


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _origins(values) -> np.ndarray:
    origins = np.asarray(values, dtype=np.float64)
    _require(origins.ndim == 1 and len(origins) > 0, "Origins must be a nonempty vector")
    _require(bool(np.isfinite(origins).all()), "Origins must be finite")
    _require(bool(np.all(origins[:-1] <= origins[1:])), "Origins must be chronological")
    return origins


def _horizon(value) -> float:
    horizon = float(value)
    _require(bool(np.isfinite(horizon)) and horizon > 0.0, "Horizon must be positive finite seconds")
    return horizon


def _shift(value) -> int:
    _require(isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 0,
             "Shift must be a nonnegative whole number of seconds")
    return int(value)


def _dim(value) -> int:
    _require(isinstance(value, (int, np.integer)) and not isinstance(value, bool)
             and 1 <= value <= NEURAL_WIDTH,
             "PCA dimension must be a whole number from 1 to 4")
    return int(value)


def _behavior_matrix(values, label: str = "X") -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    _require(matrix.ndim == 2 and matrix.shape[1] == FEATURE_WIDTH,
             f"{label} must have exactly {FEATURE_WIDTH} columns: {WHEEL_WIDTH} wheel then {TASK_WIDTH} task")
    _require(len(matrix) > 0, f"{label} must have at least one row")
    _require(bool(np.isfinite(matrix).all()), f"{label} must be finite")
    return matrix


def _target(values, rows: int, binary: bool, label: str = "y") -> np.ndarray:
    target = np.asarray(values, dtype=np.float64)
    _require(target.ndim == 1 and len(target) == rows, f"{label} must align with the feature rows")
    _require(len(target) > 0, f"{label} must be nonempty")
    _require(bool(np.isfinite(target).all()), f"{label} must be finite")
    if binary:
        _require(bool(np.isin(target, (0.0, 1.0)).all()), "A binary target must contain only 0 and 1")
    return target


def _mse(prediction, target) -> float:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    _require(prediction.shape == target.shape and prediction.ndim == 1 and len(target) > 0,
             "Scores need paired nonempty vectors")
    _require(bool(np.isfinite(prediction).all()) and bool(np.isfinite(target).all()),
             "Scores need finite values")
    return float(np.mean((prediction - target) ** 2))


def _finish(prediction, binary: bool) -> np.ndarray:
    values = np.asarray(prediction, dtype=np.float64)
    return np.clip(values, 0.0, 1.0) if binary else values


def folds(origins_s, horizon_s) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return five expanding purged folds as ``(train_idx, valid_idx)``.

    ``train_idx`` contains every origin before the validation block whose
    target end ``origin + horizon_s`` is not later than the first validation
    origin.  Equality is allowed because the target window is half-open.  The
    validation blocks partition the chronological remainder exactly; the
    initial half is never used for validation.

    Raises ``ValueError`` for non-chronological or nonfinite origins, a
    nonpositive horizon, a remainder too small for five nonempty blocks, or a
    fold whose purged training support has fewer than two origins.
    """
    origins = _origins(origins_s)
    horizon = _horizon(horizon_s)
    rows = len(origins)
    split = rows // 2
    _require(split >= 1, "Origins cannot supply an initial chronological half")
    remainder = rows - split
    _require(remainder >= N_FOLDS,
             f"Origins cannot supply {N_FOLDS} nonempty validation blocks from the remainder")
    blocks = np.array_split(np.arange(split, rows, dtype=np.int64), N_FOLDS)
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for number, block in enumerate(blocks, start=1):
        _require(len(block) >= 1, f"Validation block {number} is empty")
        start = int(block[0])
        first_validation = float(origins[start])
        earlier = np.arange(start, dtype=np.int64)
        train = earlier[origins[:start] + horizon <= first_validation]
        _require(len(train) >= MIN_TRAIN_ROWS,
                 f"Fold {number} has fewer than {MIN_TRAIN_ROWS} purged training origins")
        pairs.append((train.astype(np.int64, copy=False), block.astype(np.int64, copy=False)))
    return pairs


@dataclass(frozen=True)
class _ArmModel:
    arm: str
    ridge: pi3.Ridge | None
    mean: float | None

    def predict(self, features) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float64)
        if self.arm == "mean":
            _require(self.mean is not None, "A mean arm lacks its fitted intercept")
            return np.full(len(matrix), self.mean)
        _require(self.ridge is not None, "A ridge arm lacks fitted coefficients")
        _require(matrix.ndim == 2 and matrix.shape[1] == FEATURE_WIDTH,
                 "Ridge application width differs from the frozen feature layout")
        return self.ridge.predict(matrix[:, ARM_COLUMNS[self.arm]])


def _fit_arm(features, target, arm: str, penalty) -> _ArmModel:
    _require(arm in ARMS, "Unknown behavior arm")
    if arm == "mean":
        return _ArmModel("mean", None, float(np.asarray(target, dtype=np.float64).mean()))
    _require(penalty is not None and float(penalty) in PENALTIES,
             "A ridge arm needs a penalty from the frozen PI3 grid")
    return _ArmModel(arm, pi3.ridge_fit(features[:, ARM_COLUMNS[arm]], target, float(penalty)),
                     None)


def _select_family(arm_cv: dict[str, float]) -> str:
    """Mean first on an exact tie, then the frozen family order."""
    return min(ARMS, key=lambda arm: (arm_cv[arm], ARMS.index(arm)))


def _behavior_selection(features, target, origins, horizon_s, binary: bool) -> dict:
    """Fit-only family and penalty selection on purged expanding folds."""
    fold_list = folds(origins, horizon_s)
    mean_risks: list[float] = []
    penalty_risks = {arm: {float(penalty): [] for penalty in PENALTIES} for arm in ARM_COLUMNS}
    for train, valid in fold_list:
        mean_prediction = np.full(len(valid), float(target[train].mean()))
        mean_risks.append(_mse(_finish(mean_prediction, binary), target[valid]))
        for arm in ARM_COLUMNS:
            for penalty in PENALTIES:
                model = _fit_arm(features[train], target[train], arm, penalty)
                prediction = _finish(model.predict(features[valid]), binary)
                penalty_risks[arm][float(penalty)].append(_mse(prediction, target[valid]))
    arm_penalty: dict[str, float | None] = {"mean": None}
    arm_cv: dict[str, float] = {"mean": float(np.mean(mean_risks))}
    cv_by_penalty: dict[str, dict[str, float]] = {"mean": {"mean": arm_cv["mean"]}}
    for arm in ARM_COLUMNS:
        means = {float(penalty): float(np.mean(penalty_risks[arm][float(penalty)]))
                 for penalty in PENALTIES}
        best = min(PENALTIES, key=lambda penalty: (means[float(penalty)], float(penalty)))
        arm_penalty[arm] = float(best)
        arm_cv[arm] = means[float(best)]
        cv_by_penalty[arm] = {str(penalty): means[float(penalty)] for penalty in PENALTIES}
    selected = _select_family(arm_cv)
    return {
        "selected": selected,
        "arm_penalty": arm_penalty,
        "arm_cv": arm_cv,
        "cv_by_penalty": cv_by_penalty,
        "folds": [
            {"number": number, "train_rows": int(len(train)), "valid_rows": int(len(valid))}
            for number, (train, valid) in enumerate(fold_list, start=1)
        ],
    }


def behavior(X, y, origins_s, horizon_s, X_eval, y_eval, *, binary: bool = False) -> dict:
    """Select a behavior family by fit-only purged CV and score it on evaluation rows.

    ``X`` must be exactly 19 columns in the frozen order: 16 wheel history,
    then 3 task recencies.  Candidate families are ``mean``, ``wheel_ar``
    (16 columns), ``task`` (3 columns) and ``wheel_task`` (19 columns).  Each
    ridge family tunes its PI3 penalty on five expanding, time-purged folds.
    Ties are resolved by the mean prediction first, then by family order in
    ``ARMS``; penalty ties prefer the smaller frozen penalty.

    Evaluation rows never influence ``selected`` or ``cv_mse``.  When
    ``binary`` is true, the target must be 0/1, linear-probability predictions
    are clipped to ``[0, 1]`` for every arm, and the reported loss is the
    Brier score.  Insufficient fit support raises ``ValueError``.
    """
    features = _behavior_matrix(X)
    target = _target(y, len(features), binary)
    origins = _origins(origins_s)
    _require(len(origins) == len(features), "Origins must align with the fit rows")
    horizon = _horizon(horizon_s)
    selection = _behavior_selection(features, target, origins, horizon, binary)

    eval_features = _behavior_matrix(X_eval, "X_eval")
    eval_target = _target(y_eval, len(eval_features), binary, "y_eval")
    eval_mse: dict[str, float] = {}
    for arm in ARMS:
        model = _fit_arm(features, target, arm, selection["arm_penalty"][arm])
        prediction = _finish(model.predict(eval_features), binary)
        eval_mse[arm] = _mse(prediction, eval_target)

    selected = selection["selected"]
    cv_mse = {arm: float(selection["arm_cv"][arm]) for arm in ARMS}
    eval_mse["selected"] = eval_mse[selected]
    return {
        "selected": selected,
        "selected_penalty": selection["arm_penalty"][selected],
        "cv_mse": {key: float(value) for key, value in cv_mse.items()},
        "eval_mse": {key: float(value) for key, value in eval_mse.items()},
        "n_fit": int(len(features)),
        "n_eval": int(len(eval_features)),
        "horizon_s": float(horizon),
        "binary": bool(binary),
        "folds": N_FOLDS,
        "tie_order": list(ARMS),
        "cv_by_penalty": selection["cv_by_penalty"],
        "fold_sizes": selection["folds"],
    }


def _counts(values) -> np.ndarray:
    counts = np.asarray(values, dtype=np.float64)
    _require(counts.ndim == 2 and counts.shape[1] == REGION_COLUMNS,
             f"Counts must have exactly {REGION_COLUMNS} region columns")
    _require(bool(np.isfinite(counts).all()), "Counts must be finite")
    _require(bool((counts >= 0.0).all()), "Counts must be nonnegative")
    return counts


def _bins(values) -> np.ndarray:
    raw = np.asarray(values)
    _require(raw.ndim == 1 and len(raw) > 0, "Bin indices must be a nonempty vector")
    numeric = raw.astype(np.float64)
    _require(bool(np.isfinite(numeric).all()), "Bin indices must be finite")
    _require(bool(np.all(numeric == np.floor(numeric))), "Bin indices must be whole numbers")
    return numeric.astype(np.int64)


def _columns(matrix: np.ndarray, indices: np.ndarray, shift: int) -> tuple[np.ndarray, np.ndarray]:
    target = indices - int(shift)
    valid = (target >= 2) & (target < len(matrix))
    columns = np.full((len(indices), NEURAL_WIDTH), np.nan, dtype=np.float64)
    if bool(valid.any()):
        columns[valid] = pi3.neural_columns(matrix, target[valid])
    return columns, valid


def low_rank_columns(counts, bins, shift_s: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Build the four low-rank inputs per origin with an explicit validity mask.

    Columns are ordered ``[region 0 at bin-2, region 1 at bin-2, region 0 at
    bin-1, region 1 at bin-1]``.  ``shift_s`` moves the whole pair of bins
    upstream (into the past) without wraparound.  Rows whose shifted or
    current bins would fall outside ``[2, len(counts))`` are returned as NaN
    and masked false.
    """
    matrix = _counts(counts)
    indices = _bins(bins)
    shift = _shift(shift_s)
    return _columns(matrix, indices, shift)


def _low_rank_pair(counts, bins, shift_s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    matrix = _counts(counts)
    indices = _bins(bins)
    current, current_ok = _columns(matrix, indices, 0)
    shifted, shifted_ok = _columns(matrix, indices, shift_s)
    return current, shifted, current_ok, shifted_ok


def _correction_selection(features, target, origins, current, horizon_s, dim: int,
                          binary: bool) -> dict | None:
    """Select exact zero or a PI3 ridge residual correction on inner purged folds.

    Every inner training block refits the behavior family and penalty from
    scratch.  Validation labels are used only to score correction candidates;
    they never enter a fitted behavior or correction model.  ``None`` means
    the support was insufficient and no correction may be claimed.
    """
    try:
        fold_list = folds(origins, horizon_s)
    except ValueError:
        return None
    risks: dict[float, list[float]] = {0.0: []}
    risks.update({float(penalty): [] for penalty in PENALTIES})
    fold_sizes: list[dict] = []
    for train, valid in fold_list:
        try:
            selection = _behavior_selection(features[train], target[train], origins[train],
                                            horizon_s, binary)
        except ValueError:
            return None
        model = _fit_arm(features[train], target[train], selection["selected"],
                         selection["arm_penalty"][selection["selected"]])
        try:
            basis = pi3.pca_fit(current[train], dim)
        except ValueError:
            return None
        if basis.dim != dim:
            return None
        base_train = _finish(model.predict(features[train]), binary)
        base_valid = _finish(model.predict(features[valid]), binary)
        residual = target[train] - base_train
        train_modes = pi3.pca_apply(basis, current[train])
        valid_modes = pi3.pca_apply(basis, current[valid])
        risks[0.0].append(_mse(base_valid, target[valid]))
        for penalty in PENALTIES:
            correction = pi3.correction_fit(train_modes, residual, float(penalty))
            prediction = _finish(base_valid + correction.predict(valid_modes), binary)
            risks[float(penalty)].append(_mse(prediction, target[valid]))
        fold_sizes.append({"train_rows": int(len(train)), "valid_rows": int(len(valid))})
    means = {key: float(np.mean(value)) for key, value in risks.items()}
    selected = min(means, key=lambda key: (means[key], key != 0.0, key))
    return {
        "selected_penalty": None if selected == 0.0 else float(selected),
        "cv_mse": {str(key): float(value) for key, value in means.items()},
        "folds": int(len(fold_list)),
        "fold_sizes": fold_sizes,
    }


def neural(behavior_X, y, origins_s, counts, bins, horizon_s, *, shift_s: int = SHIFT_S,
           dim: int = NEURAL_DIM, binary: bool = False,
           behavior_X_eval=None, y_eval=None, counts_eval=None, bins_eval=None) -> dict | None:
    """Low-rank neural residual correction, evaluated with matched past-shift control.

    The four neural inputs per origin are two one-second bins times two region
    count columns, as built by :func:`low_rank_columns`.  A nominal two-
    component PCA basis is fitted on training rows only and must have exactly
    ``dim`` components.  The correction is either exactly zero or a PI3-grid
    ridge on the behavior residual; it is selected by inner purged folds and
    the behavior family/penalty is refit inside every correction training
    block.  The shifted control uses the same training PCA basis and the same
    selected correction penalty, with inputs moved ``shift_s`` seconds
    upstream without wraparound.

    ``cv_mse`` holds out-of-fold predictions on the five outer validation
    blocks.  When all four evaluation inputs are supplied, ``eval_mse``
    additionally scores a model refit on all usable fit rows; otherwise it is
    ``None``.  Evaluation labels never affect selection.  ``None`` is
    returned when the purged support, the nominal PCA rank, or the matched
    shifted support is insufficient.  Malformed input raises ``ValueError``.
    """
    features = _behavior_matrix(behavior_X)
    target = _target(y, len(features), binary)
    origins = _origins(origins_s)
    _require(len(origins) == len(features), "Origins must align with the behavior rows")
    horizon = _horizon(horizon_s)
    shift = _shift(shift_s)
    _require(shift > 0, "The shifted control must move strictly upstream")
    dimension = _dim(dim)

    current, shifted, current_ok, shifted_ok = _low_rank_pair(counts, bins, shift)
    _require(len(current) == len(features), "Count bins must align with the behavior rows")
    keep = current_ok & shifted_ok
    if not bool(keep.any()):
        return None
    fit_features = features[keep]
    fit_target = target[keep]
    fit_origins = origins[keep]
    fit_current = current[keep]
    fit_shifted = shifted[keep]
    fit_dropped = int((~keep).sum())
    try:
        outer = folds(fit_origins, horizon)
    except ValueError:
        return None

    names = ("behavior", "zero", "current", "shifted")
    out_of_fold = {name: np.full(len(fit_features), np.nan) for name in names}
    per_fold: list[dict] = []
    for number, (train, valid) in enumerate(outer, start=1):
        try:
            selection = _behavior_selection(fit_features[train], fit_target[train],
                                            fit_origins[train], horizon, binary)
        except ValueError:
            return None
        model = _fit_arm(fit_features[train], fit_target[train], selection["selected"],
                         selection["arm_penalty"][selection["selected"]])
        base_train = _finish(model.predict(fit_features[train]), binary)
        base_valid = _finish(model.predict(fit_features[valid]), binary)
        correction_selection = _correction_selection(
            fit_features[train], fit_target[train], fit_origins[train], fit_current[train],
            horizon, dimension, binary)
        if correction_selection is None:
            return None
        penalty = correction_selection["selected_penalty"]
        if penalty is None:
            current_valid = base_valid
            shifted_valid = base_valid
        else:
            try:
                basis = pi3.pca_fit(fit_current[train], dimension)
            except ValueError:
                return None
            if basis.dim != dimension:
                return None
            residual = fit_target[train] - base_train
            train_modes = pi3.pca_apply(basis, fit_current[train])
            current_correction = pi3.correction_fit(train_modes, residual, penalty)
            current_valid = _finish(
                base_valid + current_correction.predict(pi3.pca_apply(basis, fit_current[valid])),
                binary)
            shifted_modes = pi3.pca_apply(basis, fit_shifted[train])
            shifted_correction = pi3.correction_fit(shifted_modes, residual, penalty)
            shifted_valid = _finish(
                base_valid + shifted_correction.predict(pi3.pca_apply(basis, fit_shifted[valid])),
                binary)
        out_of_fold["behavior"][valid] = base_valid
        out_of_fold["zero"][valid] = base_valid
        out_of_fold["current"][valid] = current_valid
        out_of_fold["shifted"][valid] = shifted_valid
        per_fold.append({
            "number": number,
            "train_rows": int(len(train)),
            "valid_rows": int(len(valid)),
            "behavior": selection["selected"],
            "behavior_penalty": selection["arm_penalty"][selection["selected"]],
            "correction": "zero" if penalty is None else "ridge",
            "correction_penalty": penalty,
            "pca_dim": dimension,
            "current_mse": _mse(current_valid, fit_target[valid]),
            "shifted_mse": _mse(shifted_valid, fit_target[valid]),
            "zero_mse": _mse(base_valid, fit_target[valid]),
        })

    covered = np.concatenate([block for _, block in outer])
    expected = np.arange(len(fit_origins) // 2, len(fit_origins), dtype=np.int64)
    _require(bool(np.array_equal(covered, expected)),
             "Outer validation blocks do not partition the chronological remainder exactly")
    cv_mse = {name: _mse(out_of_fold[name][covered], fit_target[covered]) for name in names}
    cv_mse["selected"] = cv_mse["current"]

    try:
        final_selection = _behavior_selection(fit_features, fit_target, fit_origins, horizon, binary)
    except ValueError:
        return None
    final_model = _fit_arm(fit_features, fit_target, final_selection["selected"],
                           final_selection["arm_penalty"][final_selection["selected"]])
    final_correction = _correction_selection(
        fit_features, fit_target, fit_origins, fit_current, horizon, dimension, binary)
    if final_correction is None:
        return None
    final_penalty = final_correction["selected_penalty"]
    base_fit = _finish(final_model.predict(fit_features), binary)
    residual = fit_target - base_fit
    basis = None
    current_correction = shifted_correction = None
    if final_penalty is not None:
        try:
            basis = pi3.pca_fit(fit_current, dimension)
        except ValueError:
            return None
        if basis.dim != dimension:
            return None
        current_correction = pi3.correction_fit(
            pi3.pca_apply(basis, fit_current), residual, final_penalty)
        shifted_correction = pi3.correction_fit(
            pi3.pca_apply(basis, fit_shifted), residual, final_penalty)

    eval_supplied = [behavior_X_eval is not None, y_eval is not None,
                     counts_eval is not None, bins_eval is not None]
    if any(eval_supplied) and not all(eval_supplied):
        raise ValueError("Supply all four evaluation inputs or none of them")
    eval_mse = None
    n_eval_used = n_eval_dropped = 0
    if all(eval_supplied):
        eval_features = _behavior_matrix(behavior_X_eval, "X_eval")
        eval_target = _target(y_eval, len(eval_features), binary, "y_eval")
        eval_current, eval_shifted, eval_current_ok, eval_shifted_ok = _low_rank_pair(
            counts_eval, bins_eval, shift)
        _require(len(eval_current) == len(eval_features),
                 "Evaluation count bins must align with the evaluation rows")
        eval_keep = eval_current_ok & eval_shifted_ok
        n_eval_used = int(eval_keep.sum())
        n_eval_dropped = int((~eval_keep).sum())
        if n_eval_used < 1:
            return None
        eval_features = eval_features[eval_keep]
        eval_target = eval_target[eval_keep]
        eval_current = eval_current[eval_keep]
        eval_shifted = eval_shifted[eval_keep]
        base_eval = _finish(final_model.predict(eval_features), binary)
        if final_penalty is None:
            current_eval = base_eval
            shifted_eval = base_eval
        else:
            _require(basis is not None and current_correction is not None
                     and shifted_correction is not None,
                     "A ridge correction lacks its fitted basis or coefficients")
            current_eval = _finish(
                base_eval + current_correction.predict(pi3.pca_apply(basis, eval_current)), binary)
            shifted_eval = _finish(
                base_eval + shifted_correction.predict(pi3.pca_apply(basis, eval_shifted)), binary)
        eval_mse = {
            "behavior": _mse(base_eval, eval_target),
            "zero": _mse(base_eval, eval_target),
            "current": _mse(current_eval, eval_target),
            "shifted": _mse(shifted_eval, eval_target),
        }
        eval_mse["selected"] = eval_mse["current"]

    selected = "zero" if final_penalty is None else "ridge"
    return {
        "selected": selected,
        "selected_penalty": final_penalty,
        "dim": int(dimension),
        "shift_s": int(shift),
        "horizon_s": float(horizon),
        "binary": bool(binary),
        "folds": N_FOLDS,
        "cv_mse": {key: float(value) for key, value in cv_mse.items()},
        "eval_mse": None if eval_mse is None else {key: float(value) for key, value in eval_mse.items()},
        "n_fit_input": int(len(features)),
        "n_fit_used": int(len(fit_features)),
        "n_fit_dropped": fit_dropped,
        "n_eval_used": int(n_eval_used),
        "n_eval_dropped": int(n_eval_dropped),
        "control": {
            "matched": True,
            "same_train_basis": True,
            "same_selected_penalty": True,
            "no_wraparound": True,
            "shift_s": int(shift),
        },
        "per_fold": per_fold,
        "correction_cv": {
            "selected_penalty": final_correction["selected_penalty"],
            "cv_mse": final_correction["cv_mse"],
            "folds": final_correction["folds"],
            "fold_sizes": final_correction["fold_sizes"],
        },
        "behavior": {
            "selected": final_selection["selected"],
            "selected_penalty": final_selection["arm_penalty"][final_selection["selected"]],
            "cv_mse": {arm: float(final_selection["arm_cv"][arm]) for arm in ARMS},
        },
    }
