"""PI3 IBL behavior-target assay: future wheel displacement from past behavior and neural history.

Pure in-memory construction and model selection.  Wheel displacement is a
difference of recorded positions; nothing is interpolated or forward-filled.
Every transform, penalty and PCA basis is fitted on fit rows (or on the
fold-train part of fit rows) only.  Evaluation rows are used only to apply a
frozen transform and to score predictions.

The primary arm is a nested behavior baseline plus a neural residual
correction whose penalty (or exact zero) is selected by five expanding
chronological folds inside the paired fit rows.  The past-shift control applies
the same PCA basis and correction penalty to neural columns shifted 37 s into
the past.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np

from . import m3_ibl_launch as legacy
from .m0_ibl_sources import IntakeError

HORIZONS_MS = (1000, 5000, 15000, 30000)
PRIMARY_MS = 5000
LAGS_S = (0, 1, 2, 3, 4, 5, 6, 7)
TASK_KEYS = ("intervals_0", "stimOn_times", "feedback_times")
FEATURE_CAP_S = 180.0
SHIFT_S = 37
PRIMARY_DIM = 8
DIMENSIONS = (1, 2, 4, 8, 16, 32)
PENALTIES = (0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
CV_FOLDS = 5
MIN_PAIRED_FIT = 112
MIN_PAIRED_EVAL = 100


def require(condition: bool, message: str) -> None:
    if not condition:
        raise IntakeError(message)


def _vector(values, label: str, minimum: int = 0) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    require(array.ndim == 1, f"{label} must be one-dimensional")
    require(len(array) >= minimum, f"{label} needs at least {minimum} rows")
    require(np.isfinite(array).all(), f"{label} must be finite")
    return array


def _wheel(wheel_t, wheel_x, label: str = "wheel") -> tuple[np.ndarray, np.ndarray]:
    t = _vector(wheel_t, f"{label}_t")
    x = _vector(wheel_x, f"{label}_x")
    require(len(t) == len(x), f"{label} timestamps and positions are misaligned")
    require(bool(np.all(t[:-1] <= t[1:])), f"{label}_t must be non-decreasing")
    return t, x


def clip_stream(stream: dict, start: float, end: float) -> dict:
    """Half-open clip of wheel and task streams; never inspects future rows."""
    require(start < end, "Clip span must be half-open and nonempty")
    t, x = _wheel(stream["wheel_t"], stream["wheel_x"])
    left = int(np.searchsorted(t, start, side="left"))
    right = int(np.searchsorted(t, end, side="left"))
    clipped = {"wheel_t": t[left:right], "wheel_x": x[left:right]}
    if stream.get("trials") is not None:
        trials = stream["trials"]
        clipped["trials"] = {}
        for key in TASK_KEYS:
            require(key in trials, f"Behavior trials are missing {key}")
            events = np.asarray(trials[key], dtype=np.float64)
            require(events.ndim == 1, f"{key} timestamps must be a vector")
            events = events[np.isfinite(events)]
            require(bool(np.all(events[:-1] <= events[1:])), f"{key} events are not ordered")
            lo = int(np.searchsorted(events, start, side="left"))
            hi = int(np.searchsorted(events, end, side="left"))
            clipped["trials"][key] = events[lo:hi]
    return clipped


def targets(wheel_t, wheel_x, origins_s, horizon_ms: int) -> dict:
    """Net recorded position displacement over ``[t+h-1, t+h)``.

    A target exists only when at least two recorded samples lie inside the
    half-open window and at least one recorded sample precedes its start.
    """
    require(horizon_ms > 0 and horizon_ms % 1000 == 0, "Horizon must be whole positive seconds")
    t, x = _wheel(wheel_t, wheel_x)
    origins = _vector(origins_s, "origins", minimum=1)
    h = horizon_ms // 1000
    first = np.searchsorted(t, origins + h - 1, side="left")
    end = np.searchsorted(t, origins + h, side="left")
    samples = end - first
    valid = (samples >= 2) & (first >= 1)
    y = np.full(len(origins), np.nan)
    y[valid] = x[end[valid] - 1] - x[first[valid] - 1]
    return {"target": y, "samples": samples, "valid": valid}


def wheel_features(wheel_t, wheel_x, origins_s, lags=LAGS_S) -> tuple[np.ndarray, np.ndarray]:
    """Signed and absolute displacement for past one-second windows.

    Window ``l`` is ``[origin-l-1, origin-l)``.  Fewer than two recorded
    samples yields an exact zero, never a backfill from outside the window.
    """
    t, x = _wheel(wheel_t, wheel_x)
    origins = _vector(origins_s, "origins", minimum=1)
    columns, counts = [], []
    for lag in lags:
        require(isinstance(lag, (int, np.integer)) and lag >= 0, "Wheel lags must be nonnegative seconds")
        first = np.searchsorted(t, origins - lag - 1, side="left")
        end = np.searchsorted(t, origins - lag, side="left")
        count = end - first
        displacement = np.zeros(len(origins), dtype=np.float64)
        observed = count >= 2
        displacement[observed] = x[end[observed] - 1] - x[first[observed]]
        columns.extend((displacement, np.abs(displacement)))
        counts.append(count)
    return np.column_stack(columns), np.column_stack(counts)


def task_features(trials, origins_s) -> np.ndarray:
    """Origin-minus-recency for each stream, strictly earlier and capped at 180 s."""
    origins = _vector(origins_s, "origins", minimum=1)
    rows = np.full((len(origins), len(TASK_KEYS)), FEATURE_CAP_S, dtype=np.float64)
    for column, key in enumerate(TASK_KEYS):
        require(key in trials, f"Behavior trials are missing {key}")
        events = np.asarray(trials[key], dtype=np.float64)
        require(events.ndim == 1, f"{key} timestamps must be a vector")
        events = events[np.isfinite(events)]
        require(bool(np.all(events[:-1] <= events[1:])), f"{key} events are not ordered")
        index = np.searchsorted(events, origins, side="left") - 1
        arrived = index >= 0
        rows[arrived, column] = np.clip(origins[arrived] - events[index[arrived]], 0.0, FEATURE_CAP_S)
    return rows


def behavior_matrix(wheel_t, wheel_x, trials, origins_s) -> np.ndarray:
    """Wheel history, plus task recencies only when the trial streams exist."""
    features, _ = wheel_features(wheel_t, wheel_x, origins_s)
    if trials is not None:
        features = np.column_stack((features, task_features(trials, origins_s)))
    return features


def phase_counts(times, clusters, ids, span) -> np.ndarray:
    """Exact per-unit one-second counts over a half-open 180 s phase."""
    edges = legacy._phase_edges(int(span[0]), int(span[1]), 1000)
    return legacy._unit_counts(times, clusters, ids, edges)


def neural_columns(counts, origin_bins, lead=(-2, -1)) -> np.ndarray:
    """Unit counts from fixed one-second bins preceding each origin bin."""
    matrix = np.asarray(counts)
    require(matrix.ndim == 2 and matrix.shape[1] > 0, "Neural counts must be [bins, units]")
    require((matrix >= 0).all(), "Neural counts must be nonnegative")
    bins = np.asarray(origin_bins, dtype=np.int64)
    require(bins.ndim == 1 and len(bins) > 0, "Origin bins must be a nonempty vector")
    columns = []
    for offset in lead:
        index = bins + int(offset)
        require(int(index.min()) >= 0 and int(index.max()) < len(matrix),
                "A neural window escaped the supplied count stream")
        columns.append(matrix[index])
    return np.column_stack(columns).astype(np.float64)


@dataclass(frozen=True)
class Pca:
    center: np.ndarray
    scale: np.ndarray
    keep: np.ndarray
    components: np.ndarray

    @property
    def dim(self) -> int:
        return int(len(self.components))


def pca_fit(features, dim: int) -> Pca:
    """Fit-only SVD after dropping within-fit constant columns.

    Constant columns carry no information and would otherwise make the rank
    silently smaller than the requested dimension.  The returned dimension is
    the largest supported dimension not above ``dim``; callers that require an
    exact dimension must inspect it.
    """
    values = np.asarray(features, dtype=np.float64)
    require(values.ndim == 2 and values.shape[1] > 0, "PCA needs a nonempty feature matrix")
    require(np.isfinite(values).all(), "PCA features must be finite")
    require(1 <= dim, "PCA dimension must be positive")
    center = values.mean(axis=0)
    scale = values.std(axis=0)
    keep = scale > 0.0
    require(bool(keep.any()), "Every PCA column is constant within fit rows")
    center, scale = center[keep], scale[keep]
    z = (values[:, keep] - center) / scale
    _, singular, vt = np.linalg.svd(z, full_matrices=False)
    positive = int(np.count_nonzero(singular > 0.0))
    actual = min(int(dim), positive, len(keep))
    require(actual >= 1, "PCA has no positive component")
    components = vt[:actual].copy()
    for row in range(actual):
        pivot = int(np.argmax(np.abs(components[row])))
        if components[row, pivot] < 0.0:
            components[row] *= -1.0
    return Pca(center, scale, keep, components)


def pca_apply(fit: Pca, features) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    require(values.ndim == 2 and values.shape[1] == len(fit.keep),
            "PCA application width differs from the fit basis")
    require(np.isfinite(values).all(), "PCA application features must be finite")
    return ((values[:, fit.keep] - fit.center) / fit.scale) @ fit.components.T


@dataclass(frozen=True)
class Ridge:
    center: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    mean: float

    def predict(self, features) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        require(values.ndim == 2 and values.shape[1] == len(self.weight),
                "Ridge application width differs from the fit coefficients")
        require(np.isfinite(values).all(), "Ridge application features must be finite")
        return self.mean + ((values - self.center) / self.scale) @ self.weight


def ridge_fit(features, target, penalty: float) -> Ridge:
    """Fit-only standardized ridge on a scalar target with a fitted intercept."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    require(x.ndim == 2 and y.shape == (len(x),), "Ridge needs aligned matrices")
    require(len(x) >= 2 and x.shape[1] > 0, "Ridge needs at least two rows and one column")
    require(np.isfinite(x).all() and np.isfinite(y).all(), "Ridge inputs must be finite")
    require(penalty >= 0.0, "Ridge penalty must be nonnegative")
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    design = (x - center) / scale
    mean = float(y.mean())
    weight = np.linalg.solve(design.T @ design + penalty * len(design) * np.eye(design.shape[1]),
                             design.T @ (y - mean))
    return Ridge(center, scale, weight, mean)


def correction_fit(features, residual, penalty: float) -> Ridge:
    """Ridge correction with its intercept deliberately fixed at zero."""
    fit = ridge_fit(features, residual, penalty)
    return Ridge(fit.center, fit.scale, fit.weight, 0.0)


def cv_folds(rows: int, folds: int = CV_FOLDS) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Expanding chronological folds wholly inside the fit rows."""
    require(rows >= folds + 1, "Too few fit rows for expanding folds")
    block = rows // (folds + 1)
    require(block >= 2, "Expanding folds need at least two validation rows")
    pairs = []
    for fold in range(1, folds + 1):
        train = np.arange(0, fold * block)
        validate = np.arange(fold * block, min(rows, (fold + 1) * block))
        require(len(validate) >= 1, "An expanding fold has no validation rows")
        pairs.append((train, validate))
    used = int((folds + 1) * block)
    return pairs, np.arange(used, rows)


def select_behavior(features, target, folds: int = CV_FOLDS) -> dict:
    """Select the fit-target mean or one standardized ridge penalty by fit-only CV."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    require(x.ndim == 2 and x.shape[1] > 0 and y.shape == (len(x),), "Behavior inputs must align")
    require(np.isfinite(x).all() and np.isfinite(y).all(), "Behavior inputs must be finite")
    pairs, _ = cv_folds(len(y), folds)
    risks = {"mean": [], **{penalty: [] for penalty in PENALTIES}}
    for train, validate in pairs:
        risks["mean"].append(float(np.mean((y[train].mean() - y[validate]) ** 2)))
        for penalty in PENALTIES:
            fit = ridge_fit(x[train], y[train], penalty)
            risks[penalty].append(float(np.mean((fit.predict(x[validate]) - y[validate]) ** 2)))
    means = {key: float(np.mean(value)) for key, value in risks.items()}
    order = sorted(means, key=lambda key: (means[key], key != "mean", key if key == "mean" else float(key)))
    return {"selected": order[0], "cv_mean_mse": means, "folds": len(pairs),
            "fold_mse": {str(key): value for key, value in risks.items()}}


@dataclass(frozen=True)
class BehaviorModel:
    kind: object
    ridge: Ridge | None
    mean: float

    def predict(self, features) -> np.ndarray:
        if self.kind == "mean":
            return np.full(len(features), self.mean)
        require(self.ridge is not None, "A ridge behavior model lacks coefficients")
        return self.ridge.predict(features)


def fit_behavior(features, target, selection: dict) -> BehaviorModel:
    y = np.asarray(target, dtype=np.float64)
    kind = selection["selected"]
    if kind == "mean":
        return BehaviorModel("mean", None, float(y.mean()))
    require(float(kind) in PENALTIES, "Behavior selection is outside the frozen penalty grid")
    return BehaviorModel(float(kind), ridge_fit(features, y, float(kind)), float(y.mean()))


def select_correction(behavior_features, behavior_selection: dict, target, neural_features,
                      dim: int = PRIMARY_DIM, folds: int = CV_FOLDS) -> dict:
    """Select an exact-zero or ridge neural correction by fit-only expanding CV.

    The behavior configuration is fixed by fit-only selection; its coefficients
    are refit inside each fold.  The neural PCA basis is refit inside each fold.
    """
    xb = np.asarray(behavior_features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    require(xb.ndim == 2 and y.shape == (len(xb),), "Correction inputs must be aligned")
    neural = np.asarray(neural_features, dtype=np.float64)
    require(neural.ndim == 2 and len(neural) == len(xb), "Neural features must align with fit rows")
    require(np.isfinite(neural).all(), "Neural features must be finite")
    require(1 <= dim <= neural.shape[1], "Correction dimension exceeds the neural columns")
    pairs, _ = cv_folds(len(y), folds)
    risks = {0.0: []}
    risks.update({penalty: [] for penalty in PENALTIES})
    supported = 0
    for train, validate in pairs:
        if len(train) < dim:
            continue  # a fold-train block cannot identify a rank-dim basis
        behavior = fit_behavior(xb[train], y[train], behavior_selection)
        residual = y[train] - behavior.predict(xb[train])
        basis = pca_fit(neural[train], dim)
        if basis.dim < dim:
            continue  # the fold-train block supports fewer than the requested dimensions
        supported += 1
        train_modes = pca_apply(basis, neural[train])
        validate_modes = pca_apply(basis, neural[validate])
        risks[0.0].append(float(np.mean((behavior.predict(xb[validate]) - y[validate]) ** 2)))
        for penalty in PENALTIES:
            correction = correction_fit(train_modes, residual, penalty)
            risks[penalty].append(float(np.mean(
                (behavior.predict(xb[validate]) + correction.predict(validate_modes) - y[validate]) ** 2)))
    if supported < 2:
        return {"selected": None, "dim": int(dim), "unsupported": True,
                "cv_mean_mse": {}, "folds": supported, "fold_mse": {}}
    means = {key: float(np.mean(value)) for key, value in risks.items()}
    order = sorted(means, key=lambda key: (means[key], key != 0.0, key))
    selected = order[0]
    return {"selected": None if selected == 0.0 else float(selected),
            "dim": int(dim), "unsupported": False,
            "cv_mean_mse": {str(key): value for key, value in means.items()},
            "folds": supported,
            "fold_mse": {str(key): value for key, value in risks.items()}}


def score(prediction, target) -> dict:
    p = np.asarray(prediction, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    require(p.shape == y.shape and p.ndim == 1 and len(p) > 0, "Scores need paired nonempty vectors")
    require(np.isfinite(p).all() and np.isfinite(y).all(), "Scores need finite values")
    error = p - y
    return {"mse": float(np.mean(error ** 2)), "bias": float(error.mean()),
            "mae": float(np.mean(np.abs(error))), "n_origins": int(len(y))}


def paired_stats(reference, challenger) -> dict:
    """Per-mouse paired relative gains; ordering follows the cohort."""
    require(len(reference) == len(challenger) and len(reference) > 0, "Paired MSE vectors must align")
    relative, wins, nonzero = [], 0, 0
    for base, arm in zip(reference, challenger, strict=True):
        require(np.isfinite(base) and np.isfinite(arm), "Paired MSEs must be finite")
        relative.append(float((base - arm) / base) if base > 0.0 else None)
        wins += int(arm < base)
        nonzero += int(arm != base)
    valid = bool(relative) and None not in relative
    sign_p = (sum(comb(nonzero, k) for k in range(wins, nonzero + 1)) / 2 ** nonzero) if nonzero else None
    return {"wins": int(wins), "nonzero_pairs": int(nonzero),
            "per_mouse_relative_gain": relative,
            "equal_mouse_mean_relative_gain": float(np.mean(relative)) if valid else None,
            "worst_mouse_relative_gain": min(relative) if valid else None,
            "descriptive_one_sided_sign_p": sign_p}


def dimension_curve(behavior_features, target, neural_fit, neural_eval, eval_features, eval_target,
                    behavior_selection: dict, behavior_model: BehaviorModel,
                    dimensions=DIMENSIONS, folds: int = CV_FOLDS) -> dict:
    """Fit-only selection and evaluation curve for each neural dimension.

    The evaluation risk is descriptive only; the primary arm remains dim 8.
    """
    xb = np.asarray(behavior_features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    neural_fit = np.asarray(neural_fit, dtype=np.float64)
    neural_eval = np.asarray(neural_eval, dtype=np.float64)
    require(len(xb) == len(y) == len(neural_fit), "Dimension-curve fit inputs must align")
    require(len(neural_eval) == len(eval_features) == len(eval_target), "Dimension-curve eval inputs must align")
    residual = y - behavior_model.predict(xb)
    base_eval = behavior_model.predict(eval_features)
    curve = {}
    for dim in dimensions:
        require(dim <= neural_fit.shape[1], "Dimension exceeds the neural channel count")
        selection = select_correction(xb, behavior_selection, y, neural_fit, dim=dim, folds=folds)
        if selection.get("unsupported"):
            curve[str(dim)] = {"selected_penalty": None, "unsupported": True,
                               "cv_mean_mse": {}, "eval_mse": None}
            continue
        basis = pca_fit(neural_fit, dim)
        if basis.dim < dim:
            curve[str(dim)] = {"selected_penalty": None, "unsupported": True,
                               "cv_mean_mse": {}, "eval_mse": None}
            continue
        penalty = selection["selected"]
        if penalty is None:
            prediction = base_eval
        else:
            correction = correction_fit(pca_apply(basis, neural_fit), residual, penalty)
            prediction = base_eval + correction.predict(pca_apply(basis, neural_eval))
        curve[str(dim)] = {"selected_penalty": penalty, "unsupported": False,
                           "cv_mean_mse": selection["cv_mean_mse"],
                           "eval_mse": float(np.mean((prediction - np.asarray(eval_target)) ** 2))}
    return curve


def d_neural_from_curve(correction_curve: dict) -> dict:
    """Smallest dimension within 2% of the best fit-internal correction risk."""
    zero_risk = None
    risks = {}
    for dim, row in correction_curve.items():
        values = row["cv_mean_mse"]
        if not values:
            continue
        zero_risk = float(values["0.0"]) if zero_risk is None else zero_risk
        risks[int(dim)] = min(float(value) for value in values.values())
    require(zero_risk is not None, "The correction curve lacks an exact-zero reference")
    floor = min(risks.values())
    within = [dim for dim, value in sorted(risks.items()) if value <= floor * 1.02]
    identified = bool(floor < zero_risk)
    return {"d_neural": int(within[0]) if identified and within else None,
            "identified": identified,
            "zero_correction_cv_mse": zero_risk,
            "best_correction_cv_mse": floor,
            "within_2pct": within}


def evaluate_horizon(wheel_fit, wheel_eval, trials_fit, trials_eval,
                     fit_origins_s, eval_origins_s, horizon_ms: int,
                     counts_fit=None, counts_eval=None, fit_bins=None, eval_bins=None) -> dict:
    """Fit and score one horizon on paired rows.

    ``wheel_fit``/``wheel_eval`` are already clipped streams.
    ``counts_fit`` is the fit phase count matrix; ``counts_eval`` is the
    contiguous calibration+evaluation matrix.  ``fit_bins`` indexes origins in
    ``counts_fit``; ``eval_bins`` maps ``current`` and ``shifted`` origin bin
    indices in ``counts_eval``.  Neural arms are enabled exactly when all four
    are supplied.
    """
    neural = counts_fit is not None or counts_eval is not None or fit_bins is not None or eval_bins is not None
    if neural:
        require(counts_fit is not None and counts_eval is not None
                and fit_bins is not None and eval_bins is not None,
                "The neural arm needs both count streams and both bin maps")
    fit_y = targets(wheel_fit["wheel_t"], wheel_fit["wheel_x"], fit_origins_s, horizon_ms)
    eval_y = targets(wheel_eval["wheel_t"], wheel_eval["wheel_x"], eval_origins_s, horizon_ms)
    xb_fit = behavior_matrix(wheel_fit["wheel_t"], wheel_fit["wheel_x"], trials_fit, fit_origins_s)
    xb_eval = behavior_matrix(wheel_eval["wheel_t"], wheel_eval["wheel_x"], trials_eval, eval_origins_s)
    fit_ok = fit_y["valid"].copy()
    eval_ok = eval_y["valid"].copy()
    current_fit = current_eval = shifted_fit = shifted_eval = None
    if neural:
        fit_bins = np.asarray(fit_bins, dtype=np.int64)
        require(len(fit_bins) == len(fit_origins_s), "Fit bin map differs from the fit origins")
        current_fit = neural_columns(counts_fit, fit_bins)
        shifted_fit = neural_columns(counts_fit, fit_bins - SHIFT_S)
        current_bins = np.asarray(eval_bins["current"], dtype=np.int64)
        shifted_bins = np.asarray(eval_bins["shifted"], dtype=np.int64)
        require(len(current_bins) == len(eval_origins_s) and len(shifted_bins) == len(eval_origins_s),
                "Evaluation bin maps differ from the evaluation origins")
        current_eval = neural_columns(counts_eval, current_bins)
        shifted_eval = neural_columns(counts_eval, shifted_bins)
        fit_ok &= np.isfinite(current_fit).all(axis=1) & np.isfinite(shifted_fit).all(axis=1)
        eval_ok &= np.isfinite(current_eval).all(axis=1) & np.isfinite(shifted_eval).all(axis=1)
    fit_rows = np.flatnonzero(fit_ok)
    eval_rows = np.flatnonzero(eval_ok)
    require(len(fit_rows) >= 2, "No paired fit rows remain")
    require(len(eval_rows) >= 1, "No paired evaluation rows remain")
    behavior_selection = select_behavior(xb_fit[fit_rows], fit_y["target"][fit_rows])
    behavior = fit_behavior(xb_fit[fit_rows], fit_y["target"][fit_rows], behavior_selection)
    base_eval = behavior.predict(xb_eval[eval_rows])
    train_mean = float(fit_y["target"][fit_rows].mean())
    arms = {
        "behavior_only": base_eval,
        "fit_target_mean": np.full(len(eval_rows), train_mean),
        "persistence": xb_eval[eval_rows, 0],
    }
    diagnostics = {
        "fit_rows": int(len(fit_rows)),
        "eval_rows": int(len(eval_rows)),
        "fit_target_missing": int((~fit_y["valid"]).sum()),
        "eval_target_missing": int((~eval_y["valid"]).sum()),
        "behavior_selection": behavior_selection,
        "behavior_kind": behavior.kind,
        "task_events": trials_fit is not None and trials_eval is not None,
    }
    if neural:
        correction_selection = select_correction(xb_fit[fit_rows], behavior_selection,
                                                 fit_y["target"][fit_rows], current_fit[fit_rows])
        penalty = correction_selection["selected"]
        basis = pca_fit(current_fit[fit_rows], PRIMARY_DIM)
        residual = fit_y["target"][fit_rows] - behavior.predict(xb_fit[fit_rows])
        if penalty is None:
            neural_eval = base_eval.copy()
            shifted_pred = base_eval.copy()
        else:
            correction = correction_fit(pca_apply(basis, current_fit[fit_rows]), residual, penalty)
            neural_eval = base_eval + correction.predict(pca_apply(basis, current_eval[eval_rows]))
            shifted_correction = correction_fit(pca_apply(basis, shifted_fit[fit_rows]), residual, penalty)
            shifted_pred = base_eval + shifted_correction.predict(pca_apply(basis, shifted_eval[eval_rows]))
        arms["behavior_plus_neural"] = neural_eval
        arms["behavior_plus_past_shift"] = shifted_pred
        curve = dimension_curve(xb_fit[fit_rows], fit_y["target"][fit_rows], current_fit[fit_rows],
                                current_eval[eval_rows], xb_eval[eval_rows], eval_y["target"][eval_rows],
                                behavior_selection, behavior)
        diagnostics.update({
            "correction_selection": correction_selection,
            "correction_penalty": penalty,
            "neural_columns": int(current_fit.shape[1]),
            "pca_dim": PRIMARY_DIM,
            "past_shift_s": SHIFT_S,
            "correction_zero_identity": bool(np.array_equal(neural_eval, base_eval)),
            "dimension_curve": curve,
            "d_neural": d_neural_from_curve(curve),
        })
    scores = {name: score(value, eval_y["target"][eval_rows]) for name, value in arms.items()}
    return {"horizon_ms": int(horizon_ms), "scores": scores, "diagnostics": diagnostics,
            "eval_origins": eval_origins_s[eval_rows].tolist(),
            "fit_targets": fit_y["target"][fit_rows].tolist(),
            "eval_targets": eval_y["target"][eval_rows].tolist()}


def primary_gate(behavior, neural, shift, positive_mice: int, *, required_mice: int = 6,
                 required_wins: int = 5, min_relative_gain: float = 0.02,
                 max_mean_guard_loss: float = 0.03, max_single_guard_loss: float = 0.10) -> dict:
    """Frozen 5 s gate over equal-mouse paired MSE vectors.

    ``behavior``, ``neural`` and ``shift`` are per-mouse MSE lists.  A positive
    gate requires a strictly lower neural MSE than both controls, at least five
    strict mouse wins, at least 2% equal-mouse mean relative gain, and at least
    five mice with a positive selected neural correction.
    """
    require(len(behavior) == len(neural) == len(shift) and len(behavior) > 0,
            "Primary gate vectors must align")
    gain = paired_stats(behavior, neural)
    shift_gain = paired_stats(shift, neural)
    means = {"behavior_only": float(np.mean(behavior)),
             "behavior_plus_neural": float(np.mean(neural)),
             "behavior_plus_past_shift": float(np.mean(shift))}
    guard = bool(gain["equal_mouse_mean_relative_gain"] is not None
                 and gain["equal_mouse_mean_relative_gain"] >= -max_mean_guard_loss
                 and gain["worst_mouse_relative_gain"] >= -max_single_guard_loss)
    supports = bool(len(behavior) == required_mice and positive_mice >= required_wins
                    and gain["wins"] >= required_wins
                    and gain["equal_mouse_mean_relative_gain"] is not None
                    and gain["equal_mouse_mean_relative_gain"] >= min_relative_gain
                    and means["behavior_plus_neural"] < means["behavior_only"]
                    and means["behavior_plus_neural"] < means["behavior_plus_past_shift"])
    if len(behavior) != required_mice:
        status = "engineering_incomplete"
    elif positive_mice < required_wins:
        status = "not_identified_no_positive_neural_correction"
    elif supports:
        status = "supported"
    else:
        status = "not_supported_at_primary_5s"
    return {"n_mice": len(behavior), "positive_neural_correction_mice": int(positive_mice),
            "mean_mse": means, "neural_vs_behavior": gain, "neural_vs_shift": shift_gain,
            "guard_pass": guard, "supports": supports, "status": status}
