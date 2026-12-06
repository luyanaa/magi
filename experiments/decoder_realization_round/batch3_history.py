"""D6-pre: conditional full-state long-history closure probe.

Scientific question
-------------------
The D5.3 ``IntegratedMAGIDGenerator`` already realizes a complete explicit Markov
state ``Z_u = (x_u, x_{u-H}, s_u, s_{u-H}, o_u, o_perp,u, r_u, e_u)``.  D6-pre asks
whether *strictly past* histories add a reproducible conditional mean correction
to the generator's colored observation residual ``e`` once that complete state is
available.  The probe is deliberately NOT a direct multi-step forecast head:

* Every arm starts from the same fitted generator, the same filtered ``e``
  initialization, and the same per-arm ``np.random.default_rng(seed)`` stream.
* The head predicts only a bounded one-macro-step closure residual, which is added
  to ``e`` at the next macro endpoint.  The corrected ``e`` is written back into
  ``IntegratedState`` and the generator is called again for the next macro step.
  Histories for later steps therefore contain generated, not observed, values.
* No generator parameter, feature basis, ridge coefficient, or clipping bound is
  fitted on the held-out test block.  ``fit_history_heads`` reads data through
  ``cal_end`` only; test arrays are retained solely so that ``roll_history_paths``
  can build a causal state prefix at an arbitrary origin.

Arms
----
``Filtered``
    The unmodified D5.3 generator with filtered ``e`` initialization (reference).
``Markov``
    The same generator plus a regularized Z-only closure head.
``Trace``
    ``Markov`` features plus multiscale exponential traces of strict past ``e``.
``TDEPCA``
    ``Markov`` features plus train-only PCA scores of lagged residual vectors.
``LagY``
    ``Markov`` features plus train-only PCA scores of strict past standardized ``y``.

All four corrected arms share the same closure target, fit/cal origin grid, feature
standardization rule, ridge alpha grid, target basis, and clipping rule.  The only
difference is the history block, which keeps the comparison matched.  The toy
cohort's known stimulus schedule is encoded once (origin and target phase harmonics)
and given identically to every arm; it uses only ``first_frame``/``half_period``
record metadata and never future neural observations.

Feature layout
--------------
The matched Markov base keeps **every raw standardized dimension** of the current
``o_perp``, ``r`` and ``e`` vectors, together with ``x``, ``x_prev``, ``s``,
``s_prev``, ``o`` and the shared schedule harmonics.  No current state direction is
projected away, so a history block cannot substitute for a dropped current-state
coordinate.  Only the closure target and the optional history blocks are compressed:
``Trace`` uses the target PCA basis, ``TDEPCA`` uses a train-only PCA of stacked
lagged residuals, and ``LagY`` uses a train-only PCA of standardized lagged ``y``.
Physical lags are capped by the actual fit support (``fit_macros - 2`` at most).

Closure target
--------------
For an origin frame ``u`` (not necessarily macro aligned), with filtered ``e_hat``:

    Y_u = e_hat[u + H] - diag(phi)^H e_hat[u]

where ``phi = gen.R_phi_``.  The target mean is removed before fitting (the probe
does not inject a constant drift); the ridge head predicts zero-mean conditional
deviations in a train-only target PCA subspace.  Corrections are clipped per channel
to four fit-target standard deviations.  Predictions are added at frame ``u + H``
and to the macro-end ``IntegratedState.e``, so generated histories feed later
macro steps and recursive closure is genuine.

Protocol
--------
``protocol`` is accepted for provenance.  Only ``protocol["history_grid"]`` may
override defaults (``max_lag_macro_cap``, ``min_fit_rows``, ``stride_frames``,
``history_lags_macro``, ``trace_taus_macro``, ``lagy_lags_macro``, ``target_rank``,
``tdepca_ranks``, ``lagy_rank``, ``alpha_grid``, ``feature_clip``,
``correction_clip_std``).  All other protocol keys are ignored by the grid and
recorded by name only; this is the documented "grid may be ignored" escape hatch.

API
---
``fit_history_heads(gen, p, rec, protocol) -> HistoryProbe``
    ``gen`` is a fitted ``IntegratedMAGIDGenerator``; ``p`` is a
    ``d2_orthogonal_coupled_residual._prepare_record`` dictionary.  The returned
    probe exposes ``.metadata`` (JSON-scalar dictionary with exact fit/cal slices,
    origin grids, selected parameters, and held-out cal scores) and ``.arms``.

``roll_history_paths(probe, origins, steps, draws, seed) -> dict[str, ndarray]``
    Each value has shape ``(draws, n_origins, steps * H, C)``.  Output frame
    ``(u, t)`` corresponds to generator frame ``u + t + 1``; corrections occur at
    ``u + H, u + 2H, ...``.  Origins may be any common test times (integer frames);
    all observed prefix data used for initialization is at or before the origin.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import eigh

from decoder.integrated_magi_d import IntegratedMAGIDGenerator, IntegratedState
from decoder.orthogonal_anchor import orthogonal_residual_std

ARM_ORDER: Tuple[str, ...] = ("Filtered", "Markov", "Trace", "TDEPCA", "LagY")
HISTORY_ARMS: Tuple[str, ...] = ("Trace", "TDEPCA", "LagY")
CORRECTED_ARMS: Tuple[str, ...] = ("Markov", "Trace", "TDEPCA", "LagY")

_DEFAULT_HISTORY_LAGS = (1, 2, 3, 4, 6, 8)
_DEFAULT_TRACE_TAUS = (1, 2, 4, 8)
_DEFAULT_LAGY_LAGS = (1, 2, 4, 8)
_DEFAULT_ALPHA_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
_DEFAULT_TDEPCA_RANKS = (2, 4, 8)
_EPS = 1e-12


# --------------------------------------------------------------------------------------
# Causal colored + white observation filter
# --------------------------------------------------------------------------------------
def filter_ar1_white(
    w: np.ndarray,
    phi: np.ndarray,
    innovation_var: np.ndarray,
    observation_var: np.ndarray,
    init_var: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-channel causal Kalman filter for ``e_{t+1}=phi*e_t+eps``, ``w=e+nu``.

    This is the diagonal-marginal filter used equally by every D6 arm.  The state
    transition is diagonal AR(1); the observation is the scalar residual
    ``w_t = y_std,t - (r_t + o_perp,t)`` with white variance ``observation_var``.
    No future sample is touched: ``out[t]`` depends only on ``w[:t+1]``.

    If both innovation and observation variances vanish for a channel, the filter
    degenerates safely to the identity ``e_hat = w`` for that channel.
    """
    arr = np.asarray(w, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("w must be (T, C)")
    T, C = arr.shape
    phi = np.asarray(phi, dtype=np.float64).reshape(C)
    q = np.maximum(np.asarray(innovation_var, dtype=np.float64).reshape(C), 0.0)
    r_obs = np.maximum(np.asarray(observation_var, dtype=np.float64).reshape(C), 0.0)
    if not (np.isfinite(phi).all() and np.isfinite(q).all() and np.isfinite(r_obs).all()):
        raise ValueError("filter parameters must be finite")
    phi = np.clip(phi, -0.9999, 0.9999)

    if init_var is None:
        denom = np.maximum(1.0 - phi * phi, 1e-6)
        P = q / denom
    else:
        P = np.maximum(np.asarray(init_var, dtype=np.float64).reshape(C), 0.0)
    m = np.zeros(C, dtype=np.float64)
    out = np.empty_like(arr)
    var_out = np.empty_like(arr)

    for t in range(T):
        pred_m = phi * m
        pred_P = phi * phi * P + q
        S = pred_P + r_obs
        # S == 0 means no latent or observation noise: copy the observation.
        K = np.divide(pred_P, S, out=np.ones_like(S), where=S > _EPS)
        m = pred_m + K * (arr[t] - pred_m)
        P = np.maximum((1.0 - K) * pred_P, 0.0)
        out[t] = m
        var_out[t] = P
    return out, var_out


def _generator_e_filter_parameters(gen: IntegratedMAGIDGenerator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw fit-only AR(1) parameters used by the shared ``e`` state filter.

    The D5.3 variance-budget scale is a sampling-amplitude knob, not part of the
    state estimator, so the filter uses the fitted ``R_phi`` and the fitted
    innovation/white variances (including the low-rank marginal contribution).
    """
    if gen.R_phi_ is None or gen.sig_eps_diag_ is None or gen.B_eps_ is None or gen.sig_nu_ is None:
        raise RuntimeError("IntegratedMAGIDGenerator must be fitted before D6 history probing")
    phi = np.asarray(gen.R_phi_, dtype=np.float64)
    C = int(phi.size)
    B = np.asarray(gen.B_eps_, dtype=np.float64)
    if B.ndim != 2 or B.shape[0] != C:
        raise ValueError("B_eps_ must have shape (C, r)")
    q = np.maximum(np.asarray(gen.sig_eps_diag_, dtype=np.float64).reshape(C), 0.0) ** 2
    if B.shape[1] > 0:
        q = q + np.sum(B * B, axis=1)
    obs_var = np.maximum(np.asarray(gen.sig_nu_, dtype=np.float64).reshape(C), 0.0) ** 2
    return np.clip(phi, -0.9999, 0.9999), np.maximum(q, 0.0), obs_var


# --------------------------------------------------------------------------------------
# Causal sequence precomputation
# --------------------------------------------------------------------------------------
def _causal_state_sequences(
    gen: IntegratedMAGIDGenerator,
    data: Mapping[str, Any],
    end_frame: int,
) -> Dict[str, np.ndarray]:
    """Precompute causal full-state component sequences through ``end_frame``.

    All components at frame ``t`` are functions of observations ``<= t``.  A caller
    may therefore compute this once to ``max(origins)`` and index every earlier
    origin; no per-origin prefix re-initialization is performed.
    """
    if gen.chart is None or gen.decoder is None or gen.adaptive_anchor is None:
        raise RuntimeError("IntegratedMAGIDGenerator must be fitted before causal sequencing")
    end = int(end_frame)
    if end < 0:
        raise ValueError("end_frame must be >= 0")
    y_std = np.asarray(data["y_std"], dtype=np.float64)
    x = np.asarray(data["x"], dtype=np.float64)
    s = np.asarray(data["s"], dtype=np.float64)
    o = np.asarray(data["o"], dtype=np.float64)
    if y_std.ndim != 2 or x.shape[0] != y_std.shape[0] or s.shape[0] != y_std.shape[0] or o.shape[0] != y_std.shape[0]:
        raise ValueError("y_std/x/s/o must share the same frame axis")
    if end >= y_std.shape[0]:
        raise ValueError(f"end_frame {end} outside stored frames {y_std.shape[0]}")
    sl = slice(0, end + 1)
    y = y_std[sl]
    x = x[sl]
    s = s[sl]
    o = o[sl]

    z = orthogonal_residual_std(gen.chart, y)
    o_prev_pred, _ = gen.adaptive_anchor.anchor.predict_sequence(z)
    o_perp = gen._project_perp(gen.adaptive_anchor.anchor.step(o_prev_pred, z))
    r, _ = gen.decoder.stateful.predict_mean_sequence(x, s, o, dt=gen.dt_)
    w = y - (r + o_perp)
    phi, q, obs_var = _generator_e_filter_parameters(gen)
    e_hat, _ = filter_ar1_white(w, phi, q, obs_var)
    return {
        "y_std": y,
        "x": x,
        "s": s,
        "o": o,
        "o_perp": o_perp,
        "r": r,
        "e": e_hat,
    }


def _state_at(
    seq: Mapping[str, np.ndarray],
    u: int,
    H: int,
    C: int,
    B_lag: int,
) -> IntegratedState:
    if u < H:
        raise ValueError(f"origin {u} must be >= H={H}")
    if u >= seq["x"].shape[0]:
        raise ValueError(f"origin {u} exceeds causal sequence length {seq['x'].shape[0]}")
    zeros_psi = np.zeros((C, B_lag), dtype=np.float64)
    return IntegratedState(
        x=np.array(seq["x"][u], dtype=np.float64, copy=True),
        x_prev=np.array(seq["x"][u - H], dtype=np.float64, copy=True),
        s=np.array(seq["s"][u], dtype=np.float64, copy=True),
        s_prev=np.array(seq["s"][u - H], dtype=np.float64, copy=True),
        o=np.array(seq["o"][u], dtype=np.float64, copy=True),
        o_perp=np.array(seq["o_perp"][u], dtype=np.float64, copy=True),
        r=np.array(seq["r"][u], dtype=np.float64, copy=True),
        e=np.array(seq["e"][u], dtype=np.float64, copy=True),
        psi=zeros_psi,
    )


def _gather_lags(arr: np.ndarray, origins: np.ndarray, lags: np.ndarray, H: int) -> np.ndarray:
    """Return ``(n_origins, n_lags, C)`` strict-past samples at ``u - lag*H``."""
    idx = np.asarray(origins, dtype=np.int64)[:, None] - int(H) * np.asarray(lags, dtype=np.int64)[None, :]
    if idx.size and int(idx.min()) < 0:
        raise ValueError(f"history lag exceeds prefix support (min index {int(idx.min())})")
    return np.asarray(arr[idx], dtype=np.float64)


# --------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------
def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _phase_features(frames: np.ndarray, first_frame: float, half_period: float) -> np.ndarray:
    """Eight causal schedule harmonics at ``frames`` (zeros when non-periodic)."""
    rows = np.asarray(frames, dtype=np.float64).reshape(-1)
    hp = _as_float(half_period, math.inf)
    if not (math.isfinite(hp) and hp > 0.0):
        return np.zeros((rows.size, 8), dtype=np.float64)
    ff = _as_float(first_frame, 0.0)
    period = 2.0 * hp
    phase = 2.0 * math.pi * np.mod((rows - ff) / period, 1.0)
    cols: List[np.ndarray] = []
    for k in range(1, 5):
        cols.extend((np.sin(k * phase), np.cos(k * phase)))
    return np.column_stack(cols)


def _base_features(
    x: np.ndarray,
    x_prev: np.ndarray,
    s: np.ndarray,
    s_prev: np.ndarray,
    o: np.ndarray,
    o_perp: np.ndarray,
    r: np.ndarray,
    e: np.ndarray,
    phase_now: np.ndarray,
    phase_next: np.ndarray,
) -> np.ndarray:
    """Complete-state features with every raw standardized current dimension.

    The D6 blocker fix requires the matched Markov base to condition on the full
    current ``o_perp``, ``r`` and ``e`` vectors, not a low-rank projection that a
    history block could replace.  These arrays are already in standardized-y units;
    the ridge feature standardizer below only rescales columns for conditioning.
    """
    blocks = [
        np.asarray(x, dtype=np.float64),
        np.asarray(x_prev, dtype=np.float64),
        np.asarray(s, dtype=np.float64),
        np.asarray(s_prev, dtype=np.float64),
        np.asarray(o, dtype=np.float64),
        np.asarray(o_perp, dtype=np.float64),
        np.asarray(r, dtype=np.float64),
        np.asarray(e, dtype=np.float64),
        np.asarray(phase_now, dtype=np.float64),
        np.asarray(phase_next, dtype=np.float64),
    ]
    return np.column_stack(blocks)


def _trace_block(past_e: np.ndarray, taus: Sequence[float], target_basis: np.ndarray) -> np.ndarray:
    """Multiscale exponential traces of strict past ``e`` (excluding the current frame)."""
    if past_e.shape[1] == 0 or len(taus) == 0:
        return np.zeros((past_e.shape[0], 0), dtype=np.float64)
    lags = np.arange(1, past_e.shape[1] + 1, dtype=np.float64)
    cols: List[np.ndarray] = []
    for tau in taus:
        weights = np.exp(-(lags - 1.0) / max(float(tau), 1e-6))
        weights = weights / float(np.sum(weights))
        trace = np.einsum("nlc,l->nc", past_e, weights)
        cols.append(trace @ target_basis)
    return np.column_stack(cols)


def _lag_vector(past_e: np.ndarray, lags: Sequence[int]) -> np.ndarray:
    if len(lags) == 0:
        return np.zeros((past_e.shape[0], 0), dtype=np.float64)
    return np.concatenate([past_e[:, int(lag) - 1, :] for lag in lags], axis=1)


def _fit_lag_pca(past_e_fit: np.ndarray, lags: Sequence[int]) -> Dict[str, Any]:
    vec = _lag_vector(past_e_fit, lags)
    mean = np.mean(vec, axis=0) if vec.size else np.zeros(vec.shape[1], dtype=np.float64)
    scale = np.std(vec, axis=0) if vec.size else np.ones(vec.shape[1], dtype=np.float64)
    scale = np.where(scale > 1e-8, scale, 1.0)
    z = (vec - mean[None, :]) / scale[None, :]
    z = np.clip(z, -8.0, 8.0)
    if z.shape[1] == 0:
        return {
            "mean": mean,
            "scale": scale,
            "components": np.zeros((0, 0), dtype=np.float64),
            "explained_variance_ratio": np.zeros(0, dtype=np.float64),
        }
    _, svals, vt = np.linalg.svd(z, full_matrices=False)
    energy = svals * svals
    total = float(np.sum(energy))
    ratio = energy / total if total > 0.0 else np.zeros_like(energy)
    return {
        "mean": mean,
        "scale": scale,
        "components": vt.T,
        "explained_variance_ratio": ratio,
    }


def _lag_pca_block(past_e: np.ndarray, lags: Sequence[int], model: Mapping[str, Any], rank: int) -> np.ndarray:
    vec = _lag_vector(past_e, lags)
    z = (vec - np.asarray(model["mean"])[None, :]) / np.asarray(model["scale"])[None, :]
    z = np.clip(z, -8.0, 8.0)
    comp = np.asarray(model["components"], dtype=np.float64)
    r = min(int(rank), comp.shape[1])
    if r <= 0:
        return np.zeros((past_e.shape[0], 0), dtype=np.float64)
    return z @ comp[:, :r]


def _fit_y_pca(y_fit: np.ndarray, rank: int) -> Dict[str, Any]:
    y = np.asarray(y_fit, dtype=np.float64)
    mean = np.mean(y, axis=0)
    centered = y - mean[None, :]
    _, svals, vt = np.linalg.svd(centered, full_matrices=False)
    energy = svals * svals
    total = float(np.sum(energy))
    ratio = energy / total if total > 0.0 else np.zeros_like(energy)
    r = max(1, min(int(rank), vt.shape[0], vt.shape[1]))
    return {
        "mean": mean,
        "components": vt[:r].T,
        "explained_variance_ratio": ratio[:r],
    }


def _y_pca_scores(y: np.ndarray, model: Mapping[str, Any]) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64)
    return (arr - np.asarray(model["mean"])[None, :]) @ np.asarray(model["components"], dtype=np.float64)


def _lagy_block(past_y: np.ndarray, lags: Sequence[int], y_model: Mapping[str, Any]) -> np.ndarray:
    """PCA scores of strict past standardized ``y`` at macro lags."""
    if len(lags) == 0 or past_y.shape[1] == 0:
        return np.zeros((past_y.shape[0], 0), dtype=np.float64)
    # past_y is already gathered at the requested positive lags in order.
    selected = [past_y[:, int(lag) - 1, :] for lag in lags]
    scores = [_y_pca_scores(block, y_model) for block in selected]
    return np.column_stack(scores)


def _standardizer(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.mean(X, axis=0)
    scale = np.std(X, axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    return mean, scale


def _standardize(X: np.ndarray, mean: np.ndarray, scale: np.ndarray, clip: float) -> np.ndarray:
    z = (np.asarray(X, dtype=np.float64) - mean[None, :]) / scale[None, :]
    z = np.clip(z, -float(clip), float(clip))
    return np.nan_to_num(z, nan=0.0, posinf=float(clip), neginf=-float(clip))


class _RidgeSolver:
    """No-intercept ridge solver with one eigendecomposition reused over alphas.

    For ``n`` rows and ``d`` standardized features, the primal Gram matrix is
    diagonalized when ``d <= n`` and the dual row Gram matrix when ``d > n``.
    Solving for any number of ridge penalties then costs only matrix products, so
    the calibration alpha grid does not repeat an O(d^3) or O(n^3) solve.
    """

    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.n, self.d = X.shape
        self.dual = self.d > self.n
        self.y_cols = int(Y.shape[1])
        self.X: Optional[np.ndarray] = None
        self.evals: Optional[np.ndarray] = None
        self.evecs: Optional[np.ndarray] = None
        self.xty: Optional[np.ndarray] = None
        self.yproj: Optional[np.ndarray] = None
        if self.d == 0:
            return
        if self.dual:
            gram = X @ X.T
            evals, evecs = eigh(gram, check_finite=False)
            self.X = np.asarray(X, dtype=np.float64)
            self.evals = np.maximum(evals, 0.0)
            self.evecs = evecs
            self.yproj = evecs.T @ Y
        else:
            gram = X.T @ X
            evals, evecs = eigh(gram, check_finite=False)
            self.evals = np.maximum(evals, 0.0)
            self.evecs = evecs
            self.xty = X.T @ Y

    def solve(self, alpha: float) -> np.ndarray:
        if self.d == 0:
            return np.zeros((0, self.y_cols), dtype=np.float64)
        assert self.evals is not None and self.evecs is not None
        ridge = max(float(alpha), 1e-10)
        inv = 1.0 / (self.evals + ridge)
        if self.dual:
            assert self.X is not None and self.yproj is not None
            return self.X.T @ (self.evecs @ (inv[:, None] * self.yproj))
        assert self.xty is not None
        return self.evecs @ (inv[:, None] * (self.evecs.T @ self.xty))


# --------------------------------------------------------------------------------------
# Heads and probe
# --------------------------------------------------------------------------------------
@dataclass
class _RidgeHead:
    name: str
    alpha: float
    rank: Optional[int]
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    coef_: np.ndarray
    target_basis: np.ndarray
    target_scale: np.ndarray
    correction_clip: np.ndarray
    feature_clip: float
    fit_nmse: float
    cal_nmse: Optional[float]
    feature_dim: int
    history_dim: int

    def predict(self, features: np.ndarray) -> np.ndarray:
        z = _standardize(features, self.feature_mean, self.feature_scale, self.feature_clip)
        scores = (z @ self.coef_) * self.target_scale[None, :]
        pred = scores @ self.target_basis.T
        return np.clip(pred, -self.correction_clip[None, :], self.correction_clip[None, :])


@dataclass
class HistoryProbe:
    gen: IntegratedMAGIDGenerator
    data: Mapping[str, Any]
    arms: Dict[str, Optional[_RidgeHead]]
    metadata: Dict[str, Any]
    H: int
    dt: float
    channels: int
    target_basis: np.ndarray
    target_scale: np.ndarray
    target_mean: np.ndarray
    max_lag: int
    history_lags: Tuple[int, ...]
    trace_taus: Tuple[int, ...]
    lagy_lags: Tuple[int, ...]
    phase: Dict[str, float]
    tau_values: Dict[str, Tuple[float, ...]]

    def arm_names(self) -> Tuple[str, ...]:
        return tuple(name for name in ARM_ORDER if name in self.arms)


def _protocol_grid(protocol: Any) -> Dict[str, Any]:
    if not isinstance(protocol, Mapping):
        return {}
    grid = protocol.get("history_grid")
    return dict(grid) if isinstance(grid, Mapping) else {}


def _values(values: Any) -> Tuple[Any, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes)):
        return (values,)
    try:
        return tuple(values)
    except TypeError:
        return (values,)


def _bounded_ints(values: Any, cap: int) -> Tuple[int, ...]:
    out: List[int] = []
    for value in _values(values):
        v = int(value)
        if v >= 1:
            out.append(min(v, int(cap)))
    return tuple(sorted(set(out)))


def _bounded_floats(values: Any, cap: int) -> Tuple[float, ...]:
    out: List[float] = []
    for value in _values(values):
        v = float(value)
        if v > 0.0:
            out.append(min(v, float(cap)))
    return tuple(sorted(set(out)))


def _select_fit_origins(
    fit_start: int,
    fit_end: int,
    H: int,
    stride: int,
    min_rows: int,
    lag_cap: int,
) -> Tuple[np.ndarray, int]:
    """Choose the longest history support with at least ``min_rows`` fit origins."""
    for max_lag in range(int(lag_cap), 0, -1):
        start = int(fit_start) + max_lag * int(H)
        stop = int(fit_end) - int(H)
        if stop <= start:
            continue
        origins = np.arange(start, stop, int(stride), dtype=np.int64)
        if origins.size >= int(min_rows):
            return origins, max_lag
    # Relax the row requirement only after every lag has been tried.
    for max_lag in range(int(lag_cap), 0, -1):
        start = int(fit_start) + max_lag * int(H)
        stop = int(fit_end) - int(H)
        if stop <= start:
            continue
        origins = np.arange(start, stop, int(stride), dtype=np.int64)
        if origins.size:
            return origins, max_lag
    raise ValueError(
        "no fit origins support even a one-macro history; "
        f"fit frames [{fit_start}, {fit_end}), H={H}, stride={stride}"
    )


def _empty_roll(draws: int, n_origins: int, steps: int, H: int, C: int) -> Dict[str, np.ndarray]:
    return {name: np.empty((draws, n_origins, steps * H, C), dtype=np.float64) for name in ARM_ORDER}


def _roll_one_arm(
    probe: HistoryProbe,
    arm: str,
    origins: np.ndarray,
    seq: Mapping[str, np.ndarray],
    steps: int,
    draws: int,
    seed: int,
) -> np.ndarray:
    gen = probe.gen
    H = probe.H
    C = probe.channels
    n_origins = int(origins.size)
    batch = int(draws) * n_origins
    if batch == 0 or steps == 0:
        return np.empty((draws, n_origins, steps * H, C), dtype=np.float64)

    states = [_state_at(seq, int(u), H, C, gen.B) for u in origins]
    st = gen._stack_batch_states(states, int(draws))
    head = probe.arms.get(arm)

    # Strict-past buffers.  ``curr_*`` is the origin frame and is part of the
    # Markov state (or observed y); printed history starts at lag 1.
    L = int(probe.max_lag)
    lag_ids = np.arange(1, L + 1, dtype=np.int64)
    past_e_obs = _gather_lags(seq["e"], origins, lag_ids, H)  # (N, L, C)
    past_y_obs = _gather_lags(seq["y_std"], origins, lag_ids, H)
    curr_e = np.repeat(seq["e"][origins][None, :, :], int(draws), axis=0).reshape(batch, C)
    curr_y = np.repeat(seq["y_std"][origins][None, :, :], int(draws), axis=0).reshape(batch, C)
    past_e = np.repeat(past_e_obs[None, :, :, :], int(draws), axis=0).reshape(batch, L, C)
    past_y = np.repeat(past_y_obs[None, :, :, :], int(draws), axis=0).reshape(batch, L, C)

    y_model = getattr(probe, "_y_model", None)
    lag_model = getattr(probe, "_lag_model", None)
    lag_lags = probe.tau_values.get("tdepca_lags", ())
    tdepca_rank = 0 if head is None or head.rank is None else int(head.rank)

    rng = np.random.default_rng(int(seed))
    out = np.empty((batch, steps * H, C), dtype=np.float64)

    for step in range(int(steps)):
        base_now = int(step) * H
        target_frames = origins + base_now + H
        frames_now = np.tile(origins + base_now, int(draws))
        frames_next = np.tile(target_frames, int(draws))
        phase_now = _phase_features(frames_now, probe.phase["first_frame"], probe.phase["half_period"])
        phase_next = _phase_features(frames_next, probe.phase["first_frame"], probe.phase["half_period"])
        base = _base_features(
            st.x, st.x_prev, st.s, st.s_prev, st.o, st.o_perp, st.r, st.e,
            phase_now, phase_next,
        )

        correction = np.zeros((batch, C), dtype=np.float64)
        if head is not None:
            blocks = [base]
            if arm == "Trace":
                blocks.append(_trace_block(past_e, probe.trace_taus, probe.target_basis))
            elif arm == "TDEPCA":
                if lag_model is None:
                    raise RuntimeError("TDEPCA model missing from probe")
                blocks.append(_lag_pca_block(past_e, lag_lags, lag_model, tdepca_rank))
            elif arm == "LagY":
                if y_model is None:
                    raise RuntimeError("LagY model missing from probe")
                blocks.append(_lagy_block(past_y, probe.lagy_lags, y_model))
            correction = head.predict(np.column_stack(blocks))

        y_step, end_state = gen.rollout_simulate(
            st,
            n_macro_steps=1,
            num_samples=batch,
            rng=rng,
            stochastic=True,
        )
        if correction.size:
            y_step[:, -1, :] += correction
            end_state.e = end_state.e + correction
        out[:, base_now : base_now + H, :] = y_step
        st = end_state

        # Strict-past buffers are shifted only at macro boundaries.  The next
        # step's lag-1 item is the previous current-frame value; the newly
        # generated endpoint becomes the next current state and is visible
        # through IntegratedState (and as lag 1 one step later).
        if step + 1 < int(steps):
            new_e = np.array(st.e, dtype=np.float64, copy=True)
            new_y = np.array(y_step[:, -1, :], dtype=np.float64, copy=True)
            # For the next macro boundary, lag-1 history is the *previous*
            # current-frame value, not the newly generated endpoint.
            past_e = np.concatenate([curr_e[:, None, :], past_e[:, :-1, :]], axis=1)
            past_y = np.concatenate([curr_y[:, None, :], past_y[:, :-1, :]], axis=1)
            curr_e = new_e
            curr_y = new_y

    return out.reshape(int(draws), n_origins, steps * H, C)


def roll_history_paths(
    probe: HistoryProbe,
    origins: Sequence[int],
    steps: int,
    draws: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Roll all D6 arms autonomously from common origin frame(s).

    Returns one array per arm with shape ``(draws, n_origins, steps * H, C)``.
    The same seed yields the same generator innovation stream for every arm; arms
    differ only by the bounded closure correction written back into ``e``.
    """
    if not isinstance(probe, HistoryProbe):
        raise TypeError("probe must be a HistoryProbe returned by fit_history_heads")
    steps = int(steps)
    draws = int(draws)
    H = int(probe.H)
    C = int(probe.channels)
    if steps < 0:
        raise ValueError("steps must be >= 0")
    if draws < 1:
        raise ValueError("draws must be >= 1")
    arr = np.asarray(origins, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        return _empty_roll(draws, 0, steps, H, C)
    if np.any(arr < int(probe.max_lag) * H):
        raise ValueError(
            f"all origins must be >= max_lag*H={int(probe.max_lag) * H} for strict-past buffers"
        )
    if np.any(arr >= np.asarray(probe.data["y_std"]).shape[0]):
        raise ValueError("origin outside stored frame range")

    max_origin = int(arr.max())
    seq = _causal_state_sequences(probe.gen, probe.data, max_origin)
    out: Dict[str, np.ndarray] = {}
    for arm in probe.arm_names():
        out[arm] = _roll_one_arm(probe, arm, arr, seq, steps, draws, int(seed))
    return out


# --------------------------------------------------------------------------------------
# Fit
# --------------------------------------------------------------------------------------
def _fit_target_basis(Y_fit: np.ndarray, rank: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    C = Y_fit.shape[1]
    mean = np.mean(Y_fit, axis=0)
    dev = Y_fit - mean[None, :]
    if dev.shape[0] < 2 or C == 0:
        basis = np.eye(C, dtype=np.float64)[:, :1]
        return basis, np.ones(1, dtype=np.float64), mean, np.zeros(1, dtype=np.float64)
    _, svals, vt = np.linalg.svd(dev, full_matrices=False)
    r = max(1, min(int(rank), C, vt.shape[0]))
    basis = vt[:r].T
    scores = dev @ basis
    scale = np.std(scores, axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    energy = svals * svals
    total = float(np.sum(energy))
    ratio = energy / total if total > 0.0 else np.zeros_like(energy)
    return basis, scale, mean, ratio[:r]


def _feature_matrix(
    blocks: Sequence[np.ndarray],
) -> np.ndarray:
    return np.column_stack([np.asarray(block, dtype=np.float64) for block in blocks])


def fit_history_heads(
    gen: IntegratedMAGIDGenerator,
    p: Mapping[str, Any],
    rec: Mapping[str, Any],
    protocol: Mapping[str, Any] | None = None,
) -> HistoryProbe:
    """Fit the matched D6-pre full-state/history closure heads on fit and cal only.

    ``p`` must be the dictionary returned by
    ``d2_orthogonal_coupled_residual._prepare_record``.  No array beyond
    ``p["cal_end"]`` is consulted during fitting; the returned ``probe.metadata``
    records exact fit/cal frames, origin grids, history support, selected ridge
    parameters, and held-out calibration scores for every candidate.
    """
    if gen.chart is None or gen.decoder is None or gen.adaptive_anchor is None:
        raise RuntimeError("gen must be a fitted IntegratedMAGIDGenerator")
    if gen.step_frames_ <= 0 or gen.C_ <= 0:
        raise RuntimeError("gen.step_frames_ and gen.C_ must be positive")
    H = int(gen.step_frames_)
    C = int(gen.C_)
    dt = float(gen.dt_)
    y_std = np.asarray(p["y_std"], dtype=np.float64)
    if y_std.ndim != 2 or y_std.shape[1] != C:
        raise ValueError("p['y_std'] channel count does not match gen.C_")
    fs = int(p["fit_start"])
    fe = int(p["fit_end"])
    cs = int(p["cal_start"])
    ce = int(p["cal_end"])
    ts = int(p.get("test_start", ce))
    te0 = int(p.get("test_end", y_std.shape[0]))
    if not (0 <= fs < fe <= cs < ce <= y_std.shape[0]):
        raise ValueError("invalid fit/cal frame splits in p")
    if not np.isfinite(y_std[:ce]).all():
        raise ValueError("nonfinite fit/cal observations")

    grid = _protocol_grid(protocol)
    max_lag_cap = max(1, min(8, _as_int(grid.get("max_lag_macro_cap", 8), 8)))
    stride = max(1, _as_int(grid.get("stride_frames", max(1, H // 2)), max(1, H // 2)))
    min_rows = max(1, _as_int(grid.get("min_fit_rows", 4), 4))
    feature_clip = abs(_as_float(grid.get("feature_clip", 8.0), 8.0))
    correction_clip_std = abs(_as_float(grid.get("correction_clip_std", 4.0), 4.0))
    target_rank = max(1, _as_int(grid.get("target_rank", 8), 8))
    lagy_rank = max(1, _as_int(grid.get("lagy_rank", 8), 8))
    alpha_grid = tuple(
        float(v)
        for v in _values(grid.get("alpha_grid", _DEFAULT_ALPHA_GRID))
        if math.isfinite(float(v)) and float(v) >= 0.0
    )
    if not alpha_grid:
        alpha_grid = _DEFAULT_ALPHA_GRID
    tdepca_ranks = _bounded_ints(grid.get("tdepca_ranks", _DEFAULT_TDEPCA_RANKS), 64)

    fit_macros = max(1, (fe - fs) // H)
    lag_cap = min(max_lag_cap, max(1, fit_macros - 2))
    fit_origins, max_lag = _select_fit_origins(fs, fe, H, stride, min_rows, lag_cap)
    fit_origins = np.asarray(fit_origins, dtype=np.int64)

    # The full lag candidate set must be supported by the selected longest lag.
    history_lags = _bounded_ints(grid.get("history_lags_macro", _DEFAULT_HISTORY_LAGS), max_lag)
    trace_taus = _bounded_floats(grid.get("trace_taus_macro", _DEFAULT_TRACE_TAUS), max_lag)
    lagy_lags = _bounded_ints(grid.get("lagy_lags_macro", _DEFAULT_LAGY_LAGS), max_lag)
    if not history_lags:
        history_lags = (1,)
    if not trace_taus:
        trace_taus = (1.0,)
    if not lagy_lags:
        lagy_lags = (1,)
    L = int(max_lag)
    lag_ids = np.arange(1, L + 1, dtype=np.int64)

    cal_start = max(cs, max_lag * H)
    cal_stop = ce - H
    if cal_stop > cal_start:
        cal_origins = np.arange(cal_start, cal_stop, stride, dtype=np.int64)
    else:
        cal_origins = np.empty(0, dtype=np.int64)

    # Causal sequences only through the last calibration frame; the test block is
    # never read here.
    seq = _causal_state_sequences(gen, p, ce - 1)
    e_all = seq["e"]
    y_all = seq["y_std"]
    phi, q_e, obs_var = _generator_e_filter_parameters(gen)
    phi_h = np.power(np.maximum(phi, 0.0), H)

    def _target_rows(origins: np.ndarray) -> np.ndarray:
        return e_all[origins + H] - phi_h[None, :] * e_all[origins]

    Y_fit_raw = _target_rows(fit_origins)
    Y_cal_raw = _target_rows(cal_origins) if cal_origins.size else np.zeros((0, C), dtype=np.float64)

    basis_rank = min(target_rank, C, max(1, fit_origins.size - 1), max(1, 8))
    target_basis, target_scale, target_mean, target_explained = _fit_target_basis(Y_fit_raw, basis_rank)
    target_rank_eff = int(target_basis.shape[1])
    Y_fit_dev = Y_fit_raw - target_mean[None, :]
    Y_cal_dev = Y_cal_raw - target_mean[None, :]
    Y_fit_score = (Y_fit_dev @ target_basis) / target_scale[None, :]
    Y_cal_score = (Y_cal_dev @ target_basis) / target_scale[None, :]

    channel_scale = np.std(Y_fit_raw, axis=0)
    channel_scale = np.where(channel_scale > 1e-8, channel_scale, 1.0)
    corr_clip = np.maximum(correction_clip_std * np.std(Y_fit_raw - target_mean[None, :], axis=0), 1e-6)

    # Train-only LagY PCA on the fit window.
    y_model = _fit_y_pca(y_std[fs:fe], lagy_rank)
    phase_ff = _as_float(rec.get("first_frame", 0.0), 0.0)
    if not math.isfinite(phase_ff):
        phase_ff = 0.0
    phase_hp = _as_float(rec.get("half_period", math.inf), math.inf)

    def _past_blocks(origins: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        past_e = _gather_lags(e_all, origins, lag_ids, H)
        past_y = _gather_lags(y_all, origins, lag_ids, H)
        phase_now = _phase_features(origins, phase_ff, phase_hp)
        phase_next = _phase_features(origins + H, phase_ff, phase_hp)
        base = _base_features(
            seq["x"][origins], seq["x"][origins - H],
            seq["s"][origins], seq["s"][origins - H],
            seq["o"][origins], seq["o_perp"][origins],
            seq["r"][origins], seq["e"][origins],
            phase_now, phase_next,
        )
        trace = _trace_block(past_e, trace_taus, target_basis)
        lagy = _lagy_block(past_y, lagy_lags, y_model)
        return base, trace, lagy

    # Fit the TDEPCA basis only on fit origins; cal/roll use the same basis.
    past_e_fit = _gather_lags(e_all, fit_origins, lag_ids, H)
    lag_model = _fit_lag_pca(past_e_fit, history_lags)

    base_fit, trace_fit, lagy_fit = _past_blocks(fit_origins)
    lag_pca_fit = _lag_pca_block(
        past_e_fit, history_lags, lag_model, max(tdepca_ranks) if tdepca_ranks else 1
    )
    if cal_origins.size:
        base_cal, trace_cal, lagy_cal = _past_blocks(cal_origins)
        past_e_cal = _gather_lags(e_all, cal_origins, lag_ids, H)
        lag_pca_cal = _lag_pca_block(
            past_e_cal, history_lags, lag_model, max(tdepca_ranks) if tdepca_ranks else 1
        )
    else:
        base_cal = np.zeros((0, base_fit.shape[1]), dtype=np.float64)
        trace_cal = np.zeros((0, trace_fit.shape[1]), dtype=np.float64)
        lag_pca_cal = np.zeros((0, lag_pca_fit.shape[1]), dtype=np.float64)
        lagy_cal = np.zeros((0, lagy_fit.shape[1]), dtype=np.float64)

    # Construct each feature variant exactly once.  TDEPCA rank variants share the
    # same base matrix; only the lag-PCA prefix changes.  Alpha search below reuses
    # one eigendecomposition per variant instead of refitting for every penalty.
    trace_fit_full = _feature_matrix((base_fit, trace_fit))
    trace_cal_full = _feature_matrix((base_cal, trace_cal))
    lagy_fit_full = _feature_matrix((base_fit, lagy_fit))
    lagy_cal_full = _feature_matrix((base_cal, lagy_cal))
    max_rank = int(lag_pca_fit.shape[1])
    ranks = [int(r) for r in tdepca_ranks if 1 <= int(r) <= max_rank]
    if not ranks:
        ranks = [max(1, min(1, max_rank))]
    tdepca_variants: List[Tuple[Optional[int], np.ndarray, np.ndarray]] = []
    for r in ranks:
        tdepca_variants.append(
            (
                int(r),
                _feature_matrix((base_fit, lag_pca_fit[:, : int(r)])),
                _feature_matrix((base_cal, lag_pca_cal[:, : int(r)])),
            )
        )
    variant_specs: Dict[str, List[Tuple[Optional[int], np.ndarray, np.ndarray]]] = {
        "Markov": [(None, base_fit, base_cal)],
        "Trace": [(None, trace_fit_full, trace_cal_full)],
        "TDEPCA": tdepca_variants,
        "LagY": [(None, lagy_fit_full, lagy_cal_full)],
    }

    def _fit_select(
        name: str,
        variants: Sequence[Tuple[Optional[int], np.ndarray, np.ndarray]],
        base_dim: int,
    ) -> Tuple[_RidgeHead, Dict[str, Any]]:
        best: Optional[Dict[str, Any]] = None
        for rank, xf, xc in variants:
            if xf.shape[0] == 0:
                raise ValueError(f"no fit rows for arm {name}")
            fmean, fscale = _standardizer(xf)
            zf = _standardize(xf, fmean, fscale, feature_clip)
            solver = _RidgeSolver(zf, Y_fit_score)
            zc = _standardize(xc, fmean, fscale, feature_clip) if xc.shape[0] > 0 else None
            for alpha in alpha_grid:
                coef = solver.solve(float(alpha))
                pred_fit = ((zf @ coef) * target_scale[None, :]) @ target_basis.T
                fit_nmse = float(np.mean(((pred_fit - Y_fit_dev) / channel_scale[None, :]) ** 2))
                if zc is not None:
                    pred_cal = ((zc @ coef) * target_scale[None, :]) @ target_basis.T
                    cal_nmse = float(np.mean(((pred_cal - Y_cal_dev) / channel_scale[None, :]) ** 2))
                    if not np.isfinite(cal_nmse):
                        cal_nmse = None
                else:
                    cal_nmse = None
                score = float(cal_nmse) if cal_nmse is not None else fit_nmse
                if best is None or score < float(best["score"]) - 1e-15:
                    best = {
                        "score": score,
                        "alpha": float(alpha),
                        "rank": rank,
                        "xf": xf,
                        "xc": xc,
                        "feature_mean": fmean,
                        "feature_scale": fscale,
                        "fit_nmse": fit_nmse,
                        "cal_nmse": cal_nmse,
                    }
        assert best is not None
        alpha = float(best["alpha"])
        rank = best["rank"]
        xf = best["xf"]
        xc = best["xc"]
        fmean = best["feature_mean"]
        fscale = best["feature_scale"]
        zf = _standardize(xf, fmean, fscale, feature_clip)
        if xc.shape[0] > 0:
            zc = _standardize(xc, fmean, fscale, feature_clip)
            X_final = np.vstack([zf, zc])
            Y_final = np.vstack([Y_fit_score, Y_cal_score])
        else:
            X_final = zf
            Y_final = Y_fit_score
        final_solver = _RidgeSolver(X_final, Y_final)
        coef = final_solver.solve(alpha)
        # Refit residuals and the in-sample score are reported separately from the
        # held-out calibration score above.
        pred_fit_refit = ((zf @ coef) * target_scale[None, :]) @ target_basis.T
        fit_nmse_refit = float(np.mean(((pred_fit_refit - Y_fit_dev) / channel_scale[None, :]) ** 2))
        head = _RidgeHead(
            name=name,
            alpha=alpha,
            rank=rank,
            feature_mean=fmean,
            feature_scale=fscale,
            coef_=coef,
            target_basis=target_basis,
            target_scale=target_scale,
            correction_clip=corr_clip,
            feature_clip=feature_clip,
            fit_nmse=fit_nmse_refit,
            cal_nmse=best["cal_nmse"],
            feature_dim=int(xf.shape[1]),
            history_dim=int(xf.shape[1] - base_dim),
        )
        info: Dict[str, Any] = {
            "alpha": alpha,
            "rank": rank,
            "feature_dim": int(xf.shape[1]),
            "history_dim": int(xf.shape[1] - base_dim),
            "fit_rows": int(xf.shape[0]),
            "cal_rows": int(xc.shape[0]),
            "fit_nmse": float(fit_nmse_refit),
            "cal_nmse_holdout": None if best["cal_nmse"] is None else float(best["cal_nmse"]),
            "fit_nmse_selection_head": float(best["fit_nmse"]),
            "coef_l2": float(np.linalg.norm(coef)),
            "coef_max_abs": float(np.max(np.abs(coef))) if coef.size else 0.0,
            "alpha_search_size": int(len(alpha_grid)),
            "variant_search_size": int(len(variants)),
        }
        return head, info

    arms: Dict[str, Optional[_RidgeHead]] = {"Filtered": None}
    selected: Dict[str, Any] = {
        "Filtered": {
            "note": "unmodified IntegratedMAGIDGenerator with filtered e initialization; no closure head",
            "alpha": None,
            "rank": None,
            "feature_dim": 0,
            "history_dim": 0,
            "cal_nmse_holdout": None,
        }
    }

    base_dim = int(base_fit.shape[1])
    for name in CORRECTED_ARMS:
        head, info = _fit_select(name, variant_specs[name], base_dim)
        arms[name] = head
        selected[name] = info

    cal_scores = {
        name: (None if selected[name].get("cal_nmse_holdout") is None else float(selected[name]["cal_nmse_holdout"]))
        for name in CORRECTED_ARMS
    }
    cal_best: Optional[str] = None
    finite = [(name, score) for name, score in cal_scores.items() if score is not None and name in HISTORY_ARMS and np.isfinite(score)]
    if finite:
        cal_best = min(finite, key=lambda kv: kv[1])[0]

    probe = HistoryProbe(
        gen=gen,
        data=p,
        arms=arms,
        metadata={},
        H=H,
        dt=dt,
        channels=C,
        target_basis=target_basis,
        target_scale=target_scale,
        target_mean=target_mean,
        max_lag=int(max_lag),
        history_lags=tuple(int(v) for v in history_lags),
        trace_taus=tuple(float(v) for v in trace_taus),
        lagy_lags=tuple(int(v) for v in lagy_lags),
        phase={
            "first_frame": phase_ff,
            "half_period": phase_hp,
        },
        tau_values={"tdepca_lags": tuple(int(v) for v in history_lags)},
    )
    # Attach the train-only bases used by the roll-time history blocks.
    probe._y_model = y_model
    probe._lag_model = lag_model

    fit_stop_exclusive = int(fit_origins[-1] + stride)
    cal_stop_exclusive = int(cal_origins[-1] + stride) if cal_origins.size else int(cal_start)
    metadata: Dict[str, Any] = {
        "schema": "magi_d.d6_pre.history_probe.v1",
        "cohort": str(rec.get("cohort", "")),
        "record_id": str(rec.get("record_id", "")),
        "H": H,
        "dt": dt,
        "channels": C,
        "fit": {
            "start_frame": fs,
            "end_frame_exclusive": fe,
            "origin_start": int(fit_origins[0]),
            "origin_stop_exclusive": fit_stop_exclusive,
            "origin_stride": int(stride),
            "n_origins": int(fit_origins.size),
            "history_floor_frame": int(max_lag * H),
        },
        "cal": {
            "start_frame": cs,
            "end_frame_exclusive": ce,
            "origin_start": int(cal_origins[0]) if cal_origins.size else None,
            "origin_stop_exclusive": cal_stop_exclusive,
            "origin_stride": int(stride),
            "n_origins": int(cal_origins.size),
            "history_floor_frame": int(max_lag * H),
        },
        "test_context": {"start_frame": ts, "end_frame_exclusive": te0},
        "feature_lags": {
            "max_lag_macro": int(max_lag),
            "max_lag_frames": int(max_lag * H),
            "fit_macros": int(fit_macros),
            "lag_cap": int(lag_cap),
            "tdepca_lags_macro": [int(v) for v in history_lags],
            "tdepca_lags_frames": [int(v) * H for v in history_lags],
            "trace_taus_macro": [float(v) for v in trace_taus],
            "trace_taus_frames": [float(v) * H for v in trace_taus],
            "lagy_lags_macro": [int(v) for v in lagy_lags],
            "lagy_lags_frames": [int(v) * H for v in lagy_lags],
            "origin_stride_frames": int(stride),
            "min_fit_rows": int(min_rows),
        },
        "filter": {
            "method": "diagonal-marginal causal AR(1)+white Kalman filter on w=y_std-(r+o_perp)",
            "phi_min": float(np.min(phi)),
            "phi_max": float(np.max(phi)),
            "phi_mean": float(np.mean(phi)),
            "innovation_var_median": float(np.median(q_e)),
            "observation_var_median": float(np.median(obs_var)),
            "phi_per_channel": [float(v) for v in phi],
            "innovation_var_per_channel": [float(v) for v in q_e],
            "observation_var_per_channel": [float(v) for v in obs_var],
            "generator_res_budget_scale": float(gen.res_budget_scale_),
            "note": "uses raw fitted generator variances, not the D5 sampling budget scale, for state estimation",
        },
        "ridge": {
            "alpha_grid": [float(v) for v in alpha_grid],
            "intercept": False,
            "solver": "scipy.linalg.eigh; dual when feature_dim > rows, primal otherwise; one decomposition per feature variant/rank reused across alphas",
            "feature_standardization": "fit mean/std, then clip to +/-feature_clip",
            "selection_metric": "held-out cal normalized MSE; lower is better",
            "target_scaling": "per-target-PC fit standard deviation",
            "tdepca_ranks_requested": [int(r) for r in tdepca_ranks],
            "tdepca_rank_max_effective": int(lag_pca_fit.shape[1]),
            "lagy_rank_requested": int(lagy_rank),
            "lagy_rank_effective": int(y_model["components"].shape[1]),
            "coefficients_location": "probe.arms[arm].coef_ (ndarray; metadata stores norms only)",
        },
        "target": {
            "definition": "e_hat[u+H] - diag(phi)^H e_hat[u]",
            "rank": int(target_rank_eff),
            "requested_rank": int(target_rank),
            "explained_variance_ratio": [float(v) for v in np.asarray(target_explained).reshape(-1)],
            "mean_norm": float(np.linalg.norm(target_mean)),
            "channel_scale_median": float(np.median(channel_scale)),
            "mean_removed": True,
            "note": "zero-mean conditional correction; no constant drift is injected",
        },
        "correction": {
            "clip_std": float(correction_clip_std),
            "clip_median": float(np.median(corr_clip)),
            "clip_max": float(np.max(corr_clip)),
            "bounded": True,
            "applied_to": "macro-end e and y, then written back into IntegratedState.e",
        },
        "feature_layout": {
            "markov_base_dim": int(base_dim),
            "raw_current_state": "all C dimensions of o_perp, r and e; no projection",
            "raw_state_components": ["x", "x_prev", "s", "s_prev", "o", "o_perp", "r", "e"],
            "history_compression": {
                "Trace": "target-basis compressed exponential traces",
                "TDEPCA": "train-only lagged-residual PCA",
                "LagY": "train-only lagged-y PCA",
            },
            "target_basis_rank": int(target_rank_eff),
            "phase": "8 harmonics at origin and target for all arms; zeros when half_period is non-finite",
            "feature_clip": float(feature_clip),
        },
        "phase": {
            "first_frame": phase_ff,
            "half_period": phase_hp if math.isfinite(phase_hp) else None,
            "periodic": bool(math.isfinite(phase_hp) and phase_hp > 0.0),
            "harmonics_per_time": 4,
            "encoded_times": ["origin", "origin_plus_H"],
            "shared_by_all_arms": True,
        },
        "selected": selected,
        "cal_scores": cal_scores,
        "candidate_cal_scores": {name: cal_scores[name] for name in HISTORY_ARMS},
        "cal_best_history_candidate": cal_best,
        "cal_best_note": "advisory only; parent fixes the primary candidate by the frozen D6 rule",
        "arms": list(ARM_ORDER),
        "protocol": {
            "history_grid_keys": sorted(str(k) for k in grid.keys()),
            "grid_overrode_defaults": bool(grid),
        },
        "roll_alignment": {
            "output_frame_offset": 1,
            "output_frames_per_origin": "origin+1 ... origin+steps*H",
            "correction_relative_frames": "H, 2H, ... (macro endpoints)",
            "rng": "fresh default_rng(seed) per arm; identical innovation streams",
        },
    }
    probe.metadata = metadata
    return probe
