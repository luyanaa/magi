"""A2 matched local-covariance realization checks for the D9.2 9D population prior.

This module is a pure scoring helper for the single Toyoshima 24-record / 21-animal
LOAO benchmark. The caller supplies the exact D9.2 W46 forecast errors and empirical
forecast covariances for one target recording's causal calibration window and test
origins (same mean/model/origin/seed). No cohort loader is called and no cohort data
is read here.

Matched covariance candidates
-----------------------------
All three primary candidates use the same D9.2 fixed gamma, the same
``PopulationCovariancePrior.causal_scale_from_cal`` rule, and the same D9.2
``_local_conformal_q90`` local conformal threshold rule:

``Local_Shrink_Diag``
    ``(1 - gamma) C_local + gamma diag(C_local)``. The diagonal target is a
    Ledoit-Wolf-style fixed target, but gamma is D9.2's fixed empirical-Bayes
    coefficient, not an estimated Ledoit-Wolf optimal coefficient. The
    mixture keeps every local marginal variance unchanged.

``Local_Shrink_Iso``
    ``(1 - gamma) C_local + gamma (tr(C_local) / 9) I``. Same honest label:
    a fixed-gamma isotropic Ledoit-Wolf-style target, not an estimated
    Ledoit-Wolf coefficient. The mixture keeps the local trace (mean marginal
    variance) unchanged.

``PopCov_Shrink``
    D9.2's transported population-prior shrinkage ``pop.shrink_covariance``
    with the same gamma and the same local calibration rule.

Display / identification arms
-----------------------------
``PopCov_Shrink_HierConformal``
    Identical covariance and causal scale to ``PopCov_Shrink``; only the D9.2
    hierarchical conformal q90 replaces the local conformal q90. This is a
    display arm, not a fourth shape-isolation candidate.

``PopCov_NoCrossTime_Check``
    Only the population prior's off-diagonal 3x3 horizon blocks are zeroed
    before mixing: ``(1 - gamma) C_local + gamma zero_cross_time(C_pop)``.
    The local off-time covariance and the population diagonal 3x3 blocks are
    preserved. Use the same fitted scale as PopCov for the paired NLL; only
    the local conformal threshold is recalculated for the coverage display.
    This is a sensitivity check, not a fourth matched gap.

Calibration discipline
----------------------
Covariance candidates are deterministic transforms of the supplied local
empirical covariance and the fitted population prior. The scalar scale and the
conformal threshold are computed exclusively from ``err_cal``/``cov_cal``;
``err_test``/``cov_test`` are only scored after those calibration quantities are
fixed. All supplied error arrays are consumed verbatim (no mean recentering).

Return schema
-------------
``{candidate_name: {"joint_9d_cov90", "nll_9d", "log_radius_per_dim",
"mean_mahal_sq", "causal_scale", "threshold"}}``, all values as Python floats.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
for _p in (REPO_ROOT, ROUND_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder.population_covariance import (  # noqa: E402
    CHI2_9_90,
    PopulationCovariancePrior,
    _sym_spd,
)
# Frozen D9.2 local conformal helper. Importing the D9.2 module binds only
# module-level constants and imports; it does not read any cohort data.
from d9_2_population_covariance_prior import _local_conformal_q90  # noqa: E402

__all__ = ["score_matched_covariances"]

_DIM = 3
_N_HORIZONS = 3
_D9 = _DIM * _N_HORIZONS


def _as_errors(errors: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(errors, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, _D9), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != _D9:
        raise ValueError(f"{name} must have shape (N, {_D9}); got {arr.shape}")
    return arr


def _as_covariances(covs: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(covs, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, _D9, _D9), dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (_D9, _D9):
        raise ValueError(f"{name} must have shape (N, {_D9}, {_D9}); got {arr.shape}")
    return arr


def _validated_pair(
    errors: np.ndarray,
    covs: np.ndarray,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    E = _as_errors(errors, f"{name} errors")
    C = _as_covariances(covs, f"{name} covariances")
    if E.shape[0] != C.shape[0]:
        raise ValueError(
            f"{name} errors/covariances disagree on N: {E.shape[0]} vs {C.shape[0]}"
        )
    return E, C


def _local_shrink_covariance(
    cov: np.ndarray,
    gamma: float,
    target: str,
    min_eig: float,
) -> np.ndarray:
    """Fixed-gamma linear shrinkage toward a local Ledoit-Wolf-style target.

    ``target="diag"`` uses ``diag(diag(C))`` and preserves every marginal
    variance exactly; ``target="iso"`` uses ``(tr(C) / 9) I`` and preserves the
    total scale (trace) exactly. Gamma is the supplied D9.2 fixed coefficient,
    not an estimated Ledoit-Wolf optimal shrinkage.
    """
    C = _sym_spd(cov, min_eig=min_eig)
    if target == "diag":
        T = np.diag(np.diag(C))
    elif target == "iso":
        T = np.eye(_D9, dtype=np.float64) * (float(np.trace(C)) / float(_D9))
    else:
        raise ValueError(f"unknown local covariance target {target!r}")
    return _sym_spd((1.0 - float(gamma)) * C + float(gamma) * T, min_eig=min_eig)


def _mix_population_covariance(
    cov: np.ndarray,
    pop_native: np.ndarray,
    gamma: float,
    min_eig: float,
) -> np.ndarray:
    """Convex mixing of local empirical covariance with a native-frame prior."""
    P = np.asarray(pop_native, dtype=np.float64)
    if P.shape != (_D9, _D9):
        raise ValueError(f"population covariance must have shape ({_D9}, {_D9})")
    C = _sym_spd(cov, min_eig=min_eig)
    return _sym_spd((1.0 - float(gamma)) * C + float(gamma) * P, min_eig=min_eig)


def _zero_cross_time_blocks(cov: np.ndarray) -> np.ndarray:
    """Zero only the off-diagonal 3x3 horizon blocks of a 9D covariance.

    Diagonal 3x3 blocks are left bit-exact, so per-coordinate marginals and the
    total trace (scale) of the population prior are unchanged.
    """
    C = np.asarray(cov, dtype=np.float64)
    if C.shape != (_D9, _D9):
        raise ValueError(f"population covariance must have shape ({_D9}, {_D9})")
    out = C.copy()
    for h_row in range(_N_HORIZONS):
        r0, r1 = h_row * _DIM, (h_row + 1) * _DIM
        for h_col in range(_N_HORIZONS):
            if h_row == h_col:
                continue
            c0, c1 = h_col * _DIM, (h_col + 1) * _DIM
            out[r0:r1, c0:c1] = 0.0
    return out


def _map_covariances(
    covs: np.ndarray, transform: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    if covs.shape[0] == 0:
        return np.zeros((0, _D9, _D9), dtype=np.float64)
    return np.stack([transform(covs[i]) for i in range(covs.shape[0])], axis=0)


def _score_with_threshold(
    pop: PopulationCovariancePrior,
    err_test: np.ndarray,
    cov_test_candidate: np.ndarray,
    scale: float,
    threshold: float,
) -> dict[str, float]:
    metrics = pop.score_9d_predictions(
        err_test, cov_test_candidate * float(scale), float(threshold)
    )
    out = {key: float(value) for key, value in metrics.items()}
    out["causal_scale"] = float(scale)
    out["threshold"] = float(threshold)
    return out


def _fit_calibration(
    pop: PopulationCovariancePrior,
    err_cal: np.ndarray,
    cov_cal_candidate: np.ndarray,
) -> tuple[float, float | None, int, float]:
    """Fit the scalar scale and conformal threshold using calibration only."""
    scale = float(pop.causal_scale_from_cal(err_cal, cov_cal_candidate))
    local_q90, n_cal = _local_conformal_q90(err_cal, cov_cal_candidate * scale)
    threshold = float(local_q90) if local_q90 is not None else float(CHI2_9_90)
    return scale, local_q90, int(n_cal), threshold


def score_matched_covariances(
    pop: PopulationCovariancePrior,
    R_align: np.ndarray,
    gamma: float,
    err_cal: np.ndarray,
    cov_cal: np.ndarray,
    err_test: np.ndarray,
    cov_test: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Score matched D9.2 covariance candidates for one target recording.

    Parameters
    ----------
    pop
        Population prior fitted by the caller on the 20 training animals only.
    R_align
        D9.2 target-to-canonical 3x3 orthogonal alignment.
    gamma
        D9.2 fixed empirical-Bayes shrinkage coefficient. Values outside
        ``[0, 1]`` are clipped exactly as ``PopulationCovariancePrior`` does.
    err_cal, cov_cal
        D9.2 W46 forecast errors ``(N_cal, 9)`` and empirical covariances
        ``(N_cal, 9, 9)`` for the target's causal calibration origins.
    err_test, cov_test
        The same quantities for the test origins. They are never used to fit
        the scalar scale or the conformal threshold.

    Returns
    -------
    dict[str, dict[str, float]]
        Five named candidates. Each entry exposes ``joint_9d_cov90``,
        ``nll_9d``, ``log_radius_per_dim``, ``mean_mahal_sq``,
        ``causal_scale``, and ``threshold``.
    """
    if int(pop.dim) != _DIM or int(pop.n_horizons) != _N_HORIZONS:
        raise ValueError(
            "score_matched_covariances requires the D9.2 3x3 (9D) protocol; "
            f"got dim={pop.dim}, n_horizons={pop.n_horizons}"
        )
    if not np.isfinite(float(gamma)):
        raise ValueError(f"gamma must be finite; got {gamma!r}")
    g = float(np.clip(float(gamma), 0.0, 1.0))

    R = np.asarray(R_align, dtype=np.float64)
    if R.shape != (_DIM, _DIM):
        raise ValueError(f"R_align must have shape ({_DIM}, {_DIM}); got {R.shape}")

    err_cal, cov_cal = _validated_pair(err_cal, cov_cal, "calibration")
    err_test, cov_test = _validated_pair(err_test, cov_test, "test")
    min_eig = float(pop.min_eig)

    def _diag(c: np.ndarray) -> np.ndarray:
        return _local_shrink_covariance(c, g, "diag", min_eig)

    def _iso(c: np.ndarray) -> np.ndarray:
        return _local_shrink_covariance(c, g, "iso", min_eig)

    def _pop(c: np.ndarray) -> np.ndarray:
        return pop.shrink_covariance(c, R, gamma=g)

    pop_native = pop.transport_covariance(R)
    pop_native_no_cross = _zero_cross_time_blocks(pop_native)

    def _no_cross(c: np.ndarray) -> np.ndarray:
        return _mix_population_covariance(c, pop_native_no_cross, g, min_eig)

    cov_cal_diag = _map_covariances(cov_cal, _diag)
    cov_cal_iso = _map_covariances(cov_cal, _iso)
    cov_cal_pop = _map_covariances(cov_cal, _pop)
    cov_cal_no_cross = _map_covariances(cov_cal, _no_cross)

    # Fix every scale and conformal threshold from calibration only; test
    # covariances are transformed and scored afterwards.
    scale_diag, _, _, threshold_diag = _fit_calibration(pop, err_cal, cov_cal_diag)
    scale_iso, _, _, threshold_iso = _fit_calibration(pop, err_cal, cov_cal_iso)
    scale_pop, q_pop, n_pop, threshold_pop = _fit_calibration(
        pop, err_cal, cov_cal_pop
    )
    q_no_cross, _ = _local_conformal_q90(err_cal, cov_cal_no_cross * scale_pop)
    threshold_no_cross = float(q_no_cross) if q_no_cross is not None else CHI2_9_90

    cov_test_diag = _map_covariances(cov_test, _diag)
    cov_test_iso = _map_covariances(cov_test, _iso)
    cov_test_pop = _map_covariances(cov_test, _pop)
    cov_test_no_cross = _map_covariances(cov_test, _no_cross)

    out: dict[str, dict[str, float]] = {}
    out["Local_Shrink_Diag"] = _score_with_threshold(
        pop, err_test, cov_test_diag, scale_diag, threshold_diag
    )
    out["Local_Shrink_Iso"] = _score_with_threshold(
        pop, err_test, cov_test_iso, scale_iso, threshold_iso
    )
    out["PopCov_Shrink"] = _score_with_threshold(
        pop, err_test, cov_test_pop, scale_pop, threshold_pop
    )

    hier_threshold = float(
        pop.hierarchical_conformal_threshold(q_pop, n_pop, gamma=g)
    )
    out["PopCov_Shrink_HierConformal"] = _score_with_threshold(
        pop, err_test, cov_test_pop, scale_pop, hier_threshold
    )
    out["PopCov_NoCrossTime_Check"] = _score_with_threshold(
        pop, err_test, cov_test_no_cross, scale_pop, threshold_no_cross
    )
    return out
