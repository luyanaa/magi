"""Causal support selection and a finite-horizon guard for macro VAR(2)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import numpy as np


def compute_support_diagnostics(
    x_fit: np.ndarray,
    fit_end: int,
    cal_end: int,
    step_frames: int,
) -> Dict[str, float]:
    """Compute strictly causal prefix diagnostics (no test observations inspected).

    Metrics:
      * n_fit_macro: macro steps inside fit split.
      * tau_int: integrated lag-1..3 autocorrelation time averaged across PCA3 dimensions.
      * n_eff: autocorrelation-adjusted effective macro sample count.
      * d_eff: effective macro VAR(2) degrees of freedom d * (2*d + 1).
      * rho: support-to-complexity ratio n_eff / d_eff.
      * var2_cond_num: condition number of standardized VAR(2) design matrix on fit.
      * n_cal_origins: available non-overlapping W_46 calibration origins.
      * fit_eff_rank: Shannon effective rank of fit-split macro empirical covariance.
    """
    H = max(int(step_frames), 1)
    xf = np.asarray(x_fit[:fit_end], dtype=np.float64)
    T_f, d = xf.shape
    x_macro = xf[::H]
    n_fit_macro = int(x_macro.shape[0])

    # Integrated autocorrelation time up to lag 3 on macro trajectory
    tau_list = []
    max_lag = min(3, max(n_fit_macro - 3, 0))
    for k in range(d):
        xk = x_macro[:, k] - float(np.mean(x_macro[:, k]))
        var_k = float(np.mean(xk * xk))
        tau_k = 1.0
        if var_k > 1e-12 and max_lag >= 1:
            for lag in range(1, max_lag + 1):
                acf_l = float(np.mean(xk[lag:] * xk[:-lag])) / var_k
                tau_k += 2.0 * max(acf_l, 0.0)
        tau_list.append(tau_k)
    tau_int = float(np.mean(tau_list)) if tau_list else 1.0
    n_eff = float(n_fit_macro) / max(tau_int, 1.0)
    d_eff = float(d * (2 * d + 1))
    rho = n_eff / max(d_eff, 1.0)

    # Condition number of standardized VAR(2) design matrix on fit
    cond_num = 1e6
    if T_f > 2 * H + 4:
        idx = np.arange(H, T_f - H, dtype=np.int64)
        X_des = np.concatenate([xf[idx], xf[idx - H]], axis=1)
        X_std = (X_des - np.mean(X_des, axis=0, keepdims=True)) / np.maximum(np.std(X_des, axis=0, keepdims=True), 1e-6)
        svals = np.linalg.svd(X_std, compute_uv=False)
        cond_num = float(svals[0] / max(float(svals[-1]), 1e-8)) if svals.size > 0 else 1e6

    # Effective rank of macro fit covariance
    cov_x = np.cov(xf, rowvar=False, ddof=1) if T_f > d else np.eye(d, dtype=np.float64)
    evals = np.maximum(np.linalg.eigvalsh(0.5 * (cov_x + cov_x.T)), 0.0)
    p_eig = evals / max(float(np.sum(evals)), 1e-12)
    p_nz = p_eig[p_eig > 1e-12]
    eff_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz)))) if p_nz.size > 0 else 1.0

    # Calibration W_46 origin count
    cal_avail = max(int(cal_end) - max(int(fit_end), H) - 6 * H, 0)
    n_cal_origins = int((cal_avail + H - 1) // H) if cal_avail > 0 else 0

    return {
        "n_fit_macro": float(n_fit_macro),
        "n_cal_macro": float(max(int(cal_end) - int(fit_end), 0) // H),
        "tau_int": tau_int,
        "n_eff": n_eff,
        "d_eff": d_eff,
        "rho": rho,
        "var2_cond_num": cond_num,
        "n_cal_origins": float(n_cal_origins),
        "fit_eff_rank": eff_rank,
    }


@dataclass
class DataSupportModelSelector:
    """Data-support-aware 3-tier MAGI-D complexity selector (never hard-coded to 30H)."""

    rho_low: float = 0.55
    rho_high: float = 1.05
    min_cal_origins_high: int = 4
    max_cond_high: float = 40.0

    def select_tier(self, diagnostics: Dict[str, float]) -> str:
        rho = float(diagnostics["rho"])
        n_cal = float(diagnostics["n_cal_origins"])
        cond = float(diagnostics["var2_cond_num"])
        if rho < self.rho_low or n_cal < 2:
            return "Low_StochPersist"
        if rho >= self.rho_high and n_cal >= self.min_cal_origins_high and cond <= self.max_cond_high:
            return "High_Integrated_D8_2"
        return "Medium_D5B"


@dataclass(frozen=True)
class FastStability:
    radius_before: float
    gain_before: float
    radius_after: float
    gain_after: float
    damping: float
    accepted: bool


def guard_fast_var2(
    a1: np.ndarray,
    a2: np.ndarray,
    *,
    delta: float = 0.015,
    horizon: int = 12,
    max_gain: float = 4.0,
) -> FastStability:
    """Guard the homogeneous fast companion, not the slow/driven states."""
    if not (0.0 < delta < 1.0 and horizon >= 1 and 1.0 <= max_gain < np.inf):
        raise ValueError("Invalid VAR(2) stability limits")
    d = a1.shape[0]
    companion = np.zeros((2 * d, 2 * d))
    companion[d:, :d] = np.eye(d)

    def diagnostics(g: float) -> tuple[float, float]:
        companion[:d, :d] = g * a1
        companion[:d, d:] = (g * g) * a2
        radius = float(np.max(np.abs(np.linalg.eigvals(companion))))
        power = companion
        gain = float(np.linalg.norm(power, ord=2))
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(1, horizon):
                power = power @ companion
                if not np.isfinite(power).all():
                    return radius, float("inf")
                gain = max(gain, float(np.linalg.norm(power, ord=2)))
        return radius, gain

    if not (np.isfinite(a1).all() and np.isfinite(a2).all()):
        return FastStability(*(float("inf"),) * 4, damping=1.0, accepted=False)
    radius, gain = diagnostics(1.0)
    limit = 1.0 - delta
    tol = 32 * np.finfo(float).eps
    if radius <= limit + tol and gain <= max_gain:
        return FastStability(radius, gain, radius, gain, 1.0, True)
    # [g A1, g² A2; I, 0] is similar to g times the original companion.
    # Transient gain need not scale the same way; check the actual lag system.
    g = min(1.0, limit / max(radius, limit))
    for _ in range(24):
        r_out, g_out = diagnostics(g)
        if r_out <= limit + tol and g_out <= max_gain:
            return FastStability(radius, gain, r_out, g_out, g, True)
        g *= 0.8
    return FastStability(radius, gain, r_out, g_out, g / 0.8, False)


def ridge_var2_dof(gram: np.ndarray, d: int, prior_weight: float) -> float:
    """Target-data leverage of a VAR2 fitted toward fixed population coefficients."""
    if np.isposinf(prior_weight):
        return 0.0
    if prior_weight == 0.0:
        return float(d * gram.shape[0])
    penalty = np.full(gram.shape[0], prior_weight + 1e-2)
    penalty[-1] = prior_weight  # mirror SharedMacroDynamicsPrior's intercept penalty
    return float(d * np.trace(np.linalg.solve(gram + np.diag(penalty), gram)))


@dataclass(frozen=True)
class DynamicsGateDecision:
    reason: str
    n_eff: float
    d_eff: float
    rho: float
    n_cal: int
    cal_mse_gain: float | None

    @property
    def enabled(self) -> bool:
        return self.reason == "supported_skill_and_stability"

    def select(self, candidate: np.ndarray, persistence: np.ndarray) -> np.ndarray:
        """Return the selected samples unchanged, including on fallback."""
        return candidate if self.enabled else persistence


def decide_dynamics_gate(
    *,
    n_eff: float,
    d_eff: float,
    n_cal: int,
    stable: bool,
    cal_mse: float,
    persist_cal_mse: float,
    min_rho: float = 0.55,
) -> DynamicsGateDecision:
    """Select the mean with fit leverage and matched calibration MSE, never variance."""
    rho = n_eff / max(d_eff, 1.0)
    gain = persist_cal_mse - cal_mse
    if not stable:
        reason = "unsafe_fast_dynamics"
    elif not np.isfinite(rho) or rho < min_rho:
        reason = "low_fit_support"
    elif n_cal < 2:
        reason = "low_cal_support"
    elif not np.isfinite(gain) or gain < 0.0:
        reason = "negative_or_invalid_cal_skill"
    else:
        reason = "supported_skill_and_stability"
    return DynamicsGateDecision(reason, n_eff, d_eff, rho, n_cal, float(gain) if np.isfinite(gain) else None)
