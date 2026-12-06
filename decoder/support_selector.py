"""MAGI-D D8.3: Data-Support-Aware Model Selection via effective degrees of freedom."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional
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
