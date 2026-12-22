"""MAGI-HG ETGI v2 Real-Mouse Phase 4 (etgi_v2_real4) common constants & helpers.

Pins 10-layer historical read-only SHA-256 chain (v1, P0, D1, D1R1, D1R2, D1R3,
real1, real2, real3) plus artifacts/magi_hg/m8/manifest.json and all 35 sealed
.npy count arrays (7 mice x {T110, T220, T440, T880, eval}).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import betainc, gammaln

from experiments.magi_hg_round import etgi_v2_real3_common as R3

ROOT = R3.ROOT

DESIGN_DOC = "docs/MAGI_HG_ETGI_V2_REAL4_DESIGN.zh-CN.md"
PLAN_DOC = "docs/MAGI_HG_ETGI_V2_REAL4_EXPERIMENT_PLAN.zh-CN.md"
RESULTS_DOC = "docs/MAGI_HG_ETGI_V2_REAL4_RESULTS.zh-CN.md"

M8_MANIFEST_REL = R3.M8_MANIFEST_REL
M8_MANIFEST_PATH = R3.M8_MANIFEST_PATH
M8_MANIFEST_SHA256 = R3.M8_MANIFEST_SHA256

OUTPUT_PATHS = {
    "protocol_path": "results/magi_hg/etgi_v2_real4_protocol.json",
    "result_path": "results/magi_hg/etgi_v2_real4_results.json",
    "validation_path": "results/magi_hg/etgi_v2_real4_validation.json",
    "score_path": "results/magi_hg/etgi_v2_real4_score.json",
}

PROTOCOL_PATH = ROOT / OUTPUT_PATHS["protocol_path"]
RESULT_PATH = ROOT / OUTPUT_PATHS["result_path"]
VALIDATION_PATH = ROOT / OUTPUT_PATHS["validation_path"]
SCORE_PATH = ROOT / OUTPUT_PATHS["score_path"]
SMOKE_PATH = Path("/tmp/etgi_v2_real4_smoke.json")

SCHEMA_PROTOCOL = "magi_hg.etgi_v2.real4.protocol.v1"
SCHEMA_RESULT = "magi_hg.etgi_v2.real4.results.v1"
SCHEMA_VALIDATION = "magi_hg.etgi_v2.real4.validation.v1"
SCHEMA_SCORE = "magi_hg.etgi_v2.real4.score.v1"

STATUS_TEXT = (
    "ETGI v2 Real-Mouse Phase 4 (零抵消 Boxed NB log_r 梯度与泊松参考稳定化 log-PMF + "
    "2分量防御混合 SMC (0.85 Lap + 0.15 Prior) + T x Reg x Drift 完整 4x4 因子解耦实验 + "
    "Phase 3 P2_A_Reg/P2_B_M16_Reg 干净重评 + 未中心化协方差/CRN/H=8 路径 ESS/统一上限计数)；"
    "scored=false；promotion=none"
)
COHORT_CAVEAT = R3.COHORT_CAVEAT
CLOCK_AND_COVARIATE_NOTE = R3.CLOCK_AND_COVARIATE_NOTE
BASELINE_COMMIT = "2da2f11"

V1_PINNED_SHA = dict(R3.V1_PINNED_SHA)
P0_FROZEN_FILE_SHA = dict(R3.P0_FROZEN_FILE_SHA)
D1_FROZEN_FILE_SHA = dict(R3.D1_FROZEN_FILE_SHA)
D1R_PHASE1_FROZEN_FILE_SHA = dict(R3.D1R_PHASE1_FROZEN_FILE_SHA)
D1R_PHASE2_FROZEN_FILE_SHA = dict(R3.D1R_PHASE2_FROZEN_FILE_SHA)
D1R_PHASE3_FROZEN_FILE_SHA = dict(R3.D1R_PHASE3_FROZEN_FILE_SHA)
REAL1_FROZEN_FILE_SHA = dict(R3.REAL1_FROZEN_FILE_SHA)
REAL2_FROZEN_FILE_SHA = dict(R3.REAL2_FROZEN_FILE_SHA)
REAL3_FROZEN_FILE_SHA = {
    "results/magi_hg/etgi_v2_real3_protocol.json": "255dc4a9d8ffbac68169181251406932c3b313abda580abf9c995e07d1818509",
    "results/magi_hg/etgi_v2_real3_results.json": "37908c36e6f4accab6bea07970e4af91a94c48373217e3bbf72606a02d42d8ad",
    "results/magi_hg/etgi_v2_real3_validation.json": "0a0a1dc3e5de1303fc842c91bdd0bb2d44cf2aa525fa61ce7ab64261df6e5b38",
    "results/magi_hg/etgi_v2_real3_score.json": "aa2e5aaca06eaf74aa226879f76d3c513eee3ebd1f0eb44bf41d1d4a482b3957",
}

ANIMALS = R3.ANIMALS
TARGET_PAIR = R3.TARGET_PAIR
WHEEL_COMPLETE_ANIMALS = R3.WHEEL_COMPLETE_ANIMALS
TRAIN_WINDOWS_S = R3.TRAIN_WINDOWS_S
DT_250MS = R3.DT_250MS
T_EVAL_250MS = R3.T_EVAL_250MS
ACTIVE_FIT_MIN_SPIKES = R3.ACTIVE_FIT_MIN_SPIKES
FIT_EVAL_GAP_S = R3.FIT_EVAL_GAP_S
GAP_TOL_S = R3.GAP_TOL_S

DIMS = R3.DIMS
FACTORIAL_D = 2
FACTORIAL_M = 8
RHO_MAX = R3.RHO_MAX
ALPHA_BOUNDS = R3.ALPHA_BOUNDS
K_BOUNDS = R3.K_BOUNDS
C_FREE_BOUNDS = R3.C_FREE_BOUNDS
B_BOUNDS = R3.B_BOUNDS
BETA_BOUNDS = (-6.0, 6.0)
R_BOUNDS = R3.R_BOUNDS
LOG_R_BOUNDS = R3.LOG_R_BOUNDS
R_HI_THRESH = R3.R_HI_THRESH
ETA_EXP_CAP = R3.ETA_EXP_CAP
POSITIVE_COUNT_LL_TOL = R3.POSITIVE_COUNT_LL_TOL
NB_CF_MAX_Y = R3.NB_CF_MAX_Y

MODE_MAX_ITER = R3.MODE_MAX_ITER
MODE_NEWTON_DEC_ERR_TOL = R3.MODE_NEWTON_DEC_ERR_TOL
MODE_STEP_INF_TOL = R3.MODE_STEP_INF_TOL
MODE_SCALED_GRAD_INF_TOL = R3.MODE_SCALED_GRAD_INF_TOL
MODE_ARMIJO_C1 = R3.MODE_ARMIJO_C1
MODE_MAX_BACKTRACKS = R3.MODE_MAX_BACKTRACKS

OPT_MAXITER = 400
OPT_MAXCOR = 30
OPT_FTOL = 1.0e-12
OPT_GTOL = 1.0e-7
N_WORKERS = 4

ORACLE_TORCH_REL_TOL = 1.0e-10
ORACLE_FD_REL_TOL = 1.0e-5
ORACLE_MP_ABS_TOL = 1.0e-12
ORACLE_MP_TRUE_REL_TOL = 1.0e-11
ORACLE_REG_FD_TOL = 1.0e-7
ORACLE_LYAP_TOL = 1.0e-14
ORACLE_SMC_REF_TOL = 1.0e-3
ORACLE_SMC_STAB_TOL = 0.005

SMC_PARTICLES = 2048
SMC_SEEDS = (0, 1, 2, 3, 4)
SMC_REF_PARTICLES = 4096
SMC_STABILITY_TOL = 0.01
SMC_LOG_RATE_CAP = 20.0
DEF_MIX_W_LAP = 0.85
DEF_MIX_W_PRIOR = 0.15
EVAL_BURNIN = R3.EVAL_BURNIN
MULTISTEP_HORIZONS = R3.MULTISTEP_HORIZONS
MULTISTEP_STEP = R3.MULTISTEP_STEP

N_ROLLOUTS = R3.N_ROLLOUTS
MC_FREEGEN_DRAWS = R3.MC_FREEGEN_DRAWS
MC_RATE_CAP = R3.MC_RATE_CAP
LAGS = R3.LAGS
TAILS_250MS = R3.TAILS_250MS

LOG_R_PRIOR_MEAN = R3.LOG_R_PRIOR_MEAN
REG_G5_BASE = dict(R3.REG_G5_BASE)
LAM_BETA_PHYS = 2.0


def _scaled_reg(mult: float, lam_beta: float) -> dict[str, float]:
    return {
        "lam_C": float(REG_G5_BASE["lam_C"] * mult),
        "lam_s": float(REG_G5_BASE["lam_s"] * mult),
        "lam_r": float(REG_G5_BASE["lam_r"] * mult),
        "lam_r0": float(REG_G5_BASE["lam_r0"] * mult),
        "lam_beta": float(lam_beta),
    }


FACTORIAL_REGIMES = ("FixedReg", "TscaledReg", "Drift_FixedReg", "Drift_TscaledReg")

FACTORIAL_CELLS: dict[str, dict[str, Any]] = {}
for _T_s in TRAIN_WINDOWS_S:
    _mult = float(_T_s) / 110.0
    _K = int(_T_s) // 110
    FACTORIAL_CELLS[f"T{_T_s}_FixedReg"] = {
        "T_s": int(_T_s), "M": FACTORIAL_M, "d": FACTORIAL_D,
        "regime": "FixedReg", "reg_mult": 1.0, "use_drift": False, "K": 0,
        "reg": _scaled_reg(1.0, 0.0),
    }
    if _T_s > 110:
        FACTORIAL_CELLS[f"T{_T_s}_TscaledReg"] = {
            "T_s": int(_T_s), "M": FACTORIAL_M, "d": FACTORIAL_D,
            "regime": "TscaledReg", "reg_mult": _mult, "use_drift": False, "K": 0,
            "reg": _scaled_reg(_mult, 0.0),
        }
    FACTORIAL_CELLS[f"T{_T_s}_Drift_FixedReg"] = {
        "T_s": int(_T_s), "M": FACTORIAL_M, "d": FACTORIAL_D,
        "regime": "Drift_FixedReg", "reg_mult": 1.0, "use_drift": True, "K": _K,
        "reg": _scaled_reg(1.0, LAM_BETA_PHYS),
    }
    if _T_s > 110:
        FACTORIAL_CELLS[f"T{_T_s}_Drift_TscaledReg"] = {
            "T_s": int(_T_s), "M": FACTORIAL_M, "d": FACTORIAL_D,
            "regime": "Drift_TscaledReg", "reg_mult": _mult, "use_drift": True, "K": _K,
            "reg": _scaled_reg(_mult, LAM_BETA_PHYS),
        }

# Exact 4x4 grid lookup (documents exact T=110 reg_mult=1.0 aliases)
FACTORIAL_GRID_MAP: dict[str, dict[str, str]] = {
    "110": {
        "FixedReg": "T110_FixedReg",
        "TscaledReg": "T110_FixedReg",
        "Drift_FixedReg": "T110_Drift_FixedReg",
        "Drift_TscaledReg": "T110_Drift_FixedReg",
    },
    "220": {
        "FixedReg": "T220_FixedReg",
        "TscaledReg": "T220_TscaledReg",
        "Drift_FixedReg": "T220_Drift_FixedReg",
        "Drift_TscaledReg": "T220_Drift_TscaledReg",
    },
    "440": {
        "FixedReg": "T440_FixedReg",
        "TscaledReg": "T440_TscaledReg",
        "Drift_FixedReg": "T440_Drift_FixedReg",
        "Drift_TscaledReg": "T440_Drift_TscaledReg",
    },
    "880": {
        "FixedReg": "T880_FixedReg",
        "TscaledReg": "T880_TscaledReg",
        "Drift_FixedReg": "T880_Drift_FixedReg",
        "Drift_TscaledReg": "T880_Drift_TscaledReg",
    },
}

REAL3_REVAL_CONDS = ("P2_A_Reg", "P2_B_M16_Reg")
N_STARTS = 2
EXPECTED_COUNTS = {
    "P4_FACTORIAL": len(ANIMALS) * len(FACTORIAL_CELLS) * N_STARTS,  # 7 * 14 * 2 = 196
}
EXPECTED_TOTAL_FITS = sum(EXPECTED_COUNTS.values())  # 196
EXPECTED_FACTORIAL_WINNERS = EXPECTED_TOTAL_FITS // N_STARTS  # 98
EXPECTED_REAL3_REVALS = len(ANIMALS) * len(REAL3_REVAL_CONDS) * len(DIMS)  # 56
EXPECTED_TOTAL_EVALS = EXPECTED_FACTORIAL_WINNERS + EXPECTED_REAL3_REVALS  # 154

GATE_ORDER = [
    "G1_preserve_10layer_and_m8_35_ok",
    "G2_protocol_and_strict_finite_ok",
    "G3_p4_oracle_nb_stab_and_drift_ok",
    "G4_p4_oracle_def_smc_ok",
    "G5_count_ll_sanity_and_certs_ok",
    "G6_complete_196_fits_and_154_evals",
    "G7_independent_validation_ok",
]

REAL4_CONSTANTS: dict[str, Any] = {
    "ANIMALS": list(ANIMALS),
    "TARGET_PAIR": list(TARGET_PAIR),
    "WHEEL_COMPLETE_ANIMALS": list(WHEEL_COMPLETE_ANIMALS),
    "TRAIN_WINDOWS_S": list(TRAIN_WINDOWS_S),
    "DT_250MS": DT_250MS,
    "T_EVAL_250MS": T_EVAL_250MS,
    "ACTIVE_FIT_MIN_SPIKES": ACTIVE_FIT_MIN_SPIKES,
    "FIT_EVAL_GAP_S": FIT_EVAL_GAP_S,
    "DIMS": list(DIMS),
    "FACTORIAL_D": FACTORIAL_D,
    "FACTORIAL_M": FACTORIAL_M,
    "RHO_MAX": RHO_MAX,
    "ALPHA_BOUNDS": list(ALPHA_BOUNDS),
    "K_BOUNDS": list(K_BOUNDS),
    "C_FREE_BOUNDS": list(C_FREE_BOUNDS),
    "B_BOUNDS": list(B_BOUNDS),
    "BETA_BOUNDS": list(BETA_BOUNDS),
    "R_BOUNDS": list(R_BOUNDS),
    "LOG_R_BOUNDS": list(LOG_R_BOUNDS),
    "R_HI_THRESH": R_HI_THRESH,
    "NB_CF_MAX_Y": NB_CF_MAX_Y,
    "POSITIVE_COUNT_LL_TOL": POSITIVE_COUNT_LL_TOL,
    "MODE_NEWTON_DEC_ERR_TOL": MODE_NEWTON_DEC_ERR_TOL,
    "MODE_STEP_INF_TOL": MODE_STEP_INF_TOL,
    "MODE_SCALED_GRAD_INF_TOL": MODE_SCALED_GRAD_INF_TOL,
    "OPT_MAXITER": OPT_MAXITER,
    "OPT_MAXCOR": OPT_MAXCOR,
    "OPT_FTOL": OPT_FTOL,
    "OPT_GTOL": OPT_GTOL,
    "ORACLE_TORCH_REL_TOL": ORACLE_TORCH_REL_TOL,
    "ORACLE_FD_REL_TOL": ORACLE_FD_REL_TOL,
    "ORACLE_MP_ABS_TOL": ORACLE_MP_ABS_TOL,
    "ORACLE_MP_TRUE_REL_TOL": ORACLE_MP_TRUE_REL_TOL,
    "ORACLE_REG_FD_TOL": ORACLE_REG_FD_TOL,
    "ORACLE_LYAP_TOL": ORACLE_LYAP_TOL,
    "ORACLE_SMC_REF_TOL": ORACLE_SMC_REF_TOL,
    "ORACLE_SMC_STAB_TOL": ORACLE_SMC_STAB_TOL,
    "SMC_PARTICLES": SMC_PARTICLES,
    "SMC_SEEDS": list(SMC_SEEDS),
    "SMC_REF_PARTICLES": SMC_REF_PARTICLES,
    "SMC_STABILITY_TOL": SMC_STABILITY_TOL,
    "SMC_LOG_RATE_CAP": SMC_LOG_RATE_CAP,
    "DEF_MIX_W_LAP": DEF_MIX_W_LAP,
    "DEF_MIX_W_PRIOR": DEF_MIX_W_PRIOR,
    "EVAL_BURNIN": EVAL_BURNIN,
    "MULTISTEP_HORIZONS": list(MULTISTEP_HORIZONS),
    "MULTISTEP_STEP": MULTISTEP_STEP,
    "N_ROLLOUTS": N_ROLLOUTS,
    "MC_FREEGEN_DRAWS": MC_FREEGEN_DRAWS,
    "MC_RATE_CAP": MC_RATE_CAP,
    "LAGS": list(LAGS),
    "TAILS_250MS": list(TAILS_250MS),
    "LOG_R_PRIOR_MEAN": LOG_R_PRIOR_MEAN,
    "LAM_BETA_PHYS": LAM_BETA_PHYS,
    "FACTORIAL_REGIMES": list(FACTORIAL_REGIMES),
    "FACTORIAL_CELLS": FACTORIAL_CELLS,
    "FACTORIAL_GRID_MAP": FACTORIAL_GRID_MAP,
    "REAL3_REVAL_CONDS": list(REAL3_REVAL_CONDS),
    "N_STARTS": N_STARTS,
    "EXPECTED_COUNTS": dict(EXPECTED_COUNTS),
    "EXPECTED_TOTAL_FITS": EXPECTED_TOTAL_FITS,
    "EXPECTED_FACTORIAL_WINNERS": EXPECTED_FACTORIAL_WINNERS,
    "EXPECTED_REAL3_REVALS": EXPECTED_REAL3_REVALS,
    "EXPECTED_TOTAL_EVALS": EXPECTED_TOTAL_EVALS,
}

sha_file = R3.sha_file
load_json = R3.load_json
all_finite_obj = R3.all_finite_obj
protocol_body_sha256 = R3.protocol_body_sha256
scan_json_nonfinite_tokens = R3.scan_json_nonfinite_tokens
write_json_strict_atomic = R3.write_json_strict_atomic
empirical_summary = R3.empirical_summary
collect_m8_35_sha_pins = R3.collect_m8_35_sha_pins
load_multiwindow_mouse_panel_M = R3.load_multiwindow_mouse_panel_M


def real4_seed(*parts: Any) -> int:
    payload = "ETGI_V2_REAL4|" + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2 ** 31)


def governance_flags() -> dict[str, Any]:
    return {
        "scored": False,
        "promotion": "none",
        "real_panel_joint_fit_authorized": True,
        "real_panel_joint_fit_executed": True,
        "nonlogconcave_nb_deployment_authorized": False,
        "p2_dim_scaling_executed": True,
        "factorial_drift_executed": True,
        "real3_def_smc_reval_executed": True,
        "v1_preserved_failed": True,
        "d1_preserved_failed": True,
        "d1r_phase1_preserved": True,
        "d1r_phase2_preserved": True,
        "d1r_phase3_preserved": True,
        "real1_preserved": True,
        "real2_preserved": True,
        "real3_preserved": True,
    }


def make_drift_basis(T_bins: int, T_s: int) -> tuple[np.ndarray, np.ndarray]:
    """Right-anchored orthonormal cosine basis psi_k(tau) = cos((2k-1)*pi/2 * tau).

    Guarantees psi_k(1) == 0 exactly so b_j is the end-of-training current baseline
    and delta_eval == 0 on future eval. Physical H^1 weights w_k = (2k-1)^2 / (T_s/110)
    keep Brownian-diffusivity smoothness constant across all window lengths T_s.
    """
    K = int(T_s) // 110
    if K < 1:
        raise ValueError(f"Unsupported T_s={T_s} for drift basis")
    tau = np.linspace(0.0, 1.0, int(T_bins), dtype=np.float64)
    Psi = np.empty((int(T_bins), K), dtype=np.float64)
    w_phys = np.empty(K, dtype=np.float64)
    mult = float(T_s) / 110.0
    for k in range(1, K + 1):
        odd = 2.0 * float(k) - 1.0
        Psi[:, k - 1] = np.cos((odd * math.pi * 0.5) * tau)
        w_phys[k - 1] = (odd * odd) / mult
    Psi[-1, :] = 0.0
    return np.ascontiguousarray(Psi, dtype=np.float64), np.ascontiguousarray(w_phys, dtype=np.float64)


def penalty_and_grad_nd_drift(
    p: dict[str, Any],
    blocks: list[tuple[str, int, int]],
    n_raw: int,
    reg_cfg: dict[str, Any] | None,
    w_phys: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    pen, g = R3.penalty_and_grad_nd(p, blocks, n_raw, reg_cfg)
    if not reg_cfg:
        return pen, g
    lam_beta = float(reg_cfg.get("lam_beta", 0.0))
    if lam_beta > 0.0 and p.get("beta") is not None and w_phys is not None:
        beta = np.asarray(p["beta"], dtype=np.float64)
        wp = np.asarray(w_phys, dtype=np.float64)
        pen += 0.5 * lam_beta * float(np.sum((beta * beta) * wp[None, :]))
        g_beta = (lam_beta * (beta * wp[None, :])).reshape(-1)
        for name, s, e in blocks:
            if name == "beta":
                g[s:e] += g_beta
    return float(pen), g


def _log1p_minus_u_py(u: float) -> float:
    if u < 0.05:
        acc = 0.0
        for j in range(11, -1, -1):
            sign = -1.0 if (j % 2 == 0) else 1.0
            acc = acc * u + sign / float(j + 2)
        return u * u * acc
    return math.log1p(u) - u


def _nb_nll_1col_stab(yj: np.ndarray, mu: float, rj: float) -> float:
    u = mu / rj
    log_mu = math.log(max(mu, 1.0e-300))
    lf = gammaln(yj + 1.0)
    tot = 0.0
    if u < 1.0e-3:
        l1p_u = math.log1p(u)
        l1p_mu = _log1p_minus_u_py(u)
        r_l1p_mu = rj * l1p_mu
        lg_r = math.lgamma(rj)
        log_r = math.log(rj)
        for idx in range(yj.size):
            yi = int(yj[idx])
            yf = float(yi)
            pois = lf[idx] + mu - (yf * log_mu if yi > 0 else 0.0)
            if yi <= NB_CF_MAX_Y:
                sl = 0.0
                for m in range(yi):
                    sl += math.log1p(float(m) / rj)
            else:
                sl = math.lgamma(rj + yf) - lg_r - yf * log_r
            tot += pois - sl + yf * l1p_u + r_l1p_mu
    else:
        l1p_u = math.log1p(u)
        log_q = -l1p_u
        log_p = math.log(u) - l1p_u
        lg_r = math.lgamma(rj)
        for idx in range(yj.size):
            yi = int(yj[idx])
            yf = float(yi)
            if yi <= NB_CF_MAX_Y:
                acc = 0.0
                for m in range(yi):
                    acc += math.log(rj + float(m))
                yc = lf[idx] - acc
            else:
                yc = lf[idx] + lg_r - math.lgamma(rj + yf)
            tot += yc - rj * log_q - (yf * log_p if yi > 0 else 0.0)
    return float(tot)


def static_h0_nb_eval(
    Y_fit: np.ndarray,
    Y_eval: np.ndarray,
    dt: float,
    eval_stats: dict[str, Any],
    seed_key: tuple[Any, ...],
) -> dict[str, Any]:
    T_f, M = Y_fit.shape
    T_e = Y_eval.shape[0]
    mu_fit = np.maximum(np.mean(Y_fit, axis=0), 1.0e-6)
    var_fit = np.var(Y_fit, axis=0)
    r_hat = np.empty(M, dtype=np.float64)
    nll_tot = 0.0
    for j in range(M):
        yj = Y_fit[:, j]
        mj = float(mu_fit[j])

        def _obj(x: np.ndarray) -> float:
            return _nb_nll_1col_stab(yj, mj, math.exp(float(x[0]))) / float(T_f)

        init_r = (
            R_BOUNDS[1] * 0.5
            if var_fit[j] <= mj
            else min(max((mj * mj) / max(var_fit[j] - mj, 1.0e-6), 0.2), 100.0)
        )
        res = minimize(
            _obj, np.array([math.log(init_r)]), method="L-BFGS-B",
            bounds=[LOG_R_BOUNDS], options={"ftol": 1.0e-13, "maxiter": 200},
        )
        rj = math.exp(float(res.x[0]))
        r_hat[j] = rj
        nll_tot += _nb_nll_1col_stab(Y_eval[:, j], mj, rj)
    eval_nll = float(nll_tot / float(T_e * M))
    ev_cov = np.asarray(eval_stats["cov"], dtype=np.float64)
    ev_var = np.diag(ev_cov)
    ev_fano = np.array([float(v) if v is not None else 0.0 for v in eval_stats["fano"]], dtype=np.float64)
    var0 = mu_fit + (mu_fit * mu_fit) / r_hat
    cov0 = np.diag(var0)
    den_c = float(np.linalg.norm(ev_cov))
    stat_cov = float(np.linalg.norm(cov0 - ev_cov) / den_c) if den_c > 1.0e-15 else 0.0
    fano0 = var0 / np.maximum(mu_fit, 1.0e-12)
    mask_f = ev_fano > 1.0e-12
    fano_rel = float(np.median(np.abs(fano0[mask_f] - ev_fano[mask_f]) / ev_fano[mask_f])) if np.any(mask_f) else 0.0
    emp_post = Y_eval[EVAL_BURNIN:]
    q_nb = r_hat / (mu_fit + r_hat)
    z0 = np.power(np.maximum(q_nb, 1.0e-300), r_hat)
    z0_mae = float(np.mean(np.abs(z0 - np.mean(emp_post == 0.0, axis=0))))
    t_mae = {}
    for k in TAILS_250MS:
        tk = 1.0 - betainc(r_hat, float(k), q_nb)
        t_mae[str(k)] = float(np.mean(np.abs(tk - np.mean(emp_post >= float(k), axis=0))))
    rng = np.random.default_rng(real4_seed("h0_pit", *seed_key))
    pits = np.empty_like(emp_post, dtype=np.float64)
    for j in range(M):
        yj = emp_post[:, j].astype(np.int64)
        rj = float(r_hat[j]); qj = float(q_nb[j])
        F_hi = np.clip(betainc(rj, yj + 1.0, qj), 0.0, 1.0)
        F_lo = np.where(yj == 0, 0.0, np.clip(betainc(rj, np.maximum(yj, 1).astype(np.float64), qj), 0.0, 1.0))
        pits[:, j] = F_lo + rng.random(yj.size) * np.maximum(F_hi - F_lo, 0.0)
    pa = np.sort(pits.reshape(-1))
    n = float(pa.size)
    ii = np.arange(1, pa.size + 1, dtype=np.float64)
    ks = max(float(np.max(ii / n - pa)), float(np.max(pa - (ii - 1.0) / n)))
    cov90 = float(np.mean((pa >= 0.05) & (pa <= 0.95)))
    return {
        "d": 0,
        "M": int(M),
        "eval_nll": eval_nll,
        "stat_cov_frob_rel_eval": stat_cov,
        "stat_offdiag_frob_rel_eval": 1.0,
        "var_ratio_max_vs_eval": float(np.max(var0 / np.maximum(ev_var, 1.0e-12))),
        "stat_fano_med_rel_eval": fano_rel,
        "zero_rate_mae_eval": z0_mae,
        "tail_mae_eval": t_mae,
        "pit_ks_stat": ks,
        "pit_cov90": cov90,
        "n_r_at_hi": int(np.sum(r_hat >= R_HI_THRESH)),
        "r": [float(v) for v in r_hat],
        "b": [float(math.log(max(m / dt, 1.0e-12))) for m in mu_fit],
    }


def check_prerequisites() -> dict[str, Any]:
    base = R3.check_prerequisites()
    rl3_ok, rl3_a, rl3_e = R3.R2.R1._verify_sha_map(REAL3_FROZEN_FILE_SHA, "real3")
    errors = list(base["errors"]) + rl3_e
    checks = dict(base["checks"])
    checks["real3_preserve_ok"] = bool(rl3_ok)
    return {
        "ok": bool(base["ok"] and rl3_ok and not errors),
        "checks": checks,
        "v1_pinned_sha256": base["v1_pinned_sha256"],
        "p0_frozen_file_sha256": base["p0_frozen_file_sha256"],
        "d1_frozen_file_sha256": base["d1_frozen_file_sha256"],
        "d1r1_frozen_file_sha256": base["d1r1_frozen_file_sha256"],
        "d1r2_frozen_file_sha256": base["d1r2_frozen_file_sha256"],
        "d1r3_frozen_file_sha256": base["d1r3_frozen_file_sha256"],
        "real1_frozen_file_sha256": base["real1_frozen_file_sha256"],
        "real2_frozen_file_sha256": base["real2_frozen_file_sha256"],
        "real3_frozen_file_sha256": rl3_a,
        "m8_35_sha256": base["m8_35_sha256"],
        "errors": errors,
    }


def check_protocol() -> dict[str, Any]:
    errors: list[str] = []
    if not PROTOCOL_PATH.is_file():
        return {"ok": False, "errors": ["missing_real4_protocol"]}
    raw_bad = scan_json_nonfinite_tokens(PROTOCOL_PATH)
    if raw_bad:
        errors.append(f"protocol_raw_nonfinite:{len(raw_bad)}")
    proto = load_json(PROTOCOL_PATH)
    body_sha = protocol_body_sha256(proto)
    file_sha = sha_file(PROTOCOL_PATH)
    design_sha = sha_file(ROOT / DESIGN_DOC) if (ROOT / DESIGN_DOC).is_file() else None
    plan_sha = sha_file(ROOT / PLAN_DOC) if (ROOT / PLAN_DOC).is_file() else None
    code_ok = True
    for rel, exp_sha in sorted(proto.get("real4_code_sha256", {}).items()):
        p = ROOT / rel
        if not p.is_file() or sha_file(p) != exp_sha:
            code_ok = False
            errors.append(f"code_sha_mismatch:{rel}")
    checks = {
        "schema_ok": proto.get("schema") == SCHEMA_PROTOCOL,
        "canonical_body_sha_ok": proto.get("protocol_sha256") == body_sha,
        "design_sha_ok": proto.get("design_sha256") == design_sha,
        "plan_sha_ok": proto.get("plan_sha256") == plan_sha,
        "code_sha_ok": code_ok,
        "constants_ok": proto.get("constants") == REAL4_CONSTANTS,
        "gate_order_ok": proto.get("gate_order") == GATE_ORDER,
        "outputs_ok": proto.get("outputs") == OUTPUT_PATHS,
        "real3_pin_map_ok": proto.get("real3_frozen_file_sha256") == REAL3_FROZEN_FILE_SHA,
        "m8_manifest_pin_ok": proto.get("m8_manifest_sha256") == M8_MANIFEST_SHA256,
        "flags_ok": all(proto.get(k) == v for k, v in governance_flags().items()),
        "all_finite_ok": bool(proto.get("all_finite") is True and all_finite_obj(proto) and not raw_bad),
    }
    for k, ok in checks.items():
        if not ok:
            errors.append(f"protocol_check_failed:{k}")
    return {
        "ok": bool(all(checks.values()) and not errors),
        "checks": checks,
        "errors": errors,
        "protocol": proto,
        "protocol_sha256": body_sha,
        "protocol_file_sha256": file_sha,
        "design_sha256": design_sha,
        "plan_sha256": plan_sha,
    }


def artifact_header(schema: str, proto_ctx: dict[str, Any] | None = None) -> dict[str, Any]:
    pctx = check_protocol() if proto_ctx is None else proto_ctx
    if not pctx["ok"]:
        raise RuntimeError(f"ETGI v2 real4 protocol verification failed: {pctx['errors']}")
    hdr = {
        "schema": schema,
        "schema_protocol": SCHEMA_PROTOCOL,
        "protocol_path": OUTPUT_PATHS["protocol_path"],
        "protocol_sha256": pctx["protocol_sha256"],
        "protocol_file_sha256": pctx["protocol_file_sha256"],
        "design_sha256": pctx["design_sha256"],
        "plan_sha256": pctx["plan_sha256"],
        "baseline_commit": BASELINE_COMMIT,
        "status_text": STATUS_TEXT,
        "cohort_caveat": COHORT_CAVEAT,
        "clock_and_covariate_note": CLOCK_AND_COVARIATE_NOTE,
        "m8_manifest_sha256": M8_MANIFEST_SHA256,
    }
    hdr.update(governance_flags())
    return hdr
