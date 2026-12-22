"""MAGI-HG ETGI v2 Moment-Constrained Emission Geometry (etgi_v2_mceg1) common constants & helpers.

Pins 12-layer historical read-only SHA-256 chain (v1..real4, p1_ext, m8 manifest + 35 .npy,
ext1 manifest + 18 .npy, and the 4 archived etgi_v2_ext1_*.json files at commit 399595c).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v2_ext1_common as E1C
from experiments.magi_hg_round import etgi_v2_real3_common as R3C
from experiments.magi_hg_round import etgi_v2_real4_common as R4C

ROOT = R4C.ROOT

DESIGN_DOC = "docs/MAGI_HG_ETGI_V2_MCEG1_DESIGN.zh-CN.md"
PLAN_DOC = "docs/MAGI_HG_ETGI_V2_MCEG1_EXPERIMENT_PLAN.zh-CN.md"
RESULTS_DOC = "docs/MAGI_HG_ETGI_V2_MCEG1_RESULTS.zh-CN.md"

EXT1_MANIFEST_PATH = E1C.EXT1_MANIFEST_PATH
EXT1_MANIFEST_SHA256 = E1C.EXT1_MANIFEST_SHA256
M8_MANIFEST_PATH = R4C.M8_MANIFEST_PATH
M8_MANIFEST_SHA256 = R4C.M8_MANIFEST_SHA256

OUTPUT_PATHS = {
    "protocol_path": "results/magi_hg/etgi_v2_mceg1_protocol.json",
    "result_path": "results/magi_hg/etgi_v2_mceg1_results.json",
    "validation_path": "results/magi_hg/etgi_v2_mceg1_validation.json",
    "score_path": "results/magi_hg/etgi_v2_mceg1_score.json",
}

PROTOCOL_PATH = ROOT / OUTPUT_PATHS["protocol_path"]
RESULT_PATH = ROOT / OUTPUT_PATHS["result_path"]
VALIDATION_PATH = ROOT / OUTPUT_PATHS["validation_path"]
SCORE_PATH = ROOT / OUTPUT_PATHS["score_path"]
SMOKE_PATH = Path("/tmp/etgi_v2_mceg1_smoke.json")

SCHEMA_PROTOCOL = "magi_hg.etgi_v2.mceg1.protocol.v1"
SCHEMA_RESULT = "magi_hg.etgi_v2.mceg1.results.v1"
SCHEMA_VALIDATION = "magi_hg.etgi_v2.mceg1.validation.v1"
SCHEMA_SCORE = "magi_hg.etgi_v2.mceg1.score.v1"

STATUS_TEXT = (
    "ETGI v2 Moment-Constrained Emission Geometry (etgi_v2_mceg1: independent branched sequential "
    "conditional H=8 Defensive-Mixture SMC + gauge-invariant M0-M5 analytical moment constraints "
    "across strictly separated ext6 and dev7 slices)；scored=false；promotion=none"
)
SCOPE_CAVEAT = (
    "ext6（6 只未见 IBL 小鼠）与 dev7（7 只开发小鼠）严格分离评价、绝不混池；"
    "二者均来自同一公开 IBL Brain-Wide Map release，不声称新实验室外部队列。"
    "HNU1-R 按指令暂缓；Z-P0-C1..C5/D1/E2 已归档不重跑。"
)
BASELINE_COMMIT = "399595c"

EXT1_FROZEN_FILE_SHA = {
    "results/magi_hg/etgi_v2_ext1_protocol.json": "a5d96ce13c24d19034c33e2ef759b3af549f1dcf07fa69ace9d0b16276be6a9c",
    "results/magi_hg/etgi_v2_ext1_results.json": "0443c4c10f23ebb78c8291768f232230d05a3e60d9efc2c08173e38da1693ec5",
    "results/magi_hg/etgi_v2_ext1_validation.json": "2175570a3e3c4f0094ca15992950bf40e2635df3d340a16a25e34af5df77b7db",
    "results/magi_hg/etgi_v2_ext1_score.json": "a1e96198aac29d1849d8478bf978c1eb580d083a113d362b0db84cc16e970951",
}

EXT_ANIMALS = E1C.EXT_ANIMALS
DEV_ANIMALS = R4C.ANIMALS
DT_250MS = R4C.DT_250MS
R_HI_THRESH = R4C.R_HI_THRESH
LAGS = R4C.LAGS
TAILS_250MS = R4C.TAILS_250MS
REG_G5_BASE = dict(R4C.REG_G5_BASE)

ARMS = (
    "M0_G5",
    "M1_K_Hard",
    "M2_Fano_Hard",
    "M3_Var_Soft",
    "M4_MeanFano_Hard",
    "M5_MultiObj",
)
CONSTRAINED_ARMS = ("M1_K_Hard", "M2_Fano_Hard", "M4_MeanFano_Hard", "M5_MultiObj")
FANO_CONSTRAINED_ARMS = ("M2_Fano_Hard", "M4_MeanFano_Hard", "M5_MultiObj")

# Gauge-invariant moment geometry constants
K_FIXED = 2.0
LAM_V_M3 = 20.0
LAM_V_M5 = 10.0
LAM_OFF_M5 = 20.0
M5_OFFDIAG_MAX_LOG_MU_PLUS_K = 100.0
M5_OFFDIAG_MAX_2LOG_MU_PLUS_K = 150.0

# Smooth Rockafellar-Wets Augmented Lagrangian schedule (on scaled per-cell objective)
AL_MAX_OUTER = 10
AL_RHO_INIT = 20.0
AL_RHO_MULT = 4.0
AL_RHO_MAX = 1.0e7
AL_VIOL_TOL = 1.0e-4
AL_INNER_MAXITER = 250
FEAS_HARD_GATE_TOL = 1.0e-3

# Training 11-block bootstrap moment budget
BOOT_BLOCK_BINS = 40
BOOT_N_DRAWS = 2000
BOOT_FANO_FLOOR = 1.25
BOOT_FANO_MULT = 1.5
BOOT_MU_LO_FLOOR = 1.0e-4
BOOT_MU_LO_MULT = 0.8
BOOT_MU_HI_MULT = 1.25

# Base L-BFGS-B options (for M0 / M3)
OPT_MAXITER = R4C.OPT_MAXITER
OPT_MAXCOR = R4C.OPT_MAXCOR
OPT_FTOL = R4C.OPT_FTOL
OPT_GTOL = R4C.OPT_GTOL

# Oracle & validation tolerances
ORACLE_GAUGE_TOL = 1.0e-13
ORACLE_MCEG_FD_TOL = 1.0e-7
ORACLE_TORCH_REL_TOL = 1.0e-10
ORACLE_H8_GRID_TOL = 1.0e-3
ORACLE_H8_STAB_TOL = 0.005
ORACLE_H8_ESS_MIN = 500.0

SMC_PARTICLES = R4C.SMC_PARTICLES
SMC_REF_PARTICLES = R4C.SMC_REF_PARTICLES
SMC_SEEDS = R4C.SMC_SEEDS
SMC_STABILITY_TOL = 0.01
H8_SEQ_STABILITY_TOL = 0.01
SMC_LOG_RATE_CAP = R4C.SMC_LOG_RATE_CAP
DEF_MIX_W_LAP = R4C.DEF_MIX_W_LAP
DEF_MIX_W_PRIOR = R4C.DEF_MIX_W_PRIOR
EVAL_BURNIN = R4C.EVAL_BURNIN
MULTISTEP_HORIZONS = R4C.MULTISTEP_HORIZONS
MULTISTEP_STEP = R4C.MULTISTEP_STEP
N_ROLLOUTS = R4C.N_ROLLOUTS
MC_FREEGEN_DRAWS = R4C.MC_FREEGEN_DRAWS
N_STARTS = 2
N_WORKERS = 4

SLICES: dict[str, dict[str, Any]] = {
    "ext6_M8_d2_d8": {"cohort": "ext6", "animals": list(EXT_ANIMALS), "M": 8, "dims": [2, 8]},
    "ext6_M16_d2": {"cohort": "ext6", "animals": list(EXT_ANIMALS), "M": 16, "dims": [2]},
    "dev7_M8_d2": {"cohort": "dev7", "animals": list(DEV_ANIMALS), "M": 8, "dims": [2]},
}

EXPECTED_SLICE_FITS = {
    name: len(cfg["animals"]) * len(cfg["dims"]) * len(ARMS) * N_STARTS
    for name, cfg in SLICES.items()
}
EXPECTED_SLICE_WINNERS = {k: v // N_STARTS for k, v in EXPECTED_SLICE_FITS.items()}
EXPECTED_TOTAL_FITS = sum(EXPECTED_SLICE_FITS.values())      # 300
EXPECTED_TOTAL_EVALS = sum(EXPECTED_SLICE_WINNERS.values())  # 150

GATE_ORDER = [
    "G1_preserve_12layer_and_data_pins_ok",
    "G2_protocol_and_strict_finite_ok",
    "G3_mceg_oracle_gauge_grad_and_h8seq_ok",
    "G4_count_ll_sanity_and_certs_ok",
    "G5_complete_300_fits_and_150_evals",
    "G6_fitted_endpoint_torch_ad_and_feasibility_ok",
    "G7_def_smc_1step_and_h8seq_stability_ok",
]

MCEG1_CONSTANTS: dict[str, Any] = {
    "EXT_ANIMALS": list(EXT_ANIMALS),
    "DEV_ANIMALS": list(DEV_ANIMALS),
    "ARMS": list(ARMS),
    "CONSTRAINED_ARMS": list(CONSTRAINED_ARMS),
    "FANO_CONSTRAINED_ARMS": list(FANO_CONSTRAINED_ARMS),
    "DT_250MS": DT_250MS,
    "R_HI_THRESH": R_HI_THRESH,
    "REG_G5_BASE": dict(REG_G5_BASE),
    "K_FIXED": K_FIXED,
    "LAM_V_M3": LAM_V_M3,
    "LAM_V_M5": LAM_V_M5,
    "LAM_OFF_M5": LAM_OFF_M5,
    "M5_OFFDIAG_MAX_LOG_MU_PLUS_K": M5_OFFDIAG_MAX_LOG_MU_PLUS_K,
    "M5_OFFDIAG_MAX_2LOG_MU_PLUS_K": M5_OFFDIAG_MAX_2LOG_MU_PLUS_K,
    "AL_MAX_OUTER": AL_MAX_OUTER,
    "AL_RHO_INIT": AL_RHO_INIT,
    "AL_RHO_MULT": AL_RHO_MULT,
    "AL_RHO_MAX": AL_RHO_MAX,
    "AL_VIOL_TOL": AL_VIOL_TOL,
    "AL_INNER_MAXITER": AL_INNER_MAXITER,
    "FEAS_HARD_GATE_TOL": FEAS_HARD_GATE_TOL,
    "BOOT_BLOCK_BINS": BOOT_BLOCK_BINS,
    "BOOT_N_DRAWS": BOOT_N_DRAWS,
    "BOOT_FANO_FLOOR": BOOT_FANO_FLOOR,
    "BOOT_FANO_MULT": BOOT_FANO_MULT,
    "BOOT_MU_LO_FLOOR": BOOT_MU_LO_FLOOR,
    "BOOT_MU_LO_MULT": BOOT_MU_LO_MULT,
    "BOOT_MU_HI_MULT": BOOT_MU_HI_MULT,
    "OPT_MAXITER": OPT_MAXITER,
    "OPT_MAXCOR": OPT_MAXCOR,
    "OPT_FTOL": OPT_FTOL,
    "OPT_GTOL": OPT_GTOL,
    "ORACLE_GAUGE_TOL": ORACLE_GAUGE_TOL,
    "ORACLE_MCEG_FD_TOL": ORACLE_MCEG_FD_TOL,
    "ORACLE_TORCH_REL_TOL": ORACLE_TORCH_REL_TOL,
    "ORACLE_H8_GRID_TOL": ORACLE_H8_GRID_TOL,
    "ORACLE_H8_STAB_TOL": ORACLE_H8_STAB_TOL,
    "ORACLE_H8_ESS_MIN": ORACLE_H8_ESS_MIN,
    "SMC_PARTICLES": SMC_PARTICLES,
    "SMC_REF_PARTICLES": SMC_REF_PARTICLES,
    "SMC_SEEDS": list(SMC_SEEDS),
    "SMC_STABILITY_TOL": SMC_STABILITY_TOL,
    "H8_SEQ_STABILITY_TOL": H8_SEQ_STABILITY_TOL,
    "SMC_LOG_RATE_CAP": SMC_LOG_RATE_CAP,
    "DEF_MIX_W_LAP": DEF_MIX_W_LAP,
    "DEF_MIX_W_PRIOR": DEF_MIX_W_PRIOR,
    "EVAL_BURNIN": EVAL_BURNIN,
    "MULTISTEP_HORIZONS": list(MULTISTEP_HORIZONS),
    "MULTISTEP_STEP": MULTISTEP_STEP,
    "N_ROLLOUTS": N_ROLLOUTS,
    "MC_FREEGEN_DRAWS": MC_FREEGEN_DRAWS,
    "LAGS": list(LAGS),
    "TAILS_250MS": list(TAILS_250MS),
    "N_STARTS": N_STARTS,
    "SLICES": SLICES,
    "EXPECTED_SLICE_FITS": EXPECTED_SLICE_FITS,
    "EXPECTED_SLICE_WINNERS": EXPECTED_SLICE_WINNERS,
    "EXPECTED_TOTAL_FITS": EXPECTED_TOTAL_FITS,
    "EXPECTED_TOTAL_EVALS": EXPECTED_TOTAL_EVALS,
}

sha_file = R4C.sha_file
load_json = R4C.load_json
all_finite_obj = R4C.all_finite_obj
protocol_body_sha256 = R4C.protocol_body_sha256
scan_json_nonfinite_tokens = R4C.scan_json_nonfinite_tokens
write_json_strict_atomic = R4C.write_json_strict_atomic
empirical_summary = R4C.empirical_summary
static_h0_nb_eval = E1C.static_h0_nb_eval


def mceg1_seed(*parts: Any) -> int:
    payload = "ETGI_V2_MCEG1|" + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2 ** 31)


def governance_flags() -> dict[str, Any]:
    return {
        "scored": False,
        "promotion": "none",
        "nonlogconcave_nb_deployment_authorized": False,
        "hnu1_deferred": True,
        "ext1_preserved": True,
        "ext6_dev7_strictly_separated": True,
    }


def compute_training_moment_budget(Y_fit: np.ndarray, cohort: str, animal: str, M: int) -> dict[str, Any]:
    """Compute strictly training-only 11-block bootstrap Fano/mean/variance/cov budgets."""
    Ya = np.asarray(Y_fit, dtype=np.float64)
    T, M_obs = Ya.shape
    if M_obs != int(M):
        raise ValueError(f"M mismatch: {M_obs} vs {M}")
    nb = T // BOOT_BLOCK_BINS
    if nb < 2:
        raise ValueError(f"T={T} too short for block length {BOOT_BLOCK_BINS}")
    T_blk = nb * BOOT_BLOCK_BINS
    mu_raw = np.mean(Ya, axis=0)
    mu_fit = np.maximum(mu_raw, 1.0e-6)
    var_fit = np.maximum(np.var(Ya, axis=0), 1.0e-6)
    fano_fit = np.var(Ya, axis=0) / mu_fit
    xc = Ya - mu_raw[None, :]
    ft_cov = (xc.T @ xc) / float(T)
    ft_cov_frob_sq = max(float(np.sum(ft_cov * ft_cov)), 1.0e-12)

    rng = np.random.default_rng(mceg1_seed("boot_budget", cohort, animal, M))
    Yb = Ya[:T_blk].reshape(nb, BOOT_BLOCK_BINS, M_obs)
    draws = rng.integers(0, nb, size=(BOOT_N_DRAWS, nb))
    mb = np.empty((BOOT_N_DRAWS, M_obs), dtype=np.float64)
    fb = np.empty((BOOT_N_DRAWS, M_obs), dtype=np.float64)
    for i in range(BOOT_N_DRAWS):
        samp = Yb[draws[i]].reshape(T_blk, M_obs)
        ms = np.maximum(np.mean(samp, axis=0), 1.0e-6)
        mb[i] = ms
        fb[i] = np.var(samp, axis=0) / ms

    f95 = np.percentile(fb, 95, axis=0)
    fmax = np.maximum(BOOT_FANO_FLOOR, BOOT_FANO_MULT * np.maximum(fano_fit, f95))
    m5 = np.percentile(mb, 5, axis=0)
    m95 = np.percentile(mb, 95, axis=0)
    mu_lo = np.maximum(BOOT_MU_LO_FLOOR, np.minimum(BOOT_MU_LO_MULT * m5, BOOT_MU_LO_MULT * mu_fit))
    mu_hi = np.maximum(BOOT_MU_HI_MULT * m95, BOOT_MU_HI_MULT * mu_fit)
    log_fmax_m1 = np.log(fmax - 1.0)
    kmax_inf = np.log(1.0 + (fmax - 1.0) / mu_fit)
    return {
        "n_blocks": int(nb),
        "block_bins": int(BOOT_BLOCK_BINS),
        "n_boot": int(BOOT_N_DRAWS),
        "mu_fit": mu_fit,
        "var_fit": var_fit,
        "log_V_fit": np.log(var_fit),
        "fano_fit": fano_fit,
        "f95": f95,
        "fmax": fmax,
        "log_fmax_m1": log_fmax_m1,
        "kmax_inf_at_mufit": kmax_inf,
        "m5": m5,
        "m95": m95,
        "mu_lo": mu_lo,
        "mu_hi": mu_hi,
        "log_mu_lo": np.log(mu_lo),
        "log_mu_hi": np.log(mu_hi),
        "ft_cov": ft_cov,
        "ft_cov_frob_sq": float(ft_cov_frob_sq),
    }


def serialize_budget_summary(b: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_blocks": int(b["n_blocks"]),
        "block_bins": int(b["block_bins"]),
        "n_boot": int(b["n_boot"]),
        "mu_fit": [float(v) for v in b["mu_fit"]],
        "var_fit": [float(v) for v in b["var_fit"]],
        "fano_fit": [float(v) for v in b["fano_fit"]],
        "f95": [float(v) for v in b["f95"]],
        "fmax": [float(v) for v in b["fmax"]],
        "kmax_inf_at_mufit": [float(v) for v in b["kmax_inf_at_mufit"]],
        "mu_lo": [float(v) for v in b["mu_lo"]],
        "mu_hi": [float(v) for v in b["mu_hi"]],
        "ft_cov_frob_sq": float(b["ft_cov_frob_sq"]),
    }


def load_slice_panel(
    cohort: str,
    animal: str,
    M_dim: int,
    ext_man: dict[str, Any],
    dev_man: dict[str, Any],
) -> dict[str, Any]:
    if cohort == "ext6":
        pd = E1C.load_ext_mouse_panel_M(animal, M_dim, ext_man)
        return {
            "cohort": "ext6",
            "animal": animal,
            "M": int(M_dim),
            "lab": pd["lab"],
            "Y_fit": pd["Y_fit_T110"],
            "Y_eval": pd["Y_eval_gap60"],
            "fit_stats": pd["fit_stats"],
            "eval_stats": pd["eval_gap60_stats"],
        }
    if cohort == "dev7":
        pd = R4C.load_multiwindow_mouse_panel_M(animal, M_dim, dev_man)
        return {
            "cohort": "dev7",
            "animal": animal,
            "M": int(M_dim),
            "lab": pd["lab"],
            "Y_fit": pd["Y_fit_by_T"][110],
            "Y_eval": pd["Y_eval"],
            "fit_stats": pd["fit_stats_by_T"]["110"],
            "eval_stats": pd["eval_stats"],
        }
    raise ValueError(f"Unknown cohort={cohort}")


def check_prerequisites() -> dict[str, Any]:
    base = E1C.check_prerequisites()
    ext1_ok, ext1_a, ext1_e = R3C.R2.R1._verify_sha_map(EXT1_FROZEN_FILE_SHA, "ext1")
    errors = list(base["errors"]) + ext1_e
    checks = dict(base["checks"])
    checks["ext1_preserve_ok"] = bool(ext1_ok)
    return {
        "ok": bool(base["ok"] and ext1_ok and not errors),
        "checks": checks,
        "v1_pinned_sha256": base["v1_pinned_sha256"],
        "p0_frozen_file_sha256": base["p0_frozen_file_sha256"],
        "d1_frozen_file_sha256": base["d1_frozen_file_sha256"],
        "d1r1_frozen_file_sha256": base["d1r1_frozen_file_sha256"],
        "d1r2_frozen_file_sha256": base["d1r2_frozen_file_sha256"],
        "d1r3_frozen_file_sha256": base["d1r3_frozen_file_sha256"],
        "real1_frozen_file_sha256": base["real1_frozen_file_sha256"],
        "real2_frozen_file_sha256": base["real2_frozen_file_sha256"],
        "real3_frozen_file_sha256": base["real3_frozen_file_sha256"],
        "real4_frozen_file_sha256": base["real4_frozen_file_sha256"],
        "p1_ext_pinned_sha256": base["p1_ext_pinned_sha256"],
        "ext1_18_sha256": base["ext1_18_sha256"],
        "ext1_frozen_file_sha256": ext1_a,
        "errors": errors,
    }


def check_protocol() -> dict[str, Any]:
    errors: list[str] = []
    if not PROTOCOL_PATH.is_file():
        return {"ok": False, "errors": ["missing_mceg1_protocol"]}
    raw_bad = scan_json_nonfinite_tokens(PROTOCOL_PATH)
    if raw_bad:
        errors.append(f"protocol_raw_nonfinite:{len(raw_bad)}")
    proto = load_json(PROTOCOL_PATH)
    body_sha = protocol_body_sha256(proto)
    file_sha = sha_file(PROTOCOL_PATH)
    design_sha = sha_file(ROOT / DESIGN_DOC) if (ROOT / DESIGN_DOC).is_file() else None
    plan_sha = sha_file(ROOT / PLAN_DOC) if (ROOT / PLAN_DOC).is_file() else None
    code_ok = True
    for rel, exp_sha in sorted(proto.get("mceg1_code_sha256", {}).items()):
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
        "constants_ok": proto.get("constants") == MCEG1_CONSTANTS,
        "gate_order_ok": proto.get("gate_order") == GATE_ORDER,
        "outputs_ok": proto.get("outputs") == OUTPUT_PATHS,
        "ext1_pin_map_ok": proto.get("ext1_frozen_file_sha256") == EXT1_FROZEN_FILE_SHA,
        "ext1_manifest_pin_ok": proto.get("ext1_manifest_sha256") == EXT1_MANIFEST_SHA256,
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
        raise RuntimeError(f"ETGI v2 mceg1 protocol verification failed: {pctx['errors']}")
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
        "scope_caveat": SCOPE_CAVEAT,
        "ext1_manifest_sha256": EXT1_MANIFEST_SHA256,
        "m8_manifest_sha256": M8_MANIFEST_SHA256,
    }
    hdr.update(governance_flags())
    return hdr
