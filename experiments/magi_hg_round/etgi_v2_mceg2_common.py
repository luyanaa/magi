"""MAGI-HG ETGI v2 Clean Complexity Scaling (etgi_v2_mceg2) common constants & helpers.

Pins 13-layer historical read-only SHA-256 chain (v1..real4, p1_ext, m8 manifest + 35 .npy,
ext1 manifest + 18 .npy, etgi_v2_ext1_*.json, and the 4 archived etgi_v2_mceg1_*.json files).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v2_ext1_common as E1C
from experiments.magi_hg_round import etgi_v2_mceg1_common as CM1
from experiments.magi_hg_round import etgi_v2_real3_common as R3C
from experiments.magi_hg_round import etgi_v2_real4_common as R4C

ROOT = CM1.ROOT

DESIGN_DOC = "docs/MAGI_HG_ETGI_V2_MCEG2_DESIGN.zh-CN.md"
PLAN_DOC = "docs/MAGI_HG_ETGI_V2_MCEG2_EXPERIMENT_PLAN.zh-CN.md"
RESULTS_DOC = "docs/MAGI_HG_ETGI_V2_MCEG2_RESULTS.zh-CN.md"

EXT1_MANIFEST_PATH = CM1.EXT1_MANIFEST_PATH
EXT1_MANIFEST_SHA256 = CM1.EXT1_MANIFEST_SHA256
M8_MANIFEST_PATH = CM1.M8_MANIFEST_PATH
M8_MANIFEST_SHA256 = CM1.M8_MANIFEST_SHA256

OUTPUT_PATHS = {
    "protocol_path": "results/magi_hg/etgi_v2_mceg2_protocol.json",
    "result_path": "results/magi_hg/etgi_v2_mceg2_results.json",
    "validation_path": "results/magi_hg/etgi_v2_mceg2_validation.json",
    "score_path": "results/magi_hg/etgi_v2_mceg2_score.json",
}

PROTOCOL_PATH = ROOT / OUTPUT_PATHS["protocol_path"]
RESULT_PATH = ROOT / OUTPUT_PATHS["result_path"]
VALIDATION_PATH = ROOT / OUTPUT_PATHS["validation_path"]
SCORE_PATH = ROOT / OUTPUT_PATHS["score_path"]
SCRATCH_PARTS_DIR = Path(
    "/Users/yanlu/.gemini/antigravity-cli/brain/469ac0bc-36ce-48ce-9f1b-481db7567806/scratch/mceg2_parts"
)

SCHEMA_PROTOCOL = "magi_hg.etgi_v2.mceg2.protocol.v1"
SCHEMA_RESULT = "magi_hg.etgi_v2.mceg2.results.v1"
SCHEMA_VALIDATION = "magi_hg.etgi_v2.mceg2.validation.v1"
SCHEMA_SCORE = "magi_hg.etgi_v2.mceg2.score.v1"

BASELINE_COMMIT = "d58dcd6"
STATUS_TEXT = (
    "ETGI v2 Clean Complexity Scaling (etgi_v2_mceg2 Stage 1A: full d=0,1,2,4,8 x 5-arm "
    "scaling with closed-form lag-1/2/4/8 autocovariance & 61-pt GH tails, M8/M16 common-target "
    "T8 causal decomposition, and C4 synthetic 4-start recovery across strictly separated ext6 "
    "and dev7)；scored=false；promotion=none"
)
SCOPE_CAVEAT = (
    "Stage 1A 100% 离线：ext6（6 只 IBL 小鼠）与 dev7（7 只开发小鼠）严格分离评价、绝不混池；"
    "ext6 此前已用于 EXT1 与 MCEG1 评估，不称作未触碰终验集；全新 ext_new6 终验延后至 "
    "Stage 1B。Z-External-E3 与 03 taxis 本轮未启动；HNU1-R 维持暂缓。"
)

MCEG1_FROZEN_FILE_SHA = {
    "results/magi_hg/etgi_v2_mceg1_protocol.json": "7060263ddc6763f3176712e06e003788cd1e01331a5ae497319f101d7a1c8b77",
    "results/magi_hg/etgi_v2_mceg1_results.json": "9aba7f8bbf175dd8bcd491f69b09a87128d24b7b87ee9df5d2aa6c13a31a0e3d",
    "results/magi_hg/etgi_v2_mceg1_validation.json": "cd37ff1e690bdf7bdea353653e5671a2f618033217a8847970dbec2f87b7d5ab",
    "results/magi_hg/etgi_v2_mceg1_score.json": "d9ec5bf9b74608297f0441feed3101f4679f719a51863969490f42f353d0f801",
}

EXT_ANIMALS = CM1.EXT_ANIMALS
DEV_ANIMALS = CM1.DEV_ANIMALS
DT_250MS = CM1.DT_250MS
R_HI_THRESH = CM1.R_HI_THRESH
REG_G5_BASE = dict(CM1.REG_G5_BASE)

# Fixed 5-arm MCEG2 comparison (excludes dominated M2_Fano_Hard)
ARMS: tuple[str, ...] = (
    "M0_G5",
    "M1_K_Hard",
    "M3_Var_Soft",
    "M4_MeanFano_Hard",
    "M5_MultiObj",
)
C3_ARMS: tuple[str, ...] = ("M0_G5", "M5_MultiObj")
CONSTRAINED_ARMS: tuple[str, ...] = ("M1_K_Hard", "M4_MeanFano_Hard", "M5_MultiObj")
FANO_CONSTRAINED_ARMS: tuple[str, ...] = ("M4_MeanFano_Hard", "M5_MultiObj")

DIMS: tuple[int, ...] = (1, 2, 4, 8)
ALL_DIMS_WITH_ZERO: tuple[int, ...] = (0, 1, 2, 4, 8)
LAGS: tuple[int, ...] = (1, 2, 4, 8)
TAILS_250MS: tuple[int, ...] = (5, 10, 20)
T8_DIM = 8
GH_NODES = 61
RSE_EPS_TARGET = 0.10

# C4 Synthetic Recovery configuration
C4_REGIMES: tuple[str, ...] = ("interior_feasible", "boundary_bursty")
C4_DIMS: tuple[int, ...] = (1, 2, 4)
C4_T_GRID: tuple[int, ...] = (440, 1760)
C4_M = 8
C4_N_STARTS = 4
C4_START_LABELS: tuple[str, ...] = ("true_init", "local_perturb", "spectral_init", "wide_hard_init")

# Reuse all MCEG1 optimization, bootstrap, AL, and SMC constants verbatim
K_FIXED = CM1.K_FIXED
LAM_V_M3 = CM1.LAM_V_M3
LAM_V_M5 = CM1.LAM_V_M5
LAM_OFF_M5 = CM1.LAM_OFF_M5
M5_OFFDIAG_MAX_LOG_MU_PLUS_K = CM1.M5_OFFDIAG_MAX_LOG_MU_PLUS_K
M5_OFFDIAG_MAX_2LOG_MU_PLUS_K = CM1.M5_OFFDIAG_MAX_2LOG_MU_PLUS_K
AL_MAX_OUTER = CM1.AL_MAX_OUTER
AL_RHO_INIT = CM1.AL_RHO_INIT
AL_RHO_MULT = CM1.AL_RHO_MULT
AL_RHO_MAX = CM1.AL_RHO_MAX
AL_VIOL_TOL = CM1.AL_VIOL_TOL
AL_INNER_MAXITER = CM1.AL_INNER_MAXITER
FEAS_HARD_GATE_TOL = CM1.FEAS_HARD_GATE_TOL
BOOT_BLOCK_BINS = CM1.BOOT_BLOCK_BINS
BOOT_N_DRAWS = CM1.BOOT_N_DRAWS
BOOT_FANO_FLOOR = CM1.BOOT_FANO_FLOOR
BOOT_FANO_MULT = CM1.BOOT_FANO_MULT
BOOT_MU_LO_FLOOR = CM1.BOOT_MU_LO_FLOOR
BOOT_MU_LO_MULT = CM1.BOOT_MU_LO_MULT
BOOT_MU_HI_MULT = CM1.BOOT_MU_HI_MULT
OPT_MAXITER = CM1.OPT_MAXITER
OPT_MAXCOR = CM1.OPT_MAXCOR
OPT_FTOL = CM1.OPT_FTOL
OPT_GTOL = CM1.OPT_GTOL
ORACLE_GAUGE_TOL = CM1.ORACLE_GAUGE_TOL
ORACLE_MCEG_FD_TOL = CM1.ORACLE_MCEG_FD_TOL
ORACLE_TORCH_REL_TOL = CM1.ORACLE_TORCH_REL_TOL
ORACLE_H8_GRID_TOL = CM1.ORACLE_H8_GRID_TOL
ORACLE_H8_STAB_TOL = CM1.ORACLE_H8_STAB_TOL
ORACLE_H8_ESS_MIN = CM1.ORACLE_H8_ESS_MIN
ORACLE_MC_LAG_REL_TOL = 0.03
ORACLE_MC_TAIL_ABS_TOL = 0.005
ORACLE_PACK_TOL = 1.0e-12
SMC_PARTICLES = CM1.SMC_PARTICLES
SMC_REF_PARTICLES = CM1.SMC_REF_PARTICLES
SMC_SEEDS = CM1.SMC_SEEDS
SMC_STABILITY_TOL = CM1.SMC_STABILITY_TOL
H8_SEQ_STABILITY_TOL = CM1.H8_SEQ_STABILITY_TOL
SMC_LOG_RATE_CAP = CM1.SMC_LOG_RATE_CAP
DEF_MIX_W_LAP = CM1.DEF_MIX_W_LAP
DEF_MIX_W_PRIOR = CM1.DEF_MIX_W_PRIOR
EVAL_BURNIN = CM1.EVAL_BURNIN
MULTISTEP_HORIZONS = CM1.MULTISTEP_HORIZONS
MULTISTEP_STEP = CM1.MULTISTEP_STEP
N_ROLLOUTS = CM1.N_ROLLOUTS
MC_FREEGEN_DRAWS = CM1.MC_FREEGEN_DRAWS
N_STARTS = 2
N_WORKERS = 4

EXPECTED_COUNTS = {
    "c1_ext6_fits": len(EXT_ANIMALS) * len(DIMS) * len(ARMS) * N_STARTS,          # 240
    "c1_ext6_evals": len(EXT_ANIMALS) * len(DIMS) * len(ARMS),                    # 120
    "c1_ext6_d0": len(EXT_ANIMALS),                                               # 6
    "c1_dev7_fits": len(DEV_ANIMALS) * len(DIMS) * len(ARMS) * N_STARTS,          # 280
    "c1_dev7_evals": len(DEV_ANIMALS) * len(DIMS) * len(ARMS),                    # 140
    "c1_dev7_d0": len(DEV_ANIMALS),                                               # 7
    "c3_ext6_fits": len(EXT_ANIMALS) * len(DIMS) * len(C3_ARMS) * N_STARTS,       # 96
    "c3_ext6_evals": len(EXT_ANIMALS) * len(DIMS) * len(C3_ARMS),                 # 48
    "c3_dev7_fits": len(DEV_ANIMALS) * len(DIMS) * len(C3_ARMS) * N_STARTS,       # 112
    "c3_dev7_evals": len(DEV_ANIMALS) * len(DIMS) * len(C3_ARMS),                 # 56
    "c4_synth_fits": len(C4_REGIMES) * len(C4_DIMS) * len(C4_T_GRID) * len(ARMS) * C4_N_STARTS,  # 240
}
EXPECTED_TOTAL_FITS = (
    EXPECTED_COUNTS["c1_ext6_fits"]
    + EXPECTED_COUNTS["c1_dev7_fits"]
    + EXPECTED_COUNTS["c3_ext6_fits"]
    + EXPECTED_COUNTS["c3_dev7_fits"]
    + EXPECTED_COUNTS["c4_synth_fits"]
)  # 968
EXPECTED_TOTAL_REAL_EVALS = (
    EXPECTED_COUNTS["c1_ext6_evals"]
    + EXPECTED_COUNTS["c1_dev7_evals"]
    + EXPECTED_COUNTS["c3_ext6_evals"]
    + EXPECTED_COUNTS["c3_dev7_evals"]
)  # 364

GATE_ORDER = [
    "G1_preserve_13layer_and_data_pins_ok",
    "G2_protocol_and_strict_finite_ok",
    "G3_mceg2_oracle_all_ok",
    "G4_count_ll_sanity_and_certs_ok",
    "G5_complete_968_fits_and_364_evals",
    "G6_fitted_endpoint_torch_ad_and_feasibility_ok",
    "G7_def_smc_main_and_t8_stability_ok",
]

MCEG2_CONSTANTS: dict[str, Any] = {
    "EXT_ANIMALS": list(EXT_ANIMALS),
    "DEV_ANIMALS": list(DEV_ANIMALS),
    "ARMS": list(ARMS),
    "C3_ARMS": list(C3_ARMS),
    "CONSTRAINED_ARMS": list(CONSTRAINED_ARMS),
    "FANO_CONSTRAINED_ARMS": list(FANO_CONSTRAINED_ARMS),
    "DIMS": list(DIMS),
    "ALL_DIMS_WITH_ZERO": list(ALL_DIMS_WITH_ZERO),
    "LAGS": list(LAGS),
    "TAILS_250MS": list(TAILS_250MS),
    "T8_DIM": T8_DIM,
    "GH_NODES": GH_NODES,
    "RSE_EPS_TARGET": RSE_EPS_TARGET,
    "C4_REGIMES": list(C4_REGIMES),
    "C4_DIMS": list(C4_DIMS),
    "C4_T_GRID": list(C4_T_GRID),
    "C4_M": C4_M,
    "C4_N_STARTS": C4_N_STARTS,
    "C4_START_LABELS": list(C4_START_LABELS),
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
    "ORACLE_MC_LAG_REL_TOL": ORACLE_MC_LAG_REL_TOL,
    "ORACLE_MC_TAIL_ABS_TOL": ORACLE_MC_TAIL_ABS_TOL,
    "ORACLE_PACK_TOL": ORACLE_PACK_TOL,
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
    "N_STARTS": N_STARTS,
    "EXPECTED_COUNTS": dict(EXPECTED_COUNTS),
    "EXPECTED_TOTAL_FITS": EXPECTED_TOTAL_FITS,
    "EXPECTED_TOTAL_REAL_EVALS": EXPECTED_TOTAL_REAL_EVALS,
}

sha_file = CM1.sha_file
load_json = CM1.load_json
all_finite_obj = CM1.all_finite_obj
protocol_body_sha256 = CM1.protocol_body_sha256
scan_json_nonfinite_tokens = CM1.scan_json_nonfinite_tokens
write_json_strict_atomic = CM1.write_json_strict_atomic
compute_training_moment_budget = CM1.compute_training_moment_budget
serialize_budget_summary = CM1.serialize_budget_summary


def mceg2_seed(*parts: Any) -> int:
    payload = "ETGI_V2_MCEG2|" + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2 ** 31)


def governance_flags() -> dict[str, Any]:
    return {
        "scored": False,
        "promotion": "none",
        "nonlogconcave_nb_deployment_authorized": False,
        "hnu1_deferred": True,
        "mceg1_preserved": True,
        "ext1_preserved": True,
        "ext6_dev7_strictly_separated": True,
        "unseen_ext_new6_deferred": True,
    }


def empirical_summary_mceg2(
    Y: np.ndarray,
    lags: tuple[int, ...] = LAGS,
    tails: tuple[int, ...] = TAILS_250MS,
) -> dict[str, Any]:
    Ya = np.asarray(Y, dtype=np.float64)
    T, M = Ya.shape
    mu = np.mean(Ya, axis=0)
    Yc = Ya - mu[None, :]
    cov = (Yc.T @ Yc) / float(T)
    var = np.diag(cov)
    fano = [float(var[j] / mu[j]) if mu[j] > 1.0e-12 else None for j in range(M)]
    lag_covs: dict[str, list[list[float]]] = {}
    lag_acf_diag: dict[str, list[float]] = {}
    for l in lags:
        li = int(l)
        lc = (Yc[li:].T @ Yc[:-li]) / float(T - li)
        lag_covs[str(li)] = lc.tolist()
        lag_acf_diag[str(li)] = (np.diag(lc) / np.maximum(var, 1.0e-12)).tolist()
    zero_rate = np.mean(Ya == 0.0, axis=0)
    tail_rates = {str(int(k)): np.mean(Ya >= float(k), axis=0).tolist() for k in tails}
    return {
        "T": int(T),
        "M": int(M),
        "mean": mu.tolist(),
        "var": var.tolist(),
        "fano": fano,
        "cov": cov.tolist(),
        "lag_covs": lag_covs,
        "lag_acf_diag": lag_acf_diag,
        "zero_rate": zero_rate.tolist(),
        "tail_rates": tail_rates,
    }


def load_slice_panel_mceg2(
    cohort: str,
    animal: str,
    M_dim: int,
    ext_man: dict[str, Any],
    dev_man: dict[str, Any],
) -> dict[str, Any]:
    pd = CM1.load_slice_panel(cohort, animal, M_dim, ext_man, dev_man)
    if int(M_dim) == 16:
        p8 = CM1.load_slice_panel(cohort, animal, 8, ext_man, dev_man)
        if not (np.array_equal(pd["Y_fit"][:, :8], p8["Y_fit"]) and np.array_equal(pd["Y_eval"][:, :8], p8["Y_eval"])):
            raise ValueError(f"M8 not strictly nested in M16 for {cohort}/{animal}")
    pd["fit_stats"] = empirical_summary_mceg2(pd["Y_fit"])
    pd["eval_stats"] = empirical_summary_mceg2(pd["Y_eval"])
    return pd


def check_prerequisites() -> dict[str, Any]:
    base = CM1.check_prerequisites()
    mceg1_ok, mceg1_a, mceg1_e = R3C.R2.R1._verify_sha_map(MCEG1_FROZEN_FILE_SHA, "mceg1")
    errors = list(base["errors"]) + mceg1_e
    checks = dict(base["checks"])
    checks["mceg1_preserve_ok"] = bool(mceg1_ok)
    return {
        "ok": bool(base["ok"] and mceg1_ok and not errors),
        "checks": checks,
        "mceg1_frozen_file_sha256": mceg1_a,
        "errors": errors,
    }


def check_protocol() -> dict[str, Any]:
    errors: list[str] = []
    if not PROTOCOL_PATH.is_file():
        return {"ok": False, "errors": ["missing_mceg2_protocol"]}
    raw_bad = scan_json_nonfinite_tokens(PROTOCOL_PATH)
    if raw_bad:
        errors.append(f"protocol_raw_nonfinite:{len(raw_bad)}")
    proto = load_json(PROTOCOL_PATH)
    body_sha = protocol_body_sha256(proto)
    file_sha = sha_file(PROTOCOL_PATH)
    design_sha = sha_file(ROOT / DESIGN_DOC) if (ROOT / DESIGN_DOC).is_file() else None
    plan_sha = sha_file(ROOT / PLAN_DOC) if (ROOT / PLAN_DOC).is_file() else None
    code_ok = True
    for rel, exp_sha in sorted(proto.get("mceg2_code_sha256", {}).items()):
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
        "constants_ok": proto.get("constants") == MCEG2_CONSTANTS,
        "gate_order_ok": proto.get("gate_order") == GATE_ORDER,
        "outputs_ok": proto.get("outputs") == OUTPUT_PATHS,
        "mceg1_pin_map_ok": proto.get("mceg1_frozen_file_sha256") == MCEG1_FROZEN_FILE_SHA,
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
        raise RuntimeError(f"ETGI v2 mceg2 protocol verification failed: {pctx['errors']}")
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
