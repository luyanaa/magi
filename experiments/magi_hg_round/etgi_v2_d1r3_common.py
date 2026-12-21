"""MAGI-HG ETGI v2 D1-R Phase 3 common constants, truth builders, and 5-layer SHA pins.

Preserves v1 (11), P0 (15), D1 (4), D1-R Phase 1 (4), and D1-R Phase 2 (4) strictly read-only.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v2_d1r2_common as R2

ROOT = R2.ROOT
DT = float(R2.DT)
LOGDT = float(R2.LOGDT)

DESIGN_DOC = "docs/MAGI_HG_ETGI_V2_D1R3_DESIGN.zh-CN.md"
PLAN_DOC = "docs/MAGI_HG_ETGI_V2_D1R3_EXPERIMENT_PLAN.zh-CN.md"
RESULTS_DOC = "docs/MAGI_HG_ETGI_V2_D1R3_RESULTS.zh-CN.md"

OUTPUT_PATHS = {
    "protocol_path": "results/magi_hg/etgi_v2_d1r3_protocol.json",
    "result_path": "results/magi_hg/etgi_v2_d1r3_results.json",
    "validation_path": "results/magi_hg/etgi_v2_d1r3_validation.json",
    "score_path": "results/magi_hg/etgi_v2_d1r3_score.json",
}

PROTOCOL_PATH = ROOT / OUTPUT_PATHS["protocol_path"]
RESULT_PATH = ROOT / OUTPUT_PATHS["result_path"]
VALIDATION_PATH = ROOT / OUTPUT_PATHS["validation_path"]
SCORE_PATH = ROOT / OUTPUT_PATHS["score_path"]

SCHEMA_PROTOCOL = "magi_hg.etgi_v2.d1r3.protocol.v1"
SCHEMA_RESULT = "magi_hg.etgi_v2.d1r3.results.v1"
SCHEMA_VALIDATION = "magi_hg.etgi_v2.d1r3.validation.v1"
SCHEMA_SCORE = "magi_hg.etgi_v2.d1r3.score.v1"

STATUS_TEXT = (
    "ETGI v2 D1-R Phase 3 (d=2 Sym^3 Laplace-2 Exp-Poisson/Exp-NB, R5 LM 阻尼精确牛顿审计)；"
    "非正式 score；不 promotion；不运行 P1 / P2"
)
SAME_MICE_CAVEAT = R2.SAME_MICE_CAVEAT
G_DEV_CAVEAT = R2.G_DEV_CAVEAT
BASELINE_COMMIT = R2.BASELINE_COMMIT

V1_PINNED_SHA = dict(R2.V1_PINNED_SHA)
P0_FROZEN_FILE_SHA = dict(R2.P0_FROZEN_FILE_SHA)
D1_FROZEN_FILE_SHA = dict(R2.D1_FROZEN_FILE_SHA)
D1R_PHASE1_FROZEN_FILE_SHA = dict(R2.D1R_PHASE1_FROZEN_FILE_SHA)
D1R_PHASE2_FROZEN_FILE_SHA = {
    "results/magi_hg/etgi_v2_d1r2_protocol.json": "cde45440413ea1e643d7157663de0b14bb1bdcc0f43bf1965ffd1e90daee2456",
    "results/magi_hg/etgi_v2_d1r2_results.json": "238c773a9327efb80e01108f9d4a387c7dbae900c9c51b60d352e8656a55739a",
    "results/magi_hg/etgi_v2_d1r2_validation.json": "b164c9c5e4c0098c7de51b25cc6d0588456de8e3934c545e8cbe5298dd42e698",
    "results/magi_hg/etgi_v2_d1r2_score.json": "6f857a50883b4ba545b8c37064bcba4b9310488e7fafa6f52d06e892fd196162",
}

# Reuse frozen numerical bounds and tolerances from Phase 2
RHO_MAX = R2.RHO_MAX
ALPHA_BOUNDS = R2.ALPHA_BOUNDS
LOG_SIGMA_Q_BOUNDS = R2.LOG_SIGMA_Q_BOUNDS
LOG_SIGMA_V0_BOUNDS = R2.LOG_SIGMA_V0_BOUNDS
MU0_BOUNDS = R2.MU0_BOUNDS
C_FREE_BOUNDS = R2.C_FREE_BOUNDS
C0_UNIT_BOUNDS = R2.C0_UNIT_BOUNDS
B_BOUNDS = R2.B_BOUNDS
LOG_R_BOUNDS = R2.LOG_R_BOUNDS
LOG_GAIN_BOUNDS = R2.LOG_GAIN_BOUNDS
TAU_BOUNDS = R2.TAU_BOUNDS
EXP_LINEAR_SMOOTH_WIDTH = R2.EXP_LINEAR_SMOOTH_WIDTH
ETA_EXP_CAP = R2.ETA_EXP_CAP

MODE_MAX_ITER = R2.MODE_MAX_ITER
MODE_NEWTON_DEC_ERR_TOL = R2.MODE_NEWTON_DEC_ERR_TOL
MODE_STEP_INF_TOL = R2.MODE_STEP_INF_TOL
MODE_SCALED_GRAD_INF_TOL = R2.MODE_SCALED_GRAD_INF_TOL
MODE_ARMIJO_C1 = R2.MODE_ARMIJO_C1
MODE_MAX_BACKTRACKS = R2.MODE_MAX_BACKTRACKS

R5_LM_MAX_ITER = 200
R5_LM_STATIONARY_SCG_TOL = 1.0e-10
R5_VALID_FAILURE_CODES = (
    "ok",
    "eval_overflow",
    "mode_hessian_not_spd",
    "mode_backtrack",
    "mode_maxiter",
)

GRID_M_DEFAULT = R2.GRID_M_DEFAULT
GRID_M_WIDENED = R2.GRID_M_WIDENED
GRID_ZMAX_UNIT = R2.GRID_ZMAX_UNIT
GRID_BOUNDARY_MASS_TOL = R2.GRID_BOUNDARY_MASS_TOL

SMC_PARTICLES = R2.SMC_PARTICLES
LAP2_ABS_CORR_CAP = R2.LAP2_ABS_CORR_CAP

OPT_MAXITER = R2.OPT_MAXITER
OPT_FTOL = R2.OPT_FTOL
OPT_GTOL = R2.OPT_GTOL

R0_TORCH_GRAD_RTOL = R2.R0_TORCH_GRAD_RTOL
R0_LAPLACE_FD_TOL = R2.R0_LAPLACE_FD_TOL
R0_GRID_FD_TOL = R2.R0_GRID_FD_TOL
R0_LAP2_DENSE_TOL = R2.R0_LAP2_DENSE_TOL
R0_MC_DRAWS = R2.R0_MC_DRAWS
R0_MC_REL_TOL = R2.R0_MC_REL_TOL

REC_MEAN_REL_TOL = R2.REC_MEAN_REL_TOL
REC_VAR_REL_TOL = R2.REC_VAR_REL_TOL
REC_COV_FROB_TOL = R2.REC_COV_FROB_TOL

ANCHORS = R2.ANCHORS
R5_LINKS = R2.R5_LINKS
LAGS = R2.LAGS
TEST_T = R2.TEST_T
SEEDS = (400, 401, 402, 403, 404)
SMOKE_SEEDS = (400,)

EXPECTED_COUNTS = {
    "P3_A": 100,
    "P3_B": 60,
    "P3_C": 180,
}
EXPECTED_TOTAL_FITS = sum(EXPECTED_COUNTS.values())  # 340

GATE_ORDER = [
    "v1_preserve_ok",
    "p0_preserve_ok",
    "d1_preserve_ok",
    "d1r1_preserve_ok",
    "d1r2_preserve_ok",
    "protocol_ok",
    "complete_all_records",
    "r0_oracle_ok",
    "concave_numeric_all_ok",
]

D1R3_CONSTANTS: dict[str, Any] = {
    "DT": DT,
    "RHO_MAX": RHO_MAX,
    "ALPHA_BOUNDS": list(ALPHA_BOUNDS),
    "LOG_SIGMA_Q_BOUNDS": list(LOG_SIGMA_Q_BOUNDS),
    "LOG_SIGMA_V0_BOUNDS": list(LOG_SIGMA_V0_BOUNDS),
    "MU0_BOUNDS": list(MU0_BOUNDS),
    "C_FREE_BOUNDS": list(C_FREE_BOUNDS),
    "C0_UNIT_BOUNDS": list(C0_UNIT_BOUNDS),
    "B_BOUNDS": list(B_BOUNDS),
    "LOG_R_BOUNDS": list(LOG_R_BOUNDS),
    "LOG_GAIN_BOUNDS": list(LOG_GAIN_BOUNDS),
    "TAU_BOUNDS": list(TAU_BOUNDS),
    "EXP_LINEAR_SMOOTH_WIDTH": EXP_LINEAR_SMOOTH_WIDTH,
    "MODE_MAX_ITER": MODE_MAX_ITER,
    "MODE_NEWTON_DEC_ERR_TOL": MODE_NEWTON_DEC_ERR_TOL,
    "MODE_STEP_INF_TOL": MODE_STEP_INF_TOL,
    "MODE_SCALED_GRAD_INF_TOL": MODE_SCALED_GRAD_INF_TOL,
    "R5_LM_MAX_ITER": R5_LM_MAX_ITER,
    "R5_LM_STATIONARY_SCG_TOL": R5_LM_STATIONARY_SCG_TOL,
    "R5_VALID_FAILURE_CODES": list(R5_VALID_FAILURE_CODES),
    "GRID_M_DEFAULT": GRID_M_DEFAULT,
    "GRID_M_WIDENED": GRID_M_WIDENED,
    "GRID_ZMAX_UNIT": GRID_ZMAX_UNIT,
    "GRID_BOUNDARY_MASS_TOL": GRID_BOUNDARY_MASS_TOL,
    "SMC_PARTICLES": SMC_PARTICLES,
    "LAP2_ABS_CORR_CAP": LAP2_ABS_CORR_CAP,
    "OPT_MAXITER": OPT_MAXITER,
    "OPT_FTOL": OPT_FTOL,
    "OPT_GTOL": OPT_GTOL,
    "R0_TORCH_GRAD_RTOL": R0_TORCH_GRAD_RTOL,
    "R0_LAPLACE_FD_TOL": R0_LAPLACE_FD_TOL,
    "R0_GRID_FD_TOL": R0_GRID_FD_TOL,
    "R0_LAP2_DENSE_TOL": R0_LAP2_DENSE_TOL,
    "R0_MC_DRAWS": R0_MC_DRAWS,
    "R0_MC_REL_TOL": R0_MC_REL_TOL,
    "ANCHORS": list(ANCHORS),
    "SEEDS": list(SEEDS),
    "TEST_T": TEST_T,
    "LAGS": list(LAGS),
    "R5_LINKS": list(R5_LINKS),
    "EXPECTED_COUNTS": dict(EXPECTED_COUNTS),
    "EXPECTED_TOTAL_FITS": EXPECTED_TOTAL_FITS,
}

# Re-exported helpers from R2
sha_file = R2.sha_file
load_json = R2.load_json
write_json = R2.write_json
all_finite_obj = R2.all_finite_obj
protocol_body_sha256 = R2.protocol_body_sha256
sanitize_finite = R2.sanitize_finite
build_2d_truth = R2.build_2d_truth
build_nb_r = R2.build_nb_r
build_r5_truth = R2.build_r5_truth
link_eval_r5 = R2.link_eval_r5
simulate_2d_poisson = R2.simulate_2d_poisson
simulate_1d_nb = R2.simulate_1d_nb


def d1r3_seed(*parts: Any) -> int:
    payload = "ETGI_V2_D1R3|" + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2 ** 31)


def governance_flags() -> dict[str, Any]:
    return {
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "scored": False,
        "promotion": "none",
        "p1_authorized": False,
        "p2_authorized": False,
        "p1_p2_executed": False,
        "v1_preserved_failed": True,
        "d1_preserved_failed": True,
        "d1r_phase1_preserved": True,
        "d1r_phase2_preserved": True,
    }


def build_2d_nb_truth(anchor: str, M: int = 3) -> dict[str, Any]:
    t = dict(build_2d_truth(anchor, M=M))
    t["family"] = "nb"
    t["r"] = build_nb_r(M, anchor)
    return t


def simulate_2d_nb(truth: dict[str, Any], N: int, T: int, seed_key: tuple[Any, ...]) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(d1r3_seed(*seed_key))
    A = np.asarray(truth["A"], dtype=np.float64)
    Q = np.asarray(truth["Q"], dtype=np.float64)
    V0 = np.asarray(truth["V0"], dtype=np.float64)
    mu0 = np.asarray(truth["mu0"], dtype=np.float64)
    C = np.asarray(truth["C"], dtype=np.float64)
    b = np.asarray(truth["b"], dtype=np.float64)
    r = np.asarray(truth["r"], dtype=np.float64)
    Lq = np.linalg.cholesky(0.5 * (Q + Q.T))
    Lv0 = np.linalg.cholesky(0.5 * (V0 + V0.T))
    Z = np.empty((N, T, 2), dtype=np.float64)
    Z[:, 0, :] = mu0[None, :] + rng.standard_normal((N, 2)) @ Lv0.T
    if T > 1:
        eps = rng.standard_normal((N, T - 1, 2)) @ Lq.T
        for t in range(1, T):
            Z[:, t, :] = Z[:, t - 1, :] @ A.T + eps[:, t - 1, :]
    eta = Z @ C.T + b[None, None, :]
    lam = DT * np.exp(np.minimum(eta, ETA_EXP_CAP))
    gamma_lam = rng.gamma(shape=r[None, None, :], scale=np.maximum(lam, 1.0e-300) / r[None, None, :])
    Y = rng.poisson(gamma_lam).astype(np.float64)
    return Z, Y


def check_prerequisites() -> dict[str, Any]:
    v1_ok, v1_a, v1_e = R2._verify_sha_map(V1_PINNED_SHA, "v1")
    p0_ok, p0_a, p0_e = R2._verify_sha_map(P0_FROZEN_FILE_SHA, "p0")
    d1_ok, d1_a, d1_e = R2._verify_sha_map(D1_FROZEN_FILE_SHA, "d1")
    r1_ok, r1_a, r1_e = R2._verify_sha_map(D1R_PHASE1_FROZEN_FILE_SHA, "d1r1")
    r2_ok, r2_a, r2_e = R2._verify_sha_map(D1R_PHASE2_FROZEN_FILE_SHA, "d1r2")
    errors = v1_e + p0_e + d1_e + r1_e + r2_e
    return {
        "ok": bool(v1_ok and p0_ok and d1_ok and r1_ok and r2_ok and not errors),
        "checks": {
            "v1_preserve_ok": bool(v1_ok),
            "p0_preserve_ok": bool(p0_ok),
            "d1_preserve_ok": bool(d1_ok),
            "d1r1_preserve_ok": bool(r1_ok),
            "d1r2_preserve_ok": bool(r2_ok),
        },
        "v1_pinned_sha256": v1_a,
        "p0_frozen_file_sha256": p0_a,
        "d1_frozen_file_sha256": d1_a,
        "d1r1_frozen_file_sha256": r1_a,
        "d1r2_frozen_file_sha256": r2_a,
        "errors": errors,
    }


def check_protocol() -> dict[str, Any]:
    errors: list[str] = []
    if not PROTOCOL_PATH.is_file():
        return {"ok": False, "errors": ["missing_d1r3_protocol"]}
    proto = load_json(PROTOCOL_PATH)
    body_sha = protocol_body_sha256(proto)
    file_sha = sha_file(PROTOCOL_PATH)
    design_sha = sha_file(ROOT / DESIGN_DOC) if (ROOT / DESIGN_DOC).is_file() else None
    plan_sha = sha_file(ROOT / PLAN_DOC) if (ROOT / PLAN_DOC).is_file() else None
    checks = {
        "schema_ok": proto.get("schema") == SCHEMA_PROTOCOL,
        "canonical_body_sha_ok": proto.get("protocol_sha256") == body_sha,
        "design_sha_ok": proto.get("design_sha256") == design_sha,
        "plan_sha_ok": proto.get("plan_sha256") == plan_sha,
        "constants_ok": proto.get("constants") == D1R3_CONSTANTS,
        "gate_order_ok": proto.get("gate_order") == GATE_ORDER,
        "outputs_ok": proto.get("outputs") == OUTPUT_PATHS,
        "v1_pin_map_ok": proto.get("v1_pinned_sha256") == V1_PINNED_SHA,
        "p0_pin_map_ok": proto.get("p0_frozen_file_sha256") == P0_FROZEN_FILE_SHA,
        "d1_pin_map_ok": proto.get("d1_frozen_file_sha256") == D1_FROZEN_FILE_SHA,
        "d1r1_pin_map_ok": proto.get("d1r1_frozen_file_sha256") == D1R_PHASE1_FROZEN_FILE_SHA,
        "d1r2_pin_map_ok": proto.get("d1r2_frozen_file_sha256") == D1R_PHASE2_FROZEN_FILE_SHA,
        "flags_ok": all(proto.get(k) == v for k, v in governance_flags().items()),
        "all_finite_ok": bool(proto.get("all_finite") is True and all_finite_obj(proto)),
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
        raise RuntimeError(f"D1-R Phase 3 protocol verification failed: {pctx['errors']}")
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
        "same_mice_caveat": SAME_MICE_CAVEAT,
        "g_dev_caveat": G_DEV_CAVEAT,
        "v1_pinned_sha256": dict(V1_PINNED_SHA),
        "p0_frozen_file_sha256": dict(P0_FROZEN_FILE_SHA),
        "d1_frozen_file_sha256": dict(D1_FROZEN_FILE_SHA),
        "d1r1_frozen_file_sha256": dict(D1R_PHASE1_FROZEN_FILE_SHA),
        "d1r2_frozen_file_sha256": dict(D1R_PHASE2_FROZEN_FILE_SHA),
    }
    hdr.update(governance_flags())
    return hdr
