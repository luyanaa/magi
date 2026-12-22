"""MAGI-HG ETGI v2 Real-Mouse Phase 2 (etgi_v2_real2) common constants & data helpers.

Pins 8-layer historical read-only SHA-256 chain (v1, P0, D1, D1R1, D1R2, D1R3, real1)
plus artifacts/magi_hg/m8/manifest.json and all 35 sealed .npy count arrays
(7 mice x {T110, T220, T440, T880, eval}).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v2_real1_common as R1

ROOT = R1.ROOT

DESIGN_DOC = "docs/MAGI_HG_ETGI_V2_REAL2_DESIGN.zh-CN.md"
PLAN_DOC = "docs/MAGI_HG_ETGI_V2_REAL2_EXPERIMENT_PLAN.zh-CN.md"
RESULTS_DOC = "docs/MAGI_HG_ETGI_V2_REAL2_RESULTS.zh-CN.md"

M8_MANIFEST_REL = R1.M8_MANIFEST_REL
M8_MANIFEST_PATH = R1.M8_MANIFEST_PATH
M8_MANIFEST_SHA256 = R1.M8_MANIFEST_SHA256

OUTPUT_PATHS = {
    "protocol_path": "results/magi_hg/etgi_v2_real2_protocol.json",
    "result_path": "results/magi_hg/etgi_v2_real2_results.json",
    "validation_path": "results/magi_hg/etgi_v2_real2_validation.json",
    "score_path": "results/magi_hg/etgi_v2_real2_score.json",
}

PROTOCOL_PATH = ROOT / OUTPUT_PATHS["protocol_path"]
RESULT_PATH = ROOT / OUTPUT_PATHS["result_path"]
VALIDATION_PATH = ROOT / OUTPUT_PATHS["validation_path"]
SCORE_PATH = ROOT / OUTPUT_PATHS["score_path"]
SMOKE_PATH = Path("/tmp/etgi_v2_real2_smoke.json")

SCHEMA_PROTOCOL = "magi_hg.etgi_v2.real2.protocol.v1"
SCHEMA_RESULT = "magi_hg.etgi_v2.real2.results.v1"
SCHEMA_VALIDATION = "magi_hg.etgi_v2.real2.validation.v1"
SCHEMA_SCORE = "magi_hg.etgi_v2.real2.score.v1"

STATUS_TEXT = (
    "ETGI v2 Real-Mouse Phase 2 (P0 精确 O(T) Laplace-2 反向梯度引擎 + d=2 Exp-Poisson 优化修复 "
    "+ P1 真实小鼠 G0-G5 生成协方差归因)；scored=false；promotion=none；P2 维数扩展待 Phase 3"
)
COHORT_CAVEAT = R1.COHORT_CAVEAT
CLOCK_AND_COVARIATE_NOTE = R1.CLOCK_AND_COVARIATE_NOTE
BASELINE_COMMIT = R1.BASELINE_COMMIT

V1_PINNED_SHA = dict(R1.V1_PINNED_SHA)
P0_FROZEN_FILE_SHA = dict(R1.P0_FROZEN_FILE_SHA)
D1_FROZEN_FILE_SHA = dict(R1.D1_FROZEN_FILE_SHA)
D1R_PHASE1_FROZEN_FILE_SHA = dict(R1.D1R_PHASE1_FROZEN_FILE_SHA)
D1R_PHASE2_FROZEN_FILE_SHA = dict(R1.D1R_PHASE2_FROZEN_FILE_SHA)
D1R_PHASE3_FROZEN_FILE_SHA = dict(R1.D1R_PHASE3_FROZEN_FILE_SHA)
REAL1_FROZEN_FILE_SHA = {
    "results/magi_hg/etgi_v2_real1_protocol.json": "0c45f4d60f0411ff52634373b2f1c882ad6f062638ce25999f999e4940f6f942",
    "results/magi_hg/etgi_v2_real1_results.json": "2fe9234e88cc717967b2a9e846c194a97c3e701b1617171415cd86e95bedd2f8",
    "results/magi_hg/etgi_v2_real1_validation.json": "0b28d3cef903518a0e7772bec28b76339ae061f745bc7a370c6eb07830809a35",
    "results/magi_hg/etgi_v2_real1_score.json": "f1938da256ec40083bb5597c12e17a66df015e228b07bc7f954c59fcd60d7dd2",
}

ANIMALS = R1.ANIMALS
TARGET_PAIR = ("CSH_ZAD_025", "DY_009")
WHEEL_COMPLETE_ANIMALS = R1.WHEEL_COMPLETE_ANIMALS
TRAIN_WINDOWS_S = (110, 220, 440, 880)
DT_250MS = 0.25
DT_50MS = 0.05
T_EVAL_250MS = 720
ACTIVE_FIT_MIN_SPIKES = R1.ACTIVE_FIT_MIN_SPIKES
FIT_EVAL_GAP_S = R1.FIT_EVAL_GAP_S
GAP_TOL_S = R1.GAP_TOL_S

RHO_MAX = R1.RHO_MAX
ALPHA_BOUNDS = R1.ALPHA_BOUNDS
PHI_BOUNDS = R1.PHI_BOUNDS
C_FREE_BOUNDS = R1.C_FREE_BOUNDS
B_BOUNDS = R1.B_BOUNDS
R_BOUNDS = R1.R_BOUNDS
LOG_R_BOUNDS = R1.LOG_R_BOUNDS
R_HI_THRESH = R1.R_HI_THRESH
ETA_EXP_CAP = R1.ETA_EXP_CAP
POSITIVE_COUNT_LL_TOL = 1.0e-9

MODE_MAX_ITER = R1.MODE_MAX_ITER
MODE_NEWTON_DEC_ERR_TOL = R1.MODE_NEWTON_DEC_ERR_TOL
MODE_STEP_INF_TOL = R1.MODE_STEP_INF_TOL
MODE_SCALED_GRAD_INF_TOL = R1.MODE_SCALED_GRAD_INF_TOL
MODE_ARMIJO_C1 = R1.MODE_ARMIJO_C1
MODE_MAX_BACKTRACKS = R1.MODE_MAX_BACKTRACKS

LAP2_ABS_CORR_CAP = R1.LAP2_ABS_CORR_CAP
OPT_MAXITER = 400
OPT_FTOL = 1.0e-13
OPT_GTOL = 1.0e-7

P0_TORCH_REL_TOL = 1.0e-10
P0_FD_REL_TOL = 1.0e-5
P0_REG_FD_TOL = 1.0e-7

SMC_PARTICLES = 2048
SMC_SEEDS = (0, 1, 2)
SMC_REF_PARTICLES = 4096
SMC_STABILITY_TOL = 0.01
EVAL_BURNIN = 40
MULTISTEP_HORIZONS = (1, 4, 8)
MULTISTEP_STEP = 8

N_ROLLOUTS = 200
MC_FREEGEN_DRAWS = 50000
MC_RATE_CAP = 15.0
LAGS = (1, 2, 4)
TAILS_250MS = (5, 10, 20)

LOG_R_PRIOR_MEAN = math.log(5.0)

PRIMARY_ARMS: dict[str, dict[str, Any]] = {
    "G0":      {"T_s": 110, "lam_C": 0.0, "lam_s": 0.0,  "lam_r": 0.0, "lam_r0": 0.0},
    "G1_T220": {"T_s": 220, "lam_C": 0.0, "lam_s": 0.0,  "lam_r": 0.0, "lam_r0": 0.0},
    "G1_T440": {"T_s": 440, "lam_C": 0.0, "lam_s": 0.0,  "lam_r": 0.0, "lam_r0": 0.0},
    "G1_T880": {"T_s": 880, "lam_C": 0.0, "lam_s": 0.0,  "lam_r": 0.0, "lam_r0": 0.0},
    "G2":      {"T_s": 110, "lam_C": 2.0, "lam_s": 0.0,  "lam_r": 0.0, "lam_r0": 0.0},
    "G3":      {"T_s": 110, "lam_C": 0.0, "lam_s": 0.25, "lam_r": 0.0, "lam_r0": 0.0},
    "G4":      {"T_s": 110, "lam_C": 0.0, "lam_s": 0.0,  "lam_r": 0.5, "lam_r0": 0.1},
    "G5_T110": {"T_s": 110, "lam_C": 2.0, "lam_s": 0.25, "lam_r": 0.5, "lam_r0": 0.1},
    "G5_T880": {"T_s": 880, "lam_C": 2.0, "lam_s": 0.25, "lam_r": 0.5, "lam_r0": 0.1},
}

TARGET_SENS_ARMS: dict[str, dict[str, Any]] = {
    "G2_lam0.5":  {"T_s": 110, "lam_C": 0.5, "lam_s": 0.0,  "lam_r": 0.0, "lam_r0": 0.0},
    "G2_lam5.0":  {"T_s": 110, "lam_C": 5.0, "lam_s": 0.0,  "lam_r": 0.0, "lam_r0": 0.0},
    "G3_lam0.05": {"T_s": 110, "lam_C": 0.0, "lam_s": 0.05, "lam_r": 0.0, "lam_r0": 0.0},
    "G3_lam1.0":  {"T_s": 110, "lam_C": 0.0, "lam_s": 1.0,  "lam_r": 0.0, "lam_r0": 0.0},
}

N_STARTS_POIS_FIX = 2
N_STARTS_1D_PLAT = 3
N_STARTS_P1 = 2

EXPECTED_COUNTS = {
    "P0_POISSON_OPT_FIX": 7 * 2 * N_STARTS_POIS_FIX,       # 28
    "P0_1D_PLATEAU": 7 * 2 * N_STARTS_1D_PLAT,             # 42
    "P1_PRIMARY": 7 * len(PRIMARY_ARMS) * N_STARTS_P1,     # 126
    "P1_SENS": len(TARGET_PAIR) * len(TARGET_SENS_ARMS) * N_STARTS_P1,  # 16
}
EXPECTED_TOTAL_FITS = sum(EXPECTED_COUNTS.values())  # 212

GATE_ORDER = [
    "G1_preserve_8layer_and_m8_35_ok",
    "G2_protocol_and_strict_finite_ok",
    "G3_p0_grad_verify_ok",
    "G4_p0_poisson_opt_fix_ok",
    "G5_count_ll_sanity_and_certs_ok",
    "G6_complete_212_fits",
    "G7_independent_validation_ok",
]

REAL2_CONSTANTS: dict[str, Any] = {
    "ANIMALS": list(ANIMALS),
    "TARGET_PAIR": list(TARGET_PAIR),
    "WHEEL_COMPLETE_ANIMALS": list(WHEEL_COMPLETE_ANIMALS),
    "TRAIN_WINDOWS_S": list(TRAIN_WINDOWS_S),
    "DT_250MS": DT_250MS,
    "T_EVAL_250MS": T_EVAL_250MS,
    "ACTIVE_FIT_MIN_SPIKES": ACTIVE_FIT_MIN_SPIKES,
    "FIT_EVAL_GAP_S": FIT_EVAL_GAP_S,
    "RHO_MAX": RHO_MAX,
    "ALPHA_BOUNDS": list(ALPHA_BOUNDS),
    "PHI_BOUNDS": list(PHI_BOUNDS),
    "C_FREE_BOUNDS": list(C_FREE_BOUNDS),
    "B_BOUNDS": list(B_BOUNDS),
    "R_BOUNDS": list(R_BOUNDS),
    "LOG_R_BOUNDS": list(LOG_R_BOUNDS),
    "R_HI_THRESH": R_HI_THRESH,
    "POSITIVE_COUNT_LL_TOL": POSITIVE_COUNT_LL_TOL,
    "MODE_NEWTON_DEC_ERR_TOL": MODE_NEWTON_DEC_ERR_TOL,
    "MODE_STEP_INF_TOL": MODE_STEP_INF_TOL,
    "MODE_SCALED_GRAD_INF_TOL": MODE_SCALED_GRAD_INF_TOL,
    "OPT_MAXITER": OPT_MAXITER,
    "OPT_FTOL": OPT_FTOL,
    "OPT_GTOL": OPT_GTOL,
    "P0_TORCH_REL_TOL": P0_TORCH_REL_TOL,
    "P0_FD_REL_TOL": P0_FD_REL_TOL,
    "P0_REG_FD_TOL": P0_REG_FD_TOL,
    "SMC_PARTICLES": SMC_PARTICLES,
    "SMC_SEEDS": list(SMC_SEEDS),
    "SMC_REF_PARTICLES": SMC_REF_PARTICLES,
    "SMC_STABILITY_TOL": SMC_STABILITY_TOL,
    "EVAL_BURNIN": EVAL_BURNIN,
    "MULTISTEP_HORIZONS": list(MULTISTEP_HORIZONS),
    "MULTISTEP_STEP": MULTISTEP_STEP,
    "N_ROLLOUTS": N_ROLLOUTS,
    "MC_FREEGEN_DRAWS": MC_FREEGEN_DRAWS,
    "MC_RATE_CAP": MC_RATE_CAP,
    "LAGS": list(LAGS),
    "TAILS_250MS": list(TAILS_250MS),
    "LOG_R_PRIOR_MEAN": LOG_R_PRIOR_MEAN,
    "PRIMARY_ARMS": PRIMARY_ARMS,
    "TARGET_SENS_ARMS": TARGET_SENS_ARMS,
    "N_STARTS_POIS_FIX": N_STARTS_POIS_FIX,
    "N_STARTS_1D_PLAT": N_STARTS_1D_PLAT,
    "N_STARTS_P1": N_STARTS_P1,
    "EXPECTED_COUNTS": dict(EXPECTED_COUNTS),
    "EXPECTED_TOTAL_FITS": EXPECTED_TOTAL_FITS,
}

sha_file = R1.sha_file
load_json = R1.load_json
all_finite_obj = R1.all_finite_obj
protocol_body_sha256 = R1.protocol_body_sha256
scan_json_nonfinite_tokens = R1.scan_json_nonfinite_tokens
write_json_strict_atomic = R1.write_json_strict_atomic
empirical_summary = R1.empirical_summary


def real2_seed(*parts: Any) -> int:
    payload = "ETGI_V2_REAL2|" + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2 ** 31)


def governance_flags() -> dict[str, Any]:
    return {
        "scored": False,
        "promotion": "none",
        "real_panel_joint_fit_authorized": True,
        "real_panel_joint_fit_executed": True,
        "nonlogconcave_nb_deployment_authorized": False,
        "p2_dim_scaling_executed": False,
        "v1_preserved_failed": True,
        "d1_preserved_failed": True,
        "d1r_phase1_preserved": True,
        "d1r_phase2_preserved": True,
        "d1r_phase3_preserved": True,
        "real1_preserved": True,
    }


def collect_m8_35_sha_pins(manifest: dict[str, Any] | None = None) -> dict[str, str]:
    pins: dict[str, str] = {M8_MANIFEST_REL: M8_MANIFEST_SHA256}
    man = load_json(M8_MANIFEST_PATH) if manifest is None else manifest
    for animal in ANIMALS:
        arts = man["animals"][animal]["artifacts"]
        for key in ("fit_counts_T110", "fit_counts_T220", "fit_counts_T440", "fit_counts_T880", "eval_counts"):
            pins[arts[key]["path"]] = str(arts[key]["sha256"])
    return pins


def check_prerequisites() -> dict[str, Any]:
    r1_mod = R1.R3.R2
    v1_ok, v1_a, v1_e = r1_mod._verify_sha_map(V1_PINNED_SHA, "v1")
    p0_ok, p0_a, p0_e = r1_mod._verify_sha_map(P0_FROZEN_FILE_SHA, "p0")
    d1_ok, d1_a, d1_e = r1_mod._verify_sha_map(D1_FROZEN_FILE_SHA, "d1")
    r1_ok, r1_a, r1_e = r1_mod._verify_sha_map(D1R_PHASE1_FROZEN_FILE_SHA, "d1r1")
    r2_ok, r2_a, r2_e = r1_mod._verify_sha_map(D1R_PHASE2_FROZEN_FILE_SHA, "d1r2")
    r3_ok, r3_a, r3_e = R1._verify_sha_map(D1R_PHASE3_FROZEN_FILE_SHA, "d1r3")
    rl1_ok, rl1_a, rl1_e = R1._verify_sha_map(REAL1_FROZEN_FILE_SHA, "real1")
    m8_man_ok = M8_MANIFEST_PATH.is_file() and (sha_file(M8_MANIFEST_PATH) == M8_MANIFEST_SHA256)
    m8_errors: list[str] = [] if m8_man_ok else [f"m8_manifest_sha_mismatch:{M8_MANIFEST_REL}"]
    m8_actual: dict[str, str] = {}
    if m8_man_ok:
        man = load_json(M8_MANIFEST_PATH)
        pins = collect_m8_35_sha_pins(man)
        m8_ok, m8_actual, m8_data_e = R1._verify_sha_map(pins, "m8_35")
        m8_errors.extend(m8_data_e)
    else:
        m8_ok = False
    errors = v1_e + p0_e + d1_e + r1_e + r2_e + r3_e + rl1_e + m8_errors
    return {
        "ok": bool(v1_ok and p0_ok and d1_ok and r1_ok and r2_ok and r3_ok and rl1_ok and m8_ok and not errors),
        "checks": {
            "v1_preserve_ok": bool(v1_ok),
            "p0_preserve_ok": bool(p0_ok),
            "d1_preserve_ok": bool(d1_ok),
            "d1r1_preserve_ok": bool(r1_ok),
            "d1r2_preserve_ok": bool(r2_ok),
            "d1r3_preserve_ok": bool(r3_ok),
            "real1_preserve_ok": bool(rl1_ok),
            "m8_35_preserve_ok": bool(m8_ok),
        },
        "v1_pinned_sha256": v1_a,
        "p0_frozen_file_sha256": p0_a,
        "d1_frozen_file_sha256": d1_a,
        "d1r1_frozen_file_sha256": r1_a,
        "d1r2_frozen_file_sha256": r2_a,
        "d1r3_frozen_file_sha256": r3_a,
        "real1_frozen_file_sha256": rl1_a,
        "m8_35_sha256": m8_actual,
        "errors": errors,
    }


def check_protocol() -> dict[str, Any]:
    errors: list[str] = []
    if not PROTOCOL_PATH.is_file():
        return {"ok": False, "errors": ["missing_real2_protocol"]}
    raw_bad = scan_json_nonfinite_tokens(PROTOCOL_PATH)
    if raw_bad:
        errors.append(f"protocol_raw_nonfinite:{len(raw_bad)}")
    proto = load_json(PROTOCOL_PATH)
    body_sha = protocol_body_sha256(proto)
    file_sha = sha_file(PROTOCOL_PATH)
    design_sha = sha_file(ROOT / DESIGN_DOC) if (ROOT / DESIGN_DOC).is_file() else None
    plan_sha = sha_file(ROOT / PLAN_DOC) if (ROOT / PLAN_DOC).is_file() else None
    code_ok = True
    for rel, exp_sha in sorted(proto.get("real2_code_sha256", {}).items()):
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
        "constants_ok": proto.get("constants") == REAL2_CONSTANTS,
        "gate_order_ok": proto.get("gate_order") == GATE_ORDER,
        "outputs_ok": proto.get("outputs") == OUTPUT_PATHS,
        "real1_pin_map_ok": proto.get("real1_frozen_file_sha256") == REAL1_FROZEN_FILE_SHA,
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
        raise RuntimeError(f"ETGI v2 real2 protocol verification failed: {pctx['errors']}")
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


def load_multiwindow_mouse_panel(animal: str, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    man = load_json(M8_MANIFEST_PATH) if manifest is None else manifest
    info = man["animals"][animal]
    arts = info["artifacts"]
    wins = info["windows"]

    ev_path = ROOT / arts["eval_counts"]["path"]
    ev_sha = sha_file(ev_path)
    if ev_sha != arts["eval_counts"]["sha256"]:
        raise RuntimeError(f"eval_counts SHA mismatch for {animal}")
    ev_w = wins["eval"]
    if not (ev_w["ap_gate"]["ap_pass"] and ev_w["ap_anchors_cover_pass"] and ev_w["sync_knots_cover_pass"]):
        raise RuntimeError(f"eval AP gate failed for {animal}")
    ec = np.load(ev_path, allow_pickle=False)
    if int(ec.sum()) != int(arts["eval_counts"]["sum"]):
        raise RuntimeError(f"eval count sum mismatch for {animal}")

    raw_fits: dict[int, np.ndarray] = {}
    fit_shas: dict[str, str] = {}
    gaps: dict[str, float] = {}
    for T_s in TRAIN_WINDOWS_S:
        key = f"fit_counts_T{T_s}"
        wk = f"fit_T{T_s}"
        fp = ROOT / arts[key]["path"]
        fsha = sha_file(fp)
        if fsha != arts[key]["sha256"]:
            raise RuntimeError(f"{key} SHA mismatch for {animal}")
        w = wins[wk]
        if not (w["ap_gate"]["ap_pass"] and w["ap_anchors_cover_pass"] and w["sync_knots_cover_pass"]):
            raise RuntimeError(f"{wk} AP gate failed for {animal}")
        gap = float(ev_w["window_s_half_open"][0]) - float(w["window_s_half_open"][1])
        if abs(gap - FIT_EVAL_GAP_S) > GAP_TOL_S:
            raise RuntimeError(f"{wk} gap mismatch for {animal}: {gap}")
        arr = np.load(fp, allow_pickle=False)
        if int(arr.sum()) != int(arts[key]["sum"]):
            raise RuntimeError(f"{key} sum mismatch for {animal}")
        raw_fits[T_s] = arr
        fit_shas[str(T_s)] = fsha
        gaps[str(T_s)] = float(gap)

    # Exact bitwise right-aligned nesting verification
    if not (
        np.array_equal(raw_fits[220][-2200:], raw_fits[110])
        and np.array_equal(raw_fits[440][-4400:], raw_fits[220])
        and np.array_equal(raw_fits[880][-8800:], raw_fits[440])
    ):
        raise RuntimeError(f"Nested window alignment failed for {animal}")

    # Blind fit_T110-only unit selection (matches Phase 1 identically)
    unit_ids = [int(u) for u in info["unit_ids"]]
    idx_map = {uid: i for i, uid in enumerate(unit_ids)}
    s110 = raw_fits[110].sum(axis=0)
    ord_active = [idx_map[int(uid)] for uid in info["nested_unit_order"] if int(s110[idx_map[int(uid)]]) >= ACTIVE_FIT_MIN_SPIKES]
    if len(ord_active) < 8:
        raise RuntimeError(f"Fewer than 8 active units for {animal}")
    cols8 = ord_active[:8]
    uids8 = [unit_ids[i] for i in cols8]

    # Exact 5-bin integer aggregation to 250ms
    Y_fit_by_T: dict[int, np.ndarray] = {}
    fit_stats_by_T: dict[str, dict[str, Any]] = {}
    cons_diff = 0
    for T_s in TRAIN_WINDOWS_S:
        a50 = raw_fits[T_s][:, cols8].astype(np.int64)
        n250 = a50.shape[0] // 5
        a250 = a50.reshape(n250, 5, 8).sum(axis=1)
        cons_diff += abs(int(a250.sum()) - int(a50.sum()))
        Y_fit_by_T[T_s] = a250.astype(np.float64)
        fit_stats_by_T[str(T_s)] = empirical_summary(a250, TAILS_250MS, LAGS)

    ev50 = ec[:, cols8].astype(np.int64)
    ev250 = ev50.reshape(T_EVAL_250MS, 5, 8).sum(axis=1)
    cons_diff += abs(int(ev250.sum()) - int(ev50.sum()))
    if cons_diff != 0:
        raise RuntimeError(f"5-bin conservation failed for {animal}: {cons_diff}")

    return {
        "animal": animal,
        "lab": str(info["lab"]),
        "wheel_complete": bool(animal in WHEEL_COMPLETE_ANIMALS),
        "gcons_status": str(man["cohort_summary"][animal]["gcons_status"]),
        "unit_ids": uids8,
        "fit_shas": fit_shas,
        "eval_sha": ev_sha,
        "gaps_s": gaps,
        "nested_exact": True,
        "conservation_diff": int(cons_diff),
        "Y_fit_by_T": Y_fit_by_T,
        "fit_stats_by_T": fit_stats_by_T,
        "Y_eval": ev250.astype(np.float64),
        "eval_stats": empirical_summary(ev250, TAILS_250MS, LAGS),
    }


def penalty_and_grad_2d(
    p: dict[str, Any],
    blocks: list[tuple[str, int, int]],
    n_raw: int,
    reg_cfg: dict[str, Any] | None,
) -> tuple[float, np.ndarray]:
    g = np.zeros(n_raw, dtype=np.float64)
    if not reg_cfg:
        return 0.0, g
    lam_C = float(reg_cfg.get("lam_C", 0.0))
    lam_s = float(reg_cfg.get("lam_s", 0.0))
    lam_r = float(reg_cfg.get("lam_r", 0.0))
    lam_r0 = float(reg_cfg.get("lam_r0", 0.0))
    pen = 0.0
    if lam_C > 0.0:
        C = np.asarray(p["C"], dtype=np.float64)
        pen += 0.5 * lam_C * float(np.sum(C * C))
        for name, s, e in blocks:
            if name == "C":
                g[s:e] += (lam_C * C).reshape(-1)
    if lam_s > 0.0:
        s1, s2 = float(p["s1"]), float(p["s2"])
        u1, u2 = float(p["u1"]), float(p["u2"])
        for idx, (sk, uk) in enumerate(((s1, u1), (s2, u2))):
            den = max(1.0 - sk * sk, 1.0e-15)
            pen += 0.5 * lam_s * (sk * sk) / den
            dP_ds = lam_s * sk / (den * den)
            th = math.tanh(uk)
            g[idx] += dP_ds * RHO_MAX * (1.0 - th * th)
    if (lam_r > 0.0 or lam_r0 > 0.0) and p.get("r") is not None:
        lr = np.log(np.maximum(np.asarray(p["r"], dtype=np.float64), 1.0e-30))
        M = float(lr.size)
        lr_bar = float(np.mean(lr))
        diff = lr - lr_bar
        pen += 0.5 * lam_r * float(np.sum(diff * diff))
        pen += 0.5 * lam_r0 * ((lr_bar - LOG_R_PRIOR_MEAN) ** 2)
        g_lr = lam_r * diff + (lam_r0 / M) * (lr_bar - LOG_R_PRIOR_MEAN)
        for name, s, e in blocks:
            if name == "log_r":
                g[s:e] += g_lr
    return float(pen), g
