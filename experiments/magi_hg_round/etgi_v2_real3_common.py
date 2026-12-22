"""MAGI-HG ETGI v2 Real-Mouse Phase 3 (etgi_v2_real3) common constants & helpers.

Pins 9-layer historical read-only SHA-256 chain (v1, P0, D1, D1R1, D1R2, D1R3, real1, real2)
plus artifacts/magi_hg/m8/manifest.json and all 35 sealed .npy count arrays
(7 mice x {T110, T220, T440, T880, eval}).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import betainc, gammaln

from experiments.magi_hg_round import etgi_v2_real2_common as R2

ROOT = R2.ROOT

DESIGN_DOC = "docs/MAGI_HG_ETGI_V2_REAL3_DESIGN.zh-CN.md"
PLAN_DOC = "docs/MAGI_HG_ETGI_V2_REAL3_EXPERIMENT_PLAN.zh-CN.md"
RESULTS_DOC = "docs/MAGI_HG_ETGI_V2_REAL3_RESULTS.zh-CN.md"

M8_MANIFEST_REL = R2.M8_MANIFEST_REL
M8_MANIFEST_PATH = R2.M8_MANIFEST_PATH
M8_MANIFEST_SHA256 = R2.M8_MANIFEST_SHA256

OUTPUT_PATHS = {
    "protocol_path": "results/magi_hg/etgi_v2_real3_protocol.json",
    "result_path": "results/magi_hg/etgi_v2_real3_results.json",
    "validation_path": "results/magi_hg/etgi_v2_real3_validation.json",
    "score_path": "results/magi_hg/etgi_v2_real3_score.json",
}

PROTOCOL_PATH = ROOT / OUTPUT_PATHS["protocol_path"]
RESULT_PATH = ROOT / OUTPUT_PATHS["result_path"]
VALIDATION_PATH = ROOT / OUTPUT_PATHS["validation_path"]
SCORE_PATH = ROOT / OUTPUT_PATHS["score_path"]
SMOKE_PATH = Path("/tmp/etgi_v2_real3_smoke.json")

SCHEMA_PROTOCOL = "magi_hg.etgi_v2.real3.protocol.v1"
SCHEMA_RESULT = "magi_hg.etgi_v2.real3.results.v1"
SCHEMA_VALIDATION = "magi_hg.etgi_v2.real3.validation.v1"
SCHEMA_SCORE = "magi_hg.etgi_v2.real3.score.v1"

STATUS_TEXT = (
    "ETGI v2 Real-Mouse Phase 3 (无抵消 NB log_r 修复 + 统一一般维数 d in {1,2,4,8} 精确 O(T d^4) "
    "Laplace-2 反向梯度引擎 + 共享 Hessian Laplace-Proposal SMC + P2 预测/生成双 Scaling 曲线)；"
    "scored=false；promotion=none"
)
COHORT_CAVEAT = R2.COHORT_CAVEAT
CLOCK_AND_COVARIATE_NOTE = R2.CLOCK_AND_COVARIATE_NOTE
BASELINE_COMMIT = "8a8f733"

V1_PINNED_SHA = dict(R2.V1_PINNED_SHA)
P0_FROZEN_FILE_SHA = dict(R2.P0_FROZEN_FILE_SHA)
D1_FROZEN_FILE_SHA = dict(R2.D1_FROZEN_FILE_SHA)
D1R_PHASE1_FROZEN_FILE_SHA = dict(R2.D1R_PHASE1_FROZEN_FILE_SHA)
D1R_PHASE2_FROZEN_FILE_SHA = dict(R2.D1R_PHASE2_FROZEN_FILE_SHA)
D1R_PHASE3_FROZEN_FILE_SHA = dict(R2.D1R_PHASE3_FROZEN_FILE_SHA)
REAL1_FROZEN_FILE_SHA = dict(R2.REAL1_FROZEN_FILE_SHA)
REAL2_FROZEN_FILE_SHA = {
    "results/magi_hg/etgi_v2_real2_protocol.json": "bc5cfe1474e1d1a4f52e7a8ee47d5e3849247ee103e127fd13d37999d5e9202d",
    "results/magi_hg/etgi_v2_real2_results.json": "ed21ee96e38706176a2cae22bc23d178784475ab676464297482b626546723b0",
    "results/magi_hg/etgi_v2_real2_validation.json": "a6431d58bf93643f29be1b11e59d96801931cf7f737d16c62a0828eb4be73633",
    "results/magi_hg/etgi_v2_real2_score.json": "acb82f566457a63814ae4118fb30dd0394e2ecabcf2130d78f1cf2271cb7a597",
}

ANIMALS = R2.ANIMALS
TARGET_PAIR = R2.TARGET_PAIR
WHEEL_COMPLETE_ANIMALS = R2.WHEEL_COMPLETE_ANIMALS
TRAIN_WINDOWS_S = R2.TRAIN_WINDOWS_S
DT_250MS = R2.DT_250MS
T_EVAL_250MS = R2.T_EVAL_250MS
ACTIVE_FIT_MIN_SPIKES = R2.ACTIVE_FIT_MIN_SPIKES
FIT_EVAL_GAP_S = R2.FIT_EVAL_GAP_S
GAP_TOL_S = R2.GAP_TOL_S

DIMS = (1, 2, 4, 8)
M_DIMS = (8, 16)
RHO_MAX = R2.RHO_MAX
ALPHA_BOUNDS = R2.ALPHA_BOUNDS
K_BOUNDS = (-5.0, 5.0)
C_FREE_BOUNDS = R2.C_FREE_BOUNDS
B_BOUNDS = R2.B_BOUNDS
R_BOUNDS = R2.R_BOUNDS
LOG_R_BOUNDS = R2.LOG_R_BOUNDS
R_HI_THRESH = R2.R_HI_THRESH
ETA_EXP_CAP = R2.ETA_EXP_CAP
POSITIVE_COUNT_LL_TOL = R2.POSITIVE_COUNT_LL_TOL
NB_CF_MAX_Y = 1024

MODE_MAX_ITER = R2.MODE_MAX_ITER
MODE_NEWTON_DEC_ERR_TOL = R2.MODE_NEWTON_DEC_ERR_TOL
MODE_STEP_INF_TOL = R2.MODE_STEP_INF_TOL
MODE_SCALED_GRAD_INF_TOL = R2.MODE_SCALED_GRAD_INF_TOL
MODE_ARMIJO_C1 = R2.MODE_ARMIJO_C1
MODE_MAX_BACKTRACKS = R2.MODE_MAX_BACKTRACKS

LAP2_ABS_CORR_CAP = R2.LAP2_ABS_CORR_CAP
OPT_MAXITER = 400
OPT_MAXCOR = 30
OPT_FTOL = 1.0e-12
OPT_GTOL = 1.0e-7
N_WORKERS = 4

ORACLE_TORCH_REL_TOL = 1.0e-10
ORACLE_FD_REL_TOL = 1.0e-5
ORACLE_MP_ABS_TOL = 1.0e-12
ORACLE_REG_FD_TOL = 1.0e-7
ORACLE_DEGEN_TOL = 1.0e-12
ORACLE_LYAP_TOL = 1.0e-14
ORACLE_SMC_REF_TOL = 1.0e-3
ORACLE_SMC_STAB_TOL = 0.005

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
REG_NONE = {"lam_C": 0.0, "lam_s": 0.0, "lam_r": 0.0, "lam_r0": 0.0}
REG_G5_BASE = {"lam_C": 2.0, "lam_s": 0.25, "lam_r": 0.5, "lam_r0": 0.1}
REG_G5_T880_SCALED = {"lam_C": 16.0, "lam_s": 2.0, "lam_r": 4.0, "lam_r0": 0.8}

P2_CONDITIONS: dict[str, dict[str, Any]] = {
    "P2_A_Unreg": {"group": "P2_A", "M": 8, "T_s": 110, "reg": dict(REG_NONE)},
    "P2_A_Reg": {"group": "P2_A", "M": 8, "T_s": 110, "reg": dict(REG_G5_BASE)},
    "P2_B_M16_Reg": {"group": "P2_B", "M": 16, "T_s": 110, "reg": dict(REG_G5_BASE)},
    "P2_C_T880_RegTscaled": {"group": "P2_C", "M": 8, "T_s": 880, "reg": dict(REG_G5_T880_SCALED)},
}

N_STARTS = 2
EXPECTED_COUNTS = {
    "P2_A": 7 * 2 * len(DIMS) * N_STARTS,   # 112
    "P2_B": 7 * 1 * len(DIMS) * N_STARTS,   # 56
    "P2_C": 7 * 1 * len(DIMS) * N_STARTS,   # 56
}
EXPECTED_TOTAL_FITS = sum(EXPECTED_COUNTS.values())  # 224
EXPECTED_WINNERS = EXPECTED_TOTAL_FITS // N_STARTS   # 112

GATE_ORDER = [
    "G1_preserve_9layer_and_m8_35_ok",
    "G2_protocol_and_strict_finite_ok",
    "G3_p3_oracle_grad_and_high_r_ok",
    "G4_p3_oracle_smc_ok",
    "G5_count_ll_sanity_and_certs_ok",
    "G6_complete_224_fits",
    "G7_independent_validation_ok",
]

REAL3_CONSTANTS: dict[str, Any] = {
    "ANIMALS": list(ANIMALS),
    "TARGET_PAIR": list(TARGET_PAIR),
    "WHEEL_COMPLETE_ANIMALS": list(WHEEL_COMPLETE_ANIMALS),
    "TRAIN_WINDOWS_S": list(TRAIN_WINDOWS_S),
    "DT_250MS": DT_250MS,
    "T_EVAL_250MS": T_EVAL_250MS,
    "ACTIVE_FIT_MIN_SPIKES": ACTIVE_FIT_MIN_SPIKES,
    "FIT_EVAL_GAP_S": FIT_EVAL_GAP_S,
    "DIMS": list(DIMS),
    "M_DIMS": list(M_DIMS),
    "RHO_MAX": RHO_MAX,
    "ALPHA_BOUNDS": list(ALPHA_BOUNDS),
    "K_BOUNDS": list(K_BOUNDS),
    "C_FREE_BOUNDS": list(C_FREE_BOUNDS),
    "B_BOUNDS": list(B_BOUNDS),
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
    "ORACLE_REG_FD_TOL": ORACLE_REG_FD_TOL,
    "ORACLE_DEGEN_TOL": ORACLE_DEGEN_TOL,
    "ORACLE_LYAP_TOL": ORACLE_LYAP_TOL,
    "ORACLE_SMC_REF_TOL": ORACLE_SMC_REF_TOL,
    "ORACLE_SMC_STAB_TOL": ORACLE_SMC_STAB_TOL,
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
    "P2_CONDITIONS": P2_CONDITIONS,
    "N_STARTS": N_STARTS,
    "EXPECTED_COUNTS": dict(EXPECTED_COUNTS),
    "EXPECTED_TOTAL_FITS": EXPECTED_TOTAL_FITS,
    "EXPECTED_WINNERS": EXPECTED_WINNERS,
}

sha_file = R2.sha_file
load_json = R2.load_json
all_finite_obj = R2.all_finite_obj
protocol_body_sha256 = R2.protocol_body_sha256
scan_json_nonfinite_tokens = R2.scan_json_nonfinite_tokens
write_json_strict_atomic = R2.write_json_strict_atomic
empirical_summary = R2.empirical_summary
collect_m8_35_sha_pins = R2.collect_m8_35_sha_pins


def real3_seed(*parts: Any) -> int:
    payload = "ETGI_V2_REAL3|" + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2 ** 31)


def governance_flags() -> dict[str, Any]:
    return {
        "scored": False,
        "promotion": "none",
        "real_panel_joint_fit_authorized": True,
        "real_panel_joint_fit_executed": True,
        "nonlogconcave_nb_deployment_authorized": False,
        "p2_dim_scaling_executed": True,
        "v1_preserved_failed": True,
        "d1_preserved_failed": True,
        "d1r_phase1_preserved": True,
        "d1r_phase2_preserved": True,
        "d1r_phase3_preserved": True,
        "real1_preserved": True,
        "real2_preserved": True,
    }


def check_prerequisites() -> dict[str, Any]:
    base = R2.check_prerequisites()
    rl2_ok, rl2_a, rl2_e = R2.R1._verify_sha_map(REAL2_FROZEN_FILE_SHA, "real2")
    errors = list(base["errors"]) + rl2_e
    checks = dict(base["checks"])
    checks["real2_preserve_ok"] = bool(rl2_ok)
    return {
        "ok": bool(base["ok"] and rl2_ok and not errors),
        "checks": checks,
        "v1_pinned_sha256": base["v1_pinned_sha256"],
        "p0_frozen_file_sha256": base["p0_frozen_file_sha256"],
        "d1_frozen_file_sha256": base["d1_frozen_file_sha256"],
        "d1r1_frozen_file_sha256": base["d1r1_frozen_file_sha256"],
        "d1r2_frozen_file_sha256": base["d1r2_frozen_file_sha256"],
        "d1r3_frozen_file_sha256": base["d1r3_frozen_file_sha256"],
        "real1_frozen_file_sha256": base["real1_frozen_file_sha256"],
        "real2_frozen_file_sha256": rl2_a,
        "m8_35_sha256": base["m8_35_sha256"],
        "errors": errors,
    }


def check_protocol() -> dict[str, Any]:
    errors: list[str] = []
    if not PROTOCOL_PATH.is_file():
        return {"ok": False, "errors": ["missing_real3_protocol"]}
    raw_bad = scan_json_nonfinite_tokens(PROTOCOL_PATH)
    if raw_bad:
        errors.append(f"protocol_raw_nonfinite:{len(raw_bad)}")
    proto = load_json(PROTOCOL_PATH)
    body_sha = protocol_body_sha256(proto)
    file_sha = sha_file(PROTOCOL_PATH)
    design_sha = sha_file(ROOT / DESIGN_DOC) if (ROOT / DESIGN_DOC).is_file() else None
    plan_sha = sha_file(ROOT / PLAN_DOC) if (ROOT / PLAN_DOC).is_file() else None
    code_ok = True
    for rel, exp_sha in sorted(proto.get("real3_code_sha256", {}).items()):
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
        "constants_ok": proto.get("constants") == REAL3_CONSTANTS,
        "gate_order_ok": proto.get("gate_order") == GATE_ORDER,
        "outputs_ok": proto.get("outputs") == OUTPUT_PATHS,
        "real2_pin_map_ok": proto.get("real2_frozen_file_sha256") == REAL2_FROZEN_FILE_SHA,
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
        raise RuntimeError(f"ETGI v2 real3 protocol verification failed: {pctx['errors']}")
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


def load_multiwindow_mouse_panel_M(animal: str, M_dim: int, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    if M_dim not in M_DIMS:
        raise ValueError(f"Unsupported M_dim={M_dim}")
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

    if not (
        np.array_equal(raw_fits[220][-2200:], raw_fits[110])
        and np.array_equal(raw_fits[440][-4400:], raw_fits[220])
        and np.array_equal(raw_fits[880][-8800:], raw_fits[440])
    ):
        raise RuntimeError(f"Nested window alignment failed for {animal}")

    unit_ids = [int(u) for u in info["unit_ids"]]
    idx_map = {uid: i for i, uid in enumerate(unit_ids)}
    s110 = raw_fits[110].sum(axis=0)
    ord_active = [idx_map[int(uid)] for uid in info["nested_unit_order"] if int(s110[idx_map[int(uid)]]) >= ACTIVE_FIT_MIN_SPIKES]
    if len(ord_active) < M_dim:
        raise RuntimeError(f"Fewer than {M_dim} active units for {animal}: {len(ord_active)}")
    cols = ord_active[:M_dim]
    uids = [unit_ids[i] for i in cols]
    # Verify exact prefix nesting vs M=8
    prefix8 = ord_active[:8]
    if cols[:8] != prefix8:
        raise RuntimeError(f"M={M_dim} is not prefix-nested with M=8 for {animal}")

    Y_fit_by_T: dict[int, np.ndarray] = {}
    fit_stats_by_T: dict[str, dict[str, Any]] = {}
    cons_diff = 0
    for T_s in TRAIN_WINDOWS_S:
        a50 = raw_fits[T_s][:, cols].astype(np.int64)
        n250 = a50.shape[0] // 5
        a250 = a50.reshape(n250, 5, M_dim).sum(axis=1)
        cons_diff += abs(int(a250.sum()) - int(a50.sum()))
        Y_fit_by_T[T_s] = a250.astype(np.float64)
        fit_stats_by_T[str(T_s)] = empirical_summary(a250, TAILS_250MS, LAGS)

    ev50 = ec[:, cols].astype(np.int64)
    ev250 = ev50.reshape(T_EVAL_250MS, 5, M_dim).sum(axis=1)
    cons_diff += abs(int(ev250.sum()) - int(ev50.sum()))
    if cons_diff != 0:
        raise RuntimeError(f"5-bin conservation failed for {animal}: {cons_diff}")

    return {
        "animal": animal,
        "M": int(M_dim),
        "lab": str(info["lab"]),
        "wheel_complete": bool(animal in WHEEL_COMPLETE_ANIMALS),
        "gcons_status": str(man["cohort_summary"][animal]["gcons_status"]),
        "unit_ids": uids,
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


def penalty_and_grad_nd(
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
        sv = np.asarray(p["s"], dtype=np.float64)
        uv = np.asarray(p["u"], dtype=np.float64)
        for name, s, e in blocks:
            if name == "u":
                for k in range(sv.size):
                    sk = float(sv[k])
                    uk = float(uv[k])
                    den = max(1.0 - sk * sk, 1.0e-15)
                    pen += 0.5 * lam_s * (sk * sk) / den
                    dP_ds = lam_s * sk / (den * den)
                    th = math.tanh(uk)
                    g[s + k] += dP_ds * RHO_MAX * (1.0 - th * th)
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


def _nb_nll_1col(yj: np.ndarray, mu: float, rj: float) -> float:
    log_r = math.log(rj)
    u = mu / rj
    if u < 1.0e-3:
        log1p_u = u * (1.0 - u * (0.5 - u * (1.0 / 3.0 - u * (0.25 - u * 0.2))))
    else:
        log1p_u = math.log1p(u)
    log_q = -log1p_u
    log_p = math.log(max(u, 1.0e-300)) - log1p_u
    lf = gammaln(yj + 1.0)
    yc = np.empty_like(yj)
    for idx in range(yj.size):
        yi = int(yj[idx])
        if yi <= NB_CF_MAX_Y:
            acc = 0.0
            for m in range(yi):
                acc += math.log(rj + m)
            yc[idx] = lf[idx] - acc
        else:
            yc[idx] = lf[idx] + float(gammaln(rj) - gammaln(yi + rj))
    return float(np.sum(yc - rj * log_q - yj * log_p))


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
            return _nb_nll_1col(yj, mj, math.exp(float(x[0]))) / float(T_f)
        init_r = R_BOUNDS[1] * 0.5 if var_fit[j] <= mj else min(max((mj * mj) / max(var_fit[j] - mj, 1.0e-6), 0.2), 100.0)
        res = minimize(_obj, np.array([math.log(init_r)]), method="L-BFGS-B", bounds=[LOG_R_BOUNDS], options={"ftol": 1.0e-13, "maxiter": 200})
        rj = math.exp(float(res.x[0]))
        r_hat[j] = rj
        nll_tot += _nb_nll_1col(Y_eval[:, j], mj, rj)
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
    # Zero rate & tail MAE on Y_eval[burn:]
    emp_post = Y_eval[EVAL_BURNIN:]
    q_nb = r_hat / (mu_fit + r_hat)
    z0 = np.power(np.maximum(q_nb, 1.0e-300), r_hat)
    z0_mae = float(np.mean(np.abs(z0 - np.mean(emp_post == 0.0, axis=0))))
    t_mae = {}
    for k in TAILS_250MS:
        tk = 1.0 - betainc(r_hat, float(k), q_nb)
        t_mae[str(k)] = float(np.mean(np.abs(tk - np.mean(emp_post >= float(k), axis=0))))
    # Randomized discrete PIT on Y_eval[burn:]
    rng = np.random.default_rng(real3_seed("h0_pit", *seed_key))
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
