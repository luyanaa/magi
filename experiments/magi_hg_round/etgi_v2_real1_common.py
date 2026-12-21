"""MAGI-HG ETGI v2 Real-Mouse Phase 1 (etgi_v2_real1) common constants & data helpers.

Preserves 7-layer historical frozen SHA-256 chain (v1, P0, D1, D1R1, D1R2, D1R3)
plus artifacts/magi_hg/m8/manifest.json and all 14 loaded sealed .npy count arrays.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, expit, gammaln

from experiments.magi_hg_round import etgi_v2_d1r3_common as R3

ROOT = R3.ROOT

DESIGN_DOC = "docs/MAGI_HG_ETGI_V2_REAL1_DESIGN.zh-CN.md"
PLAN_DOC = "docs/MAGI_HG_ETGI_V2_REAL1_EXPERIMENT_PLAN.zh-CN.md"
RESULTS_DOC = "docs/MAGI_HG_ETGI_V2_REAL1_RESULTS.zh-CN.md"

M8_MANIFEST_REL = "artifacts/magi_hg/m8/manifest.json"
M8_MANIFEST_PATH = ROOT / M8_MANIFEST_REL
M8_MANIFEST_SHA256 = "c62018da862aac99c929d1212d45ab0e87b521f62b6903ce22b015db0fab83e3"

OUTPUT_PATHS = {
    "protocol_path": "results/magi_hg/etgi_v2_real1_protocol.json",
    "result_path": "results/magi_hg/etgi_v2_real1_results.json",
    "validation_path": "results/magi_hg/etgi_v2_real1_validation.json",
    "score_path": "results/magi_hg/etgi_v2_real1_score.json",
}

PROTOCOL_PATH = ROOT / OUTPUT_PATHS["protocol_path"]
RESULT_PATH = ROOT / OUTPUT_PATHS["result_path"]
VALIDATION_PATH = ROOT / OUTPUT_PATHS["validation_path"]
SCORE_PATH = ROOT / OUTPUT_PATHS["score_path"]
SMOKE_PATH = Path("/tmp/etgi_v2_real1_smoke.json")

SCHEMA_PROTOCOL = "magi_hg.etgi_v2.real1.protocol.v1"
SCHEMA_RESULT = "magi_hg.etgi_v2.real1.results.v1"
SCHEMA_VALIDATION = "magi_hg.etgi_v2.real1.validation.v1"
SCHEMA_SCORE = "magi_hg.etgi_v2.real1.score.v1"

STATUS_TEXT = (
    "ETGI v2 Real-Mouse Phase 1 (7 只封存 IBL 小鼠：Exp-Poisson/Exp-NB Laplace-1/2 vs Grid，"
    "d=2 P_inf=I_2 Sym^3 Laplace-2，以及非对数凹 NB 幻象峰护栏审计)；"
    "scored=false；promotion=none；非对数凹 NB 禁止部署"
)
COHORT_CAVEAT = (
    "7 sealed IBL Neuropixels mice (CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048) "
    "are disjoint from the historical 6 ETGI v1 mice, but were previously used in M6/M7/M8 "
    "development; this is a strictly future out-of-sample evaluation (+60 s gap) on a sealed "
    "development cohort, not an untouched external confirmation cohort."
)
CLOCK_AND_COVARIATE_NOTE = (
    "All 7/7 mice pass AP clock verification and have gcons_status='no_overlap_all_windows'. "
    "3/7 mice (PL033, PL050, UCLA048) pass all wheel coverage gates; the other 4 fail "
    "wheel_max_gap (no behavioral covariates are used in this pure neural count model). "
    "Primary summaries report both all 7/7 mice and the 3/7 wheel-complete subset separately."
)
BASELINE_COMMIT = R3.BASELINE_COMMIT

V1_PINNED_SHA = dict(R3.V1_PINNED_SHA)
P0_FROZEN_FILE_SHA = dict(R3.P0_FROZEN_FILE_SHA)
D1_FROZEN_FILE_SHA = dict(R3.D1_FROZEN_FILE_SHA)
D1R_PHASE1_FROZEN_FILE_SHA = dict(R3.D1R_PHASE1_FROZEN_FILE_SHA)
D1R_PHASE2_FROZEN_FILE_SHA = dict(R3.D1R_PHASE2_FROZEN_FILE_SHA)
D1R_PHASE3_FROZEN_FILE_SHA = {
    "results/magi_hg/etgi_v2_d1r3_protocol.json": "d562ff3ec8565a361b2aa209b6923ffc509a1d48cbef5ae37d772a11959faee8",
    "results/magi_hg/etgi_v2_d1r3_results.json": "69aed1b5ab9134337cca5b7301d16e5b28e456567d1ab4256c4d20d05028f961",
    "results/magi_hg/etgi_v2_d1r3_validation.json": "df7662a90ff7783630b1786b52aa50bb19c52a7c676a1c6ff618a754772d94ce",
    "results/magi_hg/etgi_v2_d1r3_score.json": "5aef0fcf5ce7a4dd52ebfc1ca282e76164413f21716d14f578fc7a790c276018",
}

ANIMALS = ("CSH_ZAD_025", "DY_009", "DY_016", "KS043", "PL033", "PL050", "UCLA048")
WHEEL_COMPLETE_ANIMALS = ("PL033", "PL050", "UCLA048")
REGIMES_R1A = ("sparse_50ms_M3", "sparse_250ms_M3", "pop_250ms_M8")
REGIMES_R1C = ("sparse_50ms_M3", "pop_250ms_M8")
FAMILIES = ("poisson", "nb")
ENGINES_R1A = ("lap1", "lap2", "grid")
ENGINES_R1B = ("lap1_2d", "lap2_2d")
LINKS_R1C = ("softplus_nb", "exp_linear_nb")
ENGINES_R1C = ("lm_exact_hess_laplace", "exact_grid")

ACTIVE_FIT_MIN_SPIKES = 20
FIT_EVAL_GAP_S = 60.0
GAP_TOL_S = 1.0e-6
DT_50MS = 0.05
DT_250MS = 0.25
T_FIT_50MS = 2200
T_EVAL_50MS = 3600
T_FIT_250MS = 440
T_EVAL_250MS = 720

RHO_MAX = 0.99
ALPHA_BOUNDS = (-4.0, 4.0)
PHI_BOUNDS = (-math.pi, math.pi)
C_FREE_BOUNDS = (-10.0, 10.0)
B_BOUNDS = (-12.0, 8.0)
R_BOUNDS = (1.0e-2, 1.0e5)
LOG_R_BOUNDS = (math.log(R_BOUNDS[0]), math.log(R_BOUNDS[1]))
TAU_BOUNDS = (-4.0, 6.0)
R_HI_THRESH = 9.5e4
EXP_LINEAR_SMOOTH_WIDTH = 0.05
ETA_EXP_CAP = 500.0
PHANTOM_GAP_NATS = 5.0

FANO_POISSON_BOUNDARY = 1.05
FANO_OVERDISP_THRESH = 1.20
R_GRID_FINITE_THRESH = 1.0e3

MODE_MAX_ITER = 150
MODE_NEWTON_DEC_ERR_TOL = 1.0e-20
MODE_STEP_INF_TOL = 1.0e-11
MODE_SCALED_GRAD_INF_TOL = 1.0e-12
MODE_ARMIJO_C1 = 1.0e-4
MODE_MAX_BACKTRACKS = 40
R5_LM_MAX_ITER = 200
R5_LM_STATIONARY_SCG_TOL = 1.0e-10
R5_VALID_FAILURE_CODES = (
    "ok",
    "eval_overflow",
    "mode_hessian_not_spd",
    "mode_backtrack",
    "mode_maxiter",
)

GRID_ZMAX = 8.0
GRID_G = 161
GRID_G_REF = 321
GRID_BOUNDARY_MASS_TOL = 1.0e-6

OPT_MAXITER = 400
OPT_FTOL = 1.0e-13
OPT_GTOL = 1.0e-6
LAP2_MAXITER = 150
LAP2_FTOL = 1.0e-12
LAP2_GTOL = 1.0e-5
LAP2_FD_EPS = 1.0e-5
LAP2_ABS_CORR_CAP = 1.0e4
R5_OPT_MAXITER = 120
R5_OPT_FTOL = 1.0e-11
R5_OPT_GTOL = 1.0e-4

SMC_PARTICLES = 2048
SMC_SEEDS = (0, 1, 2)
SMC_REF_PARTICLES = 4096
SMC_STABILITY_TOL = 0.01

MC_FREEGEN_DRAWS = 50000
MC_FREEGEN_TRAJS = 2000
MC_RATE_CAP = 15.0
GH_MOMENT_ORDER = 64
GH_LAG_ORDER = 24
LAGS = (1, 2, 4)
TAILS_50MS = (2, 5, 10)
TAILS_250MS = (5, 10, 20)

N_STARTS_R1A = 3
N_STARTS_R1B = 2
N_STARTS_R1C = 2

EXPECTED_COUNTS = {
    "R1_A": 7 * 3 * 2 * 3 * N_STARTS_R1A,  # 378
    "R1_B": 7 * 2 * 2 * N_STARTS_R1B,      # 56
    "R1_C": 7 * 2 * 2 * 2 * N_STARTS_R1C,  # 112
}
EXPECTED_TOTAL_FITS = sum(EXPECTED_COUNTS.values())  # 546
EXPECTED_CONCAVE_CERT_FITS = 7 * 3 * 2 * 2 * N_STARTS_R1A + 7 * 2 * 2 * N_STARTS_R1B  # 308

GATE_ORDER = [
    "G1_preserve_7layer_and_m8_ok",
    "G2_protocol_and_strict_finite_ok",
    "G3_r0_oracle_ok",
    "G4_complete_546_fits",
    "G5_concave_mode_certs_ok",
    "G6_independent_validation_ok",
]

REAL1_CONSTANTS: dict[str, Any] = {
    "ANIMALS": list(ANIMALS),
    "WHEEL_COMPLETE_ANIMALS": list(WHEEL_COMPLETE_ANIMALS),
    "REGIMES_R1A": list(REGIMES_R1A),
    "REGIMES_R1C": list(REGIMES_R1C),
    "FAMILIES": list(FAMILIES),
    "ENGINES_R1A": list(ENGINES_R1A),
    "ENGINES_R1B": list(ENGINES_R1B),
    "LINKS_R1C": list(LINKS_R1C),
    "ENGINES_R1C": list(ENGINES_R1C),
    "ACTIVE_FIT_MIN_SPIKES": ACTIVE_FIT_MIN_SPIKES,
    "FIT_EVAL_GAP_S": FIT_EVAL_GAP_S,
    "DT_50MS": DT_50MS,
    "DT_250MS": DT_250MS,
    "T_FIT_50MS": T_FIT_50MS,
    "T_EVAL_50MS": T_EVAL_50MS,
    "T_FIT_250MS": T_FIT_250MS,
    "T_EVAL_250MS": T_EVAL_250MS,
    "RHO_MAX": RHO_MAX,
    "ALPHA_BOUNDS": list(ALPHA_BOUNDS),
    "PHI_BOUNDS": list(PHI_BOUNDS),
    "C_FREE_BOUNDS": list(C_FREE_BOUNDS),
    "B_BOUNDS": list(B_BOUNDS),
    "R_BOUNDS": list(R_BOUNDS),
    "LOG_R_BOUNDS": list(LOG_R_BOUNDS),
    "TAU_BOUNDS": list(TAU_BOUNDS),
    "R_HI_THRESH": R_HI_THRESH,
    "EXP_LINEAR_SMOOTH_WIDTH": EXP_LINEAR_SMOOTH_WIDTH,
    "ETA_EXP_CAP": ETA_EXP_CAP,
    "PHANTOM_GAP_NATS": PHANTOM_GAP_NATS,
    "FANO_POISSON_BOUNDARY": FANO_POISSON_BOUNDARY,
    "FANO_OVERDISP_THRESH": FANO_OVERDISP_THRESH,
    "R_GRID_FINITE_THRESH": R_GRID_FINITE_THRESH,
    "MODE_MAX_ITER": MODE_MAX_ITER,
    "MODE_NEWTON_DEC_ERR_TOL": MODE_NEWTON_DEC_ERR_TOL,
    "MODE_STEP_INF_TOL": MODE_STEP_INF_TOL,
    "MODE_SCALED_GRAD_INF_TOL": MODE_SCALED_GRAD_INF_TOL,
    "R5_LM_MAX_ITER": R5_LM_MAX_ITER,
    "R5_LM_STATIONARY_SCG_TOL": R5_LM_STATIONARY_SCG_TOL,
    "GRID_ZMAX": GRID_ZMAX,
    "GRID_G": GRID_G,
    "GRID_G_REF": GRID_G_REF,
    "GRID_BOUNDARY_MASS_TOL": GRID_BOUNDARY_MASS_TOL,
    "OPT_MAXITER": OPT_MAXITER,
    "OPT_FTOL": OPT_FTOL,
    "OPT_GTOL": OPT_GTOL,
    "LAP2_MAXITER": LAP2_MAXITER,
    "LAP2_FTOL": LAP2_FTOL,
    "LAP2_GTOL": LAP2_GTOL,
    "LAP2_FD_EPS": LAP2_FD_EPS,
    "LAP2_ABS_CORR_CAP": LAP2_ABS_CORR_CAP,
    "R5_OPT_MAXITER": R5_OPT_MAXITER,
    "R5_OPT_FTOL": R5_OPT_FTOL,
    "R5_OPT_GTOL": R5_OPT_GTOL,
    "SMC_PARTICLES": SMC_PARTICLES,
    "SMC_SEEDS": list(SMC_SEEDS),
    "SMC_REF_PARTICLES": SMC_REF_PARTICLES,
    "SMC_STABILITY_TOL": SMC_STABILITY_TOL,
    "MC_FREEGEN_DRAWS": MC_FREEGEN_DRAWS,
    "MC_FREEGEN_TRAJS": MC_FREEGEN_TRAJS,
    "MC_RATE_CAP": MC_RATE_CAP,
    "GH_MOMENT_ORDER": GH_MOMENT_ORDER,
    "GH_LAG_ORDER": GH_LAG_ORDER,
    "LAGS": list(LAGS),
    "TAILS_50MS": list(TAILS_50MS),
    "TAILS_250MS": list(TAILS_250MS),
    "N_STARTS_R1A": N_STARTS_R1A,
    "N_STARTS_R1B": N_STARTS_R1B,
    "N_STARTS_R1C": N_STARTS_R1C,
    "EXPECTED_COUNTS": dict(EXPECTED_COUNTS),
    "EXPECTED_TOTAL_FITS": EXPECTED_TOTAL_FITS,
    "EXPECTED_CONCAVE_CERT_FITS": EXPECTED_CONCAVE_CERT_FITS,
}

_NONFINITE_RE = re.compile(r"(?<![A-Za-z0-9_])(-?Infinity|NaN)(?![A-Za-z0-9_])")

sha_file = R3.sha_file
load_json = R3.load_json
all_finite_obj = R3.all_finite_obj
protocol_body_sha256 = R3.protocol_body_sha256


def real1_seed(*parts: Any) -> int:
    payload = "ETGI_V2_REAL1|" + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2 ** 31)


def governance_flags() -> dict[str, Any]:
    return {
        "scored": False,
        "promotion": "none",
        "real_panel_joint_fit_authorized": True,
        "real_panel_joint_fit_executed": True,
        "nonlogconcave_nb_deployment_authorized": False,
        "diagnostic_phantom_audit_only": True,
        "v1_preserved_failed": True,
        "d1_preserved_failed": True,
        "d1r_phase1_preserved": True,
        "d1r_phase2_preserved": True,
        "d1r_phase3_preserved": True,
    }


def scan_json_nonfinite_tokens(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return _NONFINITE_RE.findall(text)


def write_json_strict_atomic(path: Path, payload: dict[str, Any]) -> None:
    if not all_finite_obj(payload):
        raise ValueError(f"Refusing to write non-finite payload to {path}")
    text = json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False) + "\n"
    bad = _NONFINITE_RE.findall(text)
    if bad:
        raise ValueError(f"Raw non-finite JSON tokens detected for {path}: {bad[:5]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _verify_sha_map(expected: dict[str, str], label: str) -> tuple[bool, dict[str, str], list[str]]:
    actual: dict[str, str] = {}
    errors: list[str] = []
    for rel, exp_sha in sorted(expected.items()):
        p = ROOT / rel
        if not p.is_file():
            errors.append(f"{label}_missing:{rel}")
            continue
        got = sha_file(p)
        actual[rel] = got
        if got != exp_sha:
            errors.append(f"{label}_sha_mismatch:{rel}")
    return len(errors) == 0, actual, errors


def collect_m8_data_sha_pins(manifest: dict[str, Any] | None = None) -> dict[str, str]:
    pins: dict[str, str] = {M8_MANIFEST_REL: M8_MANIFEST_SHA256}
    man = load_json(M8_MANIFEST_PATH) if manifest is None else manifest
    for animal in ANIMALS:
        arts = man["animals"][animal]["artifacts"]
        for key in ("fit_counts_T110", "eval_counts"):
            pins[arts[key]["path"]] = str(arts[key]["sha256"])
    return pins


def check_prerequisites() -> dict[str, Any]:
    r1_mod = R3.R2
    v1_ok, v1_a, v1_e = r1_mod._verify_sha_map(V1_PINNED_SHA, "v1")
    p0_ok, p0_a, p0_e = r1_mod._verify_sha_map(P0_FROZEN_FILE_SHA, "p0")
    d1_ok, d1_a, d1_e = r1_mod._verify_sha_map(D1_FROZEN_FILE_SHA, "d1")
    r1_ok, r1_a, r1_e = r1_mod._verify_sha_map(D1R_PHASE1_FROZEN_FILE_SHA, "d1r1")
    r2_ok, r2_a, r2_e = r1_mod._verify_sha_map(D1R_PHASE2_FROZEN_FILE_SHA, "d1r2")
    r3_ok, r3_a, r3_e = _verify_sha_map(D1R_PHASE3_FROZEN_FILE_SHA, "d1r3")
    m8_man_ok = M8_MANIFEST_PATH.is_file() and (sha_file(M8_MANIFEST_PATH) == M8_MANIFEST_SHA256)
    m8_errors: list[str] = [] if m8_man_ok else [f"m8_manifest_sha_mismatch:{M8_MANIFEST_REL}"]
    m8_actual: dict[str, str] = {}
    if m8_man_ok:
        man = load_json(M8_MANIFEST_PATH)
        pins = collect_m8_data_sha_pins(man)
        m8_ok, m8_actual, m8_data_e = _verify_sha_map(pins, "m8_data")
        m8_errors.extend(m8_data_e)
    else:
        m8_ok = False
    errors = v1_e + p0_e + d1_e + r1_e + r2_e + r3_e + m8_errors
    return {
        "ok": bool(v1_ok and p0_ok and d1_ok and r1_ok and r2_ok and r3_ok and m8_ok and not errors),
        "checks": {
            "v1_preserve_ok": bool(v1_ok),
            "p0_preserve_ok": bool(p0_ok),
            "d1_preserve_ok": bool(d1_ok),
            "d1r1_preserve_ok": bool(r1_ok),
            "d1r2_preserve_ok": bool(r2_ok),
            "d1r3_preserve_ok": bool(r3_ok),
            "m8_data_preserve_ok": bool(m8_ok),
        },
        "v1_pinned_sha256": v1_a,
        "p0_frozen_file_sha256": p0_a,
        "d1_frozen_file_sha256": d1_a,
        "d1r1_frozen_file_sha256": r1_a,
        "d1r2_frozen_file_sha256": r2_a,
        "d1r3_frozen_file_sha256": r3_a,
        "m8_data_sha256": m8_actual,
        "errors": errors,
    }


def check_protocol() -> dict[str, Any]:
    errors: list[str] = []
    if not PROTOCOL_PATH.is_file():
        return {"ok": False, "errors": ["missing_real1_protocol"]}
    raw_bad = scan_json_nonfinite_tokens(PROTOCOL_PATH)
    if raw_bad:
        errors.append(f"protocol_raw_nonfinite:{len(raw_bad)}")
    proto = load_json(PROTOCOL_PATH)
    body_sha = protocol_body_sha256(proto)
    file_sha = sha_file(PROTOCOL_PATH)
    design_sha = sha_file(ROOT / DESIGN_DOC) if (ROOT / DESIGN_DOC).is_file() else None
    plan_sha = sha_file(ROOT / PLAN_DOC) if (ROOT / PLAN_DOC).is_file() else None
    code_ok = True
    for rel, exp_sha in sorted(proto.get("real1_code_sha256", {}).items()):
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
        "constants_ok": proto.get("constants") == REAL1_CONSTANTS,
        "gate_order_ok": proto.get("gate_order") == GATE_ORDER,
        "outputs_ok": proto.get("outputs") == OUTPUT_PATHS,
        "v1_pin_map_ok": proto.get("v1_pinned_sha256") == V1_PINNED_SHA,
        "p0_pin_map_ok": proto.get("p0_frozen_file_sha256") == P0_FROZEN_FILE_SHA,
        "d1_pin_map_ok": proto.get("d1_frozen_file_sha256") == D1_FROZEN_FILE_SHA,
        "d1r1_pin_map_ok": proto.get("d1r1_frozen_file_sha256") == D1R_PHASE1_FROZEN_FILE_SHA,
        "d1r2_pin_map_ok": proto.get("d1r2_frozen_file_sha256") == D1R_PHASE2_FROZEN_FILE_SHA,
        "d1r3_pin_map_ok": proto.get("d1r3_frozen_file_sha256") == D1R_PHASE3_FROZEN_FILE_SHA,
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
        raise RuntimeError(f"ETGI v2 real1 protocol verification failed: {pctx['errors']}")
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


def empirical_summary(Y: np.ndarray, tail_ks: tuple[int, ...], lags: tuple[int, ...] = LAGS) -> dict[str, Any]:
    arr = np.asarray(Y, dtype=np.float64)
    T, M = arr.shape
    mu = np.mean(arr, axis=0)
    xc = arr - mu[None, :]
    cov = (xc.T @ xc) / float(T)
    var = np.diag(cov).copy()
    fano = [float(var[j] / mu[j]) if mu[j] > 0.0 else None for j in range(M)]
    lag_covs: dict[str, list[list[float]]] = {}
    for k in lags:
        lk = (xc[k:].T @ xc[:-k]) / float(T - k)
        lag_covs[str(k)] = lk.tolist()
    zero_rate = np.mean(arr == 0.0, axis=0)
    tails = {str(k): np.mean(arr >= float(k), axis=0).tolist() for k in tail_ks}
    return {
        "T": int(T),
        "M": int(M),
        "mean": mu.tolist(),
        "var": var.tolist(),
        "fano": fano,
        "cov": cov.tolist(),
        "lag_covs": lag_covs,
        "zero_rate": zero_rate.tolist(),
        "tail_ge_k": tails,
    }


def load_sealed_mouse_panel(animal: str, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    man = load_json(M8_MANIFEST_PATH) if manifest is None else manifest
    info = man["animals"][animal]
    arts = info["artifacts"]
    fit_path = ROOT / arts["fit_counts_T110"]["path"]
    eval_path = ROOT / arts["eval_counts"]["path"]
    fit_sha = sha_file(fit_path)
    eval_sha = sha_file(eval_path)
    if fit_sha != arts["fit_counts_T110"]["sha256"]:
        raise RuntimeError(f"fit_counts SHA mismatch for {animal}")
    if eval_sha != arts["eval_counts"]["sha256"]:
        raise RuntimeError(f"eval_counts SHA mismatch for {animal}")

    w_fit = info["windows"]["fit_T110"]
    w_eval = info["windows"]["eval"]
    ap_fit_ok = bool(w_fit["ap_gate"]["ap_pass"] and w_fit["ap_anchors_cover_pass"] and w_fit["sync_knots_cover_pass"])
    ap_eval_ok = bool(w_eval["ap_gate"]["ap_pass"] and w_eval["ap_anchors_cover_pass"] and w_eval["sync_knots_cover_pass"])
    gap_s = float(w_eval["window_s_half_open"][0]) - float(w_fit["window_s_half_open"][1])
    if not (ap_fit_ok and ap_eval_ok):
        raise RuntimeError(f"AP clock gate failed for {animal}")
    if abs(gap_s - FIT_EVAL_GAP_S) > GAP_TOL_S:
        raise RuntimeError(f"Fit-eval gap mismatch for {animal}: {gap_s}")

    fc = np.load(fit_path, allow_pickle=False)
    ec = np.load(eval_path, allow_pickle=False)
    if fc.shape[0] != T_FIT_50MS or ec.shape[0] != T_EVAL_50MS:
        raise RuntimeError(f"Unexpected count shapes for {animal}: {fc.shape}, {ec.shape}")
    if int(fc.sum()) != int(arts["fit_counts_T110"]["sum"]) or int(ec.sum()) != int(arts["eval_counts"]["sum"]):
        raise RuntimeError(f"Count sum mismatch for {animal}")

    # Blind fit-only active unit selection (eval_counts strictly NOT touched!)
    unit_ids = [int(u) for u in info["unit_ids"]]
    idx_map = {uid: i for i, uid in enumerate(unit_ids)}
    fit_sums = fc.sum(axis=0)
    ord_active = [idx_map[int(uid)] for uid in info["nested_unit_order"] if int(fit_sums[idx_map[int(uid)]]) >= ACTIVE_FIT_MIN_SPIKES]
    if len(ord_active) < 8:
        raise RuntimeError(f"Fewer than 8 active units for {animal}: {len(ord_active)}")
    cols8 = ord_active[:8]
    cols3 = ord_active[:3]
    uids8 = [unit_ids[i] for i in cols8]
    uids3 = [unit_ids[i] for i in cols3]

    # Build 50ms and exact 5-bin integer aggregated 250ms arrays
    fit50_3_i = fc[:, cols3].astype(np.int64)
    ev50_3_i = ec[:, cols3].astype(np.int64)
    fit250_3_i = fit50_3_i.reshape(T_FIT_250MS, 5, 3).sum(axis=1)
    ev250_3_i = ev50_3_i.reshape(T_EVAL_250MS, 5, 3).sum(axis=1)

    fit50_8_i = fc[:, cols8].astype(np.int64)
    ev50_8_i = ec[:, cols8].astype(np.int64)
    fit250_8_i = fit50_8_i.reshape(T_FIT_250MS, 5, 8).sum(axis=1)
    ev250_8_i = ev50_8_i.reshape(T_EVAL_250MS, 5, 8).sum(axis=1)

    cons_diff = (
        abs(int(fit250_3_i.sum()) - int(fit50_3_i.sum()))
        + abs(int(ev250_3_i.sum()) - int(ev50_3_i.sum()))
        + abs(int(fit250_8_i.sum()) - int(fit50_8_i.sum()))
        + abs(int(ev250_8_i.sum()) - int(ev50_8_i.sum()))
    )
    if cons_diff != 0:
        raise RuntimeError(f"5-bin conservation failed for {animal}: diff={cons_diff}")

    regimes = {
        "sparse_50ms_M3": {
            "Y_fit": fit50_3_i.astype(np.float64),
            "Y_eval": ev50_3_i.astype(np.float64),
            "dt": DT_50MS,
            "T_fit": T_FIT_50MS,
            "T_eval": T_EVAL_50MS,
            "M": 3,
            "unit_ids": uids3,
            "tail_ks": TAILS_50MS,
            "fit_stats": empirical_summary(fit50_3_i, TAILS_50MS),
            "eval_stats": empirical_summary(ev50_3_i, TAILS_50MS),
        },
        "sparse_250ms_M3": {
            "Y_fit": fit250_3_i.astype(np.float64),
            "Y_eval": ev250_3_i.astype(np.float64),
            "dt": DT_250MS,
            "T_fit": T_FIT_250MS,
            "T_eval": T_EVAL_250MS,
            "M": 3,
            "unit_ids": uids3,
            "tail_ks": TAILS_250MS,
            "fit_stats": empirical_summary(fit250_3_i, TAILS_250MS),
            "eval_stats": empirical_summary(ev250_3_i, TAILS_250MS),
        },
        "pop_250ms_M8": {
            "Y_fit": fit250_8_i.astype(np.float64),
            "Y_eval": ev250_8_i.astype(np.float64),
            "dt": DT_250MS,
            "T_fit": T_FIT_250MS,
            "T_eval": T_EVAL_250MS,
            "M": 8,
            "unit_ids": uids8,
            "tail_ks": TAILS_250MS,
            "fit_stats": empirical_summary(fit250_8_i, TAILS_250MS),
            "eval_stats": empirical_summary(ev250_8_i, TAILS_250MS),
        },
    }
    return {
        "animal": animal,
        "lab": str(info["lab"]),
        "wheel_complete": bool(animal in WHEEL_COMPLETE_ANIMALS),
        "gcons_status": str(man["cohort_summary"][animal]["gcons_status"]),
        "ap_pass": True,
        "gap_s": float(gap_s),
        "conservation_diff": int(cons_diff),
        "fit_sha256": fit_sha,
        "eval_sha256": eval_sha,
        "fit_spikes_min_m8": int(fit_sums[cols8].min()),
        "regimes": regimes,
    }


def _nb_tail_probs(mu: float, r: float, tail_ks: tuple[int, ...]) -> tuple[float, list[float]]:
    if mu <= 0.0:
        return 1.0, [0.0 for _ in tail_ks]
    diff = math.log(mu) - math.log(r)
    log_p = -float(np.logaddexp(0.0, -diff))
    log_q = -float(np.logaddexp(0.0, diff))
    lp0 = r * log_q
    zero_p = 0.0 if lp0 < -745.0 else math.exp(lp0)
    kmax = max(tail_ks)
    cdf = 0.0
    pmf_dict: dict[int, float] = {}
    gr = float(gammaln(r))
    for y in range(kmax):
        lpy = float(gammaln(y + r)) - gr - float(gammaln(y + 1.0)) + r * log_q + y * log_p
        py = 0.0 if lpy < -745.0 else math.exp(lpy)
        cdf += py
        pmf_dict[y + 1] = cdf
    tails = [float(np.clip(1.0 - pmf_dict[k], 0.0, 1.0)) for k in tail_ks]
    return float(np.clip(zero_p, 0.0, 1.0)), tails


def _pois_tail_probs(mu: float, tail_ks: tuple[int, ...]) -> tuple[float, list[float]]:
    if mu <= 0.0:
        return 1.0, [0.0 for _ in tail_ks]
    if mu > 700.0:
        return 0.0, [1.0 for _ in tail_ks]
    zero_p = math.exp(-mu)
    log_mu = math.log(mu)
    kmax = max(tail_ks)
    cdf = 0.0
    cdf_at: dict[int, float] = {}
    for y in range(kmax):
        lpy = y * log_mu - mu - float(gammaln(y + 1.0))
        py = 0.0 if lpy < -745.0 else math.exp(lpy)
        cdf += py
        cdf_at[y + 1] = cdf
    tails = [float(np.clip(1.0 - cdf_at[k], 0.0, 1.0)) for k in tail_ks]
    return float(np.clip(zero_p, 0.0, 1.0)), tails


def fit_eval_h0_baselines(Y_fit: np.ndarray, Y_eval: np.ndarray, dt: float, tail_ks: tuple[int, ...]) -> dict[str, Any]:
    Yf = np.asarray(Y_fit, dtype=np.float64)
    Ye = np.asarray(Y_eval, dtype=np.float64)
    Tf, M = Yf.shape
    Te = Ye.shape[0]
    mu_fit = np.maximum(np.mean(Yf, axis=0), 1.0e-12)
    log_mu = np.log(mu_fit)

    # H0 Poisson
    pois_nll_fit = float(np.mean(mu_fit[None, :] - Yf * log_mu[None, :] + gammaln(Yf + 1.0)))
    pois_nll_eval = float(np.mean(mu_fit[None, :] - Ye * log_mu[None, :] + gammaln(Ye + 1.0)))
    pois_zero = []
    pois_tails: dict[str, list[float]] = {str(k): [] for k in tail_ks}
    for j in range(M):
        z0, ts = _pois_tail_probs(float(mu_fit[j]), tail_ks)
        pois_zero.append(z0)
        for k, tv in zip(tail_ks, ts):
            pois_tails[str(k)].append(tv)

    # H0 NB (exact per-neuron MLE with fixed mu_fit)
    r_hat = np.empty(M, dtype=np.float64)
    nb_fit_ll = 0.0
    nb_eval_ll = 0.0
    y_lf_f = gammaln(Yf + 1.0)
    y_lf_e = gammaln(Ye + 1.0)
    nb_zero = []
    nb_tails: dict[str, list[float]] = {str(k): [] for k in tail_ks}
    for j in range(M):
        yj = Yf[:, j]
        yej = Ye[:, j]
        mj = float(mu_fit[j])
        lmj = float(log_mu[j])
        sy = float(np.sum(yj))
        ylfj = float(np.sum(y_lf_f[:, j]))
        # Empirical MoM init clipped safely
        vj = float(np.var(yj))
        if vj > mj * 1.05:
            lr0 = math.log(float(np.clip((mj * mj) / (vj - mj), 0.1, 1.0e4)))
        else:
            lr0 = math.log(1.0e3)

        def nll_grad_j(x: np.ndarray) -> tuple[float, np.ndarray]:
            lr = float(x[0])
            rv = math.exp(lr)
            diff = lmj - lr
            p = float(expit(diff))
            q = 1.0 - p
            log_p = -float(np.logaddexp(0.0, -diff))
            log_q = -float(np.logaddexp(0.0, diff))
            ll = float(np.sum(gammaln(yj + rv))) - float(Tf) * float(gammaln(rv)) - ylfj + float(Tf) * rv * log_q + sy * log_p
            psi_part = float(np.sum(digamma(yj + rv))) - float(Tf) * float(digamma(rv))
            dl_dlogr = rv * (psi_part + float(Tf) * (log_q + p)) - sy * q
            return -ll, np.array([-dl_dlogr], dtype=np.float64)

        best_val = 1.0e300
        best_lr = lr0
        for init_lr in (lr0, math.log(1.0), math.log(1.0e4)):
            init_c = float(np.clip(init_lr, LOG_R_BOUNDS[0], LOG_R_BOUNDS[1]))
            res = minimize(nll_grad_j, np.array([init_c], dtype=np.float64), method="L-BFGS-B", jac=True,
                           bounds=[LOG_R_BOUNDS], options={"maxiter": 200, "ftol": 1.0e-14, "gtol": 1.0e-9})
            if float(res.fun) < best_val and math.isfinite(float(res.fun)):
                best_val = float(res.fun)
                best_lr = float(np.clip(res.x[0], LOG_R_BOUNDS[0], LOG_R_BOUNDS[1]))
        rj = math.exp(best_lr)
        r_hat[j] = rj
        nb_fit_ll += -best_val
        diff_e = lmj - best_lr
        log_pe = -float(np.logaddexp(0.0, -diff_e))
        log_qe = -float(np.logaddexp(0.0, diff_e))
        ll_ej = float(np.sum(gammaln(yej + rj))) - float(Te) * float(gammaln(rj)) - float(np.sum(y_lf_e[:, j])) + float(Te) * rj * log_qe + float(np.sum(yej)) * log_pe
        nb_eval_ll += ll_ej
        z0, ts = _nb_tail_probs(mj, rj, tail_ks)
        nb_zero.append(z0)
        for k, tv in zip(tail_ks, ts):
            nb_tails[str(k)].append(tv)

    nb_var = mu_fit + (mu_fit * mu_fit) / r_hat
    return {
        "dt": float(dt),
        "H0_Pois": {
            "mu": mu_fit.tolist(),
            "rate_hz": (mu_fit / dt).tolist(),
            "fit_nll": pois_nll_fit,
            "eval_nll": pois_nll_eval,
            "stat_mean": mu_fit.tolist(),
            "stat_var": mu_fit.tolist(),
            "stat_fano": [1.0] * M,
            "zero_rate": pois_zero,
            "tail_ge_k": pois_tails,
        },
        "H0_NB": {
            "mu": mu_fit.tolist(),
            "rate_hz": (mu_fit / dt).tolist(),
            "r": r_hat.tolist(),
            "n_r_at_hi": int(np.sum(r_hat >= R_HI_THRESH)),
            "fit_nll": float(-nb_fit_ll / float(Tf * M)),
            "eval_nll": float(-nb_eval_ll / float(Te * M)),
            "stat_mean": mu_fit.tolist(),
            "stat_var": nb_var.tolist(),
            "stat_fano": (nb_var / mu_fit).tolist(),
            "zero_rate": nb_zero,
            "tail_ge_k": nb_tails,
        },
    }
