"""MAGI-HG ETGI v2 D1-R Phase 1 common constants, truth anchors, and provenance.

D1-R isolates recovery mechanisms on d=1 Exp-Poisson while keeping all v1, P0,
and D1 artifacts strictly immutable and cryptographically pinned.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from experiments.magi_hg_round import etgi_v2_common as V
from experiments.magi_hg_round import etgi_v2_d1_common as D1

ROOT = D1.ROOT
DT = float(D1.C.DT)
LOGDT = math.log(DT)

DESIGN_DOC = "docs/MAGI_HG_ETGI_V2_D1R_DESIGN.zh-CN.md"
PLAN_DOC = "docs/MAGI_HG_ETGI_V2_D1R_EXPERIMENT_PLAN.zh-CN.md"
RESULTS_DOC = "docs/MAGI_HG_ETGI_V2_D1R_RESULTS.zh-CN.md"

OUTPUT_PATHS = {
    "protocol_path": "results/magi_hg/etgi_v2_d1r_protocol.json",
    "result_path": "results/magi_hg/etgi_v2_d1r_results.json",
    "validation_path": "results/magi_hg/etgi_v2_d1r_validation.json",
    "score_path": "results/magi_hg/etgi_v2_d1r_score.json",
}

PROTOCOL_PATH = ROOT / OUTPUT_PATHS["protocol_path"]
RESULT_PATH = ROOT / OUTPUT_PATHS["result_path"]
VALIDATION_PATH = ROOT / OUTPUT_PATHS["validation_path"]
SCORE_PATH = ROOT / OUTPUT_PATHS["score_path"]

SCHEMA_PROTOCOL = "magi_hg.etgi_v2.d1r.protocol.v1"
SCHEMA_RESULT = "magi_hg.etgi_v2.d1r.results.v1"
SCHEMA_VALIDATION = "magi_hg.etgi_v2.d1r.validation.v1"
SCHEMA_SCORE = "magi_hg.etgi_v2.d1r.score.v1"

STATUS_TEXT = (
    "ETGI v2 D1-R Phase 1 (d=1 Exp-Poisson 恢复机制隔离)；"
    "非正式 score；不 promotion；不运行 Phase 2 / P1 / P2"
)
SAME_MICE_CAVEAT = D1.SAME_MICE_CAVEAT
G_DEV_CAVEAT = D1.G_DEV_CAVEAT
BASELINE_COMMIT = str(D1.C.ETGI_BASELINE_COMMIT)

V1_PINNED_SHA = dict(D1.V1_PINNED_SHA)
P0_FROZEN_FILE_SHA = dict(D1.P0_FROZEN_FILE_SHA)
D1_FROZEN_FILE_SHA = {
    "results/magi_hg/etgi_v2_d1_protocol.json": "ce951e416e172b7478d863fc916a9ee4205c96ec6316df344c9d9ce714c13914",
    "results/magi_hg/etgi_v2_d1_synthetic.json": "088ed67733179bb0a0f1b8b0cf2de7341be9af31b1ea7e5ec10776ae45fccdf0",
    "results/magi_hg/etgi_v2_d1_validation.json": "07013d6bc30bb18627073fd8412a67b74ece229d5161adb9b90b56f38931839e",
    "results/magi_hg/etgi_v2_d1_score.json": "c6c103bbb5171d3cc1398a5b2e342a33768ebe3286ea06033ec96a727000d497",
}

# Frozen Phase 1 constants
RHO_MAX = 0.99
ALPHA_BOUNDS = (-4.0, 4.0)
LOG_SIGMA_Q_BOUNDS = (math.log(0.01), math.log(5.0))
LOG_SIGMA_V0_BOUNDS = (math.log(0.01), math.log(5.0))
MU0_BOUNDS = (-6.0, 6.0)
C_FREE_BOUNDS = (-10.0, 10.0)
C0_UNIT_BOUNDS = (0.05, 10.0)
B_BOUNDS = (-10.0, 10.0)
ETA_EXP_CAP = 500.0

# Pre-registered Mode error certificate thresholds (unified inner/outer/FD)
MODE_MAX_ITER = 150
MODE_NEWTON_DEC_ERR_TOL = 1.0e-20
MODE_STEP_INF_TOL = 1.0e-11
MODE_SCALED_GRAD_INF_TOL = 1.0e-12
MODE_ARMIJO_C1 = 1.0e-4
MODE_MAX_BACKTRACKS = 40

# Exact 1D grid reference settings
GRID_M_DEFAULT = 251
GRID_M_CONV = (161, 251, 401)
GRID_M_WIDENED = 401
GRID_ZMAX_UNIT = 10.0
GRID_ZMAX_CANON_MULT = 12.0
GRID_BOUNDARY_MASS_TOL = 1.0e-6
GRID_CONV_CELL_TOL = 1.0e-6
GH_LEGACY_ORDER = 128

# Optimizer settings (scipy L-BFGS-B)
OPT_MAXITER = 500
OPT_FTOL = 1.0e-14
OPT_GTOL = 1.0e-7

# Verification tolerances (R0)
R0_TORCH_GRAD_ATOL = 1.0e-7
R0_TORCH_GRAD_RTOL = 1.0e-7
R0_LAPLACE_FD_TOL = 1.0e-5
R0_GRID_FD_TOL = 1.0e-6
R0_MPMATH_DPS = 50
R0_MPMATH_MODE_TOL = 1.0e-10
R0_MPMATH_OBJ_TOL = 1.0e-12
R0_MC_DRAWS = 200000
R0_MC_REL_TOL = 0.05
R0_MC_ZSCORE_TOL = 4.5

# Reference recovery thresholds (aligned with D1 for cross-round comparison)
REC_MEAN_REL_TOL = 0.10
REC_VAR_REL_TOL = 0.25
REC_COV_FROB_TOL = 0.35
REC_NLL_GAP_TOL = 0.03
BOUND_EPS = 1.0e-5

# Experiment design
ANCHORS = ("hi_snr", "d1_sparse")
GAUGES = ("canonical_c0", "unit_pinf")
SEEDS = (200, 201, 202, 203, 204)
SMOKE_SEEDS = (200,)
BASE_T = 200
TEST_T = 200
BASE_M = 3
R4_N_LIST = (1, 10, 50)
S1_T_LIST = (1000, 5000)
S1_M_LIST = (8, 16)
LAGS = (1, 2, 4)

EXPECTED_COUNTS = {
    "R1": 2 * len(SEEDS),                # 10
    "R2": 2 * 2 * 2 * len(SEEDS),        # 40
    "R3": 2 * 2 * 3 * 2 * len(SEEDS),    # 120
    "R4": 2 * 3 * 2 * len(SEEDS),        # 60
    "S1_T": 2 * 2 * 2 * len(SEEDS),      # 40
    "S1_M": 2 * 2 * 2 * len(SEEDS),      # 40
}
EXPECTED_TOTAL_FITS = sum(EXPECTED_COUNTS.values())  # 310

GATE_ORDER = [
    "v1_preserve_ok",
    "p0_preserve_ok",
    "d1_preserve_ok",
    "protocol_ok",
    "complete_all_records",
    "r0_oracle_ok",
    "numeric_all_ok",
]

D1R_CONSTANTS: dict[str, Any] = {
    "DT": DT,
    "RHO_MAX": RHO_MAX,
    "ALPHA_BOUNDS": list(ALPHA_BOUNDS),
    "LOG_SIGMA_Q_BOUNDS": list(LOG_SIGMA_Q_BOUNDS),
    "LOG_SIGMA_V0_BOUNDS": list(LOG_SIGMA_V0_BOUNDS),
    "MU0_BOUNDS": list(MU0_BOUNDS),
    "C_FREE_BOUNDS": list(C_FREE_BOUNDS),
    "C0_UNIT_BOUNDS": list(C0_UNIT_BOUNDS),
    "B_BOUNDS": list(B_BOUNDS),
    "ETA_EXP_CAP": ETA_EXP_CAP,
    "MODE_MAX_ITER": MODE_MAX_ITER,
    "MODE_NEWTON_DEC_ERR_TOL": MODE_NEWTON_DEC_ERR_TOL,
    "MODE_STEP_INF_TOL": MODE_STEP_INF_TOL,
    "MODE_SCALED_GRAD_INF_TOL": MODE_SCALED_GRAD_INF_TOL,
    "MODE_ARMIJO_C1": MODE_ARMIJO_C1,
    "MODE_MAX_BACKTRACKS": MODE_MAX_BACKTRACKS,
    "GRID_M_DEFAULT": GRID_M_DEFAULT,
    "GRID_M_CONV": list(GRID_M_CONV),
    "GRID_M_WIDENED": GRID_M_WIDENED,
    "GRID_ZMAX_UNIT": GRID_ZMAX_UNIT,
    "GRID_ZMAX_CANON_MULT": GRID_ZMAX_CANON_MULT,
    "GRID_BOUNDARY_MASS_TOL": GRID_BOUNDARY_MASS_TOL,
    "GRID_CONV_CELL_TOL": GRID_CONV_CELL_TOL,
    "GH_LEGACY_ORDER": GH_LEGACY_ORDER,
    "OPT_MAXITER": OPT_MAXITER,
    "OPT_FTOL": OPT_FTOL,
    "OPT_GTOL": OPT_GTOL,
    "R0_TORCH_GRAD_ATOL": R0_TORCH_GRAD_ATOL,
    "R0_TORCH_GRAD_RTOL": R0_TORCH_GRAD_RTOL,
    "R0_LAPLACE_FD_TOL": R0_LAPLACE_FD_TOL,
    "R0_GRID_FD_TOL": R0_GRID_FD_TOL,
    "R0_MPMATH_DPS": R0_MPMATH_DPS,
    "R0_MPMATH_MODE_TOL": R0_MPMATH_MODE_TOL,
    "R0_MPMATH_OBJ_TOL": R0_MPMATH_OBJ_TOL,
    "R0_MC_DRAWS": R0_MC_DRAWS,
    "R0_MC_REL_TOL": R0_MC_REL_TOL,
    "R0_MC_ZSCORE_TOL": R0_MC_ZSCORE_TOL,
    "REC_MEAN_REL_TOL": REC_MEAN_REL_TOL,
    "REC_VAR_REL_TOL": REC_VAR_REL_TOL,
    "REC_COV_FROB_TOL": REC_COV_FROB_TOL,
    "REC_NLL_GAP_TOL": REC_NLL_GAP_TOL,
    "BOUND_EPS": BOUND_EPS,
    "ANCHORS": list(ANCHORS),
    "GAUGES": list(GAUGES),
    "SEEDS": list(SEEDS),
    "BASE_T": BASE_T,
    "TEST_T": TEST_T,
    "BASE_M": BASE_M,
    "R4_N_LIST": list(R4_N_LIST),
    "S1_T_LIST": list(S1_T_LIST),
    "S1_M_LIST": list(S1_M_LIST),
    "LAGS": list(LAGS),
    "EXPECTED_COUNTS": dict(EXPECTED_COUNTS),
    "EXPECTED_TOTAL_FITS": EXPECTED_TOTAL_FITS,
}

ANCHOR_SPECS_UNIT: dict[str, dict[str, Any]] = {
    "hi_snr": {
        "A": 0.80,
        "Q": 1.0 - 0.80 ** 2,
        "P_inf": 1.0,
        "mu0_nonstat": 0.70,
        "V0_nonstat": 0.40,
        "C_base": [0.75, -0.60, 0.50],
        "b_base": [2.00, 2.40, 2.15],
        "ext_c_range": (0.45, 0.80),
        "ext_b_range": (1.80, 2.60),
    },
    "d1_sparse": {
        "A": 0.50,
        "Q": 1.0 - 0.50 ** 2,
        "P_inf": 1.0,
        "mu0_nonstat": 0.60,
        "V0_nonstat": 0.45,
        "C_base": [0.60, 0.39, -0.36],
        "b_base": [-0.20, -0.80, 0.70],
        "ext_c_range": (0.30, 0.65),
        "ext_b_range": (-0.90, 0.80),
    },
}


def sha_file(path: Path | str) -> str:
    return V.sha_file(path)


def load_json(path: Path | str) -> Any:
    return V.load_json(path)


def write_json(path: Path | str, obj: Any) -> None:
    V.write_json(path, obj)


def all_finite_obj(obj: Any) -> bool:
    return bool(V.all_finite_obj(obj))


def protocol_body_sha256(proto: dict) -> str:
    return V.protocol_body_sha256(proto)


def d1r_seed(*parts: Any) -> int:
    payload = "ETGI_V2_D1R|" + "|".join(str(p) for p in parts)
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
    }


def build_anchor_truth(
    anchor: str,
    M: int = BASE_M,
    gauge: str = "unit_pinf",
    stationary_init: bool = True,
) -> dict[str, Any]:
    """Build strictly nested Exp-Poisson 1D truth params in requested gauge."""
    if anchor not in ANCHOR_SPECS_UNIT:
        raise ValueError(f"unknown anchor: {anchor}")
    if gauge not in GAUGES:
        raise ValueError(f"unknown gauge: {gauge}")
    if M < BASE_M:
        raise ValueError(f"M must be >= {BASE_M}, got {M}")
    spec = ANCHOR_SPECS_UNIT[anchor]
    C_unit = list(spec["C_base"])
    b_vec = list(spec["b_base"])
    if M > BASE_M:
        rng = np.random.default_rng(d1r_seed("truth_ext", anchor))
        c_lo, c_hi = spec["ext_c_range"]
        b_lo, b_hi = spec["ext_b_range"]
        for j in range(BASE_M, M):
            sign = 1.0 if (j % 2 == 0) else -1.0
            C_unit.append(float(sign * rng.uniform(c_lo, c_hi)))
            b_vec.append(float(rng.uniform(b_lo, b_hi)))
    C_u = np.asarray(C_unit, dtype=np.float64)
    b = np.asarray(b_vec, dtype=np.float64)
    A = float(spec["A"])
    Q_u = float(spec["Q"])
    if stationary_init:
        mu0_u = 0.0
        V0_u = 1.0
    else:
        mu0_u = float(spec["mu0_nonstat"])
        V0_u = float(spec["V0_nonstat"])

    if gauge == "unit_pinf":
        return {
            "A": A,
            "Q": Q_u,
            "mu0": mu0_u,
            "V0": V0_u,
            "C": C_u,
            "b": b,
            "gauge": "unit_pinf",
            "anchor": anchor,
            "stationary_init": bool(stationary_init),
        }
    c0 = float(C_u[0])
    # Exact observational equivalence: z_canon = c0 * z_unit
    return {
        "A": A,
        "Q": Q_u * c0 * c0,
        "mu0": mu0_u * c0,
        "V0": V0_u * c0 * c0,
        "C": C_u / c0,
        "b": b,
        "gauge": "canonical_c0",
        "anchor": anchor,
        "stationary_init": bool(stationary_init),
    }


def convert_params_to_unit_pinf(params: dict[str, Any]) -> dict[str, Any]:
    """Convert any stable d=1 params into unit stationary variance gauge.

    Sign is aligned so that C[0] > 0 (matching truth anchors).
    """
    A = float(params["A"])
    Q = float(params["Q"])
    mu0 = float(params["mu0"])
    V0 = float(params["V0"])
    C = np.asarray(params["C"], dtype=np.float64).copy()
    b = np.asarray(params["b"], dtype=np.float64).copy()
    p_inf = Q / max(1.0 - A * A, 1.0e-15)
    s = math.sqrt(max(p_inf, 1.0e-30))
    sign = -1.0 if C[0] < 0.0 else 1.0
    return {
        "A": A,
        "Q": 1.0 - A * A,
        "mu0": (mu0 / s) * sign,
        "V0": V0 / max(p_inf, 1.0e-30),
        "C": C * s * sign,
        "b": b,
    }


def simulate_exp_poisson_1d(
    truth_unit: dict[str, Any],
    N: int,
    T: int,
    seed_key: tuple[Any, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate (Z, Y) with shapes (N, T) and (N, T, M) from unit_pinf truth."""
    rng = np.random.default_rng(d1r_seed(*seed_key))
    A = float(truth_unit["A"])
    sd_q = math.sqrt(float(truth_unit["Q"]))
    mu0 = float(truth_unit["mu0"])
    sd_v0 = math.sqrt(float(truth_unit["V0"]))
    C = np.asarray(truth_unit["C"], dtype=np.float64)
    b = np.asarray(truth_unit["b"], dtype=np.float64)
    M = C.shape[0]
    Z = np.empty((N, T), dtype=np.float64)
    Z[:, 0] = rng.normal(mu0, sd_v0, size=N)
    if T > 1:
        eps = rng.normal(0.0, sd_q, size=(N, T - 1))
        for t in range(1, T):
            Z[:, t] = A * Z[:, t - 1] + eps[:, t - 1]
    eta = Z[:, :, None] * C[None, None, :] + b[None, None, :]
    lam = DT * np.exp(np.minimum(eta, ETA_EXP_CAP))
    Y = rng.poisson(lam).astype(np.float64)
    assert Y.shape == (N, T, M)
    return Z, Y


def alpha_from_A(A: float) -> float:
    x = max(min(float(A) / RHO_MAX, 1.0 - 1.0e-12), -1.0 + 1.0e-12)
    return math.atanh(x)


def A_from_alpha(alpha: float) -> float:
    return RHO_MAX * math.tanh(float(alpha))


def dA_dalpha(alpha: float) -> float:
    t = math.tanh(float(alpha))
    return RHO_MAX * (1.0 - t * t)


def make_fit_flags(mode: str) -> dict[str, bool]:
    if mode == "emission_only":
        return {"A": False, "Q": False, "V0": False, "mu0": False, "C": True, "b": True}
    if mode == "stationary_dyn":
        return {"A": True, "Q": True, "V0": False, "mu0": False, "C": True, "b": True}
    if mode == "free_init_dyn":
        return {"A": True, "Q": True, "V0": True, "mu0": True, "C": True, "b": True}
    raise ValueError(f"unknown fit mode: {mode}")


def param_rel_error(fit_u: dict[str, Any], truth_u: dict[str, Any], include_init: bool = False) -> dict[str, float]:
    """Compare fitted and true params in canonical unit_pinf coordinates."""
    err_A = abs(float(fit_u["A"]) - float(truth_u["A"]))
    err_Q = abs(float(fit_u["Q"]) - float(truth_u["Q"])) / max(abs(float(truth_u["Q"])), 1.0e-12)
    cf = np.asarray(fit_u["C"], dtype=np.float64)
    ct = np.asarray(truth_u["C"], dtype=np.float64)
    bf = np.asarray(fit_u["b"], dtype=np.float64)
    bt = np.asarray(truth_u["b"], dtype=np.float64)
    err_C = float(np.linalg.norm(cf - ct) / max(float(np.linalg.norm(ct)), 1.0e-12))
    err_b = float(np.linalg.norm(bf - bt) / max(float(np.linalg.norm(bt)), 1.0e-12))
    parts = [err_A, err_Q, err_C, err_b]
    out = {
        "A_abs": float(err_A),
        "Q_rel": float(err_Q),
        "C_rel": float(err_C),
        "b_rel": float(err_b),
    }
    if include_init:
        err_mu0 = abs(float(fit_u["mu0"]) - float(truth_u["mu0"]))
        err_V0 = abs(float(fit_u["V0"]) - float(truth_u["V0"])) / max(abs(float(truth_u["V0"])), 1.0e-12)
        out["mu0_abs"] = float(err_mu0)
        out["V0_rel"] = float(err_V0)
        parts.extend([err_mu0, err_V0])
    out["max_combined"] = float(max(parts))
    out["l2_combined"] = float(math.sqrt(sum(p * p for p in parts)))
    return out


def _verify_sha_map(expected: dict[str, str], label: str) -> tuple[bool, dict[str, str], list[str]]:
    actual: dict[str, str] = {}
    errors: list[str] = []
    for rel, exp in expected.items():
        path = ROOT / rel
        if not path.is_file():
            errors.append(f"{label}_missing:{rel}")
            continue
        got = sha_file(path)
        actual[rel] = got
        if got != exp:
            errors.append(f"{label}_sha_mismatch:{rel}")
    return len(errors) == 0, actual, errors


def check_prerequisites() -> dict[str, Any]:
    """Verify v1, P0, and D1 frozen artifacts are byte-identical and preserved."""
    v1_ok, v1_actual, v1_err = _verify_sha_map(V1_PINNED_SHA, "v1")
    p0_ok, p0_actual, p0_err = _verify_sha_map(P0_FROZEN_FILE_SHA, "p0")
    d1_ok, d1_actual, d1_err = _verify_sha_map(D1_FROZEN_FILE_SHA, "d1")
    errors = v1_err + p0_err + d1_err
    d1_score_ok = False
    d1_val_ok = False
    if d1_ok:
        d1_score = load_json(ROOT / "results/magi_hg/etgi_v2_d1_score.json")
        d1_val = load_json(ROOT / "results/magi_hg/etgi_v2_d1_validation.json")
        d1_score_ok = bool(
            d1_score.get("gate_pass") is False
            and d1_score.get("scored") is False
            and d1_score.get("promotion") == "none"
            and d1_score.get("v1_preserved_failed") is True
            and d1_score.get("all_finite") is True
        )
        d1_val_ok = bool(
            d1_val.get("all_checks_pass") is True
            and d1_val.get("all_finite") is True
        )
        if not d1_score_ok:
            errors.append("d1_score_state_unexpected")
        if not d1_val_ok:
            errors.append("d1_validation_state_unexpected")
    return {
        "ok": bool(v1_ok and p0_ok and d1_ok and d1_score_ok and d1_val_ok and not errors),
        "checks": {
            "v1_preserve_ok": bool(v1_ok),
            "p0_preserve_ok": bool(p0_ok),
            "d1_preserve_ok": bool(d1_ok and d1_score_ok and d1_val_ok),
            "d1_score_preserved_failed": bool(d1_score_ok),
            "d1_validation_ok": bool(d1_val_ok),
        },
        "v1_pinned_sha256": v1_actual,
        "p0_frozen_file_sha256": p0_actual,
        "d1_frozen_file_sha256": d1_actual,
        "errors": errors,
    }


def check_protocol() -> dict[str, Any]:
    errors: list[str] = []
    if not PROTOCOL_PATH.is_file():
        return {"ok": False, "errors": ["missing_d1r_protocol"]}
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
        "constants_ok": proto.get("constants") == D1R_CONSTANTS,
        "gate_order_ok": proto.get("gate_order") == GATE_ORDER,
        "outputs_ok": proto.get("outputs") == OUTPUT_PATHS,
        "v1_pin_map_ok": proto.get("v1_pinned_sha256") == V1_PINNED_SHA,
        "p0_pin_map_ok": proto.get("p0_frozen_file_sha256") == P0_FROZEN_FILE_SHA,
        "d1_pin_map_ok": proto.get("d1_frozen_file_sha256") == D1_FROZEN_FILE_SHA,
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
        raise RuntimeError(f"D1-R protocol verification failed: {pctx['errors']}")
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
    }
    hdr.update(governance_flags())
    return hdr


def json_native(obj: Any) -> Any:
    return V.json_native(obj)


def sanitize_finite(obj: Any) -> Any:
    """Convert non-finite float values to None recursively for strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.generic):
        return sanitize_finite(obj.item())
    if isinstance(obj, np.ndarray):
        return sanitize_finite(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_finite(v) for v in obj]
    return obj
