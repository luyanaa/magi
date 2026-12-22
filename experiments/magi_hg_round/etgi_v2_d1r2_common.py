"""MAGI-HG ETGI v2 D1-R Phase 2 common constants, anchors, and 4-layer SHA pins.

Preserves v1 (11), P0 (15), D1 (4), and D1-R Phase 1 (4) strictly read-only.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit

from experiments.magi_hg_round import etgi_v2_common as V
from experiments.magi_hg_round import etgi_v2_d1r_common as P1

ROOT = P1.ROOT
DT = float(P1.DT)
LOGDT = math.log(DT)

DESIGN_DOC = "docs/MAGI_HG_ETGI_V2_D1R2_DESIGN.zh-CN.md"
PLAN_DOC = "docs/MAGI_HG_ETGI_V2_D1R2_EXPERIMENT_PLAN.zh-CN.md"
RESULTS_DOC = "docs/MAGI_HG_ETGI_V2_D1R2_RESULTS.zh-CN.md"

OUTPUT_PATHS = {
    "protocol_path": "results/magi_hg/etgi_v2_d1r2_protocol.json",
    "result_path": "results/magi_hg/etgi_v2_d1r2_results.json",
    "validation_path": "results/magi_hg/etgi_v2_d1r2_validation.json",
    "score_path": "results/magi_hg/etgi_v2_d1r2_score.json",
}

PROTOCOL_PATH = ROOT / OUTPUT_PATHS["protocol_path"]
RESULT_PATH = ROOT / OUTPUT_PATHS["result_path"]
VALIDATION_PATH = ROOT / OUTPUT_PATHS["validation_path"]
SCORE_PATH = ROOT / OUTPUT_PATHS["score_path"]

SCHEMA_PROTOCOL = "magi_hg.etgi_v2.d1r2.protocol.v1"
SCHEMA_RESULT = "magi_hg.etgi_v2.d1r2.results.v1"
SCHEMA_VALIDATION = "magi_hg.etgi_v2.d1r2.validation.v1"
SCHEMA_SCORE = "magi_hg.etgi_v2.d1r2.score.v1"

STATUS_TEXT = (
    "ETGI v2 D1-R Phase 2 (Laplace-2/IS, Exp-NB, d=2 Exp-Poisson, R5 非对数凹 NB 审计)；"
    "非正式 score；不 promotion；不运行 P1 / P2"
)
SAME_MICE_CAVEAT = P1.SAME_MICE_CAVEAT
G_DEV_CAVEAT = P1.G_DEV_CAVEAT
BASELINE_COMMIT = P1.BASELINE_COMMIT

V1_PINNED_SHA = dict(P1.V1_PINNED_SHA)
P0_FROZEN_FILE_SHA = dict(P1.P0_FROZEN_FILE_SHA)
D1_FROZEN_FILE_SHA = dict(P1.D1_FROZEN_FILE_SHA)
D1R_PHASE1_FROZEN_FILE_SHA = {
    "results/magi_hg/etgi_v2_d1r_protocol.json": "9b3c013dce1e9524024d2dc1920f637efd7b0fb582786f3d916cf4a03e7ba7c2",
    "results/magi_hg/etgi_v2_d1r_results.json": "47b58ea7e97b5d7a923f6f1becb0ae927385266d8ec6ebda6c35af69bfbc3311",
    "results/magi_hg/etgi_v2_d1r_validation.json": "42a4496dd489d0f4365408c259192cb5a6598d69822a2ce8537cf3067aaf90e3",
    "results/magi_hg/etgi_v2_d1r_score.json": "3788fd303948662dae59686d6ae9ef0dba9a0a7b34c384851274b665611e08ff",
}

# Frozen Phase 2 constants
RHO_MAX = 0.99
ALPHA_BOUNDS = (-4.0, 4.0)
LOG_SIGMA_Q_BOUNDS = (math.log(0.01), math.log(5.0))
LOG_SIGMA_V0_BOUNDS = (math.log(0.01), math.log(5.0))
MU0_BOUNDS = (-6.0, 6.0)
C_FREE_BOUNDS = (-10.0, 10.0)
C0_UNIT_BOUNDS = (0.05, 10.0)
B_BOUNDS = (-10.0, 10.0)
LOG_R_BOUNDS = (math.log(0.05), math.log(1.0e5))
LOG_GAIN_BOUNDS = (math.log(0.05), math.log(64.0))
TAU_BOUNDS = (-4.0, 6.0)
EXP_LINEAR_SMOOTH_WIDTH = float(V.EXP_LINEAR_SMOOTH_WIDTH)
ETA_EXP_CAP = 500.0

MODE_MAX_ITER = 150
MODE_NEWTON_DEC_ERR_TOL = 1.0e-20
MODE_STEP_INF_TOL = 1.0e-11
MODE_SCALED_GRAD_INF_TOL = 1.0e-12
MODE_ARMIJO_C1 = 1.0e-4
MODE_MAX_BACKTRACKS = 40

GRID_M_DEFAULT = 251
GRID_M_CONV = (161, 251, 401)
GRID_M_WIDENED = 401
GRID_ZMAX_UNIT = 10.0
GRID_BOUNDARY_MASS_TOL = 1.0e-6
GRID_CONV_CELL_TOL = 1.0e-6
GH_LEGACY_ORDER = 128

K_IS = 512
SMC_PARTICLES = 1024
LAP2_ABS_CORR_CAP = 1.0e4

OPT_MAXITER = 400
OPT_FTOL = 1.0e-13
OPT_GTOL = 1.0e-6

R0_TORCH_GRAD_ATOL = 1.0e-7
R0_TORCH_GRAD_RTOL = 1.0e-7
R0_LAPLACE_FD_TOL = 1.0e-5
R0_GRID_FD_TOL = 1.0e-6
R0_LAP2_DENSE_TOL = 1.0e-12
R0_MC_DRAWS = 200000
R0_MC_REL_TOL = 0.05
R0_MC_ZSCORE_TOL = 4.5

REC_MEAN_REL_TOL = 0.10
REC_VAR_REL_TOL = 0.25
REC_COV_FROB_TOL = 0.35
REC_NLL_GAP_TOL = 0.03
BOUND_EPS = 1.0e-5

ANCHORS = ("hi_snr", "d1_sparse")
SEEDS = (300, 301, 302, 303, 304)
SMOKE_SEEDS = (300,)
BASE_T = 200
TEST_T = 200
LAGS = (1, 2, 4)

NB_R_BASE = [2.0, 4.0, 8.0]
R5_LINKS = ("softplus_nb", "gain_softplus_nb", "exp_linear_nb")
R5_GAIN_TRUE = 2.0
R5_TAU_TRUE = 1.0

EXPECTED_COUNTS = {
    "P2_A": 130,
    "P2_B": 120,
    "P2_C": 50,
    "P2_D": 180,
}
EXPECTED_TOTAL_FITS = sum(EXPECTED_COUNTS.values())  # 480

GATE_ORDER = [
    "v1_preserve_ok",
    "p0_preserve_ok",
    "d1_preserve_ok",
    "d1r1_preserve_ok",
    "protocol_ok",
    "complete_all_records",
    "r0_oracle_ok",
    "concave_numeric_all_ok",
]

D1R2_CONSTANTS: dict[str, Any] = {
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
    "GRID_M_DEFAULT": GRID_M_DEFAULT,
    "GRID_M_CONV": list(GRID_M_CONV),
    "GRID_M_WIDENED": GRID_M_WIDENED,
    "GRID_ZMAX_UNIT": GRID_ZMAX_UNIT,
    "GRID_BOUNDARY_MASS_TOL": GRID_BOUNDARY_MASS_TOL,
    "GRID_CONV_CELL_TOL": GRID_CONV_CELL_TOL,
    "K_IS": K_IS,
    "SMC_PARTICLES": SMC_PARTICLES,
    "LAP2_ABS_CORR_CAP": LAP2_ABS_CORR_CAP,
    "OPT_MAXITER": OPT_MAXITER,
    "OPT_FTOL": OPT_FTOL,
    "OPT_GTOL": OPT_GTOL,
    "R0_TORCH_GRAD_ATOL": R0_TORCH_GRAD_ATOL,
    "R0_LAPLACE_FD_TOL": R0_LAPLACE_FD_TOL,
    "R0_GRID_FD_TOL": R0_GRID_FD_TOL,
    "R0_LAP2_DENSE_TOL": R0_LAP2_DENSE_TOL,
    "R0_MC_DRAWS": R0_MC_DRAWS,
    "R0_MC_REL_TOL": R0_MC_REL_TOL,
    "R0_MC_ZSCORE_TOL": R0_MC_ZSCORE_TOL,
    "ANCHORS": list(ANCHORS),
    "SEEDS": list(SEEDS),
    "BASE_T": BASE_T,
    "TEST_T": TEST_T,
    "LAGS": list(LAGS),
    "NB_R_BASE": list(NB_R_BASE),
    "R5_LINKS": list(R5_LINKS),
    "R5_GAIN_TRUE": R5_GAIN_TRUE,
    "R5_TAU_TRUE": R5_TAU_TRUE,
    "EXPECTED_COUNTS": dict(EXPECTED_COUNTS),
    "EXPECTED_TOTAL_FITS": EXPECTED_TOTAL_FITS,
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


def d1r2_seed(*parts: Any) -> int:
    payload = "ETGI_V2_D1R2|" + "|".join(str(p) for p in parts)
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
    }


def sanitize_finite(obj: Any) -> Any:
    return P1.sanitize_finite(obj)


# ---------------------------------------------------------------------------
# Truth builders & simulators
# ---------------------------------------------------------------------------

def build_nb_r(M: int, anchor: str) -> np.ndarray:
    rs = list(NB_R_BASE)
    if M > 3:
        rng = np.random.default_rng(d1r2_seed("nb_r_ext", anchor))
        for _ in range(3, M):
            rs.append(float(rng.uniform(2.0, 8.0)))
    return np.asarray(rs[:M], dtype=np.float64)


def build_1d_truth(anchor: str, M: int = 3, family: str = "poisson", stationary_init: bool = True) -> dict[str, Any]:
    t = P1.build_anchor_truth(anchor, M=M, gauge="unit_pinf", stationary_init=stationary_init)
    t["family"] = family
    t["link"] = "exp"
    if family == "nb":
        t["r"] = build_nb_r(M, anchor)
    else:
        t["r"] = None
    return t


def build_2d_truth(anchor: str, M: int = 3) -> dict[str, Any]:
    """Strictly contractive d=2 Exp-Poisson truth in canonical_c0 gauge (C[:2,:2]=I_2)."""
    if anchor == "hi_snr":
        A = np.array([[0.75, 0.18], [-0.15, 0.65]], dtype=np.float64)
        Q = np.array([[0.22, 0.04], [0.04, 0.20]], dtype=np.float64)
        c_row2 = np.array([-0.65, 0.55], dtype=np.float64)
        b_base = [2.00, 2.30, 2.10]
        ext_b = (1.80, 2.50)
    elif anchor == "d1_sparse":
        A = np.array([[0.50, 0.12], [-0.10, 0.40]], dtype=np.float64)
        Q = np.array([[0.20, 0.03], [0.03, 0.18]], dtype=np.float64)
        c_row2 = np.array([-0.60, 0.50], dtype=np.float64)
        b_base = [-0.20, -0.70, 0.60]
        ext_b = (-0.90, 0.80)
    else:
        raise ValueError(f"unknown anchor: {anchor}")
    C_rows = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), c_row2]
    b_vals = list(b_base)
    if M > 3:
        rng = np.random.default_rng(d1r2_seed("truth2d_ext", anchor))
        for j in range(3, M):
            vec = rng.uniform(-0.80, 0.80, size=2)
            # avoid tiny loadings
            if np.linalg.norm(vec) < 0.35:
                vec = vec * (0.55 / max(float(np.linalg.norm(vec)), 1.0e-6))
            C_rows.append(vec)
            b_vals.append(float(rng.uniform(ext_b[0], ext_b[1])))
    C = np.asarray(C_rows[:M], dtype=np.float64)
    b = np.asarray(b_vals[:M], dtype=np.float64)
    from scipy.linalg import solve_discrete_lyapunov
    P_inf = solve_discrete_lyapunov(A, Q)
    P_inf = 0.5 * (P_inf + P_inf.T)
    return {
        "A": A, "Q": Q, "mu0": np.zeros(2, dtype=np.float64), "V0": P_inf,
        "C": C, "b": b, "anchor": anchor, "d": 2, "M": M,
    }


def smooth_exp_linear_eval(x: np.ndarray, tau: float, width: float = EXP_LINEAR_SMOOTH_WIDTH):
    """Smooth C^2 exp_linear matching etgi_v2_laplace.py (g, logg, l1, l2)."""
    x = np.asarray(x, dtype=np.float64)
    t = float(tau)
    w = float(width)
    u = (x - t) / w
    # Stable sigmoid s = expit(u)
    s = expit(u)
    ds = (s * (1.0 - s)) / w
    # phi(u) = w * log(1 + exp(u)) so transition smoothly turns x<=t linear-exp blend
    soft_pos = w * np.logaddexp(0.0, u)
    # Match exact v2 design: log g(x) = t + (x - t) - soft_pos(x - t) + log1p(soft_pos(x - t))
    # Check limits: x << t -> soft_pos -> 0 -> log g = x; x >> t -> soft_pos -> x-t -> log g = t + log(1 + x - t)!
    d1_sp = s
    d2_sp = ds
    den = 1.0 + soft_pos
    logg = t + (x - t) - soft_pos + np.log(den)
    g = np.exp(np.minimum(logg, ETA_EXP_CAP))
    inv_den = 1.0 / den
    l1 = 1.0 - d1_sp + d1_sp * inv_den
    l2 = -d2_sp + d2_sp * inv_den - (d1_sp * inv_den) ** 2
    return g, logg, l1, l2


def link_eval_r5(x: np.ndarray, link_name: str, gain: float = 1.0, tau: float = R5_TAU_TRUE):
    """Return (g, logg, l1, l2) for R5 non-log-concave NB links."""
    x = np.asarray(x, dtype=np.float64)
    if link_name == "softplus_nb":
        g = np.logaddexp(0.0, x)
        logg = np.where(x > 30.0, np.log(np.maximum(x, 1.0e-300)), np.where(x < -30.0, x, np.log(np.maximum(g, 1.0e-300))))
        s = expit(x)
        gs = np.maximum(g, 1.0e-300)
        l1 = s / gs
        l2 = (s * (1.0 - s)) / gs - l1 * l1
        return g, logg, l1, l2
    if link_name == "gain_softplus_nb":
        g0, logg0, l1, l2 = link_eval_r5(x, "softplus_nb", gain=1.0, tau=tau)
        gg = float(gain) * g0
        return gg, math.log(float(gain)) + logg0, l1, l2
    if link_name == "exp_linear_nb":
        return smooth_exp_linear_eval(x, tau=tau, width=EXP_LINEAR_SMOOTH_WIDTH)
    raise ValueError(f"unknown R5 link: {link_name}")


def build_r5_truth(link_name: str, anchor: str, M: int = 3) -> dict[str, Any]:
    """d=1 non-log-concave NB truth tuned so hi_snr~2-4 and d1_sparse~0.2-0.5 counts/bin."""
    base = P1.build_anchor_truth(anchor, M=M, gauge="unit_pinf", stationary_init=True)
    if anchor == "hi_snr":
        if link_name == "softplus_nb":
            b = np.array([11.0, 13.5, 10.5], dtype=np.float64)
            C = np.array([1.2, -1.1, 1.0], dtype=np.float64)
        elif link_name == "gain_softplus_nb":
            b = np.array([5.5, 7.0, 5.2], dtype=np.float64)
            C = np.array([1.2, -1.1, 1.0], dtype=np.float64)
        elif link_name == "exp_linear_nb":
            b = np.array([4.0, 5.2, 3.8], dtype=np.float64)
            C = np.array([1.2, -1.0, 0.9], dtype=np.float64)
        else:
            raise ValueError(link_name)
    else:
        if link_name == "softplus_nb":
            b = np.array([0.8, -0.3, 1.8], dtype=np.float64)
            C = np.array([1.0, 0.7, -0.8], dtype=np.float64)
        elif link_name == "gain_softplus_nb":
            b = np.array([-0.2, -1.1, 0.9], dtype=np.float64)
            C = np.array([1.0, 0.7, -0.8], dtype=np.float64)
        elif link_name == "exp_linear_nb":
            b = np.array([-0.1, -0.8, 0.9], dtype=np.float64)
            C = np.array([1.0, 0.7, -0.8], dtype=np.float64)
        else:
            raise ValueError(link_name)
    return {
        "A": float(base["A"]),
        "Q": float(base["Q"]),
        "mu0": 0.0,
        "V0": 1.0,
        "C": C[:M],
        "b": b[:M],
        "r": build_nb_r(M, anchor),
        "gain": (float(R5_GAIN_TRUE) if link_name == "gain_softplus_nb" else 1.0),
        "tau": (float(R5_TAU_TRUE) if link_name == "exp_linear_nb" else 0.0),
        "link_name": link_name,
        "anchor": anchor,
    }


def simulate_1d_nb(truth: dict[str, Any], N: int, T: int, seed_key: tuple[Any, ...], link_name: str = "exp") -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(d1r2_seed(*seed_key))
    A = float(truth["A"])
    sd_q = math.sqrt(float(truth["Q"]))
    mu0 = float(truth["mu0"])
    sd_v0 = math.sqrt(float(truth["V0"]))
    C = np.asarray(truth["C"], dtype=np.float64)
    b = np.asarray(truth["b"], dtype=np.float64)
    r = np.asarray(truth["r"], dtype=np.float64)
    Z = np.empty((N, T), dtype=np.float64)
    Z[:, 0] = rng.normal(mu0, sd_v0, size=N)
    if T > 1:
        eps = rng.normal(0.0, sd_q, size=(N, T - 1))
        for t in range(1, T):
            Z[:, t] = A * Z[:, t - 1] + eps[:, t - 1]
    eta = Z[:, :, None] * C[None, None, :] + b[None, None, :]
    if link_name == "exp":
        lam = DT * np.exp(np.minimum(eta, ETA_EXP_CAP))
    else:
        g, _, _, _ = link_eval_r5(eta, link_name, gain=float(truth.get("gain", 1.0)), tau=float(truth.get("tau", R5_TAU_TRUE)))
        lam = DT * g
    # NB(mean=lam, disp=r): Gamma(shape=r, scale=lam/r) -> Poisson
    gamma_lam = rng.gamma(shape=r[None, None, :], scale=np.maximum(lam, 1.0e-300) / r[None, None, :])
    Y = rng.poisson(gamma_lam).astype(np.float64)
    return Z, Y


def simulate_2d_poisson(truth: dict[str, Any], N: int, T: int, seed_key: tuple[Any, ...]) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(d1r2_seed(*seed_key))
    A = np.asarray(truth["A"], dtype=np.float64)
    Q = np.asarray(truth["Q"], dtype=np.float64)
    V0 = np.asarray(truth["V0"], dtype=np.float64)
    mu0 = np.asarray(truth["mu0"], dtype=np.float64)
    C = np.asarray(truth["C"], dtype=np.float64)
    b = np.asarray(truth["b"], dtype=np.float64)
    Lq = np.linalg.cholesky(Q)
    Lv0 = np.linalg.cholesky(V0)
    Z = np.empty((N, T, 2), dtype=np.float64)
    Z[:, 0, :] = mu0[None, :] + rng.standard_normal((N, 2)) @ Lv0.T
    if T > 1:
        eps = rng.standard_normal((N, T - 1, 2)) @ Lq.T
        for t in range(1, T):
            Z[:, t, :] = Z[:, t - 1, :] @ A.T + eps[:, t - 1, :]
    eta = Z @ C.T + b[None, None, :]
    lam = DT * np.exp(np.minimum(eta, ETA_EXP_CAP))
    Y = rng.poisson(lam).astype(np.float64)
    return Z, Y


# ---------------------------------------------------------------------------
# 4-layer SHA verification & protocol helpers
# ---------------------------------------------------------------------------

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
    v1_ok, v1_a, v1_e = _verify_sha_map(V1_PINNED_SHA, "v1")
    p0_ok, p0_a, p0_e = _verify_sha_map(P0_FROZEN_FILE_SHA, "p0")
    d1_ok, d1_a, d1_e = _verify_sha_map(D1_FROZEN_FILE_SHA, "d1")
    r1_ok, r1_a, r1_e = _verify_sha_map(D1R_PHASE1_FROZEN_FILE_SHA, "d1r1")
    errors = v1_e + p0_e + d1_e + r1_e
    return {
        "ok": bool(v1_ok and p0_ok and d1_ok and r1_ok and not errors),
        "checks": {
            "v1_preserve_ok": bool(v1_ok),
            "p0_preserve_ok": bool(p0_ok),
            "d1_preserve_ok": bool(d1_ok),
            "d1r1_preserve_ok": bool(r1_ok),
        },
        "v1_pinned_sha256": v1_a,
        "p0_frozen_file_sha256": p0_a,
        "d1_frozen_file_sha256": d1_a,
        "d1r1_frozen_file_sha256": r1_a,
        "errors": errors,
    }


def check_protocol() -> dict[str, Any]:
    errors: list[str] = []
    if not PROTOCOL_PATH.is_file():
        return {"ok": False, "errors": ["missing_d1r2_protocol"]}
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
        "constants_ok": proto.get("constants") == D1R2_CONSTANTS,
        "gate_order_ok": proto.get("gate_order") == GATE_ORDER,
        "outputs_ok": proto.get("outputs") == OUTPUT_PATHS,
        "v1_pin_map_ok": proto.get("v1_pinned_sha256") == V1_PINNED_SHA,
        "p0_pin_map_ok": proto.get("p0_frozen_file_sha256") == P0_FROZEN_FILE_SHA,
        "d1_pin_map_ok": proto.get("d1_frozen_file_sha256") == D1_FROZEN_FILE_SHA,
        "d1r1_pin_map_ok": proto.get("d1r1_frozen_file_sha256") == D1R_PHASE1_FROZEN_FILE_SHA,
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
        raise RuntimeError(f"D1-R Phase 2 protocol verification failed: {pctx['errors']}")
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
    }
    hdr.update(governance_flags())
    return hdr
