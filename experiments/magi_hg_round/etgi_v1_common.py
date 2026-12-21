"""MAGI-HG ETGI v1 common utilities.

New, self-contained layer for the Emission Transfer Geometry Identification
experiment.  Only data loading, filter reconstruction, frozen bridge helpers and
atomic JSON writing are reused from nrc_bridge_common; legacy AMEI/P0 metric or
fitting functions are not used as correctness references.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np


from scipy.special import (
    betainc,
    digamma,
    expit,
    gammainc,
    gammaincc,
    gammaln,
    logsumexp,
    ndtr,
    roots_hermitenorm,
)

from experiments.magi_hg_round import amei_v1_common as A
from experiments.magi_hg_round import nrc_bridge_common as B

ROOT = B.ROOT
DT = float(B.DT)
LOGDT = math.log(DT)
K_DIM = int(B.K_DIM)
N_OBS = int(B.N_OBS)
T_FIT = int(B.T_FIT)
TOTAL_BINS = int(B.TOTAL_BINS)
FIT_BINS = int(B.FIT_BINS)
PROBES = tuple(int(x) for x in B.PROBES)
ANIMALS = tuple(str(x) for x in B.ANIMALS)

PROTOCOL_PATH = ROOT / "results/magi_hg/etgi_v1_protocol.json"
DESIGN_DOC_PATH = ROOT / "docs/MAGI_HG_ETGI_V1_DESIGN.zh-CN.md"
DIRECT_DESIGN_DOC = ROOT / "docs/MAGI_HG_ETGI_V1_EXPERIMENT_PLAN.zh-CN.md"
SCORE_PATH = ROOT / "results/magi_hg/etgi_v1_score.json"
VALIDATION_PATH = ROOT / "results/magi_hg/etgi_v1_validation.json"
A_PATH = ROOT / "results/magi_hg/etgi_v1_a_transfer.json"
B_PATH = ROOT / "results/magi_hg/etgi_v1_b_clamp.json"
C_PATH = ROOT / "results/magi_hg/etgi_v1_c_emission.json"
D_PATH = ROOT / "results/magi_hg/etgi_v1_d_synthetic.json"
E_PATH = ROOT / "results/magi_hg/etgi_v1_e_fit.json"
F_PATH = ROOT / "results/magi_hg/etgi_v1_f_fit.json"
G_PATH = ROOT / "results/magi_hg/etgi_v1_g_eval.json"

SAME_MICE_CAVEAT = (
    "All six animals are the same historical mice across endpoints/dimensions; "
    "this is not independent cohort replication."
)
REQUIRED_TOP = (
    "real_panel_joint_fit_authorized",
    "real_panel_joint_fit_executed",
    "scored",
    "promotion",
    "all_finite",
    "protocol_sha256",
    "design_sha256",
    "frozen_checks",
)
ETGI_STATUS_TEXT = "待实现及冻结；非正式 score"
ETGI_BASELINE_COMMIT = "7f3d0b4c4c2f218d54f75bbbae8759eb5794a372"
AMEI_DESIGN_SHA = "c2f01434196bba73395b5ef9bc498c75d9940514bc4b0d0065feaa76989e2afc"
AMEI_PROTOCOL_SHA = "3884293c8258f133272f311eed3c5e57b3bab6e8843c66b7ca0fbf9b745f722c"
STCA_DESIGN_SHA = "43bbf4ac9baedc25d3716a353ef3374959ab892e189df258191581dda8cde822"
STCA_PROTOCOL_SHA = "ff9906290b8d143463fefc868919d0eb2689cf0456beb5e56bac83cbbabbac3c"
STCA_SCORE_SHA = "97d7b91a40d3e1b08fa04144e9d559a85260898a06e7f537cd7db355faa6c1e1"
STCA_VALIDATION_SHA = "a0ef1fb6913a63fe1df69a056aaf37b6c779af48afc67c2f769e2589c45cf200"

LAGS_A = (1, 2, 4, 8, 16, 32)
TAIL_THRESHOLDS = (10, 20, 50, 100, 200)
RMIN_GRID_B = (0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0)
R4_BOUNDS = (0.05, 1.0e6)
GAIN_GRID_C = (0.25, 1.0, 4.0, 16.0)
TAU_GRID_C = (-2.0, 0.0, 2.0, 4.0)
R_PROFILE_GRID_C = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0, 1.0e4)
LINK_CONFIGS_C = (
    ("exp", None),
    ("softplus", None),
    ("gain_softplus", 0.25),
    ("gain_softplus", 1.0),
    ("gain_softplus", 4.0),
    ("gain_softplus", 16.0),
    ("exp_linear", -2.0),
    ("exp_linear", 0.0),
    ("exp_linear", 2.0),
    ("exp_linear", 4.0),
)
TRAIN_WINDOW_A = (0, 440)
EVAL_WINDOW_A = (440, 668)
EVAL_OBS_FULL_A = (440, 720)
A_BOOT_B = 200
A_BOOT_BLOCK = 20
A_MATCH_ORDER = 128
A_MATCH_TOL = 1e-12
A_MATCH_MAX_ITER = 60
B_MATCH_ORDER = 512
B_MATCH_TOL = 1e-12
B_MATCH_MAX_ITER = 100
B_EVAL_ORDER_REPRO = 256
B_EVAL_ORDER_SCAN = 64
B_EVAL_TAIL_THRESHOLDS = (10, 20, 50, 100, 200)
D_SYNTH_SEED_PREFIX = "magi_hg.etgi_v1.d.synth|"
D_INIT_SEED_PREFIX = "magi_hg.etgi_v1.d.init|"
D_FD_SEED_PREFIX = "magi_hg.etgi_v1.d.fd|"
D_TEST_SEED_PREFIX = "magi_hg.etgi_v1.d.test|"
E_RESTART_SEED_PREFIX = "magi_hg.etgi_v1.e.restart|"
C_FIT_GH_ORDER = 64
C_EVAL_GH_ORDER = 128
C_CONSISTENCY_ORDER = 128
C_CONSISTENCY_ZBOUND = 40.0
C_FIT_MAXITER = 40
C2_FIT_MAXITER = 200
C2_KKT_TOL = 1e-4
D_TRUTHS = (
    ("exp_poisson", "exp", "poisson"),
    ("exp_nb", "exp", "nb"),
    ("softplus_poisson", "softplus", "poisson"),
    ("softplus_nb", "softplus", "nb"),
    ("gain_softplus_nb", "gain_softplus", "nb"),
    ("exp_linear_nb", "exp_linear", "nb"),
)
D_DIMS = (1, 2, 4)
D_SEEDS = (0, 1, 2, 3, 4)
D_T = 200
D_M = 3
D_BASE_SEED = 20261221
D_GH_MATCH_ORDER = 128
D_LBFGS_MAXITER = 2000
D_LBFGS_FTOL = 0.0
D_LBFGS_GTOL = 1e-4
D_MODE_TOL = 1e-9
D_MODE_GRAD_TOL = 1e-7
D_KKT_TOL = 1e-3
D_FD_EPS = (1e-4, 1e-5, 1e-6)
D_FD_DIRS = 3
D_FD_TOL = 1e-4
D_REC_MEAN_REL_TOL = 0.10
D_REC_VAR_REL_TOL = 0.25
D_REC_COV_FROB_TOL = 0.35
D_REC_NLL_GAP_TOL = 0.03
D_REC_MIN_SEED_FRAC = 0.8
D_TEST_T = 100
E_FIT_MAXITER = 2000
E_FIT_FTOL = 0.0
E_FIT_GTOL = 1e-4
E_KKT_TOL = 1e-3
E_SELECT_SPLIT = (0, 330)
E_VAL_SPLIT = (330, 440)
E_FULL_SPLIT = (0, 440)
E_RESTARTS = 2
E_RESTART_PERTURB = 0.05
E_VAL_GH_ORDER = 128
F_FIT_MAXITER = 2000
F_FIT_FTOL = 0.0
F_FIT_GTOL = 1e-4
F_KKT_TOL = 1e-3
PARAM_CORR_CHOL_MAX = 2.0
PARAM_CORR_RAW_BOUNDS = (-4.0, 4.0)
PARAM_Q_LOG_SCALE_BOUNDS = (math.log(1.0e-2), math.log(5.0))
PARAM_V0_LOG_SCALE_BOUNDS = (math.log(1.0e-2), math.log(5.0))
PARAM_A_BOUNDS = (-2.5, 2.5)
PARAM_MU0_BOUNDS = (-10.0, 10.0)
PARAM_C_BOUNDS = (-50.0, 50.0)
PARAM_B_BOUNDS = (-30.0, 30.0)
PARAM_R_BOUNDS = (0.02, 1.0e5)
PARAM_GAIN_BOUNDS = (0.05, 64.0)
PARAM_TAU_BOUNDS = (-6.0, 8.0)
C_NORM_TARGET_DEFAULT = 1.0
PARAM_C_FIX_NORM = False
PARAM_C_GAUGE_DEFAULT = "canonical"
PARAM_Q_HIDDEN_VAR = 1.0
FIT_LBFGS_MEMORY = 50
FIT_LS_MAX_BACKTRACKS = 40
FIT_ARMIJO_C1 = 1e-4
FIT_STEP_CAP_RAW = 10.0
FIT_FTOL_STREAK = 3
FIT_FTOL_REQUIRE_GTOL = True
G_BOOT_B = 200
G_BOOT_BLOCK = 20
G_FREEGEN_DRAWS = 16
G_FREEGEN_STEPS = 280
G_FREEGEN_SEED_PREFIX = "magi_hg.etgi_v1.g.freegen|"
G_COV_GH_ORDER = 32
G_PIT_ORDER = 128
G_PIT_VAR_TARGET = 1.0 / 12.0
G_MC_CI = 0.95
G_LAGS = (1, 2, 4, 8, 16, 32)
G_PIT_KS_TOL = 0.05
G_PIT_MEAN_TOL = 0.05
G_PIT_VAR_TOL = 0.02
G_TAIL_ABS_TOL = 0.05
G_COV_REL_FROB_TOL = 0.25
G_LAG1_ABS_TOL = 0.10
G_NLL_IMPROVE_TOL = 0.01
G_DEV_CAVEAT = "historical six-animal test repeatedly used; development evaluation only, not independent confirmation"
A_GH_MOMENT_ORDER = 128
A_GH_ORDER_CROSS = (64, 128, 256)
A_GH_VAR_TOL = 1.0e-8
A_MATCH_ABS_TOL = 1.0e-9
A_MATCH_REL_TOL = 1.0e-9
A_IDENTITY_ABS_TOL = 1.0e-9
A_IDENTITY_REL_TOL = 1.0e-9
A_ALPHA_TOL = 1.0e-9
A_BOUND_TOL = 1.0e-8
A_ZERO_VAR_TOL = 1.0e-300
A_NB_R = 1.0
A_BOOT_SEED_PREFIX = "magi_hg.etgi_v1.a.boot|"
A_BOOT_CI = 0.95
A_BAYES_BOOT_WEIGHT_FLOOR = 1.0e-12
B_ARCHIVE_ORDER = 512
B_ARCHIVE_ABS_TOL = 1.0e-8
B_ARCHIVE_REL_TOL = 1.0e-8
B_ARCHIVE_COUNT_TOL = 0
B_R_POISSON_LIMIT = 1.0e7
B_PIT_SEED_PREFIX = "magi_hg.etgi_v1.b.pit|"
B_PIT_ILLEGAL_TOL = 1.0e-9
C_PROFILE_INTERCEPT_BOUNDS = (-30.0, 30.0)
C_PROFILE_INTERCEPT_TOL = 1.0e-4
C_PROFILE_GOLDEN_MAXITER = 60
C_PROFILE_R_TIE_TOL = 1.0e-12
C_FAMILIES = ("poisson", "nb")
C_CONSISTENCY_ABS_TOL = 1.0e-8
C_CONSISTENCY_REL_TOL = 1.0e-8
C_CONSISTENCY_YMAX = 1000
C_CONSISTENCY_ORIGIN_INDICES = (0, 59)
C_CONSISTENCY_HORIZON_INDICES = (0, 3)
C_PIT_SEED_PREFIX = "magi_hg.etgi_v1.c.pit|"
C_PIT_ILLEGAL_TOL = 1.0e-9
C_J3_A = (1.8, 1.5)
C_J3_V = (1.5, 2.0)
C_J3_RHO = 0.6
C_J3_K = (25.0, 20.0)
C_J3_DRAWS = 200000
C_J3_SEED = 20261423
C_J3_ESS_MIN_HISTORICAL = 20000
C2_FIT_GTOL = 1.0e-4
G_BOOT_SEED_PREFIX = "magi_hg.etgi_v1.g.boot|"
G_PIT_SEED_PREFIX = "magi_hg.etgi_v1.g.pit|"
G_EVAL_SEED_PREFIX = "magi_hg.etgi_v1.g.eval|"
RESULTS_DOC_PATH = "docs/MAGI_HG_ETGI_V1_RESULTS.zh-CN.md"
AMEI_HISTORICAL_THRESHOLDS = {
    "source": "results/magi_hg/amei_v1_protocol.json (historical comparison only)",
    "note": "AMEI thresholds are recorded for historical comparison only and do not define ETGI gates.",
}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_json_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(path) -> str:
    return A.sha_file(path)


def load_json(path):
    return A.load_json(path)


def strict_finite(*vals) -> bool:
    return A.strict_finite(*vals)


def write_json(path, obj):
    """Atomic strict-finite JSON write (rejects NaN/Inf)."""
    return B.write_json(path, obj)


def json_native(x):
    return B.json_native(x)


def safe_float(x, cap: float = 1e300):
    if x is None:
        return None
    v = float(x)
    if not math.isfinite(v):
        return None
    if abs(v) > cap:
        return math.copysign(cap, v)
    return v


def all_finite_obj(obj) -> bool:
    """Recursively check JSON-native object for any float NaN/Inf."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return True
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, (list, tuple)):
        return all(all_finite_obj(v) for v in obj)
    if isinstance(obj, dict):
        return all(all_finite_obj(v) for v in obj.values())
    if isinstance(obj, np.ndarray):
        return bool(np.isfinite(obj).all())
    if isinstance(obj, np.generic):
        return all_finite_obj(obj.item())
    return True


def etgi_seed(*parts) -> int:
    payload = "ETGI_V1|" + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2 ** 31)


def protocol_body_sha256(proto: dict) -> str:
    body = {k: v for k, v in proto.items() if k != "protocol_sha256"}
    return sha256_bytes(canonical_json_bytes(body))


def protocol_context() -> dict:
    """Load protocol and verify canonical-body SHA, file SHA, and design SHA."""
    if not PROTOCOL_PATH.exists():
        raise FileNotFoundError(f"ETGI protocol not frozen: {PROTOCOL_PATH}")
    proto = load_json(PROTOCOL_PATH)
    body_sha = protocol_body_sha256(proto)
    file_sha = sha_file(PROTOCOL_PATH)
    design_sha = sha_file(DESIGN_DOC_PATH) if DESIGN_DOC_PATH.exists() else None
    checks = {
        "protocol_present": True,
        "protocol_canonical_body_sha_ok": bool(proto.get("protocol_sha256") == body_sha),
        "protocol_sha_equals_canonical_body_sha": bool(proto.get("protocol_sha256") == body_sha),
        "design_sha_ok": bool(proto.get("design_sha256") == design_sha),
        "file_sha256": file_sha,
        "protocol_file_sha256": file_sha,
        "protocol_body_sha256": body_sha,
        "design_sha256": design_sha,
        "all_ok": bool(proto.get("protocol_sha256") == body_sha
                       and proto.get("design_sha256") == design_sha),
    }
    return {"protocol": proto, "checks": checks, "file_sha256": file_sha,
            "body_sha256": body_sha, "design_sha256": design_sha}


def base_doc(schema: str, protocol_ctx: dict | None = None) -> dict:
    """Common top-level fields required for every new ETGI JSON artifact.

    Semantics fixed before freezing: ``protocol_sha256`` is the canonical body
    SHA of results/magi_hg/etgi_v1_protocol.json with the ``protocol_sha256``
    key excluded.  The file bytes SHA is reported separately as
    ``protocol_file_sha256``.
    """
    pctx = protocol_context() if protocol_ctx is None else protocol_ctx
    return {
        "schema": schema,
        "created_utc": now_utc(),
        "status_text": ETGI_STATUS_TEXT,
        "baseline_commit": ETGI_BASELINE_COMMIT,
        "same_mice_caveat": SAME_MICE_CAVEAT,
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "scored": False,
        "promotion": "none",
        "protocol_sha256": pctx["body_sha256"],
        "protocol_body_sha256": pctx["body_sha256"],
        "protocol_file_sha256": pctx["file_sha256"],
        "design_sha256": pctx["design_sha256"],
        "frozen_checks": dict(pctx["checks"]),
        "all_finite": True,
        "amei_p1_status": "HOLD",
        "amei_p1_freegen": False,
        "no_promotion_note": "ETGI v1 formal protocol explicitly forbids any promotion in this round.",
    }


# ---------------------------------------------------------------------------
# Gauss-Hermite and links
# ---------------------------------------------------------------------------
_GH_CACHE = {}


def gh_nodes(order: int):
    n = int(order)
    if n < 2:
        raise ValueError("GH order must be >= 2")
    cached = _GH_CACHE.get(n)
    if cached is not None:
        return cached
    z, w = roots_hermitenorm(n)
    w = w / math.sqrt(2.0 * math.pi)
    keep = np.isfinite(z) & np.isfinite(w) & (w > 0.0)
    z, w = z[keep].copy(), w[keep].copy()
    lw = np.log(w)
    out = (z.astype(np.float64), w.astype(np.float64), lw.astype(np.float64))
    _GH_CACHE[n] = out
    return out



def softplus(x):
    x = np.asarray(x, dtype=np.float64)
    return np.logaddexp(0.0, x)


def sigmoid(x):
    return expit(np.asarray(x, dtype=np.float64))


def link_eval(x, link: str, gain: float = 1.0, tau: float = 0.0):
    """Return (g, logg, l1=dlogg/dx, l2=d2logg/dx2) for g(x)."""
    x = np.asarray(x, dtype=np.float64)
    if link == "exp":
        g = np.exp(x)
        logg = x
        l1 = np.ones_like(x)
        l2 = np.zeros_like(x)
        return g, logg, l1, l2
    if link == "softplus":
        g = softplus(x)
        # robust log-softplus
        logg = np.where(x > 30.0, np.log(np.maximum(x, 1e-300)),
                        np.where(x < -30.0, x, np.log(np.maximum(g, 1e-300))))
        s = sigmoid(x)
        gs = np.maximum(g, 1e-300)
        l1 = s / gs
        l2 = s * (1.0 - s) / gs - l1 * l1
        return g, logg, l1, l2
    if link == "gain_softplus":
        g0 = softplus(x)
        gg = float(gain) * g0
        logg = math.log(float(gain)) + np.where(
            x > 30.0, np.log(np.maximum(x, 1e-300)),
            np.where(x < -30.0, x, np.log(np.maximum(g0, 1e-300))))
        s = sigmoid(x)
        gs = np.maximum(g0, 1e-300)
        l1 = s / gs
        l2 = s * (1.0 - s) / gs - l1 * l1
        return gg, logg, l1, l2
    if link == "exp_linear":
        t = float(tau)
        e_t = math.exp(t)
        low = x <= t
        g_low = np.exp(np.minimum(x, t))
        safe_hi = np.where(low, 1.0, np.maximum(1.0 + x - t, 1e-150))
        g_high = e_t * safe_hi
        g = np.where(low, g_low, g_high)
        logg = np.where(low, x, t + np.log(safe_hi))
        l1 = np.where(low, 1.0, 1.0 / safe_hi)
        l2 = np.where(low, 0.0, -1.0 / (safe_hi * safe_hi))
        return g, logg, l1, l2
    raise ValueError(f"unknown link: {link}")


def link_lam_nodes(loc, v, link, order, dt=DT, gain=1.0, tau=0.0):
    z, w, lw = gh_nodes(order)
    loc = np.asarray(loc, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if np.any(v < -1e-12):
        raise ValueError("negative latent variance")
    arg = loc[..., None] + np.sqrt(np.maximum(v, 0.0))[..., None] * z
    g, _, _, _ = link_eval(arg, link, gain, tau)
    lam = float(dt) * g
    return lam, w, lw


def _exp_linear_moments_exact(loc, v, tau, dt=DT):
    """Exact E[lam], E[lam^2] for exp_linear with a Gaussian latent input."""
    loc_b, v_b = np.broadcast_arrays(
        np.asarray(loc, dtype=np.float64),
        np.maximum(np.asarray(v, dtype=np.float64), 0.0),
    )
    t = float(tau)
    s = np.sqrt(v_b)
    eps = 1e-300
    safe_s = np.where(s > 0.0, s, 1.0)
    k = (t - loc_b) / safe_s
    phi = np.exp(-0.5 * k * k) / math.sqrt(2.0 * math.pi)
    phim = ndtr(-k)
    c = 1.0 - t + loc_b
    with np.errstate(all="ignore"):
        low1 = np.exp(loc_b + 0.5 * v_b) * ndtr(k - s)
        high1 = math.exp(t) * (c * phim + s * phi)
        low2 = np.exp(2.0 * loc_b + 2.0 * v_b) * ndtr(k - 2.0 * s)
        high2 = math.exp(2.0 * t) * ((c * c + v_b) * phim + (2.0 * c * s + v_b * k) * phi)
        g_pos = low1 + high1
        g2_pos = low2 + high2
        g_zero = np.where(loc_b <= t, np.exp(loc_b), math.exp(t) * np.maximum(1.0 + loc_b - t, eps))
        g = np.where(s > 0.0, g_pos, g_zero)
        g2 = np.where(s > 0.0, g2_pos, g_zero * g_zero)
        m1 = float(dt) * g
        m2 = (float(dt) * float(dt)) * g2
    return m1, m2


def link_moments_1d(loc, v, link, order: int = 128, dt=DT, gain=1.0, tau=0.0):
    if link == "exp_linear":
        lam, w, _ = link_lam_nodes(loc, v, link, order, dt, gain, tau)
        m1, m2 = _exp_linear_moments_exact(loc, v, tau, dt)
        var = m2 - m1 * m1
        return {"mean": m1, "second": m2, "var": var, "lam_nodes": lam, "gh_weights": w}
    lam, w, _ = link_lam_nodes(loc, v, link, order, dt, gain, tau)
    m1 = np.sum(lam * w, axis=-1)
    m2 = np.sum(lam * lam * w, axis=-1)
    var = m2 - m1 * m1
    return {"mean": m1, "second": m2, "var": var, "lam_nodes": lam, "gh_weights": w}


def solve_link_intercepts(target_mean, v, link, order: int = 128, dt=DT,
                          gain=1.0, tau=0.0, tol: float = 1e-12,
                          max_iter: int = 100):
    """Solve per-cell loc so E_Z[dt*g(loc + sqrt(v)Z)] = target_mean.

    Analytic for exp; bracketed bisection with expansion for other links.
    Zero target is represented explicitly (loc=-80 in legacy convention only
    for softplus) and flagged; no fabricated finite mean error.
    """
    target = np.asarray(target_mean, dtype=np.float64)
    vv = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    t = np.broadcast_to(target, vv.shape)
    if link == "exp":
        loc = np.where(t > 0.0, np.log(np.maximum(t, 1e-300) / dt) - 0.5 * vv, -80.0)
        mom = link_moments_1d(loc, vv, link, max(order, 64), dt, gain, tau)
        err = np.abs(mom["mean"] - t)
        zero = t <= 0.0
        rel = np.where(t > 0.0, err / np.maximum(t, 1e-300), err)
        return loc, {
            "order": int(order), "tol": float(tol), "max_iter": int(max_iter),
            "iterations": 1, "zero_target_count": int(np.sum(zero)),
            "converged_count": int(np.sum((~zero) & (rel <= tol))),
            "converged_all": bool(np.all((~zero) & (rel <= tol) | zero)),
            "max_abs_residual": float(np.max(err)) if err.size else 0.0,
            "max_rel_residual": float(np.max(rel)) if rel.size else 0.0,
            "all_finite": bool(np.isfinite(loc).all() and np.isfinite(mom["mean"]).all()),
        }
    lo = np.full(vv.shape, -80.0, dtype=np.float64)
    hi = np.full(vv.shape, 80.0, dtype=np.float64)
    zero = t <= 0.0
    expanded = 0
    # expand bracket for high target means
    for _ in range(16):
        hi_m = link_moments_1d(hi, vv, link, order, dt, gain, tau)["mean"]
        need = (hi_m < t) & (~zero)
        if not np.any(need):
            break
        hi[need] *= 2.0
        expanded += 1
    lo_m = link_moments_1d(lo, vv, link, order, dt, gain, tau)["mean"]
    need_lo = (lo_m > t) & (~zero)
    for _ in range(16):
        if not np.any(need_lo):
            break
        lo[need_lo] *= 2.0
        expanded += 1
        lo_m = link_moments_1d(lo, vv, link, order, dt, gain, tau)["mean"]
        need_lo = (lo_m > t) & (~zero)
    mid = 0.5 * (lo + hi)
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        mid = 0.5 * (lo + hi)
        mm = link_moments_1d(mid, vv, link, order, dt, gain, tau)["mean"]
        below = mm < t
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
        width = np.max(np.abs(hi - lo))
        if width <= tol:
            break
    mid = np.where(zero, -80.0, 0.5 * (lo + hi))
    mm = link_moments_1d(mid, vv, link, order, dt, gain, tau)["mean"]
    err = np.abs(mm - t)
    rel = np.where(t > 0.0, err / np.maximum(t, 1e-300), 0.0)
    conv = ((~zero) & (rel <= 1e-9)) | zero
    return mid, {
        "order": int(order), "tol": float(tol), "max_iter": int(max_iter),
        "iterations": int(iters), "bracket_expanded_count": int(expanded),
        "zero_target_count": int(np.sum(zero)),
        "converged_count": int(np.sum(conv)),
        "converged_all": bool(np.all(conv)),
        "max_abs_residual": float(np.max(err)) if err.size else 0.0,
        "max_rel_residual": float(np.max(rel)) if rel.size else 0.0,
        "max_bracket_width": float(np.max(np.abs(hi - lo))) if hi.size else 0.0,
        "all_finite": bool(np.isfinite(mid).all() and np.isfinite(mm).all()),
    }


# ---------------------------------------------------------------------------
# Count distributions: PMF/CDF/tail
# ---------------------------------------------------------------------------
def poisson_logpmf(y, lam):
    y = np.asarray(y, dtype=np.float64)
    lam = np.maximum(np.asarray(lam, dtype=np.float64), 1e-300)
    return y * np.log(lam) - lam - gammaln(y + 1.0)


def poisson_cdf_prev(y, lam):
    y = np.asarray(y, dtype=np.float64)
    lam = np.maximum(np.asarray(lam, dtype=np.float64), 1e-300)
    return np.where(y > 0.0, gammaincc(y, lam), 0.0)


def poisson_tail(y, lam):
    y = np.asarray(y, dtype=np.float64)
    lam = np.maximum(np.asarray(lam, dtype=np.float64), 1e-300)
    return np.where(y > 0.0, gammainc(y, lam), 1.0)


def nb_logpmf(y, lam, r):
    y = np.asarray(y, dtype=np.float64)
    lam = np.maximum(np.asarray(lam, dtype=np.float64), 1e-300)
    rr = np.asarray(r, dtype=np.float64)
    if np.any(rr <= 0.0):
        raise ValueError("NB r must be positive")
    shape = np.broadcast_shapes(y.shape, rr.shape)
    yb = np.broadcast_to(y, shape)
    rb = np.broadcast_to(rr, shape)
    # log(Gamma(y+r)/Gamma(r)) is a cheap stable product for integer counts.
    yi = np.rint(yb)
    if np.all(yb == yi):
        lgamma_ratio = np.zeros(shape, dtype=np.float64)
        ymax = int(np.max(yi)) if yi.size else 0
        for k in range(ymax):
            lgamma_ratio += np.where(yi > k, np.log(rb + k), 0.0)
    else:
        lgamma_ratio = gammaln(yb + rb) - gammaln(rb)
    # -r*log1p(lam/r) - y*log1p(r/lam) avoids cancellation at large r.
    return (lgamma_ratio - gammaln(yb + 1.0)
            - rb * np.log1p(lam / rb) - yb * np.log1p(rb / lam))


def nb_cdf_prev(y, lam, r):
    y = np.asarray(y, dtype=np.float64)
    lam = np.maximum(np.asarray(lam, dtype=np.float64), 1e-300)
    rr = np.asarray(r, dtype=np.float64)
    x = rr / (rr + lam)
    return np.where(y > 0.0, betainc(rr, y, x), 0.0)


def nb_tail(y, lam, r):
    y = np.asarray(y, dtype=np.float64)
    lam = np.maximum(np.asarray(lam, dtype=np.float64), 1e-300)
    rr = np.asarray(r, dtype=np.float64)
    x = lam / (lam + rr)
    return np.where(y > 0.0, betainc(y, rr, x), 1.0)


def predictive_mixture(link, family, loc, v, obs, r=None, gain=1.0, tau=0.0,
                       order: int = 128, dt=DT, need_tails: bool = True):
    """Mixture predictive for all ETGI links and Poisson/NB families.

    loc, v and obs are broadcast together to a common output shape.  r may be a
    scalar, a vector aligned with the last output axis, or a full array
    broadcastable to the output shape.
    """
    obs0 = np.asarray(obs, dtype=np.float64)
    loc0 = np.asarray(loc, dtype=np.float64)
    v0 = np.asarray(v, dtype=np.float64)
    shape = np.broadcast_shapes(obs0.shape, loc0.shape, v0.shape)
    obs_b = np.broadcast_to(obs0, shape)
    loc_b = np.broadcast_to(loc0, shape)
    v_b = np.broadcast_to(v0, shape)
    lam, w, lw = link_lam_nodes(loc_b, np.maximum(v_b, 0.0), link, order, dt, gain, tau)
    yy = obs_b[..., None]
    if family == "poisson":
        lp_node = poisson_logpmf(yy, lam)
        cdf_node = poisson_cdf_prev(yy, lam)
        tail_node = poisson_tail(yy, lam)
        tail_thr = {}
        if need_tails:
            tail_thr = {str(k): np.sum(poisson_tail(float(k), lam) * w, axis=-1)
                        for k in TAIL_THRESHOLDS}
        mean = np.sum(lam * w, axis=-1)
        var = mean + (np.sum(lam * lam * w, axis=-1) - mean * mean)
    elif family == "nb":
        if r is None:
            raise ValueError("NB requires r")
        rr = np.asarray(r, dtype=np.float64)
        if rr.ndim == 0:
            rr_b = np.full(shape, float(rr), dtype=np.float64)
        elif rr.shape == shape:
            rr_b = rr
        elif rr.ndim == 1 and rr.shape[0] == shape[-1]:
            rr_b = np.broadcast_to(rr.reshape((1,) * (len(shape) - 1) + (rr.shape[0],)), shape)
        else:
            rr_b = np.broadcast_to(rr, shape)
        rr_n = rr_b[..., None]
        lp_node = nb_logpmf(yy, lam, rr_n)
        cdf_node = nb_cdf_prev(yy, lam, rr_n)
        tail_node = nb_tail(yy, lam, rr_n)
        tail_thr = {}
        if need_tails:
            tail_thr = {str(k): np.sum(nb_tail(float(k), lam, rr_n) * w, axis=-1)
                        for k in TAIL_THRESHOLDS}
        mean = np.sum(lam * w, axis=-1)
        var = (mean + np.sum(lam * lam / rr_n * w, axis=-1)
               + (np.sum(lam * lam * w, axis=-1) - mean * mean))
    else:
        raise ValueError(f"unknown family {family}")
    logpmf = logsumexp(lp_node + lw, axis=-1)
    pmf = np.exp(logpmf)
    cdf_prev = np.sum(cdf_node * w, axis=-1)
    tail = np.sum(tail_node * w, axis=-1)
    return {
        "logpmf": logpmf, "pmf": pmf, "nll": -logpmf,
        "cdf_prev": cdf_prev, "tail": tail, "tail_thresholds": tail_thr,
        "mean": mean, "var": var, "lam_nodes": lam, "gh_weights": w,
    }


def pit_stats(pred: dict, obs, seed_prefix: str, seed_parts) -> dict:
    obs = np.asarray(obs, dtype=np.float64)
    pmf = np.asarray(pred["pmf"], dtype=np.float64)
    cdf_prev = np.asarray(pred["cdf_prev"], dtype=np.float64)
    try:
        O, H, n = obs.shape
        u = np.empty_like(obs)
        for oi in range(O):
            for hi in range(H):
                for ui in range(n):
                    rng = np.random.default_rng(etgi_seed(seed_prefix, *seed_parts, oi, hi + 1, ui))
                    u[oi, hi, ui] = rng.random()
    except ValueError:
        u = np.empty_like(obs)
        for idx in np.ndindex(obs.shape):
            rng = np.random.default_rng(etgi_seed(seed_prefix, *seed_parts, *idx))
            u[idx] = rng.random()
    pit_raw = cdf_prev + u * pmf
    tol = 1e-12
    illegal = (pit_raw < -tol) | (pit_raw > 1.0 + tol)
    pit = np.clip(pit_raw, 0.0, 1.0)
    flat = np.sort(pit.reshape(-1))
    N = flat.size
    ks = float(max(np.max(np.arange(1, N + 1) / N - flat),
                   np.max(flat - np.arange(0, N) / N))) if N else 0.0
    return {
        "pit_mean": float(np.mean(flat)), "pit_var": float(np.var(flat)),
        "pit_ks": ks, "pit_min": float(flat[0]), "pit_max": float(flat[-1]),
        "pit_raw_min": float(np.min(pit_raw)), "pit_raw_max": float(np.max(pit_raw)),
        "pit_clipped_count": int(np.sum((pit_raw < 0.0) | (pit_raw > 1.0))),
        "pit_illegal_count": int(np.sum(illegal)),
        "pit_legal_before_clip": bool(not np.any(illegal)),
        "pit_legality_tol": tol, "seed_prefix": seed_prefix,
    }


def sum_nll(logpmf) -> float:
    a = np.asarray(logpmf, dtype=np.float64)
    return float(-np.sum(a))


def tail_summary(pred_tail_thr: dict, obs, thresholds=TAIL_THRESHOLDS):
    y = np.asarray(obs, dtype=np.float64)
    out = {}
    all_fin = True
    for k in thresholds:
        emp = (y >= float(k)).astype(np.float64)
        pred = np.asarray(pred_tail_thr[str(k)], dtype=np.float64)
        diff = pred - emp
        row = {
            "threshold": int(k),
            "emp_mean": float(np.mean(emp)),
            "pred_mean": float(np.mean(pred)),
            "abs_diff_mean": float(abs(float(np.mean(pred)) - float(np.mean(emp)))),
            "mean_abs_cell_diff": float(np.mean(np.abs(diff))),
            "max_abs_cell_diff": float(np.max(np.abs(diff))) if diff.size else 0.0,
        }
        all_fin = all_fin and all(all_finite_obj(v) for v in row.values())
        out[str(k)] = row
    return {"thresholds": out, "all_finite": bool(all_fin)}


def residual_moments(obs, mean_model, var_model):
    y = np.asarray(obs, dtype=np.float64)
    m = np.asarray(mean_model, dtype=np.float64)
    v = np.asarray(var_model, dtype=np.float64)
    obs_mean = float(np.mean(y))
    model_mean = float(np.mean(m))
    obs_var = float(np.var(y))
    model_var = float(np.mean(v))
    return {
        "obs_mean": obs_mean, "model_mean": model_mean,
        "mean_abs_err": float(np.mean(np.abs(m - y))),
        "mean_target_abs_err": float(abs(model_mean - obs_mean)),
        "obs_var": obs_var, "model_var_mean": model_var,
        "var_abs_err_mean": float(np.mean(np.abs(v - obs_var))),
        "var_target_abs_err": float(abs(model_var - obs_var)),
        "all_finite": bool(np.isfinite(y).all() and np.isfinite(m).all() and np.isfinite(v).all()),
    }


# ---------------------------------------------------------------------------
# Covariance / moment helpers reused only from numerical core
# ---------------------------------------------------------------------------
def forecast_cov_blocks(Ps, A, Q, origins, horizon):
    return _forecast_cov_blocks_impl(Ps, A, Q, origins, horizon)


def _forecast_cov_blocks_impl(Ps, A, Q, origins, horizon):
    A_m = np.asarray(A, dtype=np.float64)
    Q_m = np.asarray(Q, dtype=np.float64)
    Ps_m = np.asarray(Ps, dtype=np.float64)
    H = int(horizon)
    out = []
    for r0 in origins:
        P_prev = 0.5 * (Ps_m[int(r0) - 1] + Ps_m[int(r0) - 1].T)
        ph = []
        for _ in range(H):
            P_prev = A_m @ P_prev @ A_m.T + Q_m
            P_prev = 0.5 * (P_prev + P_prev.T)
            ph.append(P_prev)
        blocks = [[None] * H for _ in range(H)]
        for h in range(H):
            for k in range(H):
                if h <= k:
                    Ak = np.linalg.matrix_power(A_m, k - h)
                    blk = ph[h] @ Ak.T
                else:
                    Ah = np.linalg.matrix_power(A_m, h - k)
                    blk = Ah @ ph[k]
                blocks[h][k] = blk
        out.append({"P": ph, "cross": blocks})
    return out


def pair_softplus_expectation(a_i, v_i, a_j, v_j, cov_ij, link, order: int = 16,
                              dt=DT, gain=1.0, tau=0.0):
    """E[lam_i lam_j] for two jointly Gaussian latent variables, 2D GH."""
    z, w, _ = gh_nodes(order)
    a_i = np.asarray(a_i, dtype=np.float64)
    a_j = np.asarray(a_j, dtype=np.float64)
    v_i = np.maximum(np.asarray(v_i, dtype=np.float64), 0.0)
    v_j = np.maximum(np.asarray(v_j, dtype=np.float64), 0.0)
    cov = np.asarray(cov_ij, dtype=np.float64)
    rho = np.where((v_i > 0.0) & (v_j > 0.0), cov / np.sqrt(np.maximum(v_i * v_j, 1e-300)), 0.0)
    rho_clip_count = int(np.sum((np.abs(rho) > 1.0 + 1e-10)))
    rho = np.clip(rho, -1.0, 1.0)
    ai_b, aj_b, vi_b, vj_b, rho_b = np.broadcast_arrays(a_i, a_j, v_i, v_j, rho)
    if link == "exp_linear" and np.all(rho_b == 0.0):
        mi, _ = _exp_linear_moments_exact(ai_b, vi_b, tau, dt)
        mj, _ = _exp_linear_moments_exact(aj_b, vj_b, tau, dt)
        return np.asarray(mi * mj, dtype=np.float64).reshape(ai_b.shape), rho_clip_count
    x1 = ai_b[..., None, None] + np.sqrt(vi_b)[..., None, None] * z[None, None, :]
    z2 = (rho_b[..., None, None] * z[None, None, :]
          + np.sqrt(np.maximum(1.0 - rho_b * rho_b, 0.0))[..., None, None] * z[None, :, None])
    x2 = aj_b[..., None, None] + np.sqrt(vj_b)[..., None, None] * z2
    g1, _, _, _ = link_eval(x1, link, gain, tau)
    g2, _, _, _ = link_eval(x2, link, gain, tau)
    W = (w[:, None] * w[None, :])
    eprod = (dt * dt) * np.sum(g1 * g2 * W, axis=(-2, -1))
    eprod = np.asarray(eprod, dtype=np.float64).reshape(ai_b.shape)
    return eprod, rho_clip_count


def cov_from_latent(a_i, v_i, a_j, v_j, cov_ij, link, order: int = 16,
                    dt=DT, gain=1.0, tau=0.0):
    """Cov(lam_i, lam_j) for jointly Gaussian latent variables."""
    ai = np.asarray(a_i, dtype=np.float64)
    aj = np.asarray(a_j, dtype=np.float64)
    vi = np.maximum(np.asarray(v_i, dtype=np.float64), 0.0)
    vj = np.maximum(np.asarray(v_j, dtype=np.float64), 0.0)
    eprod, rho_clip = pair_softplus_expectation(ai, vi, aj, vj, cov_ij, link, order, dt, gain, tau)
    mi = link_moments_1d(ai, vi, link, max(order, 32), dt, gain, tau)["mean"]
    mj = link_moments_1d(aj, vj, link, max(order, 32), dt, gain, tau)["mean"]
    return eprod - mi * mj, rho_clip


# ---------------------------------------------------------------------------
# Synthetic truth / model parameter helpers for Laplace engine
# ---------------------------------------------------------------------------
def solve_discrete_lyapunov(A, Q):
    from scipy.linalg import solve_discrete_lyapunov
    A = np.asarray(A, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    P = solve_discrete_lyapunov(A, Q)
    return 0.5 * (P + P.T)


def sym(M):
    M = np.asarray(M, dtype=np.float64)
    return 0.5 * (M + M.T)


def make_spd_from_lower(L):
    L = np.asarray(L, dtype=np.float64)
    return 0.5 * (L @ L.T + (L @ L.T).T)


def default_link_params(link: str):
    if link == "gain_softplus":
        return {"gain": 4.0}
    if link == "exp_linear":
        return {"tau": 2.0}
    return {}


def make_model_params(A, Q, V0, mu0, C, b, r=None, gain=1.0, tau=0.0):
    p = {
        "A": np.asarray(A, dtype=np.float64),
        "Q": sym(Q), "V0": sym(V0),
        "mu0": np.asarray(mu0, dtype=np.float64),
        "C": np.asarray(C, dtype=np.float64),
        "b": np.asarray(b, dtype=np.float64),
    }
    if r is not None:
        p["r"] = np.asarray(r, dtype=np.float64)
    if gain is not None:
        p["gain"] = float(gain)
    if tau is not None:
        p["tau"] = float(tau)
    return p
