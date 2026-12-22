"""Shared utilities for MAGI NRC-to-Production Bridge v1 (new files only).

No old frozen files are modified.  All numerical helpers here are independent
Bridge implementations except explicitly read-only imports of NRC v1 reference
terms and archived filter/decoder reconstruction helpers.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, logsumexp, roots_hermitenorm
from scipy.stats import poisson
import mpmath as mp

from experiments.magi_hg_round import nrc_v1_common as N
from experiments.magi_hg_round import nrc_v1_laplace_ref as L
from experiments.magi_hg_round import p0i_laplace_direct as P
from experiments.magi_hg_round import p2_cosmoothing as p2c
from experiments.magi_hg_round import p2_obs_scaling as p2o
from experiments.magi_hg_round import p0klmnop_common as K

ROOT = N.ROOT
PROTOCOL_PATH = "results/magi_hg/nrc_bridge_v1_protocol.json"
DESIGN_DOC = "docs/MAGI_HG_NRC_TO_PRODUCTION_BRIDGE_DESIGN.zh-CN.md"
FREEZE_SCRIPT = "scripts/magi_hg_nrc_bridge_v1_freeze_protocol.py"
SCHEMA = "magi_hg.nrc_bridge_v1"
DT = 0.25
LOG2PI = math.log(2.0 * math.pi)
TWO_PI_LOG = LOG2PI
NLL_FLOOR = 1e-300
LOG_NLL_FLOOR = math.log(NLL_FLOOR)
MODEL = "E1"
K_DIM = 4
N_OBS = 12
T_FIT = 440
COUNT_CACHE = "/tmp/magi_p0_counts_cache.npz"

PROBES = [12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8]
EXPECTED_PROTOCOL_SHA = "09834e817324f207cb16deba19504b3b1cf2cd47830c45f874f5a11b5ecb3e88"

POOL = [1, 2, 3, 5, 7, 9, 13, 14, 15, 16, 17, 18, 20, 21, 23, 24, 25, 27, 28,
        29, 31, 32, 33, 34, 36, 37, 38, 39]
HORIZON = 8
ORIGINS = tuple(480 + 4 * i for i in range(48))
S3_TRAIN_ORIGINS = tuple(200 + 4 * i for i in range(60))
S3_TRAIN_HORIZON = 4
S3_S_GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5,
             2.0, 3.0)
S3_TIE_TOL = 1e-12
TAIL_THRESHOLDS = (10, 20, 50, 100, 200)
ANIMALS = ("UCLA034", "ZFM-02373", "ZM_2241", "ZM_2240", "CSH_ZAD_029", "KS094")
GH_ORDERS = (16, 32, 64, 128, 256, 512, 1024)
MOMENT_ORDERS = (256, 512, 1024)
FIT_BINS = 440
TOTAL_BINS = 720
N_GRID = 200
QUAD_TOL = 1e-6
GH_LP_TOL = 1e-5
GH_TAIL_TOL = 1e-5
MOMENT_TOL = 1e-5
ARCHIVE_TOL = 5e-3
DECODER_REPRO_TOL = 1e-6
MP_DPS = 50
B4_SEED_PREFIX = "magi_hg.nrc_bridge.v1.b4"
JOINT_H_PRIMARY = 8
JOINT_H_ARCHIVE = 4
S_JOINT_DRAWS = 2048
S_ENERGY_DRAWS = 256
JOINT_ETA_CLIP = 30.0
COEXCEED_THRESHOLDS = (10, 20, 50)
B3_CONFIGS = ("F-F", "F-E", "E-F", "E-E")

NRC_V1_FILES = {
    "results/magi_hg/nrc_v1_protocol.json":
        "dfc42c73c5d08998927f65391340aa887031cf7c8c8a6081b12ac85df9180ce8",
    "docs/MAGI_HG_NUMERICAL_REFERENCE_CORE_V1_DESIGN.zh-CN.md":
        "026aa8fd5e0fbbea16b639bed9600680b2b12f13a8eb1c866f8c60155e702760",
    "scripts/magi_hg_nrc_v1_freeze_protocol.py":
        "d5caa04a05491e48fb51507e2564a4d485b6abe87cf5dca23fafe2e1f622ee49",
}


# ---------------------------------------------------------------------------
# SHAs, JSON, compliance and protocol verification
# ---------------------------------------------------------------------------
def sha_file(path) -> str:
    return N.sha_file(path)


def load_json(path):
    return N.load_json(path)


def write_json(path, obj) -> None:
    N.write_json(path, obj)


def all_finite(obj) -> bool:
    return N.all_finite(obj)


def json_native(obj):
    return N.json_native(obj)


def require_top_level(doc: dict) -> None:
    for key, val in (
        ("scored", False),
        ("promotion", "none"),
        ("real_panel_joint_fit_authorized", False),
        ("real_panel_joint_fit_executed", False),
    ):
        if doc.get(key) != val:
            raise ValueError(f"top-level field {key!r} must equal {val!r}")


def frozen_checks() -> dict:
    base = N.frozen_checks()
    nrc = {}
    nrc_all = True
    for rel in sorted(NRC_V1_FILES):
        exp = NRC_V1_FILES[rel]
        got = sha_file(rel)
        ok = bool(got == exp)
        nrc[rel] = {"expected": exp, "got": got, "ok": ok}
        nrc_all = nrc_all and ok
    frozen_all = bool(base.get("frozen_all_ok", False))
    old_all = bool(base.get("old_all_ok", False))
    return {
        "frozen": base.get("frozen", {}),
        "old_readonly": base.get("old_readonly", {}),
        "nrc_v1_files": nrc,
        "frozen_all_ok": frozen_all,
        "old_all_ok": old_all,
        "nrc_v1_all_ok": bool(nrc_all),
        "all_ok": bool(frozen_all and old_all and nrc_all),
        "frozen_count": base.get("frozen_count", len(base.get("frozen", {}))),
        "old_readonly_count": base.get("old_readonly_count", len(base.get("old_readonly", {}))),
        "nrc_v1_count": len(NRC_V1_FILES),
    }


def checks_summary(checks: dict) -> dict:
    return {
        "frozen_all_ok": bool(checks.get("frozen_all_ok", False)),
        "old_all_ok": bool(checks.get("old_all_ok", False)),
        "nrc_v1_all_ok": bool(checks.get("nrc_v1_all_ok", False)),
        "all_ok": bool(checks.get("all_ok", False)),
        "frozen_count": int(checks.get("frozen_count", 0)),
        "old_readonly_count": int(checks.get("old_readonly_count", 0)),
        "nrc_v1_count": int(checks.get("nrc_v1_count", 0)),
    }


def load_protocol(require_frozen_ok: bool = True):
    checks = frozen_checks()
    if require_frozen_ok and not checks["all_ok"]:
        bad = [k for k, v in checks["frozen"].items() if not v.get("ok")]
        bad += [k for k, v in checks["old_readonly"].items() if not v.get("ok")]
        bad += [k for k, v in checks["nrc_v1_files"].items() if not v.get("ok")]
        raise RuntimeError(f"frozen/read-only SHA check failed: {bad}")
    doc = load_json(PROTOCOL_PATH)
    if doc.get("schema") != "magi_hg.nrc_bridge_v1.protocol.v1":
        raise ValueError("bridge protocol schema mismatch")
    require_top_level(doc)
    if sha_file(DESIGN_DOC) != doc.get("design_sha256"):
        raise ValueError("bridge design SHA mismatch")
    design_sha = sha_file(DESIGN_DOC)
    proto_sha = sha_file(PROTOCOL_PATH)
    return doc, {
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": proto_sha,
        "design_doc": DESIGN_DOC,
        "design_sha256": design_sha,
        "frozen_checks": checks_summary(checks),
    }


def _protocol_file_sha_checks(protocol: dict) -> dict:
    out = {}
    for rel, exp in sorted(protocol.get("readonly_sources", {}).items()):
        got = sha_file(rel)
        out[rel] = {"expected": exp, "got": got, "ok": bool(got == exp)}
    return out


# ---------------------------------------------------------------------------
# Independent GH, mpmath, adaptive quadrature helpers
# ---------------------------------------------------------------------------
_GH_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def gh_nodes(order: int):
    order = int(order)
    if order not in _GH_CACHE:
        z, w = roots_hermitenorm(order)
        w = w / math.sqrt(2.0 * math.pi)
        pos = np.isfinite(z) & np.isfinite(w) & (w > 0.0)
        z = z[pos]
        w = w[pos]
        logw = np.log(w)
        _GH_CACHE[order] = (z, logw, w)
    z, logw, w = _GH_CACHE[order]
    return z.copy(), logw.copy(), w.copy()


def _chunks(total: int, size: int):
    for start in range(0, total, size):
        yield start, min(total, start + size)


def _as_1d(x):
    return np.asarray(x, dtype=np.float64).reshape(-1)


def gh_logpmf_array(lm, v, y, order: int, chunk: int = 256) -> np.ndarray:
    lm = _as_1d(lm)
    v = np.maximum(_as_1d(v), 0.0)
    y = _as_1d(y)
    if not (lm.size == v.size == y.size):
        raise ValueError("gh_logpmf_array size mismatch")
    z, logw, _w = gh_nodes(order)
    out = np.empty(lm.size, dtype=np.float64)
    const = gammaln(y + 1.0)
    for a, b in _chunks(lm.size, chunk):
        lmc = lm[a:b, None]
        vc = v[a:b]
        yc = y[a:b]
        eta = lmc + np.sqrt(vc)[:, None] * z[None, :]
        ec = np.clip(eta, -745.0, 700.0)
        lam = np.exp(ec)
        cond = yc[:, None] * ec - lam - const[a:b, None]
        out[a:b] = logsumexp(logw[None, :] + cond, axis=1)
    return out


def gh_logpmf_scalar(lm: float, v: float, y: float, order: int) -> float:
    return float(gh_logpmf_array([lm], [v], [y], order)[0])


def gh_logtail_array(lm, v, k, order: int, chunk: int = 256) -> np.ndarray:
    lm = _as_1d(lm)
    v = np.maximum(_as_1d(v), 0.0)
    if lm.size != v.size:
        raise ValueError("gh_logtail_array size mismatch")
    k = int(k)
    z, logw, _w = gh_nodes(order)
    out = np.empty(lm.size, dtype=np.float64)
    for a, b in _chunks(lm.size, chunk):
        eta = lm[a:b, None] + np.sqrt(v[a:b])[:, None] * z[None, :]
        ec = np.clip(eta, -745.0, 700.0)
        lam = np.exp(ec)
        lt = poisson.logsf(k - 1, lam)
        arr = logw[None, :] + lt
        finite = np.isfinite(arr)
        out[a:b] = np.where(finite.any(axis=1),
                            logsumexp(np.where(finite, arr, -np.inf), axis=1),
                            -np.inf)
    return out


def gh_logtail_scalar(lm: float, v: float, k: int, order: int) -> float:
    return float(gh_logtail_array([lm], [v], k, order)[0])


def gh_moments_array(lm, v, order: int, chunk: int = 256):
    lm = _as_1d(lm)
    v = np.maximum(_as_1d(v), 0.0)
    z, _logw, w = gh_nodes(order)
    mean = np.empty(lm.size, dtype=np.float64)
    var = np.empty(lm.size, dtype=np.float64)
    for a, b in _chunks(lm.size, chunk):
        eta = lm[a:b, None] + np.sqrt(v[a:b])[:, None] * z[None, :]
        lam = np.exp(np.clip(eta, -745.0, 700.0))
        m1 = lam @ w
        m2 = (lam + lam * lam) @ w
        mean[a:b] = m1
        var[a:b] = np.maximum(m2 - m1 * m1, 0.0)
    zero = v == 0.0
    if np.any(zero):
        lam0 = np.exp(np.clip(lm[zero], -745.0, 700.0))
        mean[zero] = lam0
        var[zero] = lam0
    return mean, var


def _mp_make(lm: float, v: float):
    return mp.mpf(repr(float(lm))), mp.mpf(repr(float(v)))


def mp_logpmf(lm: float, v: float, y: float, dps: int = MP_DPS) -> float:
    old = mp.mp.dps
    mp.mp.dps = int(dps)
    try:
        lmb, vb = _mp_make(lm, v)
        yint = int(round(float(y)))
        yb = mp.mpf(yint)
        sd = mp.sqrt(vb)

        def h(zm):
            e = lmb + sd * zm
            return yb * e - mp.exp(e) - mp.loggamma(yb + 1) - zm * zm / 2

        zs = np.linspace(-15.0, 15.0, 3001)
        zf = float(lm) + math.sqrt(max(float(v), 0.0)) * zs
        hf = float(y) * zf - np.exp(np.clip(zf, -745.0, 700.0)) - math.lgamma(float(y) + 1.0) - 0.5 * zs * zs
        hmax = float(np.max(hf))
        hm = mp.mpf(repr(hmax))

        def f(zm):
            return mp.exp(h(zm) - hm)

        pts = [mp.mpf(x) for x in (-15, -10, -6, -3, -1, 0, 1, 3, 6, 10, 15)]
        integral = mp.quad(f, pts, maxdegree=10)
        return float(hm + mp.log(integral) - mp.mpf("0.5") * mp.log(2 * mp.pi))
    finally:
        mp.mp.dps = old


def mp_tail(lm: float, v: float, k: int, dps: int = MP_DPS):
    old = mp.mp.dps
    mp.mp.dps = int(dps)
    try:
        lmb, vb = _mp_make(lm, v)
        sd = mp.sqrt(vb)
        kk = int(k)

        def f(zm):
            lam = mp.exp(lmb + sd * zm)
            # P(Y >= k) = regularized lower incomplete gamma P(k, lambda)
            return (mp.gammainc(kk, 0, lam, regularized=True)
                    * mp.exp(-zm * zm / 2) / mp.sqrt(2 * mp.pi))

        pts = [mp.mpf(x) for x in (-15, -10, -6, -3, -1, 0, 1, 3, 6, 10, 15)]
        val = mp.quad(f, pts, maxdegree=8)
        return val, float(val), (float(mp.log(val)) if val > 0 else None)
    finally:
        mp.mp.dps = old


def logf_logpmf(z: float, lm: float, v: float, y: float) -> float:
    sd = math.sqrt(max(float(v), 0.0))
    eta = float(lm) + sd * float(z)
    ec = min(max(eta, -745.0), 700.0)
    lam = math.exp(ec)
    return float(y) * ec - lam - math.lgamma(float(y) + 1.0) - 0.5 * float(z) * float(z) - 0.5 * LOG2PI


def logf_tail(z: float, lm: float, v: float, k: int) -> float:
    sd = math.sqrt(max(float(v), 0.0))
    eta = float(lm) + sd * float(z)
    ec = min(max(eta, -745.0), 700.0)
    lam = math.exp(ec)
    lt = float(poisson.logsf(int(k) - 1, lam))
    if not math.isfinite(lt):
        return -math.inf
    return lt - 0.5 * float(z) * float(z) - 0.5 * LOG2PI


_QUAD_BREAKS = (-40.0, -30.0, -20.0, -15.0, -10.0, -6.0, -3.0, -1.0, 0.0,
                1.0, 3.0, 6.0, 10.0, 15.0, 20.0, 30.0, 40.0)


def global_quad_logint(fun, zmax: float = 40.0, n: int = 16001) -> float:
    zs = np.linspace(-zmax, zmax, n)
    vals = np.array([fun(float(z)) for z in zs], dtype=np.float64)
    hmax = float(np.nanmax(vals))
    if not math.isfinite(hmax):
        return -math.inf
    pts = [p for p in _QUAD_BREAKS if -zmax <= p <= zmax]

    def g(z):
        if z <= -zmax or z >= zmax:
            return 0.0
        val = fun(float(z))
        if not math.isfinite(val) or val - hmax < -745.0:
            return 0.0
        return math.exp(val - hmax)

    integral = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        val, _err = quad(g, a, b, epsabs=1e-13, epsrel=1e-12, limit=200)
        integral += val
    if integral <= 0.0 or not math.isfinite(integral):
        return -math.inf
    return hmax + math.log(integral)


def mode_quad_logint(fun, zmax: float = 40.0, width: float = 15.0) -> float:
    zs = np.linspace(-zmax, zmax, 6001)
    vals = np.array([fun(float(z)) for z in zs], dtype=np.float64)
    finite = np.isfinite(vals)
    if not np.any(finite):
        return -math.inf
    idx = int(np.nanargmax(np.where(finite, vals, -np.inf)))
    a = float(zs[max(0, idx - 1)])
    b = float(zs[min(len(zs) - 1, idx + 1)])
    res = minimize_scalar(lambda z: -fun(float(z)), bounds=(a, b),
                          method="bounded", options={"xatol": 1e-12})
    mode = float(res.x)
    hmax = float(fun(mode))
    if not math.isfinite(hmax):
        return -math.inf
    lo = max(-zmax, mode - width)
    hi = min(zmax, mode + width)

    def g(z):
        val = fun(float(z))
        if not math.isfinite(val) or val - hmax < -745.0:
            return 0.0
        return math.exp(val - hmax)

    i1, _e1 = quad(g, lo, mode, epsabs=1e-13, epsrel=1e-12, limit=200)
    i2, _e2 = quad(g, mode, hi, epsabs=1e-13, epsrel=1e-12, limit=200)
    integral = i1 + i2
    if integral <= 0.0 or not math.isfinite(integral):
        return -math.inf
    return hmax + math.log(integral)


def analytic_log_lognormal_poisson_moments(lm, v):
    lm = _as_1d(lm)
    v = np.maximum(_as_1d(v), 0.0)
    mean = np.exp(np.clip(lm + 0.5 * v, -745.0, 700.0))
    var = mean + mean * mean * np.maximum(np.expm1(v), 0.0)
    return mean, var


# ---------------------------------------------------------------------------
# No-jitter block mode solvers and Laplace objective/gradient
# ---------------------------------------------------------------------------
def _tensor_z(z_init, T: int, k: int):
    if z_init is None:
        return torch.zeros(T * k, dtype=torch.float64)
    return torch.as_tensor(np.asarray(z_init, dtype=np.float64)).reshape(-1).clone()


def _as_Y_tensor(Y_t):
    if torch.is_tensor(Y_t):
        return Y_t.to(dtype=torch.float64)
    return torch.as_tensor(np.asarray(Y_t), dtype=torch.float64)


def solve_mode_exact(th, Y_t, model: str = MODEL, k: int = K_DIM, n: int = N_OBS,
                     dt: float = DT, z_init=None, max_iter: int = 80,
                     tol: float = 1e-12) -> dict:
    Y_t = _as_Y_tensor(Y_t)
    th_t = torch.as_tensor(np.asarray(th, dtype=np.float64), dtype=torch.float64)
    T = int(Y_t.shape[0])
    z = _tensor_z(z_init, T, k)
    par = N.unpack_params(th_t, k, n, model)
    converged = False
    indefinite = False
    detail = ""
    it = 0
    steps = 0
    for it in range(1, max_iter + 1):
        bc = L.block_components(Y_t, z.reshape(T, k), par, model, dt, "exact")
        g = bc["grad"].reshape(-1)
        gn = float(g.abs().max())
        if gn <= tol:
            converged = True
            break
        try:
            d = L.block_solve(bc["D"], bc["U"], bc["L"], g, k)
        except Exception as exc:  # non-positive-definite block Hessian
            indefinite = True
            detail = f"mode_solver:{type(exc).__name__}:{str(exc)[:200]}"
            break
        gd = float((g * d).sum())
        val = float(bc["logjoint"])
        step = 1.0
        accepted = False
        for _ in range(30):
            zt = z + d * step
            lj = float(L.block_components(
                Y_t, zt.reshape(T, k), par, model, dt, "exact")["logjoint"])
            if lj >= val + 1e-4 * step * gd or lj >= val:
                z = zt
                accepted = True
                steps += 1
                break
            step *= 0.5
        if not accepted:
            break
    bc = L.block_components(Y_t, z.reshape(T, k), par, model, dt, "exact")
    g = bc["grad"].reshape(-1)
    gn = float(g.abs().max())
    if gn <= tol:
        converged = True
    if not indefinite:
        try:
            L.block_factor(bc["D"], bc["U"], bc["L"])
        except Exception as exc:
            indefinite = True
            detail = f"mode_hessian:{type(exc).__name__}:{str(exc)[:200]}"
    return {
        "z": z.detach(),
        "logjoint": float(bc["logjoint"]),
        "gz_inf": gn,
        "iters": int(it),
        "accepted_steps": int(steps),
        "converged": bool(converged),
        "indefinite": bool(indefinite),
        "indefinite_detail": detail,
        "solver": "exact_hessian_newton_no_jitter",
    }


def solve_mode_fisher(th, Y_t, model: str = MODEL, k: int = K_DIM, n: int = N_OBS,
                      dt: float = DT, z_init=None, max_iter: int = 200,
                      tol: float = 1e-9) -> dict:
    Y_t = _as_Y_tensor(Y_t)
    th_t = torch.as_tensor(np.asarray(th, dtype=np.float64), dtype=torch.float64)
    T = int(Y_t.shape[0])
    z = _tensor_z(z_init, T, k)
    par = N.unpack_params(th_t, k, n, model)
    indefinite = False
    detail = ""
    converged = False
    steps = 0
    it = 0
    bc = L.block_components(Y_t, z.reshape(T, k), par, model, dt, "fisher")
    g = bc["grad"].reshape(-1)
    gnorm = float(g.norm())
    ginf = float(g.abs().max())
    for it in range(1, max_iter + 1):
        if ginf <= tol:
            converged = True
            break
        try:
            dvec = L.block_solve(bc["D"], bc["U"], bc["L"], g, k)
        except Exception as exc:
            indefinite = True
            detail = f"mode_solver:{type(exc).__name__}:{str(exc)[:200]}"
            break
        st = 1.0
        accepted = False
        for _ls in range(30):
            zt = z + dvec * st
            bct = L.block_components(Y_t, zt.reshape(T, k), par, model, dt, "fisher")
            gt = bct["grad"].reshape(-1)
            gn2 = float(gt.norm())
            ginf2 = float(gt.abs().max())
            if gn2 < gnorm * (1.0 - 1e-4 * st):
                z = zt
                bc = bct
                g = gt
                gnorm = gn2
                ginf = ginf2
                steps += 1
                accepted = True
                break
            st *= 0.5
        if not accepted:
            break
    bc = L.block_components(Y_t, z.reshape(T, k), par, model, dt, "fisher")
    g = bc["grad"].reshape(-1)
    gnorm = float(g.norm())
    ginf = float(g.abs().max())
    if ginf <= tol:
        converged = True
    if not indefinite:
        try:
            L.block_factor(bc["D"], bc["U"], bc["L"])
        except Exception as exc:
            indefinite = True
            detail = f"mode_hessian:{type(exc).__name__}:{str(exc)[:200]}"
    # Separate exact-Hessian SPD check at the returned mode (no jitter).
    exact_spd = True
    exact_detail = ""
    try:
        bc_ex = L.block_components(Y_t, z.reshape(T, k), par, model, dt, "exact")
        L.block_factor(bc_ex["D"], bc_ex["U"], bc_ex["L"])
    except Exception as exc:
        exact_spd = False
        exact_detail = f"exact_hessian:{type(exc).__name__}:{str(exc)[:200]}"
    return {
        "z": z.detach(),
        "logjoint": float(bc["logjoint"]),
        "gz_inf": ginf,
        "gz_l2": gnorm,
        "iters": int(it),
        "accepted_steps": int(steps),
        "converged": bool(converged),
        "indefinite": bool(indefinite),
        "indefinite_detail": detail,
        "fisher_hessian_spd": bool(not indefinite),
        "exact_hessian_spd": bool(exact_spd),
        "exact_indefinite_detail": exact_detail,
        "solver": "fisher_hessian_gradient_norm_ls_no_jitter",
    }


def _solve_mode_dispatch(th, Y_t, mode: str, model: str, k: int, n: int, dt: float,
                         z_init, tol_exact: float, tol_fisher: float,
                         max_iter_exact: int, max_iter_fisher: int) -> dict:
    if mode == "exact":
        return solve_mode_exact(th, Y_t, model, k, n, dt, z_init=z_init,
                                max_iter=max_iter_exact, tol=tol_exact)
    if mode == "fisher":
        return solve_mode_fisher(th, Y_t, model, k, n, dt, z_init=z_init,
                                 max_iter=max_iter_fisher, tol=tol_fisher)
    raise ValueError(f"unknown mode solver: {mode}")


def objective_and_grad(th, Y_t, model: str = MODEL, k: int = K_DIM, n: int = N_OBS,
                       dt: float = DT, z_init=None, mode: str = "exact",
                       corr: str = "exact", need_grad: bool = True,
                       tol_exact: float = 1e-12, tol_fisher: float = 1e-9,
                       max_iter_exact: int = 80, max_iter_fisher: int = 200) -> dict:
    Y_t = _as_Y_tensor(Y_t)
    T = int(Y_t.shape[0])
    th = torch.as_tensor(np.asarray(th, dtype=np.float64), dtype=torch.float64)
    ms = _solve_mode_dispatch(th, Y_t, mode, model, k, n, dt, z_init,
                              tol_exact, tol_fisher, max_iter_exact, max_iter_fisher)
    if ms["indefinite"]:
        return {"ok": False, "reason": "mode_indefinite", "detail": ms.get("indefinite_detail", ""),
                "stage": "mode_solver", "mode": ms}
    if mode == "fisher" and not ms.get("exact_hessian_spd", True):
        return {"ok": False, "reason": "exact_hessian_indefinite",
                "detail": ms.get("exact_indefinite_detail", ""),
                "stage": "mode_hessian_exact", "mode": ms}
    z0 = ms["z"].reshape(-1)
    with torch.no_grad():
        par0 = N.unpack_params(th, k, n, model)
        bc0 = L.block_components(Y_t, z0.reshape(T, k), par0, model, dt, corr)
        try:
            L.block_factor(bc0["D"], bc0["U"], bc0["L"])
            ld0 = L.block_logdet(bc0["D"], bc0["U"], bc0["L"])
        except Exception as exc:
            return {"ok": False, "reason": "corr_indefinite",
                    "detail": f"corr:{type(exc).__name__}:{str(exc)[:200]}",
                    "stage": "corr_indefinite", "mode": ms}
        lj0 = float(bc0["logjoint"])
        F = float(lj0 - 0.5 * ld0 + 0.5 * T * k * TWO_PI_LOG)
    base = {
        "ok": True,
        "F": F,
        "logjoint": lj0,
        "logdet": float(ld0),
        "mode": ms,
        "mode_solver": mode,
        "laplace_correction": corr,
    }
    if not need_grad:
        return base
    try:
        thv = th.clone().requires_grad_(True)
        zv = z0.clone().detach()
        lj_fixed = L.torch_logjoint(zv, thv, Y_t, model, k, n, dt)
        par = N.unpack_params(thv, k, n, model)
        bc = L.block_components(Y_t, zv.reshape(T, k), par, model, dt, corr)
        ld, _S, _Lc = L.block_factor(bc["D"], bc["U"], bc["L"])
        Fv = lj_fixed - 0.5 * ld + 0.5 * T * k * TWO_PI_LOG
        gfix = torch.autograd.grad(Fv, thv, retain_graph=True)[0].detach()
    except Exception as exc:
        return {"ok": False, "reason": "corr_indefinite_grad",
                "detail": f"corr_grad:{type(exc).__name__}:{str(exc)[:200]}",
                "stage": "corr_indefinite_grad", "mode": ms}
    try:
        zreq = z0.clone().detach().requires_grad_(True)
        lj_z = L.torch_logjoint(zreq, th.detach(), Y_t, model, k, n, dt)
        par_z = N.unpack_params(th.detach(), k, n, model)
        bcz = L.block_components(Y_t, zreq.reshape(T, k), par_z, model, dt, corr)
        ldz, _S2, _L2 = L.block_factor(bcz["D"], bcz["U"], bcz["L"])
        gz = torch.autograd.grad(lj_z, zreq, create_graph=True)[0]
        ldgz = torch.autograd.grad(ldz, zreq, retain_graph=True)[0]
        a = (gz - 0.5 * ldgz).detach()
        par_s = N.unpack_params(th.detach(), k, n, model)
        bcs = L.block_components(Y_t, z0.reshape(T, k), par_s, model, dt, "exact")
        try:
            u = L.block_solve(bcs["D"], bcs["U"], bcs["L"], a, k)
        except Exception as exc:
            return {"ok": False, "reason": "mode_hessian_indefinite_grad",
                    "detail": f"exact_implicit:{type(exc).__name__}:{str(exc)[:200]}",
                    "stage": "mode_hessian_indefinite_grad", "mode": ms}
        thv2 = th.clone().requires_grad_(True)
        z2 = z0.clone().detach().requires_grad_(True)
        lj2 = L.torch_logjoint(z2, thv2, Y_t, model, k, n, dt)
        gz2 = torch.autograd.grad(lj2, z2, create_graph=True)[0]
        imp = torch.autograd.grad((u.detach() * gz2).sum(), thv2)[0].detach()
    except Exception as exc:
        return {"ok": False, "reason": "implicit_grad_error",
                "detail": f"implicit:{type(exc).__name__}:{str(exc)[:200]}",
                "stage": "implicit_grad_error", "mode": ms}
    g = (gfix + imp).detach().cpu().numpy().astype(np.float64)
    base.update({
        "grad": g,
        "g_fixed": gfix.cpu().numpy().astype(np.float64),
        "g_impl": imp.cpu().numpy().astype(np.float64),
        "norm_g": float(np.linalg.norm(g)),
        "obj_grad_z_inf": float(torch.max(torch.abs(a)).item()),
    })
    return base


# ---------------------------------------------------------------------------
# Packed <-> full symmetric gradient conversions
# ---------------------------------------------------------------------------
def pack_grads_full_to_packed(grads: dict, k: int, n: int, model: str = MODEL) -> np.ndarray:
    A = np.asarray(grads["A"], dtype=np.float64)
    Q = np.asarray(grads["Q"], dtype=np.float64)
    V0 = np.asarray(grads["V0"], dtype=np.float64)
    mu0 = np.asarray(grads["mu0"], dtype=np.float64)
    C = np.asarray(grads["C"], dtype=np.float64)
    b = np.asarray(grads["b"], dtype=np.float64)
    if A.shape != (k, k) or Q.shape != (k, k) or V0.shape != (k, k):
        raise ValueError("pack_grads_full_to_packed matrix shape mismatch")
    if C.shape != (n, k) or b.shape != (n,) or mu0.shape != (k,):
        raise ValueError("pack_grads_full_to_packed vector shape mismatch")
    vals = []
    vals.extend(A.reshape(-1).tolist())
    for mat in (Q, V0):
        for i in range(k):
            for j in range(i + 1):
                vals.append(float(mat[i, j] * (1.0 if i == j else 2.0)))
    vals.extend(mu0.reshape(-1).tolist())
    vals.extend(C.reshape(-1).tolist())
    vals.extend(b.reshape(-1).tolist())
    if model == "E3":
        raise ValueError("E3 not used in Bridge")
    return np.asarray(vals, dtype=np.float64)


def unpack_packed_grad_to_full(gpack, k: int, n: int, model: str = MODEL) -> dict:
    g = np.asarray(gpack, dtype=np.float64).reshape(-1)
    expected = k * k + k * (k + 1) // 2 * 2 + k + n * k + n
    if model == "E3":
        expected += n
    if g.size != expected:
        raise ValueError(f"packed gradient length mismatch {g.size} != {expected}")
    idx = 0
    A = g[idx:idx + k * k].reshape(k, k).copy()
    idx += k * k
    mats = {}
    for name in ("Q", "V0"):
        M = np.zeros((k, k), dtype=np.float64)
        for i in range(k):
            for j in range(i + 1):
                val = g[idx + i * (i + 1) // 2 + j]
                if i == j:
                    M[i, i] = val
                else:
                    half = 0.5 * val
                    M[i, j] = half
                    M[j, i] = half
        idx += k * (k + 1) // 2
        mats[name] = M
    mu0 = g[idx:idx + k].copy()
    idx += k
    C = g[idx:idx + n * k].reshape(n, k).copy()
    idx += n * k
    b = g[idx:idx + n].copy()
    idx += n
    return {"A": A, "Q": mats["Q"], "V0": mats["V0"], "mu0": mu0, "C": C, "b": b}


# ---------------------------------------------------------------------------
# Data, filter/decoder reconstruction shared by B2 and B4
# ---------------------------------------------------------------------------
def raw_float64_sha(arr) -> str:
    import hashlib
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    return hashlib.sha256(a.tobytes()).hexdigest()


def raw_int64_sha(arr) -> str:
    import hashlib
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.int64))
    return hashlib.sha256(a.tobytes()).hexdigest()


def cache_sha() -> str:
    return sha_file(COUNT_CACHE)


def load_counts(animal: str) -> dict:
    data = np.load(COUNT_CACHE)
    return {
        "Yfull": np.asarray(data[f"{animal}_Yfull"], dtype=np.int64),
        "Yprobes": np.asarray(data[f"{animal}_Yprobes"], dtype=np.int64),
        "Yfit": np.asarray(data[f"{animal}_Yfit"], dtype=np.int64),
    }


def forecast_from_filter(ms, Ps, A, Q, W, a, origins=ORIGINS, horizon=HORIZON):
    ms = np.asarray(ms, dtype=np.float64)
    Ps = np.asarray(Ps, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    O = len(origins)
    m = W.shape[0]
    eta = np.empty((O, horizon, m), dtype=np.float64)
    vp = np.empty((O, horizon, m), dtype=np.float64)
    for oi, r0 in enumerate(origins):
        r0 = int(r0)
        m_pred = ms[r0 - 1].copy()
        P_prev = Ps[r0 - 1]
        P_pred = 0.5 * (P_prev + P_prev.T)
        for hi in range(horizon):
            m_pred = A @ m_pred
            P_pred = A @ P_pred @ A.T + Q
            P_pred = 0.5 * (P_pred + P_pred.T)
            eta[oi, hi] = a + W @ m_pred
            vp[oi, hi] = np.einsum("ij,jk,ik->i", W, P_pred, W)
    return eta, vp


def reconstruct_filter(animal: str, params_archived: dict):
    counts = load_counts(animal)
    hist_full = counts["Yfull"].astype(np.float64)
    par = params_archived
    A = np.asarray(par["A"], dtype=np.float64)
    Q_calc = np.asarray(par["Q_calc"], dtype=np.float64)
    C_pool = np.asarray(par["C_pool"], dtype=np.float64)
    b_pool = np.asarray(par["b_pool"], dtype=np.float64)
    mu0 = np.asarray(par["mu0"], dtype=np.float64)
    V0 = np.asarray(par["V0"], dtype=np.float64)
    filter_params = {"A": A, "Q": Q_calc, "C": C_pool, "b": b_pool,
                     "mu0": mu0, "V0": V0}
    n_steps = int(max(ORIGINS))
    _, _, ms, Ps = p2c.filter_history_masked(
        hist_full[:, POOL], filter_params, "poisson", float(DT), [],
        return_series=True, n_steps=n_steps,
    )
    ms = np.asarray(ms, dtype=np.float64)
    Ps = np.asarray(Ps, dtype=np.float64)
    plugin_dec = p2o.fit_probe_decoders(
        ms[:FIT_BINS], hist_full[:FIT_BINS], PROBES, float(DT)
    )
    plugin_a = np.asarray(plugin_dec["a"], dtype=np.float64)
    plugin_W = np.asarray(plugin_dec["W"], dtype=np.float64)
    arch_W = np.asarray(par["decoder_W_plugin"], dtype=np.float64)
    arch_a = np.asarray(par["decoder_a_plugin"], dtype=np.float64)
    dec_diff_W = float(np.max(np.abs(plugin_W - arch_W)))
    dec_diff_a = float(np.max(np.abs(plugin_a - arch_a)))
    return {
        "Yfull": counts["Yfull"],
        "hist_full": hist_full,
        "params": par,
        "A": A, "Q_calc": Q_calc, "C_pool": C_pool, "b_pool": b_pool,
        "mu0": mu0, "V0": V0,
        "ms": ms, "Ps": Ps,
        "plugin_W": plugin_W, "plugin_a": plugin_a,
        "decoder_W_max_abs_diff": dec_diff_W,
        "decoder_a_max_abs_diff": dec_diff_a,
        "decoder_max_abs_diff": max(dec_diff_W, dec_diff_a),
    }


def select_s3_scales(eta_train, vp_train, obs_train, tie_tol: float = S3_TIE_TOL,
                     gh_order: int = 1024):
    vp = np.maximum(np.asarray(vp_train, dtype=np.float64), 0.0)
    selected = []
    per_probe = {}
    for ui, probe in enumerate(PROBES):
        eb = np.asarray(eta_train[:, :, ui], dtype=np.float64)
        vv = vp[:, :, ui]
        yy = np.asarray(obs_train[:, :, ui], dtype=np.float64)
        lm0 = DT_LOG() + eb
        mu_tr = np.exp(np.clip(lm0 + 0.5 * vv, -745.0, 700.0))
        y_flat = yy.reshape(-1)
        nll_by_s = []
        for s in S3_S_GRID:
            if s == 0.0:
                ec = np.clip(np.log(np.maximum(mu_tr.reshape(-1), 1e-300)), -745.0, 700.0)
                mu = np.exp(ec)
                lp = y_flat * ec - mu - gammaln(y_flat + 1.0)
            else:
                lm_s = (lm0 - 0.5 * (s - 1.0) * vv).reshape(-1)
                v_s = (s * vv).reshape(-1)
                lp = gh_logpmf_array(lm_s, v_s, y_flat, gh_order)
            lp = np.maximum(lp, LOG_NLL_FLOOR)
            nll_by_s.append(float(np.mean(-lp.reshape(yy.shape))))
        best_idx = 0
        best_val = nll_by_s[0]
        for idx in range(1, len(S3_S_GRID)):
            if nll_by_s[idx] < best_val - tie_tol:
                best_val = nll_by_s[idx]
                best_idx = idx
        best_s = float(S3_S_GRID[best_idx])
        selected.append(best_s)
        per_probe[str(probe)] = {
            "s_selected": best_s,
            "selected_grid_index": int(best_idx),
            "train_nll_by_s": [float(x) for x in nll_by_s],
            "train_nll_mean": float(best_val),
        }
    s_vec = np.asarray(selected, dtype=np.float64)
    target_min = int(min(S3_TRAIN_ORIGINS))
    target_max = int(max(S3_TRAIN_ORIGINS) + S3_TRAIN_HORIZON - 1)
    meta = {
        "per_probe": per_probe,
        "s_selected_by_probe": [float(x) for x in selected],
        "s_selected_mean": float(np.mean(s_vec)),
        "s_selected_min": float(np.min(s_vec)),
        "s_selected_max": float(np.max(s_vec)),
        "n_zero": int(np.sum(s_vec == 0.0)),
        "n_one": int(np.sum(s_vec == 1.0)),
        "no_eval_window_data_used": bool(
            target_max <= FIT_BINS - 1 and target_max < min(ORIGINS)
            and target_max < TOTAL_BINS),
        "train_origins": [int(x) for x in S3_TRAIN_ORIGINS],
        "train_horizon": int(S3_TRAIN_HORIZON),
        "train_window_min_origin": target_min,
        "train_window_max_target_bin": target_max,
        "fit_bins": int(FIT_BINS),
        "s_grid": [float(x) for x in S3_S_GRID],
        "tie_tol": float(tie_tol),
        "gh_order": int(gh_order),
    }
    return selected, meta


def DT_LOG() -> float:
    return math.log(DT)


def build_animal_arm_data(animal: str, p0b_cell: dict, gh_order_select: int = 1024):
    rec = reconstruct_filter(animal, p0b_cell["params"])
    eta_eval, v_raw_eval = forecast_from_filter(
        rec["ms"], rec["Ps"], rec["A"], rec["Q_calc"], rec["plugin_W"],
        rec["plugin_a"], ORIGINS, HORIZON)
    v_eval = np.maximum(v_raw_eval, 0.0)
    obs_future = np.stack(
        [rec["hist_full"][int(r0):int(r0) + HORIZON, PROBES] for r0 in ORIGINS],
        axis=0,
    ).astype(np.float64)
    eta_train, v_raw_train = forecast_from_filter(
        rec["ms"], rec["Ps"], rec["A"], rec["Q_calc"], rec["plugin_W"],
        rec["plugin_a"], S3_TRAIN_ORIGINS, S3_TRAIN_HORIZON)
    obs_train = np.stack(
        [[rec["hist_full"][int(r0) + hi, PROBES] for hi in range(S3_TRAIN_HORIZON)]
         for r0 in S3_TRAIN_ORIGINS],
        axis=0,
    ).astype(np.float64)
    s_list, s_meta = select_s3_scales(eta_train, np.maximum(v_raw_train, 0.0),
                                      obs_train, gh_order=gh_order_select)
    s_vec = np.asarray(s_list, dtype=np.float64)
    arch_s = [float(x) for x in p0b_cell["s3_calibration"]["s_selected_by_probe"]]
    return {
        "animal": animal,
        "rec": rec,
        "eta_eval": eta_eval,
        "v_raw_eval": v_raw_eval,
        "v_eval": v_eval,
        "obs_future": obs_future,
        "y_flat": obs_future.reshape(-1),
        "s_vec": s_vec,
        "s_list": [float(x) for x in s_list],
        "s_meta": s_meta,
        "archived_s": arch_s,
        "s_match": bool([float(x) for x in s_list] == arch_s),
        "s_max_abs_diff": float(np.max(np.abs(s_vec - np.asarray(arch_s, dtype=np.float64)))),
    }


def arm_logmean_var(eta_eval, v_eval, s_vec, arm: str):
    eta_eval = np.asarray(eta_eval, dtype=np.float64)
    v_eval = np.maximum(np.asarray(v_eval, dtype=np.float64), 0.0)
    if arm == "S2":
        lm = DT_LOG() + eta_eval
        vv = v_eval
    elif arm == "S3":
        s = np.asarray(s_vec, dtype=np.float64)
        lm = DT_LOG() + eta_eval - 0.5 * (s[None, None, :] - 1.0) * v_eval
        vv = s[None, None, :] * v_eval
    else:
        raise ValueError(f"unsupported B2/B4 arm: {arm}")
    return lm, vv


def b4_seed(*parts) -> int:
    import hashlib
    payload = B4_SEED_PREFIX + "|" + "|".join(str(p) for p in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], 16) % (2 ** 31)


def safe_float(x, cap: float = 1e300):
    x = float(x)
    if not math.isfinite(x):
        return None
    if abs(x) > cap:
        return math.copysign(cap, x)
    return x

def bridge_protocol_context():
    """Load frozen Bridge protocol and verify all local SHA checks."""
    protocol, info = load_protocol(require_frozen_ok=True)
    protocol_sha = info["protocol_sha256"]
    readonly = _protocol_file_sha_checks(protocol)
    readonly_all_ok = bool(all(v["ok"] for v in readonly.values()))
    frozen = info["frozen_checks"]
    return protocol, info, {
        "protocol_path": info["protocol_path"],
        "protocol_sha256": protocol_sha,
        "protocol_sha_expected": EXPECTED_PROTOCOL_SHA,
        "protocol_sha_ok": bool(protocol_sha == EXPECTED_PROTOCOL_SHA),
        "design_doc": info["design_doc"],
        "design_sha256": info["design_sha256"],
        "design_sha_ok": bool(info["design_sha256"] == protocol.get("design_sha256")),
        "frozen_checks": frozen,
        "readonly_all_ok": readonly_all_ok,
        "readonly_count": len(readonly),
        "readonly": readonly,
        "all_ok": bool(
            protocol_sha == EXPECTED_PROTOCOL_SHA
            and info["design_sha256"] == protocol.get("design_sha256")
            and readonly_all_ok
            and frozen.get("all_ok", False)
        ),
    }


def implicit_block_gradient(theta, z, Y_t, model: str = MODEL, k: int = K_DIM,
                            n: int = N_OBS, dt: float = DT) -> dict:
    """Independent block-tridiagonal exact-Hessian implicit gradient audit.

    Implements g_impl = -0.5 * (d logdet(H_exact)/dz)^T H_exact^{-1} d2l/dtheta dz.
    The inverse solve uses the exact block-tridiagonal Hessian via
    L.block_components/block_solve; d logdet/dz is obtained by autograd on the
    dense exact Hessian, matching the AD formula's definition.  A diagnostic
    variant obtains d logdet/dz by autograd through block_factor as well.
    """
    Y_t = _as_Y_tensor(Y_t)
    th = torch.as_tensor(np.asarray(theta, dtype=np.float64), dtype=torch.float64)
    z0 = torch.as_tensor(np.asarray(z, dtype=np.float64), dtype=torch.float64).reshape(-1)
    T = int(Y_t.shape[0])
    par0 = N.unpack_params(th, k, n, model)

    def gz_of_theta(thf):
        zc = z0.detach().clone().requires_grad_(True)
        g = torch.autograd.grad(
            L.torch_logjoint(zc, thf, Y_t, model, k, n, dt),
            zc, create_graph=True)[0]
        return g

    cross = torch.autograd.functional.jacobian(gz_of_theta, th)

    zr_dense = z0.detach().clone().requires_grad_(True)

    def lj_zz2(zz):
        return L.torch_logjoint(zz, th.detach(), Y_t, model, k, n, dt)

    H_dense = -torch.autograd.functional.hessian(lj_zz2, zr_dense, create_graph=True)
    sign_dense, ld_dense = torch.linalg.slogdet(H_dense)
    a_dense = torch.autograd.grad(ld_dense, zr_dense)[0].detach()
    bc = L.block_components(Y_t, z0.reshape(T, k), par0, model, dt, "exact")
    u_dense = L.block_solve(bc["D"], bc["U"], bc["L"], a_dense, k).detach()
    g_impl_block = (-0.5 * (u_dense @ cross)).detach().numpy()

    zr_block = z0.detach().clone().requires_grad_(True)

    def logdet_block_z(zz):
        par = N.unpack_params(th.detach(), k, n, model)
        b = L.block_components(Y_t, zz.reshape(T, k), par, model, dt, "exact")
        ld, _, _ = L.block_factor(b["D"], b["U"], b["L"])
        return ld

    ld_block = logdet_block_z(zr_block)
    a_block = torch.autograd.grad(ld_block, zr_block)[0].detach()
    u_block = L.block_solve(bc["D"], bc["U"], bc["L"], a_block, k).detach()
    g_impl_blockfactor = (-0.5 * (u_block @ cross)).detach().numpy()
    return {
        "method": (
            "block exact Hessian blocks from L.block_components(...,'exact') and "
            "H^{-1} via L.block_solve; d logdet(H)/dz from dense exact Hessian "
            "autograd; cross from jacobian of exact gradient wrt theta"
        ),
        "g_impl_block": g_impl_block,
        "g_impl_blockfactor_logdet_diag": g_impl_blockfactor,
        "ld_grad_z_dense_norm": float(a_dense.norm()),
        "ld_grad_z_block_norm": float(a_block.norm()),
        "ld_grad_z_dense_vs_block_max_abs": float((a_dense - a_block).abs().max()),
        "u_norm": float(u_dense.norm()),
        "cross_fro": float(cross.norm()),
        "dense_logdet_sign": float(sign_dense.detach()),
        "dense_logdet_value": float(ld_dense.detach()),
        "block_logdet_value": float(ld_block.detach()),
    }
