"""MAGI-HG STCA v1 independent common helpers (new files only).

Only explicitly allowed read-only Bridge helpers from nrc_bridge_common are
reused.  All GH/adaptive/old-semantics/metric/NB helpers are independent.
"""
from __future__ import annotations

import copy
import datetime
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
from scipy.integrate import quad
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial.distance import pdist
from scipy.special import betainc, gammainc, gammaln, logsumexp, ndtr, roots_hermitenorm
from scipy.stats import poisson

from experiments.magi_hg_round import nrc_bridge_common as B

PROTOCOL_PATH = "results/magi_hg/stca_v1_protocol.json"
EXPECTED_DESIGN_SHA = "43bbf4ac9baedc25d3716a353ef3374959ab892e189df258191581dda8cde822"
EXPECTED_PROTOCOL_SHA = "ff9906290b8d143463fefc868919d0eb2689cf0456beb5e56bac83cbbabbac3c"
JOINT_SEED_PREFIX = "magi_hg.stca_v1.joint|"
JENSEN_SEED_PREFIX = "magi_hg.stca_v1.jensen|"
SEED_RULE = (
    "p=prefix if prefix.endswith('|') else prefix+'|'; "
    "payload=p+'|'.join(str(x) for x in parts); "
    "int.from_bytes(sha256(payload.encode('utf-8')).digest()[:8],'big')%(2**31-1); "
    "exactly one separator after protocol prefix"
)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, obj) -> None:
    B.write_json(path, obj)


def all_finite(obj) -> bool:
    return bool(B.all_finite(obj))


def sf(x):
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def stca_seed(prefix: str, *parts) -> int:
    p = str(prefix)
    if not p.endswith("|"):
        p = p + "|"
    payload = p + "|".join(str(x) for x in parts)
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big") % (2**31 - 1)


def load_protocol() -> dict:
    return load_json(PROTOCOL_PATH)


def verify_frozen(protocol: dict) -> dict:
    mismatches = []
    def check_map(name: str, mapping: dict) -> dict:
        bad = []
        for path, exp in sorted(mapping.items()):
            try:
                got = sha_file(path)
            except Exception as exc:
                got = f"ERROR:{type(exc).__name__}"
            if got != exp:
                bad.append({"path": path, "expected": exp, "got": got})
        mismatches.extend({"group": name, **b} for b in bad)
        return {"count": len(mapping), "all_ok": len(bad) == 0, "mismatches": bad}

    design_sha = sha_file(protocol["design_doc"])
    design_ok = design_sha == EXPECTED_DESIGN_SHA == protocol["design_sha256"]
    protocol_sha = sha_file(PROTOCOL_PATH)
    protocol_ok = protocol_sha == EXPECTED_PROTOCOL_SHA
    groups = {
        "frozen": check_map("frozen", protocol["frozen_expected"]),
        "old_readonly": check_map("old_readonly", protocol["old_readonly_expected"]),
        "nrc_v1": check_map("nrc_v1", protocol["nrc_v1_protected"]),
        "bridge_frozen": check_map("bridge_frozen", protocol["bridge_frozen_expected"]),
        "stca_readonly_extra": check_map("stca_readonly_extra", protocol["stca_readonly_extra"]),
    }
    ro_bad = []
    for ent in protocol["readonly_sources"]:
        path = ent["path"]
        try:
            got = sha_file(path)
        except Exception as exc:
            got = f"ERROR:{type(exc).__name__}"
        if got != ent["sha256"]:
            ro_bad.append({"path": path, "expected": ent["sha256"], "got": got})
    mismatches.extend({"group": "readonly_sources", **b} for b in ro_bad)
    all_ok = (design_ok and protocol_ok and len(mismatches) == 0
              and all(g["all_ok"] for g in groups.values()))
    return {
        "all_ok": bool(all_ok),
        "design_sha_ok": bool(design_ok),
        "design_sha256": design_sha,
        "protocol_sha_ok": bool(protocol_ok),
        "protocol_sha256": protocol_sha,
        "frozen_all_ok": bool(groups["frozen"]["all_ok"]),
        "frozen_count": groups["frozen"]["count"],
        "old_all_ok": bool(groups["old_readonly"]["all_ok"]),
        "old_readonly_count": groups["old_readonly"]["count"],
        "nrc_v1_all_ok": bool(groups["nrc_v1"]["all_ok"]),
        "nrc_v1_count": groups["nrc_v1"]["count"],
        "bridge_frozen_all_ok": bool(groups["bridge_frozen"]["all_ok"]),
        "bridge_frozen_count": groups["bridge_frozen"]["count"],
        "stca_readonly_extra_all_ok": bool(groups["stca_readonly_extra"]["all_ok"]),
        "stca_readonly_extra_count": groups["stca_readonly_extra"]["count"],
        "readonly_sources_all_ok": len(ro_bad) == 0,
        "readonly_sources_count": len(protocol["readonly_sources"]),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:20],
        "_group_details": groups,
    }


def frozen_checks_public(fc: dict) -> dict:
    out = {k: v for k, v in fc.items() if k != "_group_details"}
    return out


def bridge_sources_from_protocol(protocol: dict) -> dict:
    return {e["path"]: e["sha256"] for e in protocol["readonly_sources"]}


def bridge_context():
    proto, info, info2 = B.bridge_protocol_context()
    return proto, info, info2


# ---------------------------------------------------------------------------
# Independent numerical helpers
# ---------------------------------------------------------------------------
_GH_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def gh_nodes(order: int):
    order = int(order)
    if order not in _GH_CACHE:
        z, w = roots_hermitenorm(order)
        w = w / math.sqrt(2.0 * math.pi)
        keep = np.isfinite(z) & np.isfinite(w) & (w > 0.0)
        z, w = z[keep].copy(), w[keep].copy()
        _GH_CACHE[order] = (z, w, np.log(w))
    return _GH_CACHE[order]


def gh_logpmf(lm, v, y, order: int = 512, chunk: int = 256) -> np.ndarray:
    lm = np.asarray(lm, dtype=np.float64).reshape(-1)
    v = np.maximum(np.asarray(v, dtype=np.float64).reshape(-1), 0.0)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if not (lm.size == v.size == y.size):
        raise ValueError("GH logpmf size mismatch")
    z, _, logw = gh_nodes(order)
    out = np.empty(lm.size, dtype=np.float64)
    const = gammaln(y + 1.0)
    for a in range(0, lm.size, chunk):
        b = min(lm.size, a + chunk)
        eta = lm[a:b, None] + np.sqrt(v[a:b])[:, None] * z[None, :]
        ec = np.clip(eta, -745.0, 700.0)
        lam = np.exp(ec)
        cond = y[a:b, None] * ec - lam - const[a:b, None]
        out[a:b] = logsumexp(logw[None, :] + cond, axis=1)
    return out


def gh_logtail(lm, v, k, order: int = 512, chunk: int = 256) -> np.ndarray:
    lm = np.asarray(lm, dtype=np.float64).reshape(-1)
    v = np.maximum(np.asarray(v, dtype=np.float64).reshape(-1), 0.0)
    kk = np.asarray(k, dtype=np.float64).reshape(-1)
    if not (lm.size == v.size == kk.size):
        raise ValueError("GH logtail size mismatch")
    z, _, logw = gh_nodes(order)
    out = np.empty(lm.size, dtype=np.float64)
    for a in range(0, lm.size, chunk):
        b = min(lm.size, a + chunk)
        eta = lm[a:b, None] + np.sqrt(v[a:b])[:, None] * z[None, :]
        lam = np.exp(np.clip(eta, -745.0, 700.0))
        tail = gammainc(kk[a:b, None], lam)
        good = np.isfinite(tail) & (tail > 0.0)
        vals = np.where(good, logw[None, :] + np.log(np.where(good, tail, 1.0)), -np.inf)
        out[a:b] = logsumexp(vals, axis=1)
    return out


def gh_tail_array(lm, v, k, order: int = 512, chunk: int = 256) -> np.ndarray:
    lt = gh_logtail(lm, v, k, order=order, chunk=chunk)
    out = np.exp(np.clip(lt, -745.0, 0.0))
    out[~np.isfinite(lt)] = 0.0
    return out


def gh_moments_poisson_lognormal(lm, v, order: int = 512) -> tuple[np.ndarray, np.ndarray]:
    lm = np.asarray(lm, dtype=np.float64)
    v = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    z, w, _ = gh_nodes(order)
    shape = lm.shape
    lmf = lm.reshape(-1)
    vf = v.reshape(-1)
    m1 = np.empty(lmf.size)
    m2 = np.empty(lmf.size)
    for a in range(0, lmf.size, 256):
        b = min(lmf.size, a + 256)
        ec = np.clip(lmf[a:b, None] + np.sqrt(vf[a:b])[:, None] * z[None, :], -745.0, 700.0)
        lam = np.exp(ec)
        l1 = lam @ w
        l2 = ((lam + lam * lam) @ w)
        m1[a:b] = l1
        m2[a:b] = l2
    mean = m1.reshape(shape)
    var = np.maximum(m2.reshape(shape) - mean * mean, 0.0)
    zero = vf <= 0.0
    if np.any(zero):
        ez = np.exp(np.clip(lmf[zero], -745.0, 700.0))
        mean.reshape(-1)[zero] = ez
        var.reshape(-1)[zero] = ez
    return mean, var


def analytic_moments(lm, v):
    lm = np.asarray(lm, dtype=np.float64)
    v = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    mu = np.exp(np.clip(lm + 0.5 * v, -745.0, 700.0))
    var = mu + mu * mu * np.maximum(np.expm1(v), 0.0)
    return mu, var


def _sf_logpmf_z(z, lm, v, y):
    eta = lm + math.sqrt(max(float(v), 0.0)) * z
    ec = np.clip(eta, -745.0, 700.0)
    lam = np.exp(ec)
    return y * ec - lam - gammaln(y + 1.0) - 0.5 * z * z - 0.5 * math.log(2.0 * math.pi)


def _sf_logtail_z(z, lm, v, k):
    eta = lm + math.sqrt(max(float(v), 0.0)) * z
    lam = math.exp(max(-745.0, min(700.0, eta)))
    t = float(gammainc(k, lam))
    if not (t > 0.0 and math.isfinite(t)):
        return -math.inf
    return math.log(t) - 0.5 * z * z - 0.5 * math.log(2.0 * math.pi)


def _adaptive_params(qcfg: dict):
    if "adaptive_quad" in qcfg and isinstance(qcfg["adaptive_quad"], dict):
        aq = qcfg["adaptive_quad"]
        breaks = aq["breaks"]
        epsabs = float(aq["epsabs"])
        epsrel = float(aq["epsrel"])
        limit = int(aq["limit"])
    else:
        breaks = qcfg.get("breaks", qcfg.get("adaptive_breaks"))
        if breaks is None:
            raise KeyError("adaptive breaks missing")
        epsabs = float(qcfg.get("epsabs", 1e-12))
        epsrel = float(qcfg.get("epsrel", 1e-10))
        limit = int(qcfg.get("limit", 200))
    return [float(x) for x in breaks], epsabs, epsrel, limit


def _split_breaks(breaks, mode_z):
    out = list(breaks)
    if (
        breaks
        and math.isfinite(mode_z)
        and breaks[0] < mode_z < breaks[-1]
        and all(abs(mode_z - b) > 1e-12 for b in breaks)
    ):
        out.append(float(mode_z))
        out.sort()
    return out


def adaptive_logpmf(lm: float, v: float, y: float, qcfg: dict) -> dict:
    breaks, epsabs, epsrel, limit = _adaptive_params(qcfg)
    vv = max(float(v), 0.0)

    def lf(z):
        return _sf_logpmf_z(z, float(lm), vv, float(y))

    grid = np.linspace(-40.0, 40.0, 6001)
    vals = np.array([lf(float(z)) for z in grid])
    imax = int(np.argmax(vals))
    lo = max(-40.0, grid[imax] - 1.0)
    hi = min(40.0, grid[imax] + 1.0)
    res_mode = minimize_scalar(lambda z: -lf(float(z)), bounds=(lo, hi), method="bounded",
                               options={"xatol": 1e-10})
    mode_z = float(res_mode.x)
    hmax = max(float(lf(mode_z)), float(vals[imax]))
    if not math.isfinite(hmax):
        return {"ok": False, "value": None, "log_value": None, "reason": "nonfinite_mode",
                "mode_z": sf(mode_z), "hmax": sf(hmax), "quad_abserr_sum": None,
                "segments": []}
    seg_breaks = _split_breaks(breaks, mode_z)
    segs = []
    total = 0.0
    err_sum = 0.0
    for a, b in zip(seg_breaks[:-1], seg_breaks[1:]):
        val, err = quad(lambda z: math.exp(min(lf(float(z)) - hmax, 0.0)), a, b,
                        epsabs=epsabs, epsrel=epsrel, limit=limit)
        segs.append({"a": a, "b": b, "value": sf(val), "abserr": sf(err)})
        total += float(val)
        err_sum += float(err)
    if total <= 0.0:
        return {"ok": False, "value": 0.0, "log_value": None, "reason": "zero_integral",
                "mode_z": sf(mode_z), "hmax": sf(hmax), "quad_abserr_sum": sf(err_sum),
                "segments": segs}
    logval = hmax + math.log(total)
    value = math.exp(logval) if logval > -745 else 0.0
    return {"ok": True, "value": sf(value), "log_value": sf(logval), "reason": "ok",
            "mode_z": sf(mode_z), "hmax": sf(hmax),
            "quad_abserr_sum": sf(err_sum), "segments": segs}


def adaptive_tail(lm: float, v: float, k: float, qcfg: dict) -> dict:
    breaks, epsabs, epsrel, limit = _adaptive_params(qcfg)
    vv = max(float(v), 0.0)
    kk = int(k)

    def lg(z):
        return _sf_logtail_z(z, float(lm), vv, kk)

    grid = np.linspace(-40.0, 40.0, 6001)
    vals = np.array([lg(float(z)) for z in grid])
    finite = np.isfinite(vals)
    if not np.any(finite):
        return {"ok": False, "value": 0.0, "log_value": None, "reason": "all_nonfinite_tail",
                "mode_z": None, "hmax": None, "quad_abserr_sum": None, "segments": []}
    imax = int(np.argmax(np.where(finite, vals, -np.inf)))
    mode_z = float(grid[imax])
    hmax = float(vals[imax])
    if -40.0 <= mode_z <= 40.0:
        lo = max(-40.0, mode_z - 1.0)
        hi = min(40.0, mode_z + 1.0)
        try:
            res = minimize_scalar(lambda z: -lg(float(z)), bounds=(lo, hi), method="bounded",
                                  options={"xatol": 1e-10})
            if math.isfinite(float(res.x)) and math.isfinite(-float(res.fun)) and -float(res.fun) > hmax:
                mode_z = float(res.x)
                hmax = -float(res.fun)
        except Exception:
            pass
    seg_breaks = _split_breaks(breaks, mode_z)
    segs = []
    total = 0.0
    err_sum = 0.0

    def integrand(z):
        l = lg(z)
        if not math.isfinite(l):
            return 0.0
        d = l - hmax
        return math.exp(d) if d > -745 else 0.0

    for a, b in zip(seg_breaks[:-1], seg_breaks[1:]):
        val, err = quad(integrand, a, b, epsabs=epsabs, epsrel=epsrel, limit=limit)
        segs.append({"a": a, "b": b, "value": sf(val), "abserr": sf(err)})
        total += float(val)
        err_sum += float(err)
    if total <= 0.0:
        return {"ok": True, "value": 0.0, "log_value": None, "reason": "zero",
                "mode_z": sf(mode_z), "hmax": sf(hmax),
                "quad_abserr_sum": sf(err_sum), "segments": segs}
    logval = hmax + math.log(total)
    return {"ok": True, "value": sf(math.exp(logval)), "log_value": sf(logval),
            "reason": "ok", "mode_z": sf(mode_z), "hmax": sf(hmax),
            "quad_abserr_sum": sf(err_sum), "segments": segs}


def symmetric(M):
    return 0.5 * (np.asarray(M, dtype=np.float64) + np.asarray(M, dtype=np.float64).T)


def sym_floor_explicit(M, floor: float):
    M = symmetric(M)
    vals, vecs = np.linalg.eigh(M)
    if not np.all(np.isfinite(vals)):
        raise ValueError("nonfinite covariance eigenvalues")
    floored = bool(np.any(vals < float(floor)))
    vals2 = np.maximum(vals, float(floor))
    out = (vecs * vals2) @ vecs.T
    return symmetric(out), floored


def safe_cholesky(M, name: str, tol_rel: float = 1e-10):
    A = np.asarray(M, dtype=np.float64)
    info = {"name": name, "shape": list(A.shape), "finite": bool(np.isfinite(A).all()),
            "cholesky_ok": False, "jitter": 0.0, "error": None, "min_diag": None}
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        info["error"] = "bad_shape"
        return None, info
    if not info["finite"]:
        info["error"] = "nonfinite"
        return None, info
    scale = max(1.0, float(np.max(np.abs(A))))
    asym = float(np.max(np.abs(A - A.T)))
    info["symmetry_max_abs"] = asym
    if asym > tol_rel * scale:
        info["error"] = "not_symmetric"
        return None, info
    A = 0.5 * (A + A.T)
    try:
        L = np.linalg.cholesky(A)
    except np.linalg.LinAlgError as exc:
        info["error"] = f"cholesky_failure:{type(exc).__name__}"
        return None, info
    diag = np.diag(L)
    info["min_diag"] = float(np.min(diag))
    if not (np.all(diag > 0.0) and np.all(np.isfinite(L))):
        info["error"] = "nonpositive_diag"
        return None, info
    recon = float(np.max(np.abs(L @ L.T - A)))
    info["reconstruction_max_abs"] = recon
    if recon > tol_rel * scale:
        info["error"] = "reconstruction_failed"
        return None, info
    info["cholesky_ok"] = True
    return L, info


def corr_from_cov(cov):
    C = np.asarray(cov, dtype=np.float64)
    info = {"ok": False, "reason": None, "min_diag": None}
    if not np.all(np.isfinite(C)):
        info["reason"] = "nonfinite_cov"
        return None, info
    d = np.diag(C)
    info["min_diag"] = sf(np.min(d)) if d.size else None
    if d.size == 0 or np.min(d) <= 0.0:
        info["reason"] = "nonpositive_diag"
        return None, info
    sd = np.sqrt(d)
    out = C / np.outer(sd, sd)
    np.fill_diagonal(out, 1.0)
    if not np.all(np.isfinite(out)):
        info["reason"] = "nonfinite_corr"
        return None, info
    info["ok"] = True
    return out, info


def rel_frob(X, Y, eps: float = 1e-12):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    den = max(float(np.linalg.norm(Y, ord="fro")), eps)
    return float(np.linalg.norm(X - Y, ord="fro") / den)


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        return None, 0, "size_mismatch"
    m = np.isfinite(a) & np.isfinite(b)
    n = int(m.sum())
    if n < 2:
        return None, n, "insufficient_n"
    av, bv = a[m], b[m]
    ac, bc = av - av.mean(), bv - bv.mean()
    sa, sb = float(np.dot(ac, ac)), float(np.dot(bc, bc))
    if not (sa > 0.0 and sb > 0.0):
        return None, n, "zero_variance"
    val = float(np.dot(ac, bc) / math.sqrt(sa * sb))
    if not math.isfinite(val):
        return None, n, "nonfinite"
    return val, n, None


def covariance_metrics(pred, emp):
    cov_rel = rel_frob(pred, emp)
    cp, ip = corr_from_cov(pred)
    ce, ie = corr_from_cov(emp)
    corr_rel = rel_frob(cp, ce) if (cp is not None and ce is not None) else None
    tp = float(np.trace(pred))
    te = float(np.trace(emp))
    return {
        "cov_rel_frob": sf(cov_rel),
        "corr_rel_frob": sf(corr_rel),
        "corr_pred_ok": bool(ip["ok"]),
        "corr_emp_ok": bool(ie["ok"]),
        "corr_pred_reason": ip["reason"],
        "corr_emp_reason": ie["reason"],
        "trace_pred": sf(tp),
        "trace_emp": sf(te),
        "trace_ratio": sf(tp / te) if te > 0 else None,
        "eig_pred": [float(x) for x in np.linalg.eigvalsh(symmetric(pred))],
        "eig_emp": [float(x) for x in np.linalg.eigvalsh(symmetric(emp))],
    }


# ---------------------------------------------------------------------------
# Allowed mpmath reference wrappers (Bridge read-only)
# ---------------------------------------------------------------------------
def mp_ref_logpmf(lm, v, y, dps: int = 50):
    lm_f, v_f, y_f = float(lm), float(v), float(y)
    if not (math.isfinite(lm_f) and math.isfinite(v_f) and math.isfinite(y_f)) or v_f < 0.0:
        return {"finite": False, "value": None, "reason": "nonfinite_or_negative_v"}
    val = float(B.mp_logpmf(lm_f, v_f, y_f, dps=int(dps)))
    ok = math.isfinite(val)
    return {"finite": bool(ok), "value": sf(val), "reason": None if ok else "mp_nonfinite"}


def mp_ref_tail(lm, v, k, dps: int = 50):
    lm_f, v_f = float(lm), float(v)
    if not (math.isfinite(lm_f) and math.isfinite(v_f)) or v_f < 0.0:
        return {"finite": False, "value": None, "log_value": None,
                "log_sentinel": "invalid_input", "reason": "nonfinite_or_negative_v"}
    _mpval, fval, logval = B.mp_tail(lm_f, v_f, int(k), dps=int(dps))
    val_ok = math.isfinite(fval)
    log_ok = logval is not None and math.isfinite(float(logval))
    return {
        "finite": bool(val_ok),
        "value": sf(fval),
        "log_value": sf(logval) if log_ok else None,
        "log_sentinel": None if log_ok else ("log_zero_tail" if fval <= 0.0 else "mp_nonfinite"),
        "reason": None if val_ok else "mp_nonfinite",
    }


# ---------------------------------------------------------------------------
# Independent old P0-B S2 Monte Carlo semantics (no old metric imports)
# ---------------------------------------------------------------------------
MC_DRAWS_OLD = 256
MC_SEED_BASE_OLD = 90601
MC_SEED_STRIDE_OLD = 7919
ETA_CLIP_OLD = 40.0
N_GRID_OLD = 200
NLL_FLOOR = 1e-300


def old_make_rng(seed):
    if isinstance(seed, np.random.Generator):
        return seed
    if seed is None:
        return np.random.default_rng(0)
    return np.random.default_rng(int(seed))


def old_sym(M):
    A = np.asarray(M, dtype=np.float64)
    return 0.5 * (A + A.T)


def old_sym_floor(M, floor: float = 1e-12):
    A = old_sym(M)
    try:
        np.linalg.cholesky(A)
        if floor <= 0.0:
            return A
    except np.linalg.LinAlgError:
        pass
    vals, vecs = np.linalg.eigh(A)
    if not np.all(np.isfinite(vals)):
        raise ValueError("nonfinite covariance eigenvalue in old_sym_floor")
    vals = np.maximum(vals, float(floor))
    return old_sym((vecs * vals) @ vecs.T)


def old_propagate_gaussian(m, P, A, Q, horizon: int = 1):
    m_pred = np.asarray(m, dtype=np.float64).copy()
    P_pred = old_sym(P)
    for _ in range(int(horizon)):
        P_pred = old_sym(np.asarray(A) @ P_pred @ np.asarray(A).T + np.asarray(Q))
        m_pred = np.asarray(A) @ m_pred
    return m_pred, old_sym_floor(P_pred, 1e-12)


def old_safe_exp(eta):
    return np.exp(np.clip(np.asarray(eta, dtype=np.float64), -ETA_CLIP_OLD, ETA_CLIP_OLD))


def old_compute_origin_draws(m_o, P_o, A, Q, W, a, seed: int, S: int,
                             horizon: int):
    rng = old_make_rng(seed)
    m_cur = np.asarray(m_o, dtype=np.float64).copy()
    P_cur = old_sym_floor(P_o, 1e-12)
    d = int(A.shape[0])
    W = np.asarray(W, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    m = int(W.shape[0])
    lam_out = np.empty((int(horizon), int(S), m), dtype=np.float64)
    for hi in range(int(horizon)):
        m_cur, P_cur = old_propagate_gaussian(m_cur, P_cur, A, Q, 1)
        P_sym = old_sym(P_cur)
        try:
            L = np.linalg.cholesky(P_sym)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(old_sym_floor(P_cur, 1e-12))
        z = rng.standard_normal((int(S), d))
        eta = (m_cur @ W.T + a)[None, :] + z @ (W @ L).T
        lam_out[hi] = float(B.DT) * old_safe_exp(eta)
    return lam_out


def old_mixture_pmf_poisson(lam, N: int = N_GRID_OLD):
    lam = np.asarray(lam, dtype=np.float64)
    S, n = lam.shape
    pmf = np.zeros((n, int(N) + 1), dtype=np.float64)
    N = int(N)
    if N == 0:
        pmf[:, 0] = 1.0
        return pmf
    pmf[:, 0] = np.mean(np.exp(-lam), axis=0)
    if N > 1:
        j = np.arange(1, N, dtype=np.float64)
        lg_j1 = gammaln(j + 1.0)
        log_lam = np.where(lam > 0.0, np.log(np.where(lam > 0.0, lam, 1.0)), -np.inf)
        logp = (j[None, None, :] * log_lam[:, :, None]
                - lam[:, :, None] - lg_j1[None, None, :])
        pmf[:, 1:N] = np.mean(np.exp(logp), axis=0)
    pmf[:, N] = np.maximum(1.0 - np.sum(pmf[:, :N], axis=1), 0.0)
    return pmf


def old_s2_mc_nll_grid(rec: dict, obs_future, origins, horizon: int = 8,
                       draws: int = MC_DRAWS_OLD, n_grid: int = N_GRID_OLD,
                       seed_base: int = MC_SEED_BASE_OLD,
                       seed_stride: int = MC_SEED_STRIDE_OLD):
    """Independent old P0-B S2 MC256: returns NLL grid (O,H,n) and PMF audit."""
    ms = np.asarray(rec["ms"], dtype=np.float64)
    Ps = np.asarray(rec["Ps"], dtype=np.float64)
    A = np.asarray(rec["A"], dtype=np.float64)
    Q = np.asarray(rec["Q_calc"], dtype=np.float64)
    W = np.asarray(rec["plugin_W"], dtype=np.float64)
    a = np.asarray(rec["plugin_a"], dtype=np.float64)
    obs = np.asarray(obs_future, dtype=np.float64)
    O, H, n = obs.shape
    nll = np.empty((O, H, n), dtype=np.float64)
    row_sum_max_abs_dev = 0.0
    seeds = []
    for oi, r0 in enumerate(origins):
        seed = int(seed_base + oi * seed_stride)
        seeds.append(seed)
        P_o_floor = old_sym_floor(Ps[int(r0) - 1], 1e-12)
        lam = old_compute_origin_draws(
            ms[int(r0) - 1], P_o_floor, A, Q, W, a, seed, int(draws), int(H))
        for hi in range(H):
            pmf = old_mixture_pmf_poisson(lam[hi], int(n_grid))
            row_sum_max_abs_dev = max(
                row_sum_max_abs_dev,
                float(np.max(np.abs(pmf.sum(axis=-1) - 1.0))),
            )
            idx = np.minimum(obs[oi, hi].astype(np.int64), int(n_grid))
            probs = np.take_along_axis(pmf, idx[:, None], axis=-1)[:, 0]
            nll[oi, hi] = -np.log(np.maximum(probs, NLL_FLOOR))
    return {
        "nll_grid": nll,
        "nll_overall": float(np.mean(nll)),
        "nll_h4": float(np.mean(nll[:, 3, :])),
        "nll_h8": float(np.mean(nll[:, 7, :])),
        "nll_by_horizon": [float(np.mean(nll[:, hi, :])) for hi in range(H)],
        "nll_by_horizon_probe_mean": [
            [float(np.mean(nll[:, hi, ui])) for ui in range(n)] for hi in range(H)
        ],
        "pmf_row_sum_max_abs_dev": float(row_sum_max_abs_dev),
        "seed_base": int(seed_base),
        "seed_stride": int(seed_stride),
        "draws": int(draws),
        "n_grid": int(n_grid),
        "eta_clip": float(ETA_CLIP_OLD),
        "seeds": seeds,
        "all_finite": bool(all_finite(nll)),
    }


def old_ks_uniform(vals) -> float:
    s = np.sort(np.clip(np.asarray(vals, dtype=np.float64), 0.0, 1.0))
    n = s.size
    if n == 0:
        return 0.0
    i = np.arange(1, n + 1, dtype=np.float64)
    j = np.arange(0, n, dtype=np.float64)
    return float(max(np.max(i / n - s), np.max(s - j / n)))


# ---------------------------------------------------------------------------
# Free generation / free-generation metrics (independent P0-E semantics)
# ---------------------------------------------------------------------------
MAX_COUNT_CLIP = 1e7
PSD_FLOOR = 1e-8


def _softplus_like(eta):
    e = np.asarray(eta, dtype=np.float64)
    out = np.empty_like(e)
    pos = e > 0.0
    out[pos] = e[pos] + np.log1p(np.exp(-e[pos]))
    out[~pos] = np.log1p(np.exp(e[~pos]))
    return out


def softplus_stable(eta):
    return _softplus_like(eta)


def simulate_free_counts_generic(A, Q, Cm, b, animal: str, model_label: str,
                                 link: str = "softplus", family: str = "poisson",
                                 r_vec=None, draws: int = 16, steps: int = 280,
                                 seed_prefix: str = "magi_hg.stca_v1.abl|",
                                 counts_mode: str = "trajectory",
                                 fixed_mean=None, max_clip: float = MAX_COUNT_CLIP,
                                 stationary_seed_parts=None):
    """Independent free trajectory sampler.

    counts_mode='trajectory': shared latent AR(1) stationary Pinf for
    shared-latent models.  counts_mode='independent': i.i.d. counts at each
    step using fixed_mean/r_vec (T0/T2).
    """
    A = np.asarray(A, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    Cm = np.asarray(Cm, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    k = int(A.shape[0])
    n = int(Cm.shape[0])
    Pstat = symmetric(solve_discrete_lyapunov(A, Q))
    Pstat_floor, floor_info = sym_floor_explicit(Pstat, 1e-12)
    Lp, lp_info = safe_cholesky(Pstat_floor, "Pstat")
    Lq, lq_info = safe_cholesky(symmetric(Q), "Q")
    if Lp is None or Lq is None:
        return None, {
            "ok": False,
            "cholesky_error": {"Pstat": lp_info, "Q": lq_info},
            "floor_info": floor_info,
        }
    out = np.empty((int(draws), int(steps), n), dtype=np.float64)
    max_lam = 0.0
    lam_clip_count = 0
    count_clip_count = 0
    nb_latent_clip_count = 0
    if fixed_mean is not None:
        fixed_mean = np.asarray(fixed_mean, dtype=np.float64)
    if r_vec is not None:
        r_vec = np.asarray(r_vec, dtype=np.float64)
    for d in range(int(draws)):
        if stationary_seed_parts is None:
            seed = stca_seed(seed_prefix, animal, model_label, d)
        else:
            seed = stca_seed(seed_prefix, *stationary_seed_parts, d)
        rng = np.random.default_rng(seed)
        if counts_mode == "trajectory":
            z = Lp @ rng.standard_normal(k)
        for t in range(int(steps)):
            if counts_mode == "trajectory":
                if t > 0:
                    z = A @ z + Lq @ rng.standard_normal(k)
                eta = Cm @ z + b
                if link == "softplus":
                    lam = float(B.DT) * _softplus_like(eta)
                elif link == "exp":
                    lam = float(B.DT) * np.exp(np.clip(eta, -ETA_CLIP_OLD, ETA_CLIP_OLD))
                else:
                    raise ValueError(f"unsupported link: {link}")
                lam = np.maximum(lam, 0.0)
            else:
                if fixed_mean is None:
                    raise ValueError("independent mode requires fixed_mean")
                lam = fixed_mean.copy()
            max_lam = max(max_lam, float(np.max(lam)))
            over = lam > float(max_clip)
            if np.any(over):
                lam_clip_count += int(np.sum(over))
                lam = np.minimum(lam, float(max_clip))
            if family == "poisson":
                y = rng.poisson(lam).astype(np.float64)
            elif family == "nb":
                if r_vec is None:
                    raise ValueError("nb family requires r_vec")
                rr = np.broadcast_to(r_vec, lam.shape)
                pois_lim = ~np.isfinite(rr) | (rr > 1e7)
                y = np.empty_like(lam)
                if np.any(pois_lim):
                    y[pois_lim] = rng.poisson(lam[pois_lim]).astype(np.float64)
                fin = ~pois_lim
                if np.any(fin):
                    rr_f = rr[fin]
                    lam_f = lam[fin]
                    scale = np.where(lam_f > 0.0, lam_f / rr_f, 0.0)
                    lam_draw = np.zeros_like(lam_f)
                    pos = lam_f > 0.0
                    if np.any(pos):
                        lam_draw[pos] = rng.gamma(
                            shape=rr_f[pos], scale=np.maximum(scale[pos], 1e-300))
                    over_nb = lam_draw > float(max_clip)
                    if np.any(over_nb):
                        nb_latent_clip_count += int(np.sum(over_nb))
                        lam_draw = np.minimum(lam_draw, float(max_clip))
                    y[fin] = rng.poisson(lam_draw).astype(np.float64)
            else:
                raise ValueError(f"unsupported family: {family}")
            over_y = y > float(max_clip)
            if np.any(over_y):
                count_clip_count += int(np.sum(over_y))
                y = np.minimum(y, float(max_clip))
            out[d, t] = y
    info = {
        "ok": True,
        "draws": int(draws),
        "steps": int(steps),
        "seed_prefix": seed_prefix,
        "seed_rule": SEED_RULE,
        "initial_state": "stationary N(0,Pinf), Pinf=solve_discrete_lyapunov(A,Q)",
        "link": link,
        "family": family,
        "link_eta_clip": ETA_CLIP_OLD if link == "exp" else None,
        "counts_mode": counts_mode,
        "max_lambda": float(max_lam),
        "lambda_clip_count": int(lam_clip_count),
        "count_clip_count": int(count_clip_count),
        "nb_latent_clip_count": int(nb_latent_clip_count),
        "Pstat_floor": floor_info,
        "cholesky_Pstat_ok": bool(lp_info.get("cholesky_ok", False)),
        "cholesky_Q_ok": bool(lq_info.get("cholesky_ok", False)),
        "all_finite": bool(np.all(np.isfinite(out))),
    }
    return out, info


def psd_matrix_log_metrics(cov_gen, cov_emp, floor: float = PSD_FLOOR):
    wg, vg = np.linalg.eigh(old_sym(cov_gen))
    we, ve = np.linalg.eigh(old_sym(cov_emp))
    wg_f = np.maximum(wg, float(floor))
    we_f = np.maximum(we, float(floor))
    lg = (vg * np.log(wg_f)) @ vg.T
    le = (ve * np.log(we_f)) @ ve.T
    num = float(np.linalg.norm(lg - le, ord="fro"))
    den = float(np.linalg.norm(le, ord="fro"))
    return {
        "eig_log_mae": float(np.mean(np.abs(np.log(wg_f) - np.log(we_f)))),
        "matrix_log_rel_frob": float(num / max(den, 1e-12)),
        "floor": float(floor),
        "floor_hits_gen": int(np.sum(wg < floor)),
        "floor_hits_emp": int(np.sum(we < floor)),
        "min_eig_gen_raw": float(np.min(wg)),
        "min_eig_emp_raw": float(np.min(we)),
    }


def safe_div(a, b, eps: float = 1e-12):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    den = np.where(np.abs(b) > eps, b, np.where(b >= 0.0, eps, -eps))
    return a / den


def free_generation_metrics(gen, emp, dt: float = 0.25,
                            psd_floor: float = PSD_FLOOR):
    gen = np.asarray(gen, dtype=np.float64)
    emp = np.asarray(emp, dtype=np.float64)
    D, T, n = gen.shape
    gen_mean = np.mean(gen, axis=(0, 1))
    emp_mean = np.mean(emp, axis=0)
    gen_var = np.var(gen, axis=(0, 1), ddof=0)
    emp_var = np.var(emp, axis=0, ddof=0)
    gen_fano = safe_div(gen_var, gen_mean)
    emp_fano = safe_div(emp_var, emp_mean)
    mean_rel = np.abs(gen_mean - emp_mean) / np.maximum(emp_mean, 1e-12)
    mean_abs = np.abs(gen_mean - emp_mean)
    fano_abs = np.abs(gen_fano - emp_fano)
    fano_signed = gen_fano - emp_fano
    gen_lag1 = np.empty(n, dtype=np.float64)
    for j in range(n):
        vals = []
        for d in range(D):
            x = gen[d, :, j]
            x = x - np.mean(x)
            den = float(np.dot(x[:-1], x[:-1]))
            vals.append(float(np.dot(x[:-1], x[1:]) / den) if den > 1e-18 else 0.0)
        gen_lag1[j] = float(np.mean(vals))
    emp_lag1 = np.empty(n, dtype=np.float64)
    for j in range(n):
        x = emp[:, j] - np.mean(emp[:, j])
        den = float(np.dot(x[:-1], x[:-1]))
        emp_lag1[j] = float(np.dot(x[:-1], x[1:]) / den) if den > 1e-18 else 0.0
    lag1_abs = np.abs(gen_lag1 - emp_lag1)
    cov_gen = np.cov(gen.reshape(-1, n), rowvar=False, bias=True)
    cov_emp = np.cov(emp, rowvar=False, bias=True)
    corr_gen, corr_gen_info = corr_from_cov(cov_gen)
    corr_emp, corr_emp_info = corr_from_cov(cov_emp)
    if corr_gen is None or corr_emp is None:
        cov_rel = None
        corr_rel = None
    else:
        cov_rel = float(
            np.linalg.norm(cov_gen - cov_emp, ord="fro")
            / max(float(np.linalg.norm(cov_emp, ord="fro")), 1e-12)
        )
        corr_rel = float(
            np.linalg.norm(corr_gen - corr_emp, ord="fro")
            / max(float(np.linalg.norm(corr_emp, ord="fro")), 1e-12)
        )
    psd_mat = psd_matrix_log_metrics(cov_gen, cov_emp, floor=psd_floor)
    freqs = np.fft.rfftfreq(T, d=dt)
    xg = gen - np.mean(gen, axis=1, keepdims=True)
    xe = emp - np.mean(emp, axis=0, keepdims=True)
    Xg = np.fft.rfft(xg, axis=1)
    Xe = np.fft.rfft(xe, axis=0)
    psd_g = np.mean(np.abs(Xg) ** 2, axis=0) / float(T)
    psd_e = np.abs(Xe) ** 2 / float(T)
    use = slice(1, None)
    log_psd_mae = float(np.mean(np.abs(
        np.log10(psd_g[use] + psd_floor) - np.log10(psd_e[use] + psd_floor)
    )))
    return {
        "free_mean_rel_err": float(np.mean(mean_rel)),
        "free_mean_rel_err_max": float(np.max(mean_rel)),
        "free_mean_abs_err": float(np.mean(mean_abs)),
        "free_fano_abs_err": float(np.mean(fano_abs)),
        "free_fano_abs_err_max": float(np.max(fano_abs)),
        "free_fano_signed_err": float(np.mean(fano_signed)),
        "free_fano_gen_mean": float(np.mean(gen_fano)),
        "free_fano_emp_mean": float(np.mean(emp_fano)),
        "free_lag1_abs_err": float(np.mean(lag1_abs)),
        "free_lag1_abs_err_max": float(np.max(lag1_abs)),
        "free_cov_rel_frob": float(cov_rel) if cov_rel is not None else None,
        "free_corr_rel_frob": float(corr_rel) if corr_rel is not None else None,
        "free_psd_eig_log_mae": float(psd_mat["eig_log_mae"]),
        "free_psd_matrix_log_rel_frob": float(psd_mat["matrix_log_rel_frob"]),
        "free_psd_log_spectral_mae": log_psd_mae,
        "free_lag1_mae": float(np.mean(lag1_abs)),
        "freegen_lag1_mae": float(np.mean(lag1_abs)),
        "freegen_corr_rel_frob": float(corr_rel) if corr_rel is not None else None,
        "gen_mean_by_probe": [float(x) for x in gen_mean],
        "emp_mean_by_probe": [float(x) for x in emp_mean],
        "gen_fano_by_probe": [float(x) for x in gen_fano],
        "emp_fano_by_probe": [float(x) for x in emp_fano],
        "gen_lag1_by_probe": [float(x) for x in gen_lag1],
        "emp_lag1_by_probe": [float(x) for x in emp_lag1],
        "lag1_abs_diff_by_probe": [float(x) for x in lag1_abs],
        "mean_rel_err_by_probe": [float(x) for x in mean_rel],
        "fano_abs_err_by_probe": [float(x) for x in fano_abs],
        "fano_signed_err_by_probe": [float(x) for x in fano_signed],
        "psd_floor": float(psd_floor),
        "psd_matrix_log_detail": psd_mat,
        "corr_gen_ok": bool(corr_gen_info["ok"]),
        "corr_emp_ok": bool(corr_emp_info["ok"]),
        "all_finite": bool(all_finite([
            gen_mean, emp_mean, gen_fano, emp_fano, gen_lag1, emp_lag1,
            mean_rel, mean_abs, fano_abs, lag1_abs, cov_gen, cov_emp,
            psd_mat, log_psd_mae, fano_signed,
            cov_rel if cov_rel is not None else 0.0,
            corr_rel if corr_rel is not None else 0.0,
        ])),
    }


def old_make_pit_u(animal: str, oi: int, hi: int, probe: int) -> float:
    return float(np.random.default_rng(
        stca_seed("magi_hg.stca_v1.oldpit|", animal, oi, hi, probe)).random())


def old_arm_summary(old_cell: dict, arm: str):
    """Read-only old P0-B cell summary fields (no metric recomputation)."""
    a = old_cell["arms"][arm]
    keys = [
        "nll_mean_over_origins", "entropy_mean_over_origins",
        "coverage_50_mean_over_origins", "coverage_90_mean_over_origins",
        "pit_mean_over_origins", "pit_var_over_origins",
        "pit_ks_over_origins", "conditional_mean_mean_over_origins",
        "conditional_var_mean_over_origins",
        "conditional_fano_mean_over_origins", "pooled_mean", "pooled_var",
        "pooled_fano", "tail_abs_diff_mean", "emp_mean", "emp_var",
        "emp_fano",
    ]
    out = {"all": {}, "h4": {}, "h8": {}}
    for scope in ("all", "h4", "h8"):
        src = a.get(scope, {})
        out[scope] = {k: src.get(k) for k in keys}
    repro = old_cell.get("s2_repro", {}) if arm == "S2" else {}
    if repro:
        out["s2_joint_archived_metrics"] = repro.get("s2_joint_archived_metrics")
    return out


def old_p0e_readonly_summary(animal: str):
    path = (f"results/magi_hg/p0e_emission_ablation_cells/"
            f"{animal}_p0e_emission_ablation_cell.json")
    if not os.path.exists(path):
        return None
    d = load_json(path)
    return {
        "path": path,
        "sha256": sha_file(path),
        "verdict": d.get("verdict"),
        "gates": d.get("gates"),
        "arms": d.get("arms"),
    }


def old_p0b_cell_path(animal: str) -> str:
    return (f"results/magi_hg/p0b_distribution_ablation_cells/"
            f"{animal}_p0b_distribution_ablation_cell.json")


def old_p0b_scope_metrics_readonly(animal: str):
    path = old_p0b_cell_path(animal)
    d = load_json(path)
    return {
        "path": path,
        "sha256": sha_file(path),
        "S2": old_arm_summary(d, "S2"),
        "S3": old_arm_summary(d, "S3"),
        "gates": d.get("gates"),
        "s2_clips": d.get("s2_clips"),
        "s3_calibration": {
            k: (d.get("s3_calibration", {}).get(k))
            for k in ("s_selected_by_probe", "n_zero", "n_one",
                      "selected_in_frozen_grid", "no_eval_window_data_used",
                      "train_origins_r0", "train_horizon", "tie_tol")
        } if isinstance(d.get("s3_calibration"), dict) else None,
    }


def old_b4_reference_extract(b4_score_path: str):
    """Selected read-only B4 fields for side-by-side embedding."""
    d = load_json(b4_score_path)
    out = {
        "path": b4_score_path,
        "sha256": sha_file(b4_score_path),
        "gates": d.get("gates"),
        "all_finite": d.get("all_finite"),
        "animals": {},
    }
    for animal, ad in d.get("animals", {}).items():
        aa = {}
        for arm, armd in ad.get("arms", {}).items():
            joint = {}
            for H, jd in armd.get("joint", {}).items():
                if not isinstance(jd, dict) or not isinstance(jd.get("metrics"), dict):
                    continue
                joint[str(H)] = {
                    "metrics": jd.get("metrics"),
                    "clip_count": jd.get("clip_count"),
                    "clip_count_low": jd.get("clip_count_low"),
                    "clip_count_high": jd.get("clip_count_high"),
                    "clip_fraction": jd.get("clip_fraction"),
                    "eta_eff_min": jd.get("eta_eff_min"),
                    "eta_eff_max": jd.get("eta_eff_max"),
                    "n_eta_evaluations": jd.get("n_eta_evaluations"),
                    "draws": jd.get("draws"),
                    "n_origins_expected": jd.get("n_origins_expected"),
                    "n_origins_success": jd.get("n_origins_success"),
                    "L0_aggregate": jd.get("L0_aggregate"),
                    "LQ_cholesky": jd.get("LQ_cholesky"),
                    "seed": jd.get("seed"),
                    "seed_rule": jd.get("seed_rule"),
                }
            temporal = armd.get("temporal", {}) or {}
            aa[arm] = {
                "joint": joint,
                "temporal": {
                    k: temporal.get(k) for k in (
                        "temporal_cov_rel_frob", "temporal_corr_rel_frob",
                        "mean_abs_lag_corr_error_lag1_to_7",
                        "resid_lag1", "resid_lag1_autocorr_emp",
                        "resid_lag1_autocorr_pred",
                        "resid_lag1_autocorr_abs_diff",
                    )
                },
                "residual_moments": armd.get("residual_moments"),
                "marginal_nll": armd.get("marginal_nll"),
                "marginal_comparison": armd.get("marginal_comparison"),
                "pit": {
                    k: (armd.get("pit") or {}).get(k) for k in (
                        "overall", "h4", "h8", "clipped_count",
                        "nonfinite_count", "n_points",
                    )
                },
            }
        out["animals"][animal] = aa
    return out


def b3_readonly_reference(b3_score_path: str):
    d = load_json(b3_score_path)
    arms = {}
    for arm, ad in (d.get("arms") or {}).items():
        cfgs = {}
        for cfg, cd in (ad.get("configs") or {}).items():
            opt = cd.get("optimization") or {}
            elog = cd.get("eval_log") or []
            opt_log = [e for e in elog if e.get("source") == "optimizer"]
            mc = sum(1 for e in opt_log if e.get("mode_converged") is True)
            best = cd.get("best") or {}
            cfgs[cfg] = {
                "arm": arm,
                "config": cd.get("config", cfg),
                "F_x0": cd.get("F_x0"),
                "F_x_best": cd.get("F_x_best"),
                "F_final": best.get("F"),
                "delta_F_best_minus_x0": cd.get("delta_F_best_minus_x0"),
                "rejected_eval_count": cd.get("rejected_eval_count"),
                "mode_converged_fraction": (float(mc) / float(len(opt_log))
                                            if opt_log else None),
                "mode_converged_count": int(mc),
                "optimizer_eval_count": int(len(opt_log)),
                "optimization": {
                    k: opt.get(k) for k in (
                        "method", "nit", "nfev", "njev", "status", "message",
                        "success", "fun", "x_best_dist_from_x0", "x_best_norm",
                        "x_best_in_bounds", "x_best_roundtrip_encode_max_abs",
                        "function_calls")
                },
                "baseline": {
                    k: (cd.get("baseline") or {}).get(k) for k in (
                        "ok", "F", "logjoint", "logdet", "target", "grad_norm",
                        "mode_converged")
                },
                "best": {
                    k: best.get(k) for k in (
                        "ok", "F", "logjoint", "logdet", "target", "grad_norm",
                        "mode_converged", "mode_iters")
                },
                "all_finite": cd.get("all_finite"),
            }
        arms[arm] = {
            "arm": arm,
            "x0_norm": ad.get("x0_norm"),
            "c0_protocol": ad.get("c0_protocol"),
            "c0_note": ad.get("c0_note"),
            "jitter_used": ad.get("jitter_used"),
            "no_jitter": ad.get("no_jitter"),
            "all_finite": ad.get("all_finite"),
            "configs": cfgs,
        }
    return {
        "path": b3_score_path,
        "sha256": sha_file(b3_score_path),
        "gates": d.get("gates"),
        "all_finite": d.get("all_finite"),
        "configs": d.get("configs"),
        "arms": arms,
        "raw_param_coordinate_change": d.get("raw_param_coordinate_change"),
        "notes": d.get("notes"),
        "nonpd_policy": d.get("nonpd_policy"),
        "score_seconds": d.get("seconds"),
    }


def old_status_readonly(protocol: dict):
    """Read-only preservation snapshot of old statuses/gates (never modified)."""
    out = {}
    for key, path in (
        ("p0b_score", protocol["common"]["old_p0b_score"]),
        ("p0d_v2_score", protocol["common"]["old_p0d_v2_score"]),
    ):
        d = load_json(path)
        out[key] = {
            "path": path,
            "sha256": sha_file(path),
            "verdict": d.get("verdict"),
            "gates": d.get("gates"),
            "has_top_level_verdict": "verdict" in d,
            "has_top_level_gates": "gates" in d,
        }
    return out


def b2_hard_points(protocol: dict, b2_score_path: str):
    d = load_json(b2_score_path)
    pts = []
    for animal, ad in d.get("animals", {}).items():
        for arm, armd in ad.get("arms", {}).items():
            sel = armd.get("selection") or {}
            lp = sel.get("logpmf")
            if isinstance(lp, dict):
                pts.append({
                    "kind": "logpmf",
                    "animal": animal,
                    "arm": arm,
                    "lm": float(lp["lm"]),
                    "v": float(lp["v"]),
                    "y": float(lp["y"]),
                    "archived": lp.get("archived"),
                    "archived_1024": lp.get("lp1024"),
                    "archived_512": lp.get("lp512"),
                    "coord": lp.get("coord"),
                    "selection_index": lp.get("selection_index"),
                    "origin_index": lp.get("origin_index"),
                    "horizon_index": lp.get("horizon_index"),
                    "probe_index": lp.get("probe_index"),
                })
            tl = sel.get("tail")
            if isinstance(tl, dict):
                pts.append({
                    "kind": "tail",
                    "animal": animal,
                    "arm": arm,
                    "lm": float(tl["lm"]),
                    "v": float(tl["v"]),
                    "k": int(tl["threshold"]),
                    "y": float(tl["y"]),
                    "archived": tl.get("archived"),
                    "tail512": tl.get("tail512_by_threshold"),
                    "tail1024": tl.get("tail1024_by_threshold"),
                    "coord": tl.get("coord_with_threshold"),
                    "selection_index": tl.get("selection_index"),
                    "threshold_index": tl.get("threshold_index"),
                })
    return pts, {"path": b2_score_path, "sha256": sha_file(b2_score_path),
                 "n_points": len(pts)}



# ---------------------------------------------------------------------------
# STCA shared joint predictive simulation (independent of old B4 seeds/metrics)
# ---------------------------------------------------------------------------
def cov_ddof0(X):
    X = np.asarray(X, dtype=np.float64)
    X = X - np.mean(X, axis=0, keepdims=True)
    n = float(X.shape[0])
    return symmetric((X.T @ X) / max(n, 1.0))


def stca_arm_lm_vv(eta, v_eval, s_vec, arm, dt):
    eta = np.asarray(eta, dtype=np.float64)
    vv0 = np.maximum(np.asarray(v_eval, dtype=np.float64), 0.0)
    logdt = math.log(float(dt))
    if arm == "S2":
        return logdt + eta, vv0
    if arm == "S3":
        s = np.asarray(s_vec, dtype=np.float64)
        return (logdt + eta - 0.5 * (s[None, None, :] - 1.0) * vv0,
                s[None, None, :] * vv0)
    raise ValueError(f"unsupported arm: {arm}")


def _mean_abs_lag_corr_matrix(corr_a, corr_b, H):
    lags = list(range(1, max(int(H), 1)))
    out = {}
    if corr_a is None or corr_b is None:
        for l in lags:
            out[str(l)] = {"emp": None, "pred": None, "abs_diff": None}
        return out, None
    vals = []
    for l in lags:
        ea = float(np.mean([corr_a[h, h + l] for h in range(int(H) - l)]))
        eb = float(np.mean([corr_b[h, h + l] for h in range(int(H) - l)]))
        d = abs(eb - ea)
        vals.append(d)
        out[str(l)] = {"emp": ea, "pred": eb, "abs_diff": d}
    return out, float(np.mean(vals)) if vals else 0.0


def run_joint_sim_stca(animal, arm, H, rec, data, protocol,
                       S=None, energy_draws=None, seed_override=None):
    """Independent STCA joint predictive simulation.

    Seeds: stca_seed(JOINT_SEED_PREFIX, animal, arm, H); never B4 draws.
    Records explicit Cholesky failures without jitter.
    """
    common = protocol["common"]
    origins = [int(x) for x in common["origins"]]
    probes = [int(x) for x in common["probes"]]
    dt = float(common["dt"])
    eta_clip = float(common["eta_clip"])
    tail_thresholds = [int(x) for x in common["tail_thresholds"]]
    S = int(common["joint_draws"] if S is None else S)
    energy_draws = int(common["energy_draws"] if energy_draws is None else energy_draws)
    H = int(H)
    O = len(origins)
    m = len(probes)
    A = np.asarray(rec["A"], dtype=np.float64)
    Q = np.asarray(rec["Q_calc"], dtype=np.float64)
    W = np.asarray(rec["plugin_W"], dtype=np.float64)
    k = int(A.shape[0])
    Ps = np.asarray(rec["Ps"], dtype=np.float64)
    eta_eval = np.asarray(data["eta_eval"], dtype=np.float64)[:, :H, :]
    v_eval = np.asarray(data["v_eval"], dtype=np.float64)[:, :H, :]
    s_vec = np.asarray(data["s_vec"], dtype=np.float64)
    obs_h = np.asarray(data["obs_future"], dtype=np.float64)[:, :H, :]
    lm, vv = stca_arm_lm_vv(eta_eval, v_eval, s_vec, arm, dt)
    mu_eval, var_eval = analytic_moments(lm, vv)
    mu_cum = np.sum(mu_eval, axis=1)
    if seed_override is None:
        seed = int(stca_seed(JOINT_SEED_PREFIX, animal, arm, H))
        seed_rule = (f"stca_seed({JOINT_SEED_PREFIX!r}, {animal!r}, {arm!r}, {H}) = {seed}; "
                     + SEED_RULE)
    else:
        seed = int(seed_override)
        seed_rule = (f"diagnostic seed_override={seed} (only for Bridge B4 seed-noise "
                     "reconciliation; default STCA seeds unchanged)")
    rng = np.random.default_rng(seed)
    sqrt_s = np.sqrt(np.maximum(s_vec, 0.0))
    LQ, info_lq = safe_cholesky(symmetric(Q), "Q_calc")
    base = {
        "animal": animal,
        "arm": arm,
        "H": H,
        "draws": S,
        "energy_draws": energy_draws,
        "eta_clip": eta_clip,
        "n_probes": m,
        "n_origins_expected": O,
        "seed": seed,
        "seed_rule": seed_rule,
        "simulation_formula": (
            "P0=0.5*(Ps[origin-1]+Ps[origin-1].T); L0=safe_cholesky(P0) (no jitter); "
            "LQ=safe_cholesky(Q_calc) (no jitter); delta0~N(0,P0); "
            "delta_t=delta_{t-1}@A.T+eps@LQ.T; "
            "S2 eta_eff=eta_pred_t+delta_t@W.T; "
            "S3 eta_eff=eta_pred_t-0.5*(s-1)*v_eval_t+sqrt(s)*(delta_t@W.T); "
            "lam=DT*exp(clip(eta_eff,-eta_clip,eta_clip)); Y_draw~Poisson(lam); "
            "all predictions use read-only Bridge reconstruct_filter state and plugin decoder"
        ),
        "arm_logmean_var_formula": (
            "S2 lm=log(DT)+eta_eval, vv=v_eval; "
            "S3 lm=log(DT)+eta_eval-0.5*(s-1)*v_eval, vv=s*v_eval"
        ),
        "LQ_cholesky": info_lq,
    }
    if LQ is None:
        return {
            **base,
            "all_origins_ok": False,
            "n_origins_success": 0,
            "L0_aggregate": {"n_matrices": O, "n_success": 0, "failures": [],
                             "max_reconstruction_abs": None, "min_diag": None},
            "cholesky_ok": False,
            "all_finite": False,
            "error": "LQ_cholesky_failed",
        }
    S_energy = min(S, energy_draws)
    n_tail = len(tail_thresholds)
    cov_cond_sum = np.zeros((m, m), dtype=np.float64)
    resid_pred_sum = np.zeros((m, m), dtype=np.float64)
    temp_cov_cond_sum = np.zeros((m, H, H), dtype=np.float64)
    resid_cond_cov_sum = np.zeros((m, H, H), dtype=np.float64)
    r_sum_s = np.zeros((S, H, m), dtype=np.float64)
    r_sq_s = np.zeros((S, H, m), dtype=np.float64)
    r_cross_s = np.zeros((S, max(H - 1, 0), m), dtype=np.float64)
    clip_low_ohp = np.zeros((O, H, m), dtype=np.int64)
    clip_high_ohp = np.zeros((O, H, m), dtype=np.int64)
    sim_cell_mean = np.zeros((O, H, m), dtype=np.float64)
    sim_cell_var = np.zeros((O, H, m), dtype=np.float64)
    sim_tail_cell = np.zeros((O, H, m, n_tail), dtype=np.float64)
    mu_valid = []
    obs_h_valid = []
    obs_cum_valid = []
    valid_oi_list = []
    co_sim_sum = np.zeros(n_tail, dtype=np.float64)
    energy_joint_sum = 0.0
    energy_ind_sum = 0.0
    clip_count_low = 0
    clip_count_high = 0
    clip_count_total = 0
    eta_eff_min = math.inf
    eta_eff_max = -math.inf
    l0_failures = []
    l0_max_recon = 0.0
    l0_min_diag = math.inf
    resid_nonfinite_draws = 0
    resid_nonfinite_entries = 0
    for oi, origin in enumerate(origins):
        P0_raw = np.asarray(Ps[origin - 1], dtype=np.float64)
        P0 = symmetric(P0_raw)
        L0, info0 = safe_cholesky(P0, f"P0[{animal}][{origin}]")
        if L0 is None:
            l0_failures.append({"origin": int(origin), "info": info0})
            continue
        valid_oi_list.append(oi)
        l0_max_recon = max(l0_max_recon, float(info0["reconstruction_max_abs"]))
        l0_min_diag = min(l0_min_diag, float(info0["min_diag"]))
        delta = rng.standard_normal((S, k)) @ L0.T
        traj = np.empty((S, H, m), dtype=np.int32)
        cum = np.zeros((S, m), dtype=np.float64)
        for hi in range(H):
            delta = delta @ A.T + rng.standard_normal((S, k)) @ LQ.T
            proj = delta @ W.T
            if arm == "S2":
                eta_eff = eta_eval[oi, hi][None, :] + proj
            else:
                ebase = eta_eval[oi, hi] - 0.5 * (s_vec - 1.0) * v_eval[oi, hi]
                eta_eff = ebase[None, :] + sqrt_s[None, :] * proj
            lo_mask = eta_eff < -eta_clip
            hi_mask = eta_eff > eta_clip
            c_lo = np.sum(lo_mask, axis=0).astype(np.int64)
            c_hi = np.sum(hi_mask, axis=0).astype(np.int64)
            clip_low_ohp[oi, hi] = c_lo
            clip_high_ohp[oi, hi] = c_hi
            clip_count_low += int(np.sum(c_lo))
            clip_count_high += int(np.sum(c_hi))
            clip_count_total += int(np.sum(c_lo + c_hi))
            eta_eff_min = min(eta_eff_min, float(np.min(eta_eff)))
            eta_eff_max = max(eta_eff_max, float(np.max(eta_eff)))
            lam = dt * np.exp(np.clip(eta_eff, -eta_clip, eta_clip))
            draws = rng.poisson(lam).astype(np.int32)
            traj[:, hi, :] = draws
            cum += draws.astype(np.float64)
        traj_f = traj.astype(np.float64)
        cm = np.mean(traj_f, axis=0)
        cv = np.var(traj_f, axis=0, ddof=0)
        sim_cell_mean[oi] = cm
        sim_cell_var[oi] = cv
        sim_tail_cell[oi] = np.mean(
            traj_f[:, :, :, None] >= np.asarray(tail_thresholds)[None, None, None, :],
            axis=0,
        )
        Xc = cum - np.mean(cum, axis=0, keepdims=True)
        cov_cond_sum += (Xc.T @ Xc) / float(S)
        diff_mu = cum - mu_cum[oi][None, :]
        resid_pred_sum += (diff_mu.T @ diff_mu) / float(S)
        mu_o = mu_eval[oi]
        for ui in range(m):
            Xt = traj_f[:, :, ui] - cm[:, ui][None, :]
            temp_cov_cond_sum[ui] += (Xt.T @ Xt) / float(S)
        r_draw = ((traj_f - mu_o[None, :, :])
                  / np.sqrt(var_eval[oi])[None, :, :])
        if not np.all(np.isfinite(r_draw)):
            bad = ~np.isfinite(r_draw)
            resid_nonfinite_entries += int(np.sum(bad))
            resid_nonfinite_draws += int(np.sum(np.any(bad, axis=(1, 2))))
        r_sum_s += r_draw
        r_sq_s += r_draw * r_draw
        if H > 1:
            r_cross_s += r_draw[:, :-1, :] * r_draw[:, 1:, :]
        for ui in range(m):
            rui = r_draw[:, :, ui]
            Xr = rui - np.mean(rui, axis=0, keepdims=True)
            resid_cond_cov_sum[ui] += (Xr.T @ Xr) / float(S)
        for ti, c in enumerate(tail_thresholds):
            ind = (cum >= float(c)).astype(np.float64)
            mat = ind.T @ ind / float(S)
            co_sim_sum[ti] += float((mat.sum() - np.trace(mat)) / (m * (m - 1)))
        draws_e = cum[:S_energy]
        obs_vec = np.sum(obs_h[oi], axis=0)
        es_joint = float(
            np.linalg.norm(draws_e - obs_vec[None, :], axis=1).mean()
            - 0.5 * pdist(draws_e, metric="euclidean").mean()
        )
        ind_draws = np.empty_like(draws_e)
        for j in range(m):
            ind_draws[:, j] = draws_e[rng.permutation(S_energy), j]
        es_ind = float(
            np.linalg.norm(ind_draws - obs_vec[None, :], axis=1).mean()
            - 0.5 * pdist(ind_draws, metric="euclidean").mean()
        )
        energy_joint_sum += es_joint
        energy_ind_sum += es_ind
        mu_valid.append(mu_cum[oi].copy())
        obs_h_valid.append(obs_h[oi].copy())
        obs_cum_valid.append(obs_vec.copy())
    n_success = len(valid_oi_list)
    all_origins_ok = bool(n_success == O and not l0_failures)
    l0_agg = {
        "n_matrices": O,
        "n_success": int(n_success),
        "failures": l0_failures,
        "max_reconstruction_abs": float(l0_max_recon) if n_success else None,
        "min_diag": float(l0_min_diag) if n_success else None,
    }
    cholesky_ok = bool(info_lq.get("cholesky_ok", False) and all_origins_ok)
    if n_success < 1:
        return {
            **base, "all_origins_ok": False, "n_origins_success": 0,
            "L0_aggregate": l0_agg, "cholesky_ok": False, "all_finite": False,
            "error": "no_origin_success",
        }
    ns = float(n_success)
    mu_valid_arr = np.asarray(mu_valid, dtype=np.float64)
    obs_cum_valid_arr = np.asarray(obs_cum_valid, dtype=np.float64)
    obs_h_valid_arr = np.asarray(obs_h_valid, dtype=np.float64)
    obs_cum = np.sum(obs_h_valid_arr, axis=1)
    mu_eval_valid = mu_eval[valid_oi_list]
    var_eval_valid = var_eval[valid_oi_list]
    lm_valid_arr = lm[valid_oi_list]
    vv_valid_arr = vv[valid_oi_list]
    # covariance definitions v2
    S_emp = cov_ddof0(obs_cum)
    S_cond = cov_cond_sum / ns
    C_mu = cov_ddof0(mu_valid_arr)
    S_pooled = S_cond + C_mu
    S_resid_pred = resid_pred_sum / ns
    S_resid_emp = cov_ddof0(obs_cum_valid_arr - mu_valid_arr)
    joint_v2 = {
        "definitions": {
            "S_emp": "Cov_o(sum_h Y_{o,h}) ddof=0 using observed counts",
            "S_cond": "(1/O) sum_o Cov_sim(Y_o|o) ddof=0 (within-origin draws centered)",
            "C_mu": "Cov_o(sum_h mu_{o,h}) ddof=0 analytic predictive means",
            "S_pooled": "S_cond + C_mu",
            "S_resid_pred": "(1/O) sum_o E_sim[(Y_o-mu_o)(Y_o-mu_o)^T], Y_o=sum_h Y_{o,h}",
            "S_resid_emp": "Cov_o(Y_o-mu_o) ddof=0",
        },
        "S_emp_trace": float(np.trace(S_emp)),
        "S_cond_trace": float(np.trace(S_cond)),
        "C_mu_trace": float(np.trace(C_mu)),
        "S_pooled_trace": float(np.trace(S_pooled)),
        "S_resid_pred_trace": float(np.trace(S_resid_pred)),
        "S_resid_emp_trace": float(np.trace(S_resid_emp)),
        "C_mu_eig": [float(x) for x in np.linalg.eigvalsh(C_mu)],
        "C_mu_fro": float(np.linalg.norm(C_mu, ord="fro")),
        "pooled_equals_cond_plus_cmu_max_abs": float(
            np.max(np.abs(S_pooled - (S_cond + C_mu)))),
        "metrics_vs_emp": {
            "S_cond": covariance_metrics(S_cond, S_emp),
            "S_pooled": covariance_metrics(S_pooled, S_emp),
            "S_resid_pred": covariance_metrics(S_resid_pred, S_emp),
            "S_emp_identity": covariance_metrics(S_emp, S_emp),
        },
        "resid_pred_vs_resid_emp": covariance_metrics(S_resid_pred, S_resid_emp),
        "S_emp": S_emp.tolist(),
        "S_cond": S_cond.tolist(),
        "C_mu": C_mu.tolist(),
        "S_pooled": S_pooled.tolist(),
        "S_resid_pred": S_resid_pred.tolist(),
        "S_resid_emp": S_resid_emp.tolist(),
        "corr_emp_check": corr_from_cov(S_emp)[1],
        "corr_cond_check": corr_from_cov(S_cond)[1],
        "corr_pooled_check": corr_from_cov(S_pooled)[1],
        "all_finite": bool(all_finite([
            S_emp, S_cond, C_mu, S_pooled, S_resid_pred, S_resid_emp])),
    }
    # temporal covariance v2 per probe
    T_cond_all = temp_cov_cond_sum / ns
    temporal = {
        "definitions": {
            "T_emp": "per probe Cov_o(Y_{o,0:H}) ddof=0",
            "T_cond": "(1/O) sum_o Cov_sim_h(Y_{o,0:H}|o), within-origin draws centered, X.T@X/S",
            "T_pooled": "T_cond + Cov_o(mu_{o,0:H}) ddof=0",
            "R_cond": "per probe residual trajectory r=(Y-mu)/sqrt(var), within-origin centered covariance averaged over origins",
            "R_emp": "per probe Cov_o(r_obs) ddof=0, r_obs=(Y_obs-mu)/sqrt(var)",
        },
        "by_probe": {},
    }
    tmp_cov_cond_vals = []
    tmp_cov_pooled_vals = []
    tmp_corr_cond_vals = []
    tmp_corr_pooled_vals = []
    lag_cond_abs_vals = []
    lag_pooled_abs_vals = []
    resid_cov_rel_vals = []
    resid_corr_rel_vals = []
    resid_lag_emp_probe = []
    resid_lag_pred_probe = []
    for ui, probe in enumerate(probes):
        emp_cov = cov_ddof0(obs_h_valid_arr[:, :, ui])
        pred_cond = T_cond_all[ui]
        mu_traj = mu_eval_valid[:, :, ui]
        pred_pooled = pred_cond + cov_ddof0(mu_traj)
        cm_cond = covariance_metrics(pred_cond, emp_cov)
        cm_pooled = covariance_metrics(pred_pooled, emp_cov)
        corr_emp, ie = corr_from_cov(emp_cov)
        corr_cond, ic = corr_from_cov(pred_cond)
        corr_pooled, ip = corr_from_cov(pred_pooled)
        lags_cond, mean_lag_cond = _mean_abs_lag_corr_matrix(corr_emp, corr_cond, H)
        lags_pooled, mean_lag_pooled = _mean_abs_lag_corr_matrix(corr_emp, corr_pooled, H)
        if cm_cond["cov_rel_frob"] is not None:
            tmp_cov_cond_vals.append(cm_cond["cov_rel_frob"])
        if cm_pooled["cov_rel_frob"] is not None:
            tmp_cov_pooled_vals.append(cm_pooled["cov_rel_frob"])
        if cm_cond["corr_rel_frob"] is not None:
            tmp_corr_cond_vals.append(cm_cond["corr_rel_frob"])
        if cm_pooled["corr_rel_frob"] is not None:
            tmp_corr_pooled_vals.append(cm_pooled["corr_rel_frob"])
        if mean_lag_cond is not None:
            lag_cond_abs_vals.append(mean_lag_cond)
        if mean_lag_pooled is not None:
            lag_pooled_abs_vals.append(mean_lag_pooled)
        r_obs = ((obs_h_valid_arr[:, :, ui] - mu_eval_valid[:, :, ui])
                 / np.sqrt(var_eval_valid[:, :, ui]))
        r_emp_cov = cov_ddof0(r_obs)
        r_cond_cov = resid_cond_cov_sum[ui] / ns
        rcm = covariance_metrics(r_cond_cov, r_emp_cov)
        if rcm["cov_rel_frob"] is not None:
            resid_cov_rel_vals.append(rcm["cov_rel_frob"])
        if rcm["corr_rel_frob"] is not None:
            resid_corr_rel_vals.append(rcm["corr_rel_frob"])
        emp_by_h = []
        for h in range(H - 1):
            val, _n, _r = pearson(r_obs[:, h], r_obs[:, h + 1])
            if val is not None:
                emp_by_h.append(val)
        emp_lag = float(np.mean(emp_by_h)) if emp_by_h else None
        if emp_lag is not None:
            resid_lag_emp_probe.append(emp_lag)
        pred_by_h = []
        if H > 1:
            for h in range(H - 1):
                mean_x = r_sum_s[:, h, ui] / ns
                mean_y = r_sum_s[:, h + 1, ui] / ns
                cov_xy = r_cross_s[:, h, ui] / ns - mean_x * mean_y
                var_x = r_sq_s[:, h, ui] / ns - mean_x * mean_x
                var_y = r_sq_s[:, h + 1, ui] / ns - mean_y * mean_y
                ok = (np.isfinite(cov_xy) & np.isfinite(var_x) & np.isfinite(var_y)
                      & (var_x > 1e-15) & (var_y > 1e-15))
                if np.any(ok):
                    vals = cov_xy[ok] / np.sqrt(var_x[ok] * var_y[ok])
                    pred_by_h.append(float(np.mean(vals)))
        pred_lag = float(np.mean(pred_by_h)) if pred_by_h else None
        if pred_lag is not None:
            resid_lag_pred_probe.append(pred_lag)
        temporal["by_probe"][str(probe)] = {
            "probe": int(probe),
            "conditional": {
                "metrics": cm_cond,
                "lag_corr": lags_cond,
                "mean_abs_lag_corr_error": mean_lag_cond,
                "corr_pred_check": ic,
                "corr_emp_check": ie,
            },
            "pooled": {
                "metrics": cm_pooled,
                "lag_corr": lags_pooled,
                "mean_abs_lag_corr_error": mean_lag_pooled,
                "corr_pred_check": ip,
            },
            "residual_temporal": {
                "R_cond_vs_R_emp": rcm,
                "R_emp_corr_check": corr_from_cov(r_emp_cov)[1],
                "R_cond_corr_check": corr_from_cov(r_cond_cov)[1],
                "adjacent_lag1_emp_cross_origin": emp_lag,
                "adjacent_lag1_pred_cross_origin_per_draw": pred_lag,
                "adjacent_lag1_abs_diff": (
                    abs(pred_lag - emp_lag)
                    if (pred_lag is not None and emp_lag is not None) else None),
                "r_obs_by_h": r_obs.tolist(),
                "R_emp": r_emp_cov.tolist(),
                "R_cond": r_cond_cov.tolist(),
            },
        }
    temporal["summary"] = {
        "temporal_cov_rel_frob_cond_mean": (
            float(np.mean(tmp_cov_cond_vals)) if tmp_cov_cond_vals else None),
        "temporal_cov_rel_frob_pooled_mean": (
            float(np.mean(tmp_cov_pooled_vals)) if tmp_cov_pooled_vals else None),
        "temporal_corr_rel_frob_cond_mean": (
            float(np.mean(tmp_corr_cond_vals)) if tmp_corr_cond_vals else None),
        "temporal_corr_rel_frob_pooled_mean": (
            float(np.mean(tmp_corr_pooled_vals)) if tmp_corr_pooled_vals else None),
        "mean_abs_lag_corr_error_cond": (
            float(np.mean(lag_cond_abs_vals)) if lag_cond_abs_vals else None),
        "mean_abs_lag_corr_error_pooled": (
            float(np.mean(lag_pooled_abs_vals)) if lag_pooled_abs_vals else None),
        "resid_temporal_cov_rel_frob_mean": (
            float(np.mean(resid_cov_rel_vals)) if resid_cov_rel_vals else None),
        "resid_temporal_corr_rel_frob_mean": (
            float(np.mean(resid_corr_rel_vals)) if resid_corr_rel_vals else None),
        "resid_lag1_emp_mean": (
            float(np.mean(resid_lag_emp_probe)) if resid_lag_emp_probe else None),
        "resid_lag1_pred_mean": (
            float(np.mean(resid_lag_pred_probe)) if resid_lag_pred_probe else None),
        "resid_lag1_abs_diff_mean": (
            float(np.mean([abs(a - b) for a, b in
                           zip(resid_lag_pred_probe, resid_lag_emp_probe)]))
            if resid_lag_pred_probe and resid_lag_emp_probe else None),
    }
    # B4-style joint summary from S_cond etc.
    corr_emp, ie = corr_from_cov(S_emp)
    corr_cond, ic = corr_from_cov(S_cond)
    off = ~np.eye(m, dtype=bool)
    co_sim = co_sim_sum / ns
    co_emp = np.zeros(n_tail, dtype=np.float64)
    for ti, c in enumerate(tail_thresholds):
        ind = (obs_cum >= float(c)).astype(np.float64)
        mat = ind.T @ ind / ns
        co_emp[ti] = float((mat.sum() - np.trace(mat)) / (m * (m - 1)))
    coexceed = {
        "thresholds": tail_thresholds,
        "n_probe_pairs": int(m * (m - 1) // 2),
        "pred_mean_over_pairs_by_threshold": [float(x) for x in co_sim],
        "emp_mean_over_pairs_by_threshold": [float(x) for x in co_emp],
        "abs_diff_by_threshold": [float(abs(a - b)) for a, b in zip(co_sim, co_emp)],
        "pred_mean": float(np.mean(co_sim)),
        "emp_mean": float(np.mean(co_emp)),
        "abs_diff_mean": float(np.mean(np.abs(co_sim - co_emp))),
    }
    b4_coex_idx = [tail_thresholds.index(c) for c in (10, 20, 50)
                   if c in tail_thresholds]
    co3_sim = co_sim[b4_coex_idx] if b4_coex_idx else co_sim
    co3_emp = co_emp[b4_coex_idx] if b4_coex_idx else co_emp
    coexceed["b4_thresholds"] = [tail_thresholds[i] for i in b4_coex_idx] if b4_coex_idx else tail_thresholds
    coexceed["b4_pred_mean"] = float(np.mean(co3_sim))
    coexceed["b4_emp_mean"] = float(np.mean(co3_emp))
    coexceed["b4_abs_diff_mean"] = float(np.mean(np.abs(co3_sim - co3_emp)))
    energy_joint = float(energy_joint_sum / ns)
    energy_ind = float(energy_ind_sum / ns)
    joint_b4style = {
        "cov_rel_frob": covariance_metrics(S_cond, S_emp)["cov_rel_frob"],
        "corr_rel_frob": covariance_metrics(S_cond, S_emp)["corr_rel_frob"],
        "trace_ratio": (float(np.trace(S_cond) / np.trace(S_emp))
                        if np.trace(S_emp) > 0 else None),
        "offdiag_abs_mean_pred": (
            float(np.abs(corr_cond[off]).mean()) if corr_cond is not None else None),
        "offdiag_abs_mean_emp": (
            float(np.abs(corr_emp[off]).mean()) if corr_emp is not None else None),
        "coexceed_pred": float(np.mean(co3_sim)),
        "coexceed_emp": float(np.mean(co3_emp)),
        "coexceed_abs_diff": float(np.mean(np.abs(co3_sim - co3_emp))),
        "energy_score": energy_joint,
        "energy_score_ind": energy_ind,
        "energy_dependence_skill": float(energy_ind - energy_joint),
        "energy_score_1s": energy_joint,
        "energy_score_ind_1s": energy_ind,
        "coexceed_thresholds": coexceed["b4_thresholds"],
    }
    # clip audit / probability law summaries
    clip_low_by_h = np.sum(clip_low_ohp, axis=(0, 2)).astype(int).tolist()
    clip_high_by_h = np.sum(clip_high_ohp, axis=(0, 2)).astype(int).tolist()
    clip_low_by_probe = np.sum(clip_low_ohp, axis=(0, 1)).astype(int).tolist()
    clip_high_by_probe = np.sum(clip_high_ohp, axis=(0, 1)).astype(int).tolist()
    clip_total_by_h = (np.sum(clip_low_ohp + clip_high_ohp, axis=(0, 2))
                       .astype(int).tolist())
    clip_total_by_probe = (np.sum(clip_low_ohp + clip_high_ohp, axis=(0, 1))
                           .astype(int).tolist())
    if arm == "S2":
        eta_mean_cell = eta_eval
    else:
        eta_mean_cell = eta_eval - 0.5 * (s_vec[None, None, :] - 1.0) * v_eval
    sd_cell = np.sqrt(np.maximum(vv, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        zlo = np.where(sd_cell > 0.0, (-eta_clip - eta_mean_cell) / sd_cell, 0.0)
        zhi = np.where(sd_cell > 0.0, (eta_clip - eta_mean_cell) / sd_cell, 0.0)
        p_oob_cell = np.where(
            sd_cell > 0.0,
            ndtr(zlo) + (1.0 - ndtr(zhi)),
            ((eta_mean_cell < -eta_clip) | (eta_mean_cell > eta_clip)).astype(np.float64),
        )
    n_eta_eval = int(n_success * S * H * m)
    clip_fraction = (float(clip_count_total / n_eta_eval) if n_eta_eval > 0 else None)
    clip_audit = {
        "eta_clip": eta_clip,
        "n_eta_evaluations": n_eta_eval,
        "clip_count": int(clip_count_total),
        "clip_count_low": int(clip_count_low),
        "clip_count_high": int(clip_count_high),
        "clip_fraction": clip_fraction,
        "eta_eff_min": float(eta_eff_min),
        "eta_eff_max": float(eta_eff_max),
        "by_horizon": {
            "low": clip_low_by_h, "high": clip_high_by_h, "total": clip_total_by_h,
            "n_eta_evaluations": int(n_success * S * m),
            "clip_fraction": [float(x / max(n_success * S * m, 1))
                              for x in clip_total_by_h],
        },
        "by_probe": {
            "probes": [int(p) for p in probes],
            "low": clip_low_by_probe, "high": clip_high_by_probe,
            "total": clip_total_by_probe,
            "n_eta_evaluations": int(n_success * S * H),
            "clip_fraction": [float(x / max(n_success * S * H, 1))
                              for x in clip_total_by_probe],
        },
        "analytic_eta_bounds": {
            "mean_eta_formula": "S2 eta_eval; S3 eta_eval-0.5*(s-1)*v_eval",
            "sd_formula": "sqrt(v_eval) for S2; sqrt(s*v_eval) for S3",
            "out_of_bounds_probability_sum_all_cells": float(np.sum(p_oob_cell)),
            "out_of_bounds_probability_mean_cell": float(np.mean(p_oob_cell)),
            "out_of_bounds_probability_max_cell": float(np.max(p_oob_cell)),
            "out_of_bounds_probability_by_horizon_sum": [
                float(np.sum(p_oob_cell[:, hi, :])) for hi in range(H)],
            "out_of_bounds_probability_by_probe_sum": [
                float(np.sum(p_oob_cell[:, :, ui])) for ui in range(m)],
            "expected_count_under_analytic_N": float(np.sum(p_oob_cell) * S),
            "cell_oob_probability": p_oob_cell.tolist(),
        },
        "out_of_bounds_observed_count": int(clip_count_total),
        "out_of_bounds_observed_fraction": clip_fraction,
    }
    # analytic vs simulated moments
    sim_mean = sim_cell_mean[valid_oi_list]
    sim_var = sim_cell_var[valid_oi_list]
    mean_diff = sim_mean - mu_eval_valid
    var_diff = sim_var - var_eval_valid
    mc_se_mean = np.sqrt(np.maximum(var_eval_valid, 0.0) / float(S))
    mc_se_var = np.abs(var_eval_valid) * math.sqrt(2.0 / max(S - 1, 1))
    mean_rel = np.abs(mean_diff) / np.maximum(np.abs(mu_eval_valid), 1e-300)
    var_rel = np.abs(var_diff) / np.maximum(np.abs(var_eval_valid), 1e-300)
    mom = {
        "definition": (
            "analytic_moments: mu=exp(clip(lm+0.5*vv,-745,700)), "
            "var=mu+mu^2*max(expm1(vv),0); simulated moments per cell from "
            "S joint draws; standardized diff uses analytic MC SE=sqrt(var/S); "
            "MC SE of variance uses normal-approx var*sqrt(2/(S-1))"
        ),
        "analytic_mean_mean": float(np.mean(mu_eval_valid)),
        "sim_mean_mean": float(np.mean(sim_mean)),
        "analytic_var_mean": float(np.mean(var_eval_valid)),
        "sim_var_mean": float(np.mean(sim_var)),
        "mean_rel_err_mean": float(np.mean(mean_rel)),
        "mean_rel_err_max": float(np.max(mean_rel)),
        "var_rel_err_mean": float(np.mean(var_rel)),
        "var_rel_err_max": float(np.max(var_rel)),
        "mean_abs_err_max": float(np.max(np.abs(mean_diff))),
        "var_abs_err_max": float(np.max(np.abs(var_diff))),
        "mean_std_diff_mean": float(np.mean(mean_diff / np.maximum(mc_se_mean, 1e-300))),
        "mean_std_diff_max_abs": float(np.max(np.abs(
            mean_diff / np.maximum(mc_se_mean, 1e-300)))),
        "mc_se_mean_mean": float(np.mean(mc_se_mean)),
        "mc_se_mean_max": float(np.max(mc_se_mean)),
        "mc_se_var_mean_mean": float(np.mean(mc_se_var)),
        "mc_se_var_max": float(np.max(mc_se_var)),
        "bias_signed_mean_over_cells": float(np.mean(mean_diff)),
        "bias_signed_mean_cells_se": (
            float(np.std(mean_diff, ddof=0) / math.sqrt(mean_diff.size))
            if mean_diff.size else None),
        "bias_signed_max_abs": float(np.max(np.abs(mean_diff))),
        "mean_rel_err_by_probe": [float(np.mean(mean_rel[:, :, ui]))
                                  for ui in range(m)],
        "var_rel_err_by_probe": [float(np.mean(var_rel[:, :, ui]))
                                 for ui in range(m)],
        "mean_rel_err_by_horizon": [float(np.mean(mean_rel[:, hi, :]))
                                    for hi in range(H)],
        "var_rel_err_by_horizon": [float(np.mean(var_rel[:, hi, :]))
                                   for hi in range(H)],
        "cells_with_nonzero_clip": int(np.sum(
            (clip_low_ohp + clip_high_ohp)[valid_oi_list] > 0)),
    }
    # analytic vs simulated/empirical tail frequency
    tail_consistency = {
        "thresholds": tail_thresholds,
        "analytic_vs_sim_vs_emp": {},
        "definition": (
            "analytic cell tail P(Y>=k) via GH512 of exp(tail logpmf); "
            "sim cell tail frequency over S draws; empirical cell indicator; "
            "means over all cells (origins*horizons*probes)"
        ),
    }
    lm_valid = lm_valid_arr.reshape(-1)
    vv_valid = vv_valid_arr.reshape(-1)
    for ti, kthr in enumerate(tail_thresholds):
        anal_cell = gh_tail_array(
            lm_valid, vv_valid, np.full(lm_valid.shape, float(kthr)), order=512
        ).reshape(
            n_success, H, m)
        sim_cell = sim_tail_cell[valid_oi_list, :, :, ti]
        emp_cell = (obs_h_valid_arr >= float(kthr)).astype(np.float64)
        a_mean = float(np.mean(anal_cell))
        s_mean = float(np.mean(sim_cell))
        e_mean = float(np.mean(emp_cell))
        se_cell = np.sqrt(np.maximum(sim_cell * (1.0 - sim_cell), 0.0) / float(S))
        tail_consistency["analytic_vs_sim_vs_emp"][str(kthr)] = {
            "analytic_tail_mean": a_mean,
            "sim_tail_mean": s_mean,
            "emp_tail_mean": e_mean,
            "analytic_minus_sim": float(a_mean - s_mean),
            "analytic_minus_emp": float(a_mean - e_mean),
            "sim_minus_emp": float(s_mean - e_mean),
            "sim_tail_mc_se_mean": float(np.mean(se_cell)),
            "sim_tail_mc_se_max": float(np.max(se_cell)),
            "analytic_minus_sim_mean_abs_by_cell": float(np.mean(
                np.abs(anal_cell - sim_cell))),
            "analytic_tail_max_cell": float(np.max(anal_cell)),
        }
    clipped_moments = {}
    if clip_count_total > 0:
        z, w, _ = gh_nodes(512)
        eta_un = eta_mean_cell[valid_oi_list, :, :, None] + sd_cell[valid_oi_list, :, :, None] * z[None, None, None, :]
        eta_cl = np.clip(eta_un, -eta_clip, eta_clip)
        lam_cl = dt * np.exp(eta_cl)
        mean_cl = np.sum(lam_cl * w[None, None, None, :], axis=-1)
        var_cl = np.sum(
            (lam_cl + lam_cl * lam_cl) * w[None, None, None, :], axis=-1
        ) - mean_cl * mean_cl
        clipped_moments = {
            "clipped_analytic_mean_mean": float(np.mean(mean_cl)),
            "clipped_analytic_var_mean": float(np.mean(var_cl)),
            "unclipped_analytic_mean_mean": float(np.mean(mu_eval_valid)),
            "unclipped_analytic_var_mean": float(np.mean(var_eval_valid)),
            "unclipped_minus_clipped_mean": float(np.mean(mu_eval_valid - mean_cl)),
            "unclipped_minus_clipped_var": float(np.mean(var_eval_valid - var_cl)),
        }
    out = {
        **base,
        "all_origins_ok": bool(all_origins_ok),
        "n_origins_success": int(n_success),
        "L0_aggregate": l0_agg,
        "cholesky_ok": bool(cholesky_ok),
        "n_eta_evaluations": n_eta_eval,
        "clip_count": int(clip_count_total),
        "clip_count_low": int(clip_count_low),
        "clip_count_high": int(clip_count_high),
        "clip_fraction": clip_fraction,
        "eta_eff_min": float(eta_eff_min),
        "eta_eff_max": float(eta_eff_max),
        "clip_audit": clip_audit,
        "moment_consistency": mom,
        "tail_consistency": tail_consistency,
        "clipped_analytic_moments": clipped_moments,
        "joint_v2": joint_v2,
        "temporal": temporal,
        "coexceed": coexceed,
        "energy_scores": {
            "energy_score": energy_joint,
            "energy_score_ind": energy_ind,
            "energy_dependence_skill": float(energy_ind - energy_joint),
            "energy_draws": S_energy,
        },
        "joint_b4style": joint_b4style,
        "residual_accumulation": {
            "r_sum_s_defined": True,
            "r_sq_s_defined": True,
            "r_cross_s_defined": True,
            "r_sum_s_shape": list(r_sum_s.shape),
            "r_sq_s_shape": list(r_sq_s.shape),
            "r_cross_s_shape": list(r_cross_s.shape),
            "resid_nonfinite_draws": int(resid_nonfinite_draws),
            "resid_nonfinite_entries": int(resid_nonfinite_entries),
            "n_origin_accumulations": int(n_success),
        },
        "all_finite": bool(all_finite([
            clip_audit, mom, tail_consistency, clipped_moments,
            joint_v2, temporal, coexceed, energy_joint, energy_ind, joint_b4style,
            float(eta_eff_min), float(eta_eff_max),
        ])),
    }
    return out
