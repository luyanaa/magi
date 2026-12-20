"""AMEI v1 common numeric, JSON, seed, and NB/Poisson predictive helpers.

New independent implementation for the AMEI v1 next round. It reuses only
read-only Bridge reconstruction/filter helpers and the atomic JSON writer from
the frozen common layer. It does not import old P0 metric/setup modules or old
P1 fitting functions as correctness references.
"""
from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import betainc, expit, gammainc, gammaincc, gammaln, logsumexp, roots_hermitenorm

from experiments.magi_hg_round import nrc_bridge_common as B

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/amei_v1_protocol.json"
DESIGN_PATH = "docs/MAGI_HG_ANALYTIC_MOMENT_EMISSION_IDENTIFICATION_DESIGN.zh-CN.md"
PROTOCOL_SCHEMA = "magi_hg.amei_v1.protocol.v1"
SCORE_SCHEMA = "magi_hg.amei_v1.score.v1"
VALIDATION_SCHEMA = "magi_hg.amei_v1.validation.v1"
SAME_MICE_CAVEAT = (
    "All six animals are the same historical mice across endpoints/dimensions; "
    "this is not independent cohort replication."
)
REQUIRED_TOP = {
    "real_panel_joint_fit_authorized": False,
    "real_panel_joint_fit_executed": False,
    "scored": False,
    "promotion": "none",
}
LOGDT = math.log(float(B.DT))
RMIN_GRID = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]
TAIL_THRESHOLDS = [10, 20, 50, 100, 200]
TRAIN_END_BIN = max(int(o) + int(B.S3_TRAIN_HORIZON) - 1 for o in B.S3_TRAIN_ORIGINS)
FREE_WINDOW_START = TRAIN_END_BIN + 1
FREE_WINDOW_END = B.TOTAL_BINS
FREE_STEPS = FREE_WINDOW_END - FREE_WINDOW_START
FREE_DRAWS = 16


# ---------------------------------------------------------------------------
# Basic IO / SHA / finite JSON checks
# ---------------------------------------------------------------------------
def sha_file(rel: str) -> str:
    p = Path(rel)
    if not p.is_absolute():
        p = ROOT / p
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_json(rel: str):
    p = Path(rel)
    if not p.is_absolute():
        p = ROOT / p
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def strict_finite(obj, path: str = "$", allow_none: bool = False) -> bool:
    if obj is None:
        if allow_none:
            return True
        raise ValueError(f"unexpected None at {path}")
    if isinstance(obj, bool):
        return True
    if isinstance(obj, (int, np.integer)):
        return True
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise ValueError(f"non-finite float at {path}: {v}")
        return True
    if isinstance(obj, str):
        return True
    if isinstance(obj, np.ndarray):
        return strict_finite(obj.tolist(), path, allow_none=allow_none)
    if isinstance(obj, dict):
        for k, v in obj.items():
            strict_finite(v, f"{path}.{k}", allow_none=allow_none)
        return True
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            strict_finite(v, f"{path}[{i}]", allow_none=allow_none)
        return True
    if isinstance(obj, (np.bool_,)):
        return True
    raise TypeError(f"unsupported JSON type at {path}: {type(obj).__name__}")


def write_json(rel: str, obj) -> None:
    strict_finite(obj)
    p = Path(rel)
    if not p.is_absolute():
        p = ROOT / p
    B.write_json(str(p), obj)


def native(obj):
    return B.json_native(obj)


def verify_sha_map(mapping: dict, label: str = "frozen") -> dict:
    bad = []
    observed = {}
    for rel, exp in sorted(mapping.items()):
        got = sha_file(rel)
        observed[rel] = got
        if got != exp:
            bad.append({"path": rel, "expected": exp, "got": got})
    if bad:
        raise RuntimeError(f"{label} SHA mismatch: {bad}")
    return {"label": label, "count": len(mapping), "all_ok": True, "mismatches": bad}


def verify_protocol() -> dict:
    proto = load_json(PROTOCOL_PATH)
    if proto.get("schema") != PROTOCOL_SCHEMA:
        raise RuntimeError("AMEI v1 protocol schema mismatch")
    for k, v in REQUIRED_TOP.items():
        if proto.get(k) != v:
            raise ValueError(f"protocol top-level {k} must be {v!r}")
    if sha_file(DESIGN_PATH) != proto["design_sha256"]:
        raise RuntimeError("AMEI v1 design SHA mismatch")
    checks = verify_sha_map(proto["preserved_sha256"], "preserved_sha256")
    return {
        "schema": "magi_hg.amei_v1.frozen_checks.v1",
        "all_ok": bool(checks["all_ok"]),
        "design_sha256": proto["design_sha256"],
        "protocol_sha256": sha_file(PROTOCOL_PATH),
        "preserved": checks,
    }


# ---------------------------------------------------------------------------
# Seeds / Gauss-Hermite / math primitives
# ---------------------------------------------------------------------------
def amei_seed(prefix: str, *parts) -> int:
    p = str(prefix)
    if not p.endswith("|"):
        p += "|"
    payload = p + "|".join(str(x) for x in parts)
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big") % (2**31 - 1)


@lru_cache(maxsize=64)
def gh_nodes(order: int):
    z, w = roots_hermitenorm(int(order))
    w = np.asarray(w, dtype=np.float64) / math.sqrt(2.0 * math.pi)
    z = np.asarray(z, dtype=np.float64)
    return z, w, np.log(w)


def softplus(x):
    x = np.asarray(x, dtype=np.float64)
    return np.logaddexp(0.0, x)


def softplus_moments_1d(a, v, order: int = 64, dt: float = float(B.DT)):
    """Return E[lam], E[lam^2] for lam=dt*softplus(a+sqrt(v)Z)."""
    a = np.asarray(a, dtype=np.float64)
    v = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    z, w, _ = gh_nodes(int(order))
    arg = a[..., None] + np.sqrt(v)[..., None] * z
    lam = float(dt) * softplus(arg)
    m1 = np.sum(lam * w, axis=-1)
    m2 = np.sum(lam * lam * w, axis=-1)
    return m1, m2


def solve_softplus_intercepts(mean_target, v, order: int = 64, dt: float = float(B.DT),
                              tol: float = 1e-12, max_iter: int = 70):
    """Solve E[dt*softplus(a+sqrt(v)Z)] = mean_target per element.

    Vectorized bracketed Newton/bisection. No silent clipping: non-positive
    targets raise, bracket failures and iteration counts are reported.
    """
    target = np.asarray(mean_target, dtype=np.float64)
    vv = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    if np.any(target <= 0.0) or not np.all(np.isfinite(target)):
        raise ValueError("softplus mean targets must be positive and finite")
    want = target / float(dt)
    z, w, _ = gh_nodes(int(order))
    sd = np.sqrt(vv)[..., None]
    shape = target.shape

    def f_and_df(a):
        arg = a[..., None] + sd * z
        s = softplus(arg)
        f = np.sum(s * w, axis=-1) - want
        df = np.sum(expit(arg) * w, axis=-1)
        return f, df

    # Bracket: softplus(x) >= max(x,0), so hi >= want + margin works.
    lo = np.full(shape, -60.0, dtype=np.float64)
    hi = np.maximum(60.0, want + np.sqrt(vv) + 10.0)
    for _ in range(12):
        flo, _ = f_and_df(lo)
        bad = flo > 0.0
        if not np.any(bad):
            break
        lo = np.where(bad, lo - 40.0, lo)
    fhi, _ = f_and_df(hi)
    for _ in range(12):
        bad = fhi < 0.0
        if not np.any(bad):
            break
        hi = np.where(bad, hi + np.maximum(40.0, hi), hi)
        fhi, _ = f_and_df(hi)
    if np.any(f_and_df(lo)[0] > 0.0) or np.any(fhi < 0.0):
        raise RuntimeError("failed to bracket softplus intercept")
    a = 0.5 * (lo + hi)
    iters = np.zeros(shape, dtype=np.int32)
    for it in range(int(max_iter)):
        f, df = f_and_df(a)
        iters = np.maximum(iters, it + 1)
        lo = np.where(f < 0.0, a, lo)
        hi = np.where(f > 0.0, a, hi)
        step = np.where(df > 1e-14, f / np.maximum(df, 1e-14), 0.0)
        cand = a - step
        out = (cand <= lo) | (cand >= hi) | ~np.isfinite(cand)
        a_new = np.where(out, 0.5 * (lo + hi), cand)
        if float(np.max(np.abs(a_new - a))) <= tol:
            a = a_new
            iters = np.full(shape, it + 1, dtype=np.int32)
            break
        a = a_new
    final_mean = softplus_moments_1d(a, vv, order=order, dt=dt)[0]
    rel_err = np.abs(final_mean - target) / np.maximum(np.abs(target), 1e-300)
    return a, {
        "max_abs_err": float(np.max(np.abs(final_mean - target))),
        "max_rel_err": float(np.max(rel_err)),
        "gh_order": int(order),
        "iterations": iters.tolist(),
        "nonfinite": bool(not np.all(np.isfinite(a))),
    }


# ---------------------------------------------------------------------------
# NB / Poisson predictive mixtures and corrected CDF/PIT
# ---------------------------------------------------------------------------
def nb_logpmf(y, lam, r):
    y = np.asarray(y, dtype=np.float64)
    lam = np.asarray(lam, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    lam_s = np.maximum(lam, 1e-300)
    rs = np.maximum(r, 1e-300)
    return (gammaln(y + rs) - gammaln(rs) - gammaln(y + 1.0)
            + rs * np.log(rs) + y * np.log(lam_s)
            - (rs + y) * np.log(rs + lam_s))


def nb_cdf_prev_correct(y, lam, r):
    """Correct P(Y<=y-1) for NB(r, mean=lam): I_{r/(r+lam)}(r,y)."""
    y = np.asarray(y, dtype=np.float64)
    lam = np.asarray(lam, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    x = r / (r + np.maximum(lam, 0.0))
    return np.where(y > 0.0, betainc(r, y, x), 0.0)


def nb_cdf_prev_wrong_stca(y, lam, r):
    """Historical STCA v1 wrong complement-argument formula (for audit only)."""
    y = np.asarray(y, dtype=np.float64)
    lam = np.asarray(lam, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    x = lam / (lam + r)
    return np.where(y > 0.0, betainc(r, y, x), 0.0)


def nb_tail_correct(y, lam, r):
    """P(Y>=y) for y>0; P(Y>=0)=1."""
    y = np.asarray(y, dtype=np.float64)
    lam = np.asarray(lam, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    x = lam / (lam + r)
    return np.where(y > 0.0, betainc(y, r, x), 1.0)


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


def _mixture_lam_nodes(kind: str, loc, v, order: int, dt: float, lmax=None):
    """loc: log-mean (exp) or softplus intercept (softplus); shape (...,)."""
    z, w, lw = gh_nodes(int(order))
    loc = np.asarray(loc, dtype=np.float64)
    v = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    arg = loc[..., None] + np.sqrt(v)[..., None] * z
    if kind == "exp":
        lam = float(dt) * np.exp(np.clip(arg, -745.0, 700.0))
    elif kind == "softplus":
        lam = float(dt) * softplus(arg)
        if lmax is not None:
            lam = np.clip(lam, 0.0, float(lmax))
    else:
        raise ValueError(f"unknown link kind: {kind}")
    return lam, w, lw


def mixture_predictive(kind: str, link: str, loc, v, obs, r=None, order: int = 128,
                       dt: float = float(B.DT), lmax=None,
                       need_tails: bool = True):
    """Mixture predictive metrics over GH latent fluctuation.

    kind: 'poisson' or 'nb'; link: 'exp' or 'softplus'.
    r: scalar, array broadcastable to obs shape (probe axis last), or None.
    """
    obs = np.asarray(obs, dtype=np.float64)
    loc = np.broadcast_to(np.asarray(loc, dtype=np.float64), obs.shape)
    v = np.broadcast_to(np.asarray(v, dtype=np.float64), obs.shape)
    lam, w, lw = _mixture_lam_nodes(link, loc, v, order, dt, lmax)  # (..., q)
    yy = obs[..., None]
    if kind == "poisson":
        lp_node = poisson_logpmf(yy, lam)
        cdf_node = poisson_cdf_prev(yy, lam)
        tail_node = poisson_tail(yy, lam)
        tail_thr = {str(k): np.sum(poisson_tail(float(k), lam) * w, axis=-1)
                    for k in TAIL_THRESHOLDS} if need_tails else {}
        mean = np.sum(lam * w, axis=-1)
        var = mean + (np.sum(lam * lam * w, axis=-1) - mean * mean)
    elif kind == "nb":
        if r is None:
            raise ValueError("NB requires r")
        rr = np.asarray(r, dtype=np.float64)
        if rr.ndim == 0:
            rr = np.full(obs.shape[-1], float(rr), dtype=np.float64)
        rr_b = rr.reshape((1,) * (obs.ndim - 1) + (rr.shape[0],))[..., None]
        lp_node = nb_logpmf(yy, lam, rr_b)
        cdf_node = nb_cdf_prev_correct(yy, lam, rr_b)
        tail_node = nb_tail_correct(yy, lam, rr_b)
        tail_thr = {str(k): np.sum(nb_tail_correct(float(k), lam, rr_b) * w, axis=-1)
                    for k in TAIL_THRESHOLDS} if need_tails else {}
        mean = np.sum(lam * w, axis=-1)
        var = (mean + np.sum(lam * lam / rr_b * w, axis=-1)
               + (np.sum(lam * lam * w, axis=-1) - mean * mean))
    else:
        raise ValueError(f"unknown kind: {kind}")
    logpmf = logsumexp(lp_node + lw, axis=-1)
    pmf = np.exp(logpmf)
    cdf_prev = np.sum(cdf_node * w, axis=-1)
    tail = np.sum(tail_node * w, axis=-1)
    return {
        "logpmf": logpmf,
        "pmf": pmf,
        "nll": -logpmf,
        "cdf_prev": cdf_prev,
        "tail": tail,
        "tail_thresholds": tail_thr,
        "mean": mean,
        "var": var,
        "lam_nodes": lam,
        "gh_weights": w,
    }


def pit_stats_from_pred(pred: dict, entry, seed_prefix: str, seed_parts):
    """Randomized PIT with legality checked before any clipping."""
    obs = np.asarray(entry, dtype=np.float64)
    pmf = np.asarray(pred["pmf"], dtype=np.float64)
    cdf_prev = np.asarray(pred["cdf_prev"], dtype=np.float64)
    O, H, n = obs.shape
    u = np.empty_like(obs)
    for oi in range(O):
        for hi in range(H):
            for ui in range(n):
                rng = np.random.default_rng(amei_seed(seed_prefix, *seed_parts, oi, hi + 1, ui))
                u[oi, hi, ui] = rng.random()
    pit_raw = cdf_prev + u * pmf
    tol = 1e-12
    illegal = (pit_raw < -tol) | (pit_raw > 1.0 + tol)
    pit = np.clip(pit_raw, 0.0, 1.0)
    flat = np.sort(pit.reshape(-1))
    N = flat.size
    ks = float(max(np.max(np.arange(1, N + 1) / N - flat),
                   np.max(flat - np.arange(0, N) / N))) if N else 0.0
    return {
        "pit_mean": float(np.mean(flat)),
        "pit_var": float(np.var(flat)),
        "pit_ks": ks,
        "pit_min": float(flat[0]),
        "pit_max": float(flat[-1]),
        "pit_raw_min": float(np.min(pit_raw)),
        "pit_raw_max": float(np.max(pit_raw)),
        "pit_clipped_count": int(np.sum((pit_raw < 0.0) | (pit_raw > 1.0))),
        "pit_illegal_count": int(np.sum(illegal)),
        "pit_legal_before_clip": bool(not np.any(illegal)),
        "pit_legality_tol": tol,
        "seed_prefix": seed_prefix,
    }


# ---------------------------------------------------------------------------
# Gaussian covariance propagation / moment helpers
# ---------------------------------------------------------------------------
def forecast_cov_blocks(Ps, A, Q, origins, horizon):
    """Per-origin forecast covariance blocks P[h] and cross blocks P[h,k]."""
    A = np.asarray(A, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    Ps = np.asarray(Ps, dtype=np.float64)
    H = int(horizon)
    out = []
    for r0 in origins:
        P_prev = 0.5 * (Ps[int(r0) - 1] + Ps[int(r0) - 1].T)
        ph = []
        for _ in range(H):
            P_prev = A @ P_prev @ A.T + Q
            P_prev = 0.5 * (P_prev + P_prev.T)
            ph.append(P_prev)
        blocks = [[None] * H for _ in range(H)]
        for h in range(H):
            for k in range(H):
                if h <= k:
                    Ak = np.linalg.matrix_power(A, k - h)
                    blk = ph[h] @ Ak.T
                else:
                    Ah = np.linalg.matrix_power(A, h - k)
                    blk = Ah @ ph[k]
                blocks[h][k] = blk
        out.append({"P": ph, "cross": blocks})
    return out


def loading_cross_cov(W, blocks):
    """Return K matrix size (H*m, H*m) from blocks[h][k]."""
    W = np.asarray(W, dtype=np.float64)
    H = len(blocks["P"])
    m = W.shape[0]
    K = np.empty((H * m, H * m), dtype=np.float64)
    for h in range(H):
        for k in range(H):
            blk = W @ blocks["cross"][h][k] @ W.T
            K[h * m:(h + 1) * m, k * m:(k + 1) * m] = blk
    return K


def cov_from_matrix(M):
    M = np.asarray(M, dtype=np.float64)
    return 0.5 * (M + M.T)


def min_eig_sym(M):
    M = cov_from_matrix(M)
    return float(np.min(np.linalg.eigvalsh(M)))


def rel_frob(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    den = float(np.linalg.norm(b, ord="fro"))
    return float(np.linalg.norm(a - b, ord="fro") / max(den, 1e-300))


def psd_summary(M):
    M = cov_from_matrix(M)
    tr = float(np.trace(M))
    diag = np.diag(M)
    return {
        "shape": [int(M.shape[0]), int(M.shape[1])],
        "symmetry_max_abs": float(np.max(np.abs(M - M.T))),
        "min_eig": min_eig_sym(M),
        "trace": tr,
        "min_diag": float(np.min(diag)),
        "psd_ok_1e8": bool(min_eig_sym(M) >= -1e-8 and np.min(diag) >= -1e-8),
    }
