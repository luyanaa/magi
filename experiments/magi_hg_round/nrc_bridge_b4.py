"""NRC-to-Production Bridge v1 - B4 independent distribution/joint/temporal audit.

All metrics in this module are implemented independently from the frozen Bridge
protocol.  Old P0-B/P0-D v2 cells are read only for required comparisons and
preservation; no old B4 metric helper is imported or called.
"""
from __future__ import annotations

import argparse
import datetime
import math
import time

import numpy as np
from scipy.spatial.distance import pdist
from scipy.special import gammaln, logsumexp, roots_hermitenorm
from scipy.stats import poisson

from experiments.magi_hg_round import nrc_bridge_common as B

SCHEMA = "magi_hg.nrc_bridge.b4.score.v1"
VAL_SCHEMA = "magi_hg.nrc_bridge.b4.validation.v1"
COMPLIANCE = {
    "scored": False,
    "promotion": "none",
    "real_panel_joint_fit_authorized": False,
    "real_panel_joint_fit_executed": False,
}
PROBES = tuple(int(x) for x in B.PROBES)
M = len(PROBES)
ORIGINS = tuple(int(x) for x in B.ORIGINS)
ARMS = ("S2", "S3")
ANIMALS = tuple(B.ANIMALS)
GH_NODE_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}
LOG_NLL_FLOOR = math.log(B.NLL_FLOOR)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Local independent numerical helpers
# ---------------------------------------------------------------------------
def _gh_nodes(order: int):
    order = int(order)
    if order not in GH_NODE_CACHE:
        z, w = roots_hermitenorm(order)
        w = w / math.sqrt(2.0 * math.pi)
        keep = np.isfinite(z) & np.isfinite(w) & (w > 0.0)
        GH_NODE_CACHE[order] = (z[keep].copy(), np.log(w[keep]).copy())
    z, logw = GH_NODE_CACHE[order]
    return z, logw


def _gh_logpmf_flat(lm, v, y, order: int = 512, chunk: int = 256) -> np.ndarray:
    lm = np.asarray(lm, dtype=np.float64).reshape(-1)
    v = np.maximum(np.asarray(v, dtype=np.float64).reshape(-1), 0.0)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if not (lm.size == v.size == y.size):
        raise ValueError("GH logpmf size mismatch")
    z, logw = _gh_nodes(order)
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


def _ratio_or_none(num: float, den: float):
    if not (math.isfinite(num) and math.isfinite(den)) or den == 0.0:
        return None
    return float(num / den)


def _corr_from_cov_checked(cov, label: str):
    cov = np.asarray(cov, dtype=np.float64)
    diag = np.diag(cov).astype(np.float64)
    finite = bool(np.isfinite(cov).all() and np.isfinite(diag).all())
    min_diag = float(np.min(diag)) if diag.size else None
    if not finite:
        return None, {"label": label, "ok": False, "reason": "nonfinite_cov", "min_diag": min_diag}
    if min_diag is None or min_diag <= 0.0:
        return None, {"label": label, "ok": False, "reason": "nonpositive_diag", "min_diag": min_diag}
    d = np.sqrt(diag)
    corr = cov / np.outer(d, d)
    np.fill_diagonal(corr, 1.0)
    if not np.isfinite(corr).all():
        return None, {"label": label, "ok": False, "reason": "nonfinite_corr", "min_diag": min_diag}
    return corr, {"label": label, "ok": True, "reason": None, "min_diag": min_diag}


def _safe_cholesky(mat, name: str, tol_rel: float = 1e-10):
    """Explicit Cholesky without jitter or silent symmetrization."""
    A = np.asarray(mat, dtype=np.float64)
    info = {
        "name": name,
        "shape": list(A.shape),
        "finite": bool(np.isfinite(A).all()),
        "symmetry_max_abs": None,
        "symmetry_tol": None,
        "symmetry_ok": False,
        "lower_triangular_ok": False,
        "reconstruction_max_abs": None,
        "min_diag": None,
        "cholesky_ok": False,
        "error": None,
        "jitter": 0.0,
    }
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        info["error"] = "bad_shape"
        return None, info
    if not info["finite"]:
        info["error"] = "nonfinite_matrix"
        return None, info
    sym = float(np.max(np.abs(A - A.T)))
    scale = max(1.0, float(np.max(np.abs(A))))
    tol = float(tol_rel * scale)
    info["symmetry_max_abs"] = sym
    info["symmetry_tol"] = tol
    info["symmetry_ok"] = bool(sym <= tol)
    if not info["symmetry_ok"]:
        info["error"] = "not_symmetric"
        return None, info
    try:
        L = np.linalg.cholesky(A)
    except np.linalg.LinAlgError as exc:
        info["error"] = f"cholesky_failed: {exc}"
        return None, info
    diag = np.diag(L)
    recon = float(np.max(np.abs(L @ L.T - A)))
    lower_ok = bool(np.array_equal(L, np.tril(L)))
    info["lower_triangular_ok"] = lower_ok
    info["reconstruction_max_abs"] = recon
    info["min_diag"] = float(np.min(diag))
    ok = bool(
        np.isfinite(L).all()
        and np.all(diag > 0.0)
        and lower_ok
        and recon <= tol
    )
    info["cholesky_ok"] = ok
    if not ok:
        info["error"] = "post_cholesky_check_failed"
        return None, info
    return L, info


def _pearson(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        return None, 0, "size_mismatch"
    mask = np.isfinite(a) & np.isfinite(b)
    n = int(mask.sum())
    if n < 2:
        return None, n, "insufficient_n"
    av = a[mask]
    bv = b[mask]
    ac = av - av.mean()
    bc = bv - bv.mean()
    sa = float(np.dot(ac, ac))
    sb = float(np.dot(bc, bc))
    if not (sa > 0.0 and sb > 0.0):
        return None, n, "zero_variance"
    val = float(np.dot(ac, bc) / math.sqrt(sa * sb))
    if not math.isfinite(val):
        return None, n, "nonfinite"
    return val, n, None


# ---------------------------------------------------------------------------
# Old cell loading and read-only summaries
# ---------------------------------------------------------------------------
def _cell_path(animal: str, kind: str) -> str:
    if kind == "p0b":
        return f"results/magi_hg/p0b_distribution_ablation_cells/{animal}_p0b_distribution_ablation_cell.json"
    if kind == "p0d":
        return f"results/magi_hg/p0d_v2_quadrature_tail_audit_cells/{animal}_p0d_v2_quadrature_tail_audit_cell.json"
    raise ValueError(kind)


def _load_old_cells(animal: str, protocol: dict, ctx: dict):
    p0b_rel = _cell_path(animal, "p0b")
    p0d_rel = _cell_path(animal, "p0d")
    meta = {}
    for kind, rel in (("p0b", p0b_rel), ("p0d_v2", p0d_rel)):
        got = B.sha_file(rel)
        exp = protocol.get("readonly_sources", {}).get(rel)
        ro = ctx.get("readonly", {}).get(rel, {})
        meta[kind] = {
            "path": rel,
            "sha256": got,
            "expected_sha256": exp,
            "sha_match": bool(got == exp),
            "readonly_ok": bool(ro.get("ok", False)),
            "source_note": (
                "read-only old P0-B distribution ablation cell; never modified by B4"
                if kind == "p0b"
                else "read-only old P0-D v2 quadrature/tail audit cell; never modified by B4"
            ),
        }
    return B.load_json(p0b_rel), B.load_json(p0d_rel), meta


def _old_p0b_summary(p0b: dict) -> dict:
    arm_stats = {}
    joint = {}
    stat_keys = (
        "nll_mean_over_origins", "coverage_50_mean_over_origins",
        "coverage_90_mean_over_origins", "conditional_fano_mean_over_origins",
        "conditional_mean_mean_over_origins", "conditional_var_mean_over_origins",
        "emp_fano", "emp_mean", "emp_var", "entropy_mean_over_origins",
        "pit_ks_over_origins", "pit_mean_over_origins", "pit_var_over_origins",
        "pooled_fano", "pooled_mean", "pooled_var", "tail_abs_diff_mean",
    )
    for arm in ARMS:
        arm_stats[arm] = {}
        for scope in ("all", "h4", "h8"):
            src = p0b.get("arms", {}).get(arm, {}).get(scope, {})
            arm_stats[arm][scope] = {
                k: float(src[k]) for k in stat_keys if k in src and src[k] is not None
            }
        j = p0b.get("joint", {}).get(arm, {})
        joint[arm] = {
            "seed": j.get("seed"),
            "metrics": dict(j.get("metrics", {})),
            "coexceed": dict(j.get("coexceed", {})),
        }
    return {
        "schema": p0b.get("schema"),
        "animal": p0b.get("animal"),
        "gates": dict(p0b.get("gates", {})),
        "arm_stats_readonly": arm_stats,
        "joint_readonly": joint,
    }


def _old_p0d_summary(p0d: dict) -> dict:
    checks = p0d.get("checks", {})
    gh_out = {}
    gh_keys = (
        "method", "logprob_converged", "logprob_order_used",
        "logprob_terminal_order", "logprob_max_refine_diff",
        "logprob_terminal_max_refine_diff", "tail_converged",
        "tail_order_used", "tail_terminal_order", "tail_max_refine_diff",
        "tail_terminal_max_refine_diff",
    )
    for arm in ARMS:
        g = p0d.get("gh", {}).get(arm, {})
        gh_out[arm] = {k: g.get(k) for k in gh_keys if k in g}
    return {
        "schema": p0d.get("schema"),
        "animal": p0d.get("animal"),
        "verdict": checks.get("verdict"),
        "gates": dict(checks.get("gates", {})),
        "all_gates_true": checks.get("all_gates_true"),
        "protocol_sha256": p0d.get("protocol_sha256"),
        "nll_adapted": p0d.get("nll_adapted"),
        "nll_archive": p0d.get("nll_archive"),
        "gh": gh_out,
        "archive_consistency": p0d.get("archive_consistency"),
        "archive_diff": p0d.get("archive_diff"),
        "data_checks": p0d.get("data_checks"),
        "s3_calibration": p0d.get("s3_calibration"),
        "note": "copied read-only from old P0-D v2 cell; old statuses/values are preserved unchanged",
    }


# ---------------------------------------------------------------------------
# B4 metric groups
# ---------------------------------------------------------------------------
def _marginal_nll(lm, vv, y, order: int = 512):
    lp = _gh_logpmf_flat(lm, vv, y, order=order).reshape(np.asarray(y).shape)
    nll_terms = -np.maximum(lp, LOG_NLL_FLOOR)
    if not np.isfinite(nll_terms).all():
        raise FloatingPointError("nonfinite marginal NLL terms")
    by_probe = {}
    for ui, probe in enumerate(PROBES):
        by_probe[str(probe)] = float(np.mean(nll_terms[:, :, ui]))
    return {
        "definition": "nll=-log(max(pmf,1e-300)); overall mean over origins/horizons/probes; h4=horizon 4; h8=horizon 8",
        "order": int(order),
        "nll_floor": float(B.NLL_FLOOR),
        "log_pmf_floor": float(LOG_NLL_FLOOR),
        "overall": float(np.mean(nll_terms)),
        "h4": float(np.mean(nll_terms[:, 3, :])),
        "h8": float(np.mean(nll_terms[:, 7, :])),
        "by_probe": by_probe,
        "floor_hit_count": int(np.sum(lp < LOG_NLL_FLOOR)),
        "min_logpmf": float(np.min(lp)) if np.isfinite(np.min(lp)) else None,
        "min_logpmf_is_neg_inf": bool(np.isneginf(np.min(lp))),
        "min_logpmf_sentinel": "neg_inf_probability_underflow" if np.isneginf(np.min(lp)) else None,
        "max_logpmf": float(np.max(lp)) if np.isfinite(np.max(lp)) else None,
        "n_points": int(nll_terms.size),
    }, lp


def _pit_u_array(animal: str, origins) -> np.ndarray:
    u = np.empty((len(origins), int(B.HORIZON), M), dtype=np.float64)
    for oi, origin in enumerate(origins):
        for hi in range(int(B.HORIZON)):
            for ui, probe in enumerate(PROBES):
                rng = np.random.default_rng(B.b4_seed("pit", animal, int(origin), hi + 1, int(probe)))
                u[oi, hi, ui] = float(rng.random())
    return u


def _uniformity_stats(values) -> dict:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    if n == 0 or not np.isfinite(arr).all():
        return {
            "n": n, "mean": None, "var": None, "ks": None,
            "bin_counts": None, "bin_empirical_freq": None,
            "bin_nominal_prob": None, "bin_abs_diff": None,
            "max_abs_bin_diff": None, "all_finite": False,
        }
    s = np.sort(arr)
    idx = np.arange(1, n + 1, dtype=np.float64)
    d_plus = float(np.max(idx / float(n) - s))
    d_minus = float(np.max(s - (idx - 1.0) / float(n)))
    ks = float(max(d_plus, d_minus))
    edges = np.linspace(0.0, 1.0, 21)
    counts, _ = np.histogram(arr, bins=edges)
    nominal = np.full(20, 0.05, dtype=np.float64)
    freq = counts.astype(np.float64) / float(n)
    abs_diff = freq - nominal
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "var": float(np.var(arr, ddof=0)),
        "var_ddof": 0,
        "ks": ks,
        "ks_definition": "two-sided Kolmogorov-Smirnov distance to Uniform(0,1)",
        "bin_edges": edges.tolist(),
        "bin_counts": [int(x) for x in counts],
        "bin_empirical_freq": freq.tolist(),
        "bin_nominal_prob": nominal.tolist(),
        "bin_abs_diff": abs_diff.tolist(),
        "max_abs_bin_diff": float(np.max(np.abs(abs_diff))),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "all_finite": True,
    }


def _pit_metrics(lm, vv, y, u_array, animal: str, arm: str, protocol: dict):
    pit_cfg = protocol["b4"]["pit"]
    order = 512
    z, logw = _gh_nodes(order)
    y_int = np.asarray(y, dtype=np.int64)
    if not np.allclose(np.asarray(y, dtype=np.float64), y_int.astype(np.float64), rtol=0.0, atol=1e-12):
        raise ValueError("PIT observed counts are not integer")
    lm_f = np.asarray(lm, dtype=np.float64).reshape(-1)
    v_f = np.maximum(np.asarray(vv, dtype=np.float64).reshape(-1), 0.0)
    y_f = y_int.reshape(-1)
    u_f = np.asarray(u_array, dtype=np.float64).reshape(-1)
    if not (lm_f.size == v_f.size == y_f.size == u_f.size):
        raise ValueError("PIT input size mismatch")
    pit_raw = np.empty(lm_f.size, dtype=np.float64)
    n_ge_overflow = int(np.sum(y_f >= int(pit_cfg["overflow_bin"])))
    unique_y = [int(v) for v in np.unique(y_f)]
    for Y in unique_y:
        idx = np.flatnonzero(y_f == Y)
        lm_g = lm_f[idx]
        v_g = v_f[idx]
        eta = lm_g[:, None] + np.sqrt(v_g)[:, None] * z[None, :]
        ec = np.clip(eta, -745.0, 700.0)
        lam = np.exp(ec)
        if Y < int(pit_cfg["overflow_bin"]):
            pmfs = np.empty((Y + 1, idx.size), dtype=np.float64)
            for k in range(Y + 1):
                lp_k = logsumexp(logw[None, :] + k * ec - lam - gammaln(k + 1.0), axis=1)
                pmfs[k] = np.exp(lp_k)
            cdf_prev = np.sum(pmfs[:Y], axis=0) if Y > 0 else np.zeros(idx.size, dtype=np.float64)
            p_y = pmfs[Y]
            pit_raw[idx] = cdf_prev + u_f[idx] * p_y
        else:
            pmfs = np.empty((int(pit_cfg["overflow_bin"]), idx.size), dtype=np.float64)
            for k in range(int(pit_cfg["overflow_bin"])):
                lp_k = logsumexp(logw[None, :] + k * ec - lam - gammaln(k + 1.0), axis=1)
                pmfs[k] = np.exp(lp_k)
            cdf = np.sum(pmfs, axis=0)
            log_tail = poisson.logsf(int(pit_cfg["overflow_bin"]) - 1, lam)
            log_ov = logsumexp(logw[None, :] + log_tail, axis=1)
            p_ov = np.exp(log_ov)
            pit_raw[idx] = cdf + u_f[idx] * p_ov
    nonfinite_count = int(np.sum(~np.isfinite(pit_raw)))
    clipped_mask = (pit_raw < 0.0) | (pit_raw > 1.0)
    clipped_count = int(np.sum(clipped_mask))
    pit_clipped = np.clip(pit_raw, 0.0, 1.0)
    pit3 = pit_clipped.reshape(np.asarray(y).shape)
    overall = _uniformity_stats(pit3)
    by_probe = {
        str(probe): _uniformity_stats(pit3[:, :, ui])
        for ui, probe in enumerate(PROBES)
    }
    by_horizon = {
        str(hi): _uniformity_stats(pit3[:, hi, :])
        for hi in range(int(pit3.shape[1]))
    }
    return {
        "definition": pit_cfg["definition"],
        "grid_k": int(pit_cfg["grid_k"]),
        "overflow_bin": int(pit_cfg["overflow_bin"]),
        "seed_prefix": pit_cfg["seed_prefix"],
        "seed_rule": "u per point from numpy default_rng(b4_seed('pit', animal, origin, h+1, probe)).random(); seed tuple omits arm, so S2/S3 share u",
        "u_summary": {
            "n_points": int(u_f.size),
            "min": float(np.min(u_f)),
            "max": float(np.max(u_f)),
            "mean": float(np.mean(u_f)),
        },
        "n_points": int(y_f.size),
        "n_ge_overflow": int(n_ge_overflow),
        "y_max": int(np.max(y_f)),
        "pit_raw_min": float(np.min(pit_raw)) if nonfinite_count == 0 else None,
        "pit_raw_max": float(np.max(pit_raw)) if nonfinite_count == 0 else None,
        "pit_min": float(np.min(pit_clipped)),
        "pit_max": float(np.max(pit_clipped)),
        "clipped_count": int(clipped_count),
        "nonfinite_count": int(nonfinite_count),
        "overall": overall,
        "by_probe": by_probe,
        "by_horizon": by_horizon,
        "caveat": pit_cfg["caveat"],
    }


def _residual_moment_stats(y, mu, var, r, mask) -> dict:
    ys = np.asarray(y, dtype=np.float64)[mask]
    mus = np.asarray(mu, dtype=np.float64)[mask]
    vs = np.asarray(var, dtype=np.float64)[mask]
    rs = np.asarray(r, dtype=np.float64)[mask]
    n = int(rs.size)
    if n < 2:
        return {"n": n, "all_finite": False}
    mean_r = float(np.mean(rs))
    var_r = float(np.mean((rs - mean_r) ** 2))
    skew = float(np.mean(rs ** 3))
    fourth = float(np.mean(rs ** 4))
    emp_mean = float(np.mean(ys))
    emp_var = float(np.mean((ys - emp_mean) ** 2))
    mean_mu = float(np.mean(mus))
    mean_var = float(np.mean(vs))
    var_mu = float(np.var(mus, ddof=1))
    pooled_var = float(mean_var + var_mu)
    emp_fano = _ratio_or_none(emp_var, emp_mean)
    pooled_fano = _ratio_or_none(pooled_var, mean_mu)
    cond_fano_mean = float(np.mean(vs / mus)) if np.all(mus > 0.0) else None
    out = {
        "n": n,
        "mean": mean_r,
        "var": var_r,
        "var_ddof": 0,
        "skew": skew,
        "third_moment": skew,
        "fourth_moment": fourth,
        "E_r3": skew,
        "E_r4": fourth,
        "empirical_mean": emp_mean,
        "empirical_var": emp_var,
        "empirical_var_ddof": 0,
        "empirical_fano": emp_fano,
        "mean_mu": mean_mu,
        "mean_var": mean_var,
        "var_mu_ddof1": var_mu,
        "pooled_var": pooled_var,
        "pooled_fano": pooled_fano,
        "conditional_fano_mean": cond_fano_mean,
        "all_finite": bool(all(
            math.isfinite(float(x)) for x in (
                mean_r, var_r, skew, fourth, emp_mean, emp_var, mean_mu,
                mean_var, var_mu, pooled_var,
            )
        ) and emp_fano is not None and pooled_fano is not None
          and cond_fano_mean is not None and math.isfinite(cond_fano_mean)),
    }
    return out


def _residual_metrics(y, mu, var, arm: str, protocol: dict):
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    if not (y.shape == mu.shape == var.shape):
        raise ValueError("residual shape mismatch")
    good = (
        np.isfinite(y) & np.isfinite(mu) & np.isfinite(var)
        & (var > 0.0)
    )
    degenerate_count = int(np.sum(~good))
    safe_var = np.where(good, var, 1.0)
    r = (y - mu) / np.sqrt(safe_var)
    r = np.where(good, r, np.nan)
    finite_r = np.isfinite(r)
    masked_count = int(np.sum(good & ~finite_r))
    if masked_count:
        good = good & finite_r
    overall = _residual_moment_stats(y, mu, var, r, good)
    by_probe = {}
    for ui, probe in enumerate(PROBES):
        by_probe[str(probe)] = _residual_moment_stats(
            y[:, :, ui], mu[:, :, ui], var[:, :, ui], r[:, :, ui], good[:, :, ui]
        )
    yf = y[good]
    muf = mu[good]
    vf = var[good]
    rf = r[good]
    order_idx = np.argsort(muf, kind="mergesort")
    bins = []
    bins_n = 5
    n_total = int(order_idx.size)
    base = n_total // bins_n
    rem = n_total % bins_n
    start = 0
    for bi in range(bins_n):
        size = base + (1 if bi < rem else 0)
        idx = order_idx[start:start + size]
        start += size
        if idx.size == 0:
            bins.append({
                "bin": bi + 1, "count": 0, "mu_min": None, "mu_max": None,
                "mu_mean": None, "residual_mean": None, "residual_var": None,
            })
            continue
        bins.append({
            "bin": bi + 1,
            "count": int(idx.size),
            "mu_min": float(np.min(muf[idx])),
            "mu_max": float(np.max(muf[idx])),
            "mu_mean": float(np.mean(muf[idx])),
            "residual_mean": float(np.mean(rf[idx])),
            "residual_var": float(np.mean((rf[idx] - np.mean(rf[idx])) ** 2)),
        })
    fano = {
        "definition": "empirical_fano=var(y,ddof=0)/mean(y); conditional_fano_mean=mean(var/mu); pooled_fano=(mean(var)+var(mu,ddof=1))/mean(mu)",
        "empirical_fano": overall.get("empirical_fano"),
        "conditional_fano_mean": overall.get("conditional_fano_mean"),
        "pooled_fano": overall.get("pooled_fano"),
        "by_probe": {
            str(probe): {
                "empirical_fano": by_probe[str(probe)].get("empirical_fano"),
                "conditional_fano_mean": by_probe[str(probe)].get("conditional_fano_mean"),
                "pooled_fano": by_probe[str(probe)].get("pooled_fano"),
            }
            for probe in PROBES
        },
    }
    pooled_variance = {
        "definition": protocol["b4"]["residual_moments"]["pooled_variance"],
        "empirical_var": overall.get("empirical_var"),
        "mean_conditional_var": overall.get("mean_var"),
        "var_mu_ddof1": overall.get("var_mu_ddof1"),
        "mean_var_plus_var_mu": overall.get("pooled_var"),
        "empirical_mean": overall.get("empirical_mean"),
        "mean_mu": overall.get("mean_mu"),
        "fano": fano,
    }
    return {
        "definition": {
            "mu": protocol["b4"]["residual_moments"]["mu"],
            "var": protocol["b4"]["residual_moments"]["var"],
            "r": protocol["b4"]["residual_moments"]["r"],
            "stats": protocol["b4"]["residual_moments"]["stats"],
            "quintile_bins_by_mu": int(protocol["b4"]["residual_moments"]["quintile_bins_by_mu"]),
        },
        "arm": arm,
        "overall": overall,
        "mean": overall.get("mean"),
        "var": overall.get("var"),
        "skew": overall.get("skew"),
        "third_moment": overall.get("third_moment"),
        "fourth_moment": overall.get("fourth_moment"),
        "by_probe": by_probe,
        "fano": fano,
        "quintile_bins_by_mu": {
            "n_bins": bins_n,
            "n_total": n_total,
            "binning_rule": "sort valid cells by predicted mu ascending (stable mergesort), split into 5 equal-count quantile bins; first bins receive remainder; mu_min/mu_max/mu_mean/residual_mean/residual_var reported",
            "bins": bins,
        },
        "pooled_variance": pooled_variance,
        "degenerate_count": degenerate_count,
        "nonfinite_count": masked_count,
        "all_finite": bool(overall.get("all_finite", False) and all(
            bool(v.get("all_finite", False)) for v in by_probe.values()
        )),
    }


def _joint_sim(rec, eta_eval, v_eval, s_vec, obs_future, mu_eval, var_eval,
               arm: str, H: int, animal: str, protocol: dict, collect_temporal: bool = False):
    joint_cfg = protocol["b4"]["joint"]
    S = int(joint_cfg["draws"])
    S_energy = int(joint_cfg["energy_draws"])
    eta_clip = float(joint_cfg["eta_clip"])
    thresholds = [int(x) for x in joint_cfg["coexceed_thresholds"]]
    origins = [int(x) for x in protocol["b4"]["origins"]]
    ms = np.asarray(rec["ms"], dtype=np.float64)
    Ps = np.asarray(rec["Ps"], dtype=np.float64)
    A = np.asarray(rec["A"], dtype=np.float64)
    Q = np.asarray(rec["Q_calc"], dtype=np.float64)
    W = np.asarray(rec["plugin_W"], dtype=np.float64)
    eta_eval = np.asarray(eta_eval, dtype=np.float64)
    v_eval = np.asarray(v_eval, dtype=np.float64)
    s_vec = np.asarray(s_vec, dtype=np.float64)
    obs_vectors = np.asarray(obs_future, dtype=np.float64)[:, :H, :].sum(axis=1)
    k = int(A.shape[0])
    m = M
    emp_cov = np.cov(obs_vectors, rowvar=False, ddof=0)
    corr_emp, corr_emp_info = _corr_from_cov_checked(emp_cov, "empirical_cov")
    emp_norm = float(np.linalg.norm(emp_cov, ord="fro"))
    emp_corr_norm = float(np.linalg.norm(corr_emp, ord="fro")) if corr_emp is not None else None
    emp_co_by_thr = []
    for c in thresholds:
        ind = (obs_vectors >= float(c)).astype(np.float64)
        mat = ind.T @ ind / float(len(origins))
        emp_co_by_thr.append(float((mat.sum() - np.trace(mat)) / (m * (m - 1))))
    LQ, info_lq = _safe_cholesky(Q, "Q_calc")
    seed = int(B.b4_seed("joint", animal, arm, int(H)))
    seed_rule = f"default_rng(b4_seed('joint', {animal!r}, {arm!r}, {int(H)})) = {seed}"
    base_payload = {
        "H": int(H),
        "arm": arm,
        "animal": animal,
        "draws": S,
        "energy_draws": S_energy,
        "eta_clip": eta_clip,
        "coexceed_thresholds": thresholds,
        "n_probes": m,
        "n_origins_expected": len(origins),
        "seed": seed,
        "seed_rule": seed_rule,
        "simulation_formula": joint_cfg["simulation"],
        "empirical_vector": joint_cfg["empirical_vector"],
        "pred_cov_definition": joint_cfg["pred_cov"],
        "emp_cov_definition": joint_cfg["emp_cov"],
        "energy_score_definition": "first energy_draws simulated cum vectors: mean Euclidean distance to empirical vector minus 0.5*mean pairwise Euclidean distance among draws; averaged over origins",
        "coexceed_definition": "per threshold c: over ordered off-diagonal probe pairs mean over origins and draws of 1(Y_i>=c)*1(Y_j>=c), normalized by m*(m-1); coexceed_pred/emp/abs_diff are means over thresholds",
        "LQ_cholesky": info_lq,
    }
    if LQ is None:
        return {
            **base_payload,
            "all_origins_ok": False,
            "n_origins_success": 0,
            "L0_aggregate": {"n_matrices": len(origins), "n_success": 0, "failures": [], "max_reconstruction_abs": None, "min_diag": None},
            "cholesky_ok": False,
            "metrics": None,
            "coexceed": None,
            "clip_count": 0,
            "clip_count_low": 0,
            "clip_count_high": 0,
            "clip_fraction": None,
            "eta_eff_min": None,
            "eta_eff_max": None,
            "all_finite": False,
        }, None
    rng = np.random.default_rng(seed)
    sqrt_s = np.sqrt(np.maximum(s_vec, 0.0))
    cov_pred_sum = np.zeros((m, m), dtype=np.float64)
    co_pred_sum = np.zeros(len(thresholds), dtype=np.float64)
    energy_joint_sum = 0.0
    energy_ind_sum = 0.0
    clip_count_low = 0
    clip_count_high = 0
    clip_count_total = 0
    eta_eff_min = math.inf
    eta_eff_max = -math.inf
    l0_success = 0
    l0_failures = []
    l0_max_recon = 0.0
    l0_min_diag = math.inf
    temp_cov_sum = np.zeros((m, H, H), dtype=np.float64) if collect_temporal else None
    if collect_temporal:
        r_sum_s = np.zeros((S, H, m), dtype=np.float64)
        r_sq_s = np.zeros((S, H, m), dtype=np.float64)
        r_cross_s = np.zeros((S, max(H - 1, 0), m), dtype=np.float64)
        resid_nonfinite_draws = 0
        resid_nonfinite_entries = 0
    else:
        r_sum_s = r_sq_s = r_cross_s = None
        resid_nonfinite_draws = 0
        resid_nonfinite_entries = 0
    for oi, origin in enumerate(origins):
        P0_raw = np.asarray(Ps[origin - 1], dtype=np.float64)
        P0 = 0.5 * (P0_raw + P0_raw.T)
        L0, info0 = _safe_cholesky(P0, f"P0[{animal}][{origin}]")
        if L0 is None:
            l0_failures.append({"origin": int(origin), "info": info0})
            continue
        l0_success += 1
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
            elif arm == "S3":
                base = eta_eval[oi, hi] - 0.5 * (s_vec - 1.0) * v_eval[oi, hi]
                eta_eff = base[None, :] + sqrt_s[None, :] * proj
            else:
                raise ValueError(f"unsupported arm: {arm}")
            lo_mask = eta_eff < -eta_clip
            hi_mask = eta_eff > eta_clip
            clip_count_low += int(np.sum(lo_mask))
            clip_count_high += int(np.sum(hi_mask))
            clip_count_total += int(np.sum(lo_mask | hi_mask))
            eta_eff_min = min(eta_eff_min, float(np.min(eta_eff)))
            eta_eff_max = max(eta_eff_max, float(np.max(eta_eff)))
            lam = float(B.DT) * np.exp(np.clip(eta_eff, -eta_clip, eta_clip))
            draws = rng.poisson(lam).astype(np.int32)
            traj[:, hi, :] = draws
            cum += draws.astype(np.float64)
        cov_pred_sum += np.cov(cum, rowvar=False, ddof=0)
        for ti, c in enumerate(thresholds):
            ind = (cum >= float(c)).astype(np.float64)
            mat = ind.T @ ind / float(S)
            co_pred_sum[ti] += float((mat.sum() - np.trace(mat)) / (m * (m - 1)))
        draws_e = cum[:S_energy]
        obs_vec = obs_vectors[oi]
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
        if collect_temporal:
            traj_f = traj.astype(np.float64)
            mean_traj = traj_f.mean(axis=0)
            centered = traj_f - mean_traj[None, :, :]
            for ui in range(m):
                X = centered[:, :, ui]
                temp_cov_sum[ui] += (X.T @ X) / float(S)
            mu_slice = mu_eval[oi, :H, :]
            var_slice = var_eval[oi, :H, :]
            r_draw = (traj_f - mu_slice[None, :, :]) / np.sqrt(var_slice)[None, :, :]
            if not np.isfinite(r_draw).all():
                bad = ~np.isfinite(r_draw)
                resid_nonfinite_entries += int(np.sum(bad))
                resid_nonfinite_draws += int(np.sum(np.any(bad, axis=(1, 2))))
            r_sum_s += r_draw
            r_sq_s += r_draw * r_draw
            if H > 1:
                r_cross_s += r_draw[:, :-1, :] * r_draw[:, 1:, :]
    n_success = l0_success
    all_origins_ok = bool(n_success == len(origins) and not l0_failures)
    l0_agg = {
        "n_matrices": int(len(origins)),
        "n_success": int(n_success),
        "failures": l0_failures,
        "max_reconstruction_abs": float(l0_max_recon) if l0_success else None,
        "min_diag": float(l0_min_diag) if l0_success else None,
    }
    cholesky_ok = bool(info_lq["cholesky_ok"] and all_origins_ok)
    if n_success < 1:
        return {
            **base_payload,
            "all_origins_ok": False,
            "n_origins_success": 0,
            "L0_aggregate": l0_agg,
            "cholesky_ok": False,
            "metrics": None,
            "coexceed": None,
            "clip_count": int(clip_count_total),
            "clip_count_low": int(clip_count_low),
            "clip_count_high": int(clip_count_high),
            "clip_fraction": None,
            "eta_eff_min": None,
            "eta_eff_max": None,
            "all_finite": False,
        }, None
    cov_pred = cov_pred_sum / float(n_success)
    corr_pred, corr_pred_info = _corr_from_cov_checked(cov_pred, "pred_cov")
    pred_co_by_thr = [float(x) for x in (co_pred_sum / float(n_success))]
    emp_co_by_thr_list = [float(x) for x in emp_co_by_thr]
    abs_diff_by_thr = [abs(p - e) for p, e in zip(pred_co_by_thr, emp_co_by_thr_list)]
    coexceed = {
        "thresholds": thresholds,
        "n_probe_pairs": int(m * (m - 1) // 2),
        "pred_mean_over_pairs_by_threshold": pred_co_by_thr,
        "emp_mean_over_pairs_by_threshold": emp_co_by_thr_list,
        "abs_diff_by_threshold": abs_diff_by_thr,
        "pred_mean": float(np.mean(pred_co_by_thr)),
        "emp_mean": float(np.mean(emp_co_by_thr_list)),
        "abs_diff_mean": float(np.mean(abs_diff_by_thr)),
    }
    energy_joint = float(energy_joint_sum / float(n_success))
    energy_ind = float(energy_ind_sum / float(n_success))
    off = ~np.eye(m, dtype=bool)
    if corr_pred is not None and corr_emp is not None and emp_cov.size:
        metrics = {
            "cov_rel_frob": _ratio_or_none(
                float(np.linalg.norm(cov_pred - emp_cov, ord="fro")), emp_norm),
            "corr_rel_frob": _ratio_or_none(
                float(np.linalg.norm(corr_pred - corr_emp, ord="fro")), float(emp_corr_norm)),
            "trace_ratio": _ratio_or_none(float(np.trace(cov_pred)), float(np.trace(emp_cov))),
            "offdiag_abs_mean_pred": float(np.abs(corr_pred[off]).mean()),
            "offdiag_abs_mean_emp": float(np.abs(corr_emp[off]).mean()),
            "coexceed_pred": float(coexceed["pred_mean"]),
            "coexceed_emp": float(coexceed["emp_mean"]),
            "coexceed_abs_diff": float(coexceed["abs_diff_mean"]),
            "energy_score": energy_joint,
            "energy_score_ind": energy_ind,
            "energy_dependence_skill": float(energy_ind - energy_joint),
            "energy_score_1s": energy_joint,
            "energy_score_ind_1s": energy_ind,
        }
    else:
        metrics = None
    n_eta_eval = int(n_success * S * H * m)
    clip_fraction = float(clip_count_total / n_eta_eval) if n_eta_eval > 0 else None
    payload = {
        **base_payload,
        "all_origins_ok": bool(all_origins_ok),
        "n_origins_success": int(n_success),
        "L0_aggregate": l0_agg,
        "cholesky_ok": bool(cholesky_ok),
        "metrics": metrics,
        "coexceed": coexceed,
        "cov_pred_min_diag": float(np.min(np.diag(cov_pred))),
        "cov_emp_min_diag": float(np.min(np.diag(emp_cov))),
        "corr_pred_check": corr_pred_info,
        "corr_emp_check": corr_emp_info,
        "trace_emp": float(np.trace(emp_cov)),
        "trace_pred": float(np.trace(cov_pred)),
        "clip_count": int(clip_count_total),
        "clip_count_low": int(clip_count_low),
        "clip_count_high": int(clip_count_high),
        "n_eta_evaluations": n_eta_eval,
        "clip_fraction": clip_fraction,
        "eta_eff_min": float(eta_eff_min),
        "eta_eff_max": float(eta_eff_max),
        "all_finite": bool(B.all_finite({
            "coexceed": coexceed,
            "metrics": metrics,
            "L0_aggregate": l0_agg,
            "clip": [clip_count_total, eta_eff_min, eta_eff_max],
        })),
    }
    tacc = None
    if collect_temporal:
        tacc = {
            "n_origins_success": int(n_success),
            "temp_cov_sum": temp_cov_sum,
            "r_sum_s": r_sum_s,
            "r_sq_s": r_sq_s,
            "r_cross_s": r_cross_s,
            "resid_nonfinite_draws": int(resid_nonfinite_draws),
            "resid_nonfinite_entries": int(resid_nonfinite_entries),
            "S": S,
            "H": H,
        }
    return payload, tacc


def _temporal_metrics(obs_future, mu_eval, var_eval, arm: str, tacc, protocol: dict):
    temporal_cfg = protocol["b4"]["temporal"]
    H = int(B.HORIZON)
    lags = [int(x) for x in temporal_cfg["lags"]]
    obs = np.asarray(obs_future, dtype=np.float64)[:, :H, :]
    if tacc is None or tacc.get("n_origins_success", 0) < 2:
        return {
            "arm": arm,
            "horizon": H,
            "lags": lags,
            "error": "missing_or_insufficient_simulation_accumulators",
            "temporal_cov_rel_frob": None,
            "temporal_corr_rel_frob": None,
            "mean_abs_lag_corr_error_lag1_to_7": None,
            "resid_lag1_autocorr_emp": None,
            "resid_lag1_autocorr_pred": None,
            "resid_lag1_autocorr_abs_diff": None,
            "by_probe": {},
            "resid_lag1": {"by_probe": {}},
            "all_finite": False,
        }
    n_success = int(tacc["n_origins_success"])
    S = int(tacc["S"])
    temp_cov_sum = tacc["temp_cov_sum"]
    y_obs = obs
    mu = np.asarray(mu_eval, dtype=np.float64)[:, :H, :]
    var = np.asarray(var_eval, dtype=np.float64)[:, :H, :]
    good = np.isfinite(y_obs) & np.isfinite(mu) & np.isfinite(var) & (var > 0.0)
    r_obs = (y_obs - mu) / np.sqrt(np.where(good, var, 1.0))
    r_obs = np.where(good, r_obs, np.nan)
    by_probe = {}
    cov_rel_vals = []
    corr_rel_vals = []
    cov_rel_excluded = []
    corr_excluded = []
    lag_emp_accum = {l: [] for l in lags}
    lag_pred_accum = {l: [] for l in lags}
    lag_abs_accum = {l: [] for l in lags}
    for ui, probe in enumerate(PROBES):
        emp_traj = obs[:, :, ui]
        emp_cov = np.cov(emp_traj, rowvar=False, ddof=0)
        pred_cov = temp_cov_sum[ui] / float(n_success)
        emp_corr, emp_corr_info = _corr_from_cov_checked(emp_cov, f"emp_temporal_cov[{probe}]")
        pred_corr, pred_corr_info = _corr_from_cov_checked(pred_cov, f"pred_temporal_cov[{probe}]")
        emp_fro = float(np.linalg.norm(emp_cov, ord="fro"))
        emp_corr_fro = float(np.linalg.norm(emp_corr, ord="fro")) if emp_corr is not None else None
        cov_rel = _ratio_or_none(float(np.linalg.norm(pred_cov - emp_cov, ord="fro")), emp_fro)
        if cov_rel is None:
            cov_rel_excluded.append({
                "probe": int(probe),
                "reason": "empirical_cov_fro_zero",
                "empirical_cov_fro": emp_fro,
            })
        else:
            cov_rel_vals.append(cov_rel)
        corr_rel = (
            _ratio_or_none(float(np.linalg.norm(pred_corr - emp_corr, ord="fro")), emp_corr_fro)
            if pred_corr is not None and emp_corr is not None else None
        )
        if corr_rel is None:
            corr_excluded.append({
                "probe": int(probe),
                "emp_corr_ok": bool(emp_corr_info.get("ok", False)),
                "pred_corr_ok": bool(pred_corr_info.get("ok", False)),
                "emp_corr_reason": emp_corr_info.get("reason"),
                "pred_corr_reason": pred_corr_info.get("reason"),
                "emp_cov_min_diag": emp_corr_info.get("min_diag"),
                "pred_cov_min_diag": pred_corr_info.get("min_diag"),
            })
        else:
            corr_rel_vals.append(corr_rel)
        lag_emp = {}
        lag_pred = {}
        lag_abs = {}
        for l in lags:
            if l >= H or emp_corr is None or pred_corr is None:
                lag_emp[str(l)] = None
                lag_pred[str(l)] = None
                lag_abs[str(l)] = None
                continue
            ep = float(np.mean([emp_corr[h, h + l] for h in range(H - l)])) if H > l else None
            pp = float(np.mean([pred_corr[h, h + l] for h in range(H - l)])) if H > l else None
            lag_emp[str(l)] = ep
            lag_pred[str(l)] = pp
            lag_abs[str(l)] = abs(pp - ep) if (ep is not None and pp is not None) else None
            if ep is not None:
                lag_emp_accum[l].append(ep)
            if pp is not None:
                lag_pred_accum[l].append(pp)
            if ep is not None and pp is not None:
                lag_abs_accum[l].append(abs(pp - ep))
        by_probe[str(probe)] = {
            "probe": int(probe),
            "emp_cov_min_diag": emp_corr_info.get("min_diag"),
            "pred_cov_min_diag": pred_corr_info.get("min_diag"),
            "emp_corr_ok": bool(emp_corr_info.get("ok", False)),
            "pred_corr_ok": bool(pred_corr_info.get("ok", False)),
            "emp_corr_reason": emp_corr_info.get("reason"),
            "pred_corr_reason": pred_corr_info.get("reason"),
            "temporal_cov_rel_frob": cov_rel,
            "temporal_corr_rel_frob": corr_rel,
            "lag_corr_emp_by_lag": lag_emp,
            "lag_corr_pred_by_lag": lag_pred,
            "lag_corr_abs_error_by_lag": lag_abs,
        }
    temporal_cov_rel_frob = (
        float(np.mean(cov_rel_vals)) if len(cov_rel_vals) > 0 else None
    )
    temporal_corr_rel_frob = (
        float(np.mean(corr_rel_vals)) if len(corr_rel_vals) > 0 else None
    )
    lag_emp_by_lag = {}
    lag_pred_by_lag = {}
    lag_abs_by_lag = {}
    lag_valid_probe_counts = {}
    for l in lags:
        lag_emp_by_lag[str(l)] = (
            float(np.mean(lag_emp_accum[l])) if len(lag_emp_accum[l]) > 0 else None
        )
        lag_pred_by_lag[str(l)] = (
            float(np.mean(lag_pred_accum[l])) if len(lag_pred_accum[l]) > 0 else None
        )
        lag_abs_by_lag[str(l)] = (
            float(np.mean(lag_abs_accum[l])) if len(lag_abs_accum[l]) > 0 else None
        )
        lag_valid_probe_counts[str(l)] = int(len(lag_abs_accum[l]))
    if all(lag_abs_by_lag[str(l)] is not None for l in lags) and lags:
        mean_abs_lag = float(np.mean([lag_abs_by_lag[str(l)] for l in lags]))
    else:
        mean_abs_lag = None
    # Residual lag-1 empirical: per probe and adjacent horizon pair, Pearson across origins.
    resid_emp_by_probe = {}
    resid_emp_by_h = {}
    for ui, probe in enumerate(PROBES):
        emp_by_h = []
        pred_by_h = []
        abs_by_h = []
        valid_counts = []
        for h in range(H - 1):
            c_emp, n_emp, err_emp = _pearson(r_obs[:, h, ui], r_obs[:, h + 1, ui])
            emp_by_h.append(c_emp)
            if c_emp is not None:
                resid_emp_by_h.setdefault(str(h), []).append(c_emp)
        # Predicted: cross-origin Pearson for each draw index s, averaged over draws.
        r_sum = tacc["r_sum_s"]
        r_sq = tacc["r_sq_s"]
        r_cross = tacc["r_cross_s"]
        for h in range(H - 1):
            mean_x = r_sum[:, h, ui] / float(n_success)
            mean_y = r_sum[:, h + 1, ui] / float(n_success)
            cov = r_cross[:, h, ui] / float(n_success) - mean_x * mean_y
            var_x = r_sq[:, h, ui] / float(n_success) - mean_x * mean_x
            var_y = r_sq[:, h + 1, ui] / float(n_success) - mean_y * mean_y
            valid_mask = (
                np.isfinite(cov) & np.isfinite(var_x) & np.isfinite(var_y)
                & (var_x > 1e-15) & (var_y > 1e-15)
            )
            n_valid = int(np.sum(valid_mask))
            valid_counts.append(n_valid)
            if n_valid > 0:
                corr_s = cov[valid_mask] / np.sqrt(var_x[valid_mask] * var_y[valid_mask])
                c_pred = float(np.mean(corr_s))
                if not math.isfinite(c_pred):
                    c_pred = None
            else:
                c_pred = None
            pred_by_h.append(c_pred)
            abs_by_h.append(
                abs(c_pred - emp_by_h[-1])
                if (c_pred is not None and emp_by_h[-1] is not None) else None
            )
        if all(v is not None for v in emp_by_h) and len(emp_by_h) > 0:
            emp_mean = float(np.mean(emp_by_h))
        else:
            emp_mean = None
        if all(v is not None for v in pred_by_h) and len(pred_by_h) > 0:
            pred_mean = float(np.mean(pred_by_h))
        else:
            pred_mean = None
        if all(v is not None for v in abs_by_h) and len(abs_by_h) > 0:
            abs_mean = float(np.mean(abs_by_h))
        else:
            abs_mean = None
        resid_emp_by_probe[str(probe)] = {
            "probe": int(probe),
            "emp_by_h": emp_by_h,
            "pred_by_h": pred_by_h,
            "abs_diff_by_h": abs_by_h,
            "emp_mean": emp_mean,
            "pred_mean": pred_mean,
            "abs_diff": abs(abs_mean) if abs_mean is not None else None,
            "emp_valid_origin_count_by_h": [int(obs.shape[0])] * (H - 1),
            "pred_valid_draw_count_by_h": valid_counts,
            "pred_valid_draw_count_min": int(min(valid_counts)) if valid_counts else 0,
            "pred_valid_draw_count_max": int(max(valid_counts)) if valid_counts else 0,
        }
    all_emp_vals = [
        v for probe_data in resid_emp_by_probe.values()
        for v in probe_data["emp_by_h"] if v is not None
    ]
    all_pred_vals = [
        v for probe_data in resid_emp_by_probe.values()
        for v in probe_data["pred_by_h"] if v is not None
    ]
    expected_entries = M * (H - 1)
    resid_emp_overall = (
        float(np.mean(all_emp_vals)) if len(all_emp_vals) == expected_entries else None
    )
    resid_pred_overall = (
        float(np.mean(all_pred_vals)) if len(all_pred_vals) == expected_entries else None
    )
    resid_abs_overall = (
        abs(resid_pred_overall - resid_emp_overall)
        if (resid_emp_overall is not None and resid_pred_overall is not None) else None
    )
    by_h_resid = {}
    for h in range(H - 1):
        emp_vals_h = [
            resid_emp_by_probe[str(p)]["emp_by_h"][h]
            for p in PROBES
            if resid_emp_by_probe[str(p)]["emp_by_h"][h] is not None
        ]
        pred_vals_h = [
            resid_emp_by_probe[str(p)]["pred_by_h"][h]
            for p in PROBES
            if resid_emp_by_probe[str(p)]["pred_by_h"][h] is not None
        ]
        emp_h = float(np.mean(emp_vals_h)) if len(emp_vals_h) == M else None
        pred_h = float(np.mean(pred_vals_h)) if len(pred_vals_h) == M else None
        by_h_resid[str(h)] = {
            "emp": emp_h,
            "pred": pred_h,
            "abs_diff": abs(pred_h - emp_h) if (emp_h is not None and pred_h is not None) else None,
        }
    definitions = {
        "temporal_cov_empirical": temporal_cfg["empirical_temporal_cov"],
        "temporal_cov_predicted": temporal_cfg["predicted_temporal_cov"],
        "temporal_horizon_pairs": temporal_cfg["horizon_pairs"],
        "temporal_cov_rel_frob": "mean over probes with nonzero empirical covariance Frobenius norm of ||pred_cov - emp_cov||_F / ||emp_cov||_F where covariance is over horizon pairs (H x H) per probe across origins; probes with zero empirical covariance Frobenius norm are excluded and listed in temporal_cov_rel_excluded_probes",
        "temporal_corr_rel_frob": "mean over valid probes of ||pred_corr - emp_corr||_F / ||emp_corr||_F after converting each H x H covariance to correlation matrix; correlation is undefined when a diagonal covariance entry is <=0, so probes with zero empirical or predicted variance are explicitly excluded and listed in temporal_correlation_excluded_probes",
        "lag_corr": "per probe and lag l in {1..7}: mean over h=0..H-1-l of horizon-pair correlation corr[h,h+l]; reported empirical/predicted and absolute error; lag error by lag is mean over valid probes (excluded zero-variance probes listed); mean_abs_lag_corr_error_lag1_to_7 is mean over lags 1..7",
        "resid_lag1": "per probe and h=0..H-2: empirical Pearson correlation across origins of r[origin,h] and r[origin,h+1] where r=(y-mu)/sqrt(var) with the same conditional mu,var as residual moments; predicted is Pearson correlation across origins for each simulated draw index s (r_draw=(Y_draw-mu)/sqrt(var)) averaged over s, then mean over probes/h; abs diff = |overall_pred - overall_emp|",
        "residual_lag1_prediction_caveat": "predicted correlation uses the protocol joint simulation draws with conditional mu,var; no additional model is fitted",
    }
    temporal = {
        "arm": arm,
        "horizon": H,
        "lags": lags,
        "definitions": definitions,
        "temporal_cov_rel_frob": temporal_cov_rel_frob,
        "temporal_corr_rel_frob": temporal_corr_rel_frob,
        "mean_abs_lag_corr_error_lag1_to_7": mean_abs_lag,
        "lag_corr_emp_by_lag": lag_emp_by_lag,
        "lag_corr_pred_by_lag": lag_pred_by_lag,
        "lag_corr_abs_err_by_lag": lag_abs_by_lag,
        "lag_corr_valid_probe_count_by_lag": lag_valid_probe_counts,
        "temporal_cov_rel_valid_probe_count": int(len(cov_rel_vals)),
        "temporal_cov_rel_excluded_probes": cov_rel_excluded,
        "temporal_corr_rel_valid_probe_count": int(len(corr_rel_vals)),
        "temporal_correlation_excluded_probes": corr_excluded,
        "resid_lag1_autocorr_emp": resid_emp_overall,
        "resid_lag1_autocorr_pred": resid_pred_overall,
        "resid_lag1_autocorr_abs_diff": resid_abs_overall,
        "by_probe": by_probe,
        "resid_lag1": {
            "definition": definitions["resid_lag1"],
            "n_pairs_per_probe": H - 1,
            "emp": resid_emp_overall,
            "pred": resid_pred_overall,
            "abs_diff": resid_abs_overall,
            "by_probe": resid_emp_by_probe,
            "by_horizon": by_h_resid,
            "pred_valid_draw_count_min": int(min(
                v["pred_valid_draw_count_min"] for v in resid_emp_by_probe.values()
            )) if resid_emp_by_probe else 0,
            "pred_valid_draw_count_max": int(max(
                v["pred_valid_draw_count_max"] for v in resid_emp_by_probe.values()
            )) if resid_emp_by_probe else 0,
            "resid_nonfinite_draws": int(tacc.get("resid_nonfinite_draws", 0)),
            "resid_nonfinite_entries": int(tacc.get("resid_nonfinite_entries", 0)),
        },
        "all_finite": bool(B.all_finite({
            "by_probe": by_probe,
            "resid": {
                "emp": resid_emp_overall,
                "pred": resid_pred_overall,
                "abs": resid_abs_overall,
                "by_probe": resid_emp_by_probe,
                "by_horizon": by_h_resid,
            },
            "lag": {
                "emp": lag_emp_by_lag,
                "pred": lag_pred_by_lag,
                "abs": lag_abs_by_lag,
            },
            "scalars": [
                temporal_cov_rel_frob, temporal_corr_rel_frob,
                mean_abs_lag, resid_emp_overall, resid_pred_overall,
                resid_abs_overall,
            ],
        })),
    }
    return temporal


# ---------------------------------------------------------------------------
# Per-animal driver
# ---------------------------------------------------------------------------
def _run_animal(animal: str, protocol: dict, ctx: dict, quick: bool = False):
    t0 = time.time()
    p0b, p0d, cells_meta = _load_old_cells(animal, protocol, ctx)
    data = B.build_animal_arm_data(
        animal, p0b, gh_order_select=int(protocol["b2"]["s3_select_gh_order"])
    )
    rec = data["rec"]
    decoder_diffs = {
        "W_max_abs_diff": float(rec.get("decoder_W_max_abs_diff", float("nan"))),
        "a_max_abs_diff": float(rec.get("decoder_a_max_abs_diff", float("nan"))),
        "max_abs_diff": float(rec.get("decoder_max_abs_diff", float("nan"))),
    }
    decoder_ok = bool(all(
        math.isfinite(float(v)) and float(v) <= float(protocol["b4"]["decoder_repro_tol"])
        for v in decoder_diffs.values()
    ))
    eta_eval = np.asarray(data["eta_eval"], dtype=np.float64)
    v_eval = np.asarray(data["v_eval"], dtype=np.float64)
    obs_future = np.asarray(data["obs_future"], dtype=np.float64)
    shapes_ok = bool(
        eta_eval.shape == (len(ORIGINS), int(B.HORIZON), M)
        and v_eval.shape == eta_eval.shape
        and obs_future.shape == eta_eval.shape
    )
    data_ok = bool(
        data["s_match"]
        and float(data["s_max_abs_diff"]) <= float(protocol["b4"]["s3_tie_tol"])
        and decoder_ok
        and shapes_ok
        and np.isfinite(eta_eval).all()
        and np.isfinite(v_eval).all()
        and np.isfinite(obs_future).all()
        and rec["Yfull"].shape == (720, 40)
    )
    reconstruction = {
        "s_match": bool(data["s_match"]),
        "s_max_abs_diff": float(data["s_max_abs_diff"]),
        "s_vec": [float(x) for x in data["s_vec"]],
        "archived_s": [float(x) for x in data["archived_s"]],
        "s_list": [float(x) for x in data["s_list"]],
        "s_meta": data["s_meta"],
        "decoder_diffs": decoder_diffs,
        "decoder_repro_tol": float(protocol["b4"]["decoder_repro_tol"]),
        "decoder_ok": bool(decoder_ok),
        "data_ok": bool(data_ok),
        "eta_eval_shape": list(eta_eval.shape),
        "v_eval_shape": list(v_eval.shape),
        "obs_future_shape": list(obs_future.shape),
        "Yfull_shape": list(rec["Yfull"].shape),
        "Yfull_dtype": str(rec["Yfull"].dtype),
    }
    u_array = _pit_u_array(animal, ORIGINS)
    arm_out = {}
    for arm in ARMS:
        lm, vv = B.arm_logmean_var(eta_eval, v_eval, data["s_vec"], arm)
        mu = np.exp(np.clip(lm + 0.5 * vv, -745.0, 700.0))
        var = mu + mu * mu * np.maximum(np.expm1(vv), 0.0)
        nll, _lp = _marginal_nll(lm, vv, obs_future, int(protocol["b4"]["marginal_nll"]["gh_order"]))
        old_p0b_nll = {
            "all": float(p0b["arms"][arm]["all"]["nll_mean_over_origins"]),
            "h4": float(p0b["arms"][arm]["h4"]["nll_mean_over_origins"]),
            "h8": float(p0b["arms"][arm]["h8"]["nll_mean_over_origins"]),
        }
        old_p0d_adapted = {
            "all": float(p0d["nll_adapted"][arm]["all"]),
            "h4": float(p0d["nll_adapted"][arm]["h4"]),
            "h8": float(p0d["nll_adapted"][arm]["h8"]),
        }
        old_p0d_archive = {
            "all": float(p0d["nll_archive"][arm]["all"]),
            "h4": float(p0d["nll_archive"][arm]["h4"]),
            "h8": float(p0d["nll_archive"][arm]["h8"]),
        }
        bridge_nll = {"all": nll["overall"], "h4": nll["h4"], "h8": nll["h8"]}
        tol = float(protocol["b4"]["archive_nll_tol"])

        def _nll_cmp(old):
            diff = {k: float(bridge_nll[k] - old[k]) for k in ("all", "h4", "h8")}
            abs_diff = {k: abs(float(v)) for k, v in diff.items()}
            max_abs = max(abs_diff.values())
            return {
                "old_readonly": old,
                "bridge": bridge_nll,
                "bridge_minus_old": diff,
                "abs_diff": abs_diff,
                "max_abs_diff": float(max_abs),
                "tolerance": tol,
                "within_tol": bool(max_abs <= tol),
            }

        marginal_comparison = {
            "old_p0b": _nll_cmp(old_p0b_nll),
            "old_p0d_v2_adapted": _nll_cmp(old_p0d_adapted),
            "old_p0d_v2_archive": _nll_cmp(old_p0d_archive),
            "note": "old P0-B/P0-D v2 values are read-only comparisons, never overwritten; tolerance 5e-3 is reconstruction sanity only",
        }
        pit = _pit_metrics(lm, vv, obs_future, u_array, animal, arm, protocol)
        residual = _residual_metrics(obs_future, mu, var, arm, protocol)
        joint_out = {}
        tacc = None
        for H in [int(x) for x in protocol["b4"]["joint"]["H_values"]]:
            payload, maybe_tacc = _joint_sim(
                rec, eta_eval, v_eval, data["s_vec"], obs_future, mu, var,
                arm, H, animal, protocol, collect_temporal=(H == int(B.HORIZON)),
            )
            joint_out[str(H)] = payload
            if H == int(B.HORIZON):
                tacc = maybe_tacc
        temporal = _temporal_metrics(obs_future, mu, var, arm, tacc, protocol)
        old_joint = p0b.get("joint", {}).get(arm, {})
        old_metrics = dict(old_joint.get("metrics", {}))
        old_co = dict(old_joint.get("coexceed", {}))
        bridge4 = joint_out["4"]
        b4_metrics = bridge4.get("metrics") or {}
        b4_co = bridge4.get("coexceed") or {}
        old_joint_comparison = {
            "source": "old P0-B cell joint[arm] read-only (not overwritten)",
            "old_seed": old_joint.get("seed"),
            "old_metrics": old_metrics,
            "old_coexceed": old_co,
            "bridge_H4_metrics": b4_metrics,
            "bridge_H4_coexceed": b4_co,
            "diff_bridge_H4_minus_old": {
                "cov_rel_frob": (
                    float(b4_metrics["cov_rel_frob"] - old_metrics["cov_rel_frob"])
                    if "cov_rel_frob" in b4_metrics and "cov_rel_frob" in old_metrics else None
                ),
                "corr_rel_frob": (
                    float(b4_metrics["corr_rel_frob"] - old_metrics["corr_rel_frob"])
                    if "corr_rel_frob" in b4_metrics and "corr_rel_frob" in old_metrics else None
                ),
                "trace_ratio": (
                    float(b4_metrics["trace_ratio"] - old_metrics["trace_ratio"])
                    if "trace_ratio" in b4_metrics and "trace_ratio" in old_metrics else None
                ),
                "offdiag_abs_mean_pred": (
                    float(b4_metrics["offdiag_abs_mean_pred"] - old_metrics["offdiag_abs_mean_pred"])
                    if "offdiag_abs_mean_pred" in b4_metrics and "offdiag_abs_mean_pred" in old_metrics else None
                ),
                "offdiag_abs_mean_emp": (
                    float(b4_metrics["offdiag_abs_mean_emp"] - old_metrics["offdiag_abs_mean_emp"])
                    if "offdiag_abs_mean_emp" in b4_metrics and "offdiag_abs_mean_emp" in old_metrics else None
                ),
                "energy_score_1s": (
                    float(b4_metrics["energy_score_1s"] - old_metrics["energy_score_1s"])
                    if "energy_score_1s" in b4_metrics and "energy_score_1s" in old_metrics else None
                ),
                "energy_score_ind_1s": (
                    float(b4_metrics["energy_score_ind_1s"] - old_metrics["energy_score_ind_1s"])
                    if "energy_score_ind_1s" in b4_metrics and "energy_score_ind_1s" in old_metrics else None
                ),
                "energy_dependence_skill": (
                    float(b4_metrics["energy_dependence_skill"] - old_metrics["energy_dependence_skill"])
                    if "energy_dependence_skill" in b4_metrics and "energy_dependence_skill" in old_metrics else None
                ),
                "coexceed_pred_mean": (
                    float(b4_co["pred_mean"] - old_co["pred_mean"])
                    if "pred_mean" in b4_co and "pred_mean" in old_co else None
                ),
                "coexceed_emp_mean": (
                    float(b4_co["emp_mean"] - old_co["emp_mean"])
                    if "emp_mean" in b4_co and "emp_mean" in old_co else None
                ),
                "coexceed_abs_diff_mean": (
                    float(b4_co["abs_diff_mean"] - old_co["abs_diff_mean"])
                    if "abs_diff_mean" in b4_co and "abs_diff_mean" in old_co else None
                ),
                "coexceed_pred_by_threshold": (
                    [float(a - b) for a, b in zip(
                        b4_co.get("pred_mean_over_pairs_by_threshold", []),
                        old_co.get("pred_mean_over_pairs_by_threshold", []))]
                    if len(b4_co.get("pred_mean_over_pairs_by_threshold", []))
                    == len(old_co.get("pred_mean_over_pairs_by_threshold", []))
                    and len(b4_co.get("pred_mean_over_pairs_by_threshold", [])) > 0
                    else None
                ),
            },
            "note": "B4 H=4 uses frozen b4_seed joint seed rule; old P0-B used archived seeds and H=4 only; differences are read-only diagnostic comparison, not overwritten",
        }
        arm_out[arm] = {
            "arm": arm,
            "lm_shape": list(lm.shape),
            "v_shape": list(vv.shape),
            "y_shape": list(obs_future.shape),
            "marginal_nll": nll,
            "marginal_comparison": marginal_comparison,
            "pit": pit,
            "residual_moments": residual,
            "joint": {
                "H_values": [int(x) for x in protocol["b4"]["joint"]["H_values"]],
                "metrics_required": list(protocol["b4"]["joint"]["metrics"]),
                "seed_rule": protocol["b4"]["joint"]["seed_rule"],
                "simulation": protocol["b4"]["joint"]["simulation"],
                "empirical_vector": protocol["b4"]["joint"]["empirical_vector"],
                "pred_cov": protocol["b4"]["joint"]["pred_cov"],
                "emp_cov": protocol["b4"]["joint"]["emp_cov"],
                "4": joint_out["4"],
                "8": joint_out["8"],
            },
            "temporal": temporal,
            "old_p0b_joint_comparison": old_joint_comparison,
        }
    return {
        "animal": animal,
        "cells": cells_meta,
        "old_p0b": _old_p0b_summary(p0b),
        "old_p0d_v2": _old_p0d_summary(p0d),
        "reconstruction": reconstruction,
        "arms": arm_out,
        "seconds": float(time.time() - t0),
    }


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------
def _all_finite_fields(obj) -> bool:
    return bool(B.all_finite(obj))


def _evaluate_gates(score: dict) -> dict:
    proto = score.get("protocol_checks", {})
    data_checks = score.get("data_checks", {})
    proto_ok = bool(
        proto.get("all_ok")
        and proto.get("protocol_sha_ok")
        and proto.get("design_sha_ok")
        and proto.get("frozen_checks", {}).get("all_ok")
        and proto.get("readonly_all_ok")
        and proto.get("readonly_count") == 24
        and data_checks.get("counts_cache_sha_ok")
        and score.get("schema") == SCHEMA
        and score.get("scored") is False
        and score.get("promotion") == "none"
        and score.get("real_panel_joint_fit_authorized") is False
        and score.get("real_panel_joint_fit_executed") is False
    )
    animals = score.get("animals", {})
    expected_animals = list(ANIMALS)
    animals_ok = all(a in animals for a in expected_animals)
    data_ok = bool(animals_ok)
    marginal_ok = bool(animals_ok)
    pit_ok = bool(animals_ok)
    resid_ok = bool(animals_ok)
    joint_ok = bool(animals_ok)
    temporal_ok = bool(animals_ok)
    finite_ok = bool(score.get("all_finite_reported", False) and B.all_finite(score))
    required_joint_metrics = tuple(score.get("methods", {}).get("joint_metrics_required", []))
    if not required_joint_metrics:
        required_joint_metrics = (
            "cov_rel_frob", "corr_rel_frob", "trace_ratio",
            "offdiag_abs_mean_pred", "offdiag_abs_mean_emp",
            "coexceed_pred", "coexceed_emp", "coexceed_abs_diff",
            "energy_score",
        )
    required_temporal_scalars = (
        "temporal_cov_rel_frob", "temporal_corr_rel_frob",
        "mean_abs_lag_corr_error_lag1_to_7", "resid_lag1_autocorr_emp",
        "resid_lag1_autocorr_pred", "resid_lag1_autocorr_abs_diff",
    )
    for animal in expected_animals:
        ad = animals.get(animal)
        if ad is None:
            data_ok = marginal_ok = pit_ok = resid_ok = joint_ok = temporal_ok = False
            continue
        cells = ad.get("cells", {})
        for kind in ("p0b", "p0d_v2"):
            cm = cells.get(kind, {})
            if not (cm.get("sha_match") and cm.get("readonly_ok")):
                proto_ok = False
        rec = ad.get("reconstruction", {})
        if not (rec.get("data_ok") and rec.get("s_match") and rec.get("decoder_ok") and rec.get("decoder_diffs")):
            data_ok = False
        old_p0d = ad.get("old_p0d_v2", {})
        if not old_p0d.get("verdict") or not old_p0d.get("gates"):
            data_ok = False
        for arm in ARMS:
            ao = ad.get("arms", {}).get(arm)
            if ao is None:
                data_ok = marginal_ok = pit_ok = resid_ok = joint_ok = temporal_ok = False
                continue
            nll = ao.get("marginal_nll", {})
            nll_fields_ok = bool(
                all(k in nll for k in ("overall", "h4", "h8", "by_probe"))
                and isinstance(nll.get("by_probe"), dict)
                and len(nll.get("by_probe", {})) == M
                and all(str(p) in nll.get("by_probe", {}) for p in PROBES)
                and all(math.isfinite(float(nll[k])) for k in ("overall", "h4", "h8"))
                and all(math.isfinite(float(v)) for v in nll.get("by_probe", {}).values())
                and nll.get("order") == int(score.get("thresholds", {}).get("marginal_gh_order", 512))
            )
            if not nll_fields_ok:
                marginal_ok = False
            mc = ao.get("marginal_comparison", {})
            for key in ("old_p0b", "old_p0d_v2_adapted", "old_p0d_v2_archive"):
                cmp = mc.get(key, {})
                if not (cmp.get("within_tol") is True
                        and math.isfinite(float(cmp.get("max_abs_diff", float("inf"))))):
                    marginal_ok = False
            pit = ao.get("pit", {})
            pit_fields_ok = bool(
                pit.get("definition")
                and pit.get("grid_k") == 200
                and pit.get("overflow_bin") == 200
                and pit.get("caveat")
                and pit.get("n_points") == len(ORIGINS) * int(B.HORIZON) * M
                and isinstance(pit.get("overall"), dict)
                and pit["overall"].get("all_finite") is True
                and math.isfinite(float(pit["overall"].get("mean")))
                and math.isfinite(float(pit["overall"].get("var")))
                and math.isfinite(float(pit["overall"].get("ks")))
                and len(pit["overall"].get("bin_counts", [])) == 20
                and len(pit["overall"].get("bin_counts", [])) == 20
                and sum(pit["overall"].get("bin_counts", [])) == int(pit["n_points"])
                and isinstance(pit.get("by_probe"), dict)
                and len(pit.get("by_probe", {})) == M
                and all(str(p) in pit.get("by_probe", {}) for p in PROBES)
                and isinstance(pit.get("by_horizon"), dict)
                and len(pit.get("by_horizon", {})) == int(B.HORIZON)
                and pit.get("nonfinite_count") == 0
            )
            if not pit_fields_ok:
                pit_ok = False
            resid = ao.get("residual_moments", {})
            resid_fields_ok = bool(
                resid.get("all_finite") is True
                and resid.get("degenerate_count") == 0
                and resid.get("nonfinite_count") == 0
                and isinstance(resid.get("overall"), dict)
                and resid["overall"].get("all_finite") is True
                and all(math.isfinite(float(resid[k])) for k in ("mean", "var", "skew", "fourth_moment"))
                and isinstance(resid.get("by_probe"), dict)
                and len(resid.get("by_probe", {})) == M
                and all(str(p) in resid.get("by_probe", {}) for p in PROBES)
                and isinstance(resid.get("quintile_bins_by_mu"), dict)
                and len(resid.get("quintile_bins_by_mu", {}).get("bins", [])) == 5
                and sum(int(b.get("count", 0)) for b in resid.get("quintile_bins_by_mu", {}).get("bins", [])) == int(resid["overall"].get("n", -1))
                and isinstance(resid.get("fano"), dict)
                and resid.get("fano", {}).get("empirical_fano") is not None
                and isinstance(resid.get("pooled_variance"), dict)
            )
            if not resid_fields_ok:
                resid_ok = False
            joint = ao.get("joint", {})
            if joint.get("H_values") != [4, 8] or "4" not in joint or "8" not in joint:
                joint_ok = False
            else:
                for hkey in ("4", "8"):
                    j = joint.get(hkey, {})
                    mets = j.get("metrics")
                    if not (j.get("cholesky_ok") is True
                            and j.get("all_origins_ok") is True
                            and j.get("n_origins_success") == len(ORIGINS)
                            and j.get("LQ_cholesky", {}).get("cholesky_ok") is True
                            and j.get("L0_aggregate", {}).get("n_success") == len(ORIGINS)
                            and not j.get("L0_aggregate", {}).get("failures")
                            and isinstance(mets, dict)
                            and all(k in mets and mets[k] is not None and math.isfinite(float(mets[k]))
                                    for k in required_joint_metrics)
                            and isinstance(j.get("coexceed"), dict)
                            and len(j["coexceed"].get("thresholds", [])) == 3
                            and len(j["coexceed"].get("pred_mean_over_pairs_by_threshold", [])) == 3
                            and len(j["coexceed"].get("emp_mean_over_pairs_by_threshold", [])) == 3
                            and len(j["coexceed"].get("abs_diff_by_threshold", [])) == 3
                            and j.get("clip_count") is not None
                            and j.get("clip_count_low") is not None
                            and j.get("clip_count_high") is not None
                            and j.get("clip_fraction") is not None
                            and j.get("eta_eff_min") is not None
                            and j.get("eta_eff_max") is not None
                            and j.get("all_finite") is True):
                        joint_ok = False
            temporal = ao.get("temporal", {})
            temporal_fields_ok = bool(
                temporal.get("all_finite") is True
                and temporal.get("horizon") == int(B.HORIZON)
                and temporal.get("lags") == [1, 2, 3, 4, 5, 6, 7]
                and all(temporal.get(k) is not None and math.isfinite(float(temporal[k]))
                        for k in required_temporal_scalars)
                and isinstance(temporal.get("by_probe"), dict)
                and len(temporal.get("by_probe", {})) == M
                and all(str(p) in temporal.get("by_probe", {}) for p in PROBES)
                and isinstance(temporal.get("lag_corr_abs_err_by_lag"), dict)
                and all(str(l) in temporal.get("lag_corr_abs_err_by_lag", {}) for l in range(1, 8))
                and isinstance(temporal.get("resid_lag1"), dict)
                and temporal["resid_lag1"].get("definition")
                and temporal["resid_lag1"].get("emp") is not None
                and temporal["resid_lag1"].get("pred") is not None
                and temporal["resid_lag1"].get("abs_diff") is not None
                and len(temporal["resid_lag1"].get("by_probe", {})) == M
            )
            if not temporal_fields_ok:
                temporal_ok = False
    return {
        "B4-PROTO": bool(proto_ok and data_ok and finite_ok),
        "B4-MARGINAL": bool(marginal_ok and finite_ok),
        "B4-PIT": bool(pit_ok and finite_ok),
        "B4-RESID": bool(resid_ok and finite_ok),
        "B4-JOINT": bool(joint_ok and finite_ok),
        "B4-TEMPORAL": bool(temporal_ok and finite_ok),
        "B4-FINITE": bool(finite_ok),
    }


def _gate_details(score: dict) -> dict:
    return {
        "B4-PROTO": {
            "requires": "protocol/design/frozen/readonly SHAs, counts cache SHA, cell source SHAs, reconstruction s_match/decoder <=1e-6, shapes/finite",
            "observed": {
                "protocol_checks_all_ok": bool(score.get("protocol_checks", {}).get("all_ok")),
                "counts_cache_sha_ok": bool(score.get("data_checks", {}).get("counts_cache_sha_ok")),
            },
        },
        "B4-MARGINAL": {
            "requires": "GH512 NLL finite/complete for all animal x arm; old P0-B and P0-D v2 adapted/archive within 5e-3 reconstruction sanity tolerance (read-only comparison, old values not overwritten)",
            "observed_note": "honest false preserves S2 GH512 vs old MC mixture discrepancies",
        },
        "B4-PIT": {
            "requires": "PIT fields complete/finite; grid_k=200, overflow_bin=200, 20-bin frequencies, by_probe/by_horizon; uniformity is descriptive, not joint/temporal proof",
            "caveat": score.get("methods", {}).get("pit_caveat"),
        },
        "B4-RESID": {
            "requires": "conditional residual moments overall/by_probe/quintiles/fano/pooled variance finite; no degenerate variance",
        },
        "B4-JOINT": {
            "requires": "H=4 and 8 simulations complete with explicit safe Cholesky (no jitter), 48 origins, metrics/coexceed/clip fields finite; structural completeness only, no threshold-based scientific pass claimed",
        },
        "B4-TEMPORAL": {
            "requires": "temporal covariance/correlation/lag correlations and residual lag-1 fields finite for all probes; structural completeness only",
        },
        "B4-FINITE": {
            "requires": "all reported numeric values finite / explicit null sentinels only where structurally allowed; score all_finite_reported=true",
        },
    }


# ---------------------------------------------------------------------------
# Run / validate
# ---------------------------------------------------------------------------
def run(quick: bool = False):
    protocol, info, ctx = B.bridge_protocol_context()
    if not ctx["all_ok"]:
        raise RuntimeError("protocol/design/frozen/readonly checks failed")
    counts_sha = B.sha_file(B.COUNT_CACHE)
    counts_exp = protocol.get("readonly_sources", {}).get(B.COUNT_CACHE)
    data_checks = {
        "counts_cache_path": B.COUNT_CACHE,
        "counts_cache_sha256": counts_sha,
        "counts_cache_sha_expected": counts_exp,
        "counts_cache_sha_ok": bool(counts_sha == counts_exp),
        "counts_cache_readonly_ok": bool(ctx.get("readonly", {}).get(B.COUNT_CACHE, {}).get("ok", False)),
    }
    animals_sel = list(ANIMALS[:1]) if quick else list(ANIMALS)
    animals_out = {}
    for animal in animals_sel:
        print(f"[B4] start {animal}", flush=True)
        animals_out[animal] = _run_animal(animal, protocol, ctx, quick=quick)
        print(f"[B4] done {animal} in {animals_out[animal]['seconds']:.2f}s", flush=True)
    score = {
        **COMPLIANCE,
        "schema": SCHEMA,
        "module": "B4",
        "created_utc": _utc_now(),
        "protocol_path": info["protocol_path"],
        "protocol_sha256": info["protocol_sha256"],
        "design_doc": info["design_doc"],
        "design_sha256": info["design_sha256"],
        "frozen_checks": ctx["frozen_checks"],
        "protocol_checks": {
            "protocol_path": ctx["protocol_path"],
            "protocol_sha256": ctx["protocol_sha256"],
            "protocol_sha_expected": ctx["protocol_sha_expected"],
            "protocol_sha_ok": ctx["protocol_sha_ok"],
            "design_doc": ctx["design_doc"],
            "design_sha256": ctx["design_sha256"],
            "design_sha_ok": ctx["design_sha_ok"],
            "frozen_checks": ctx["frozen_checks"],
            "readonly_all_ok": ctx["readonly_all_ok"],
            "readonly_count": ctx["readonly_count"],
            "readonly": ctx["readonly"],
            "all_ok": ctx["all_ok"],
        },
        "data_checks": data_checks,
        "thresholds": {
            "archive_nll_tol": float(protocol["b4"]["archive_nll_tol"]),
            "decoder_repro_tol": float(protocol["b4"]["decoder_repro_tol"]),
            "marginal_gh_order": int(protocol["b4"]["marginal_nll"]["gh_order"]),
            "nll_floor": float(protocol["b4"]["nll_floor"]),
            "pit_grid_k": int(protocol["b4"]["pit"]["grid_k"]),
            "pit_overflow_bin": int(protocol["b4"]["pit"]["overflow_bin"]),
            "joint_draws": int(protocol["b4"]["joint"]["draws"]),
            "joint_energy_draws": int(protocol["b4"]["joint"]["energy_draws"]),
            "joint_H_values": [int(x) for x in protocol["b4"]["joint"]["H_values"]],
            "joint_eta_clip": float(protocol["b4"]["joint"]["eta_clip"]),
            "coexceed_thresholds": [int(x) for x in protocol["b4"]["joint"]["coexceed_thresholds"]],
        },
        "methods": {
            "scope": "B4 independent distribution/joint/temporal audit; no promotion; no real-panel joint fit",
            "same_mice_caveat": "Same six mice with different endpoints/dimensions; not independent cohort replication.",
            "protocol_caveat": protocol.get("notes", {}).get("same_mice_caveat") if isinstance(protocol.get("notes"), dict) else None,
            "marginal_nll": "GH512 exact log-PMF via local roots_hermitenorm (standard-normal weights / sqrt(2*pi)); nll=-log(max(pmf,1e-300)); no old P0-B/P0-D metric helper used",
            "pit": "PIT=F(y-1)+u*p(y) on k=0..199 plus overflow bin >=200; u independent per (animal, origin, h+1, probe) via default_rng(b4_seed(...)); PIT uniformity is descriptive only and cannot substitute for joint/temporal verification",
            "residual_moments": "mu=exp(clip(lm+0.5*v,-745,700)); var=mu+mu^2*max(expm1(v),0); r=(y-mu)/sqrt(var); pooled var comparisons use ddof=1 for var(mu) and ddof=0 for empirical var(y); no old metric helper used",
            "joint": protocol["b4"]["joint"]["simulation"],
            "joint_seed": "one default_rng(B.b4_seed('joint', animal, arm, H)) per animal/arm/H; origins iterated sequentially (protocol seed omits origin)",
            "joint_metrics": protocol["b4"]["joint"]["metrics"],
            "joint_metrics_required": protocol["b4"]["joint"]["metrics"],
            "joint_energy": "first energy_draws simulated cumulative vectors per origin; energy score = mean distance to observed empirical vector - 0.5*mean pairwise distance among draws; independent baseline permutes each probe column independently; averaged over origins",
            "coexceed": "thresholds [10,20,50]; per threshold mean over origins and ordered off-diagonal probe pairs of indicator products; scalar coexceed_pred/emp/abs_diff are means over thresholds",
            "temporal": "predicted temporal covariance = average over origins of simulated trajectory covariance (H x H per probe, ddof=0 within draws); empirical = covariance across origins of observed trajectories; temporal_cov_rel_frob/temporal_corr_rel_frob are means over valid probes of relative Frobenius norms; probes with zero empirical variance/covariance Frobenius norm are explicitly excluded from the corresponding correlation/covariance means and listed in each arm's temporal exclusion lists; lag correlations and residual lag-1 definitions recorded in each arm's temporal.definitions",
            "safe_cholesky": "explicit local Cholesky; symmetry check before factor; no jitter=0; no silent symmetrization of Q_calc; P0 symmetrized only as explicitly stated in protocol; failures recorded explicitly",
            "pit_caveat": protocol["b4"]["pit"]["caveat"],
            "old_fail_preservation": "old P0-B/P0-D v2 cells are read-only; verdicts/gates/values preserved unchanged; B4 gates are audit completeness/structure gates, while B4-MARGINAL carries honest archive tolerance comparison",
        },
        "old_fail_preservation": {
            "note": "old P0-B/P0-D v2 statuses are intentionally preserved read-only in each animal entry; no old FAIL is rewritten",
            "old_p0d_v2_verdicts": {
                a: animals_out[a]["old_p0d_v2"]["verdict"] for a in animals_out
            },
            "old_p0d_v2_gates": {
                a: animals_out[a]["old_p0d_v2"]["gates"] for a in animals_out
            },
        },
        "animals": animals_out,
        "seconds": None,
        "all_finite_reported": True,
    }
    score.pop("seconds")
    from time import perf_counter
    # time is tracked per animal; top-level seconds is assigned below by caller wrapper if needed
    score["seconds"] = float(sum(v.get("seconds", 0.0) for v in animals_out.values()))
    if quick:
        print(json_dumps_safe({
            "quick": True,
            "animals": list(animals_out),
            "all_finite": B.all_finite(score),
            "gates": _evaluate_gates(score),
        }))
        return score
    gates = _evaluate_gates(score)
    score["gates"] = gates
    score["gate_details"] = _gate_details(score)
    score["all_gates_true"] = bool(all(gates.values()))
    score["all_finite"] = bool(B.all_finite(score))
    if not score["all_finite"]:
        raise RuntimeError("B4 score contains nonfinite values")
    B.require_top_level(score)
    out_path = "results/magi_hg/nrc_bridge_b4_score.json"
    B.write_json(out_path, score)
    print(f"[B4] wrote {out_path}; gates={gates}", flush=True)
    return score


def json_dumps_safe(obj) -> str:
    import json
    return json.dumps(B.json_native(obj), ensure_ascii=False, indent=1, allow_nan=False)


def validate():
    protocol, info, ctx = B.bridge_protocol_context()
    failures = []
    score_path = "results/magi_hg/nrc_bridge_b4_score.json"
    score_sha = B.sha_file(score_path)
    score = B.load_json(score_path)
    checks = {}

    def _check(name: str, cond: bool, detail=None):
        ok = bool(cond)
        checks[name] = {"ok": ok, "detail": detail}
        if not ok:
            failures.append({"check": name, "detail": detail})

    try:
        B.require_top_level(score)
        top_ok = True
    except Exception as exc:
        top_ok = False
        failures.append({"check": "top_level_compliance", "detail": str(exc)})
    _check("top_level_compliance", top_ok)
    _check("schema", score.get("schema") == SCHEMA, score.get("schema"))
    _check("module", score.get("module") == "B4", score.get("module"))
    _check("protocol_sha256", score.get("protocol_sha256") == ctx["protocol_sha256"], {
        "stored": score.get("protocol_sha256"), "current": ctx["protocol_sha256"],
        "expected": ctx["protocol_sha_expected"],
    })
    _check("design_sha256", score.get("design_sha256") == ctx["design_sha256"], {
        "stored": score.get("design_sha256"), "current": ctx["design_sha256"],
    })
    _check("protocol_sha_expected", ctx["protocol_sha_ok"] is True and ctx["protocol_sha256"] == B.EXPECTED_PROTOCOL_SHA, ctx["protocol_sha_ok"])
    _check("protocol_context_all_ok", ctx["all_ok"] is True, ctx["all_ok"])
    current_frozen = B.frozen_checks()
    _check("frozen_checks_current", current_frozen.get("all_ok") is True, {
        "frozen_all_ok": current_frozen.get("frozen_all_ok"),
        "old_all_ok": current_frozen.get("old_all_ok"),
        "nrc_v1_all_ok": current_frozen.get("nrc_v1_all_ok"),
        "counts": {
            "frozen_count": current_frozen.get("frozen_count"),
            "old_readonly_count": current_frozen.get("old_readonly_count"),
            "nrc_v1_count": current_frozen.get("nrc_v1_count"),
        },
    })
    _check("frozen_checks_stored", score.get("frozen_checks") == ctx["frozen_checks"], None)
    pc = score.get("protocol_checks", {})
    _check("protocol_checks_top", (
        pc.get("all_ok") is True and pc.get("protocol_sha_ok") is True
        and pc.get("design_sha_ok") is True and pc.get("readonly_all_ok") is True
        and pc.get("readonly_count") == 24
        and pc.get("frozen_checks", {}).get("all_ok") is True
    ), {"readonly_count": pc.get("readonly_count")})
    counts_sha = B.sha_file(B.COUNT_CACHE)
    counts_exp = protocol["readonly_sources"].get(B.COUNT_CACHE)
    dc = score.get("data_checks", {})
    _check("counts_cache_sha", (
        dc.get("counts_cache_sha256") == counts_sha
        and dc.get("counts_cache_sha_expected") == counts_exp
        and dc.get("counts_cache_sha_ok") is True
        and counts_sha == counts_exp
    ), {"current": counts_sha, "expected": counts_exp})
    # Source cell SHAs and old FAIL preservation checks
    source_sha = {}
    old_verdicts_ok = True
    old_gates_ok = True
    old_verdict_detail = {}
    for animal in ANIMALS:
        p0b_rel = _cell_path(animal, "p0b")
        p0d_rel = _cell_path(animal, "p0d")
        p0b_sha = B.sha_file(p0b_rel)
        p0d_sha = B.sha_file(p0d_rel)
        source_sha[p0b_rel] = p0b_sha
        source_sha[p0d_rel] = p0d_sha
        ad = score.get("animals", {}).get(animal, {})
        cells = ad.get("cells", {})
        c_ok = (
            cells.get("p0b", {}).get("path") == p0b_rel
            and cells.get("p0b", {}).get("sha256") == p0b_sha
            and cells.get("p0b", {}).get("expected_sha256") == protocol["readonly_sources"].get(p0b_rel)
            and cells.get("p0b", {}).get("sha_match") is True
            and cells.get("p0b", {}).get("readonly_ok") is True
            and cells.get("p0d_v2", {}).get("path") == p0d_rel
            and cells.get("p0d_v2", {}).get("sha256") == p0d_sha
            and cells.get("p0d_v2", {}).get("expected_sha256") == protocol["readonly_sources"].get(p0d_rel)
            and cells.get("p0d_v2", {}).get("sha_match") is True
            and cells.get("p0d_v2", {}).get("readonly_ok") is True
        )
        _check(f"cell_source_sha[{animal}]", c_ok, {"p0b_sha": p0b_sha, "p0d_sha": p0d_sha})
        p0d_now = B.load_json(p0d_rel)
        old_checks_now = p0d_now.get("checks", {})
        stored_old = ad.get("old_p0d_v2", {})
        same_verdict = bool(
            stored_old.get("verdict") == old_checks_now.get("verdict")
            and stored_old.get("gates") == old_checks_now.get("gates")
        )
        old_verdicts_ok = old_verdicts_ok and same_verdict
        old_verdict_detail[animal] = {
            "stored_verdict": stored_old.get("verdict"),
            "current_verdict": old_checks_now.get("verdict"),
            "stored_gates": stored_old.get("gates"),
            "current_gates": old_checks_now.get("gates"),
        }
        p0b_now = B.load_json(p0b_rel)
        stored_p0b = ad.get("old_p0b", {})
        same_p0b_gates = bool(stored_p0b.get("gates") == p0b_now.get("gates"))
        old_gates_ok = old_gates_ok and same_p0b_gates
    _check("old_p0d_v2_verdicts_preserved", old_verdicts_ok, old_verdict_detail)
    _check("old_p0b_gates_preserved", old_gates_ok, None)
    # Recompute gates independently from score
    recomputed = _evaluate_gates(score)
    stored_gates = score.get("gates", {})
    _check("gates_recomputed_equal_stored", recomputed == stored_gates, {
        "stored": stored_gates, "recomputed": recomputed,
    })
    _check("gates_keys_complete", set(stored_gates.keys()) == {
        "B4-PROTO", "B4-MARGINAL", "B4-PIT", "B4-RESID",
        "B4-JOINT", "B4-TEMPORAL", "B4-FINITE",
    }, sorted(stored_gates.keys()))
    _check("all_finite_score", B.all_finite(score) is True, None)
    _check("all_finite_reported", score.get("all_finite_reported") is True and score.get("all_finite") is True, None)
    _check("all_gates_true_consistent", score.get("all_gates_true") == bool(all(stored_gates.values())), {
        "stored_all_gates_true": score.get("all_gates_true"),
        "computed": bool(all(stored_gates.values())),
    })
    _check("methods_present", isinstance(score.get("methods"), dict) and bool(score["methods"].get("same_mice_caveat")), None)
    valid = bool(len(failures) == 0)
    out = {
        **COMPLIANCE,
        "schema": VAL_SCHEMA,
        "module": "B4",
        "created_utc": _utc_now(),
        "protocol_path": info["protocol_path"],
        "protocol_sha256": info["protocol_sha256"],
        "design_doc": info["design_doc"],
        "design_sha256": info["design_sha256"],
        "frozen_checks": ctx["frozen_checks"],
        "score_path": score_path,
        "score_sha256": score_sha,
        "source_sha256": source_sha,
        "checks": checks,
        "failures": failures,
        "all_checks_pass": valid,
        "all_checks_ok": valid,
        "validated": valid,
        "all_finite": bool(B.all_finite({
            "checks": checks,
            "failures": failures,
            "gates_stored": stored_gates,
            "gates_recomputed": recomputed,
        })),
        "gates_stored": stored_gates,
        "gates_recomputed": recomputed,
        "all_gates_true": score.get("all_gates_true"),
        "old_p0d_v2_verdicts": old_verdict_detail,
        "note": "validation checks protocol/design/frozen/readonly/cell/source SHAs, top-level compliance, finite JSON, old FAIL preservation, and independent gate recomputation; honest scientific false gates (e.g. B4-MARGINAL) are preserved and not forced true",
    }
    B.require_top_level(out)
    if not out["all_finite"]:
        raise RuntimeError("B4 validation contains nonfinite values")
    out_path = "results/magi_hg/nrc_bridge_b4_validation.json"
    B.write_json(out_path, out)
    print(f"[B4] wrote {out_path}; validated={valid}; failures={len(failures)}; gates={recomputed}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "validate"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.cmd == "run":
        run(quick=args.quick)
    elif args.cmd == "validate":
        validate()


if __name__ == "__main__":
    main()
