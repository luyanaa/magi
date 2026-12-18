"""H1-Cov-Dist-Rep + H1-Cov-QC: single-pass 7-subject MSC replication and confound audit."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
from statistics import fmean, median
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import gammaln, stdtr
from scipy.stats import spearmanr, t as student_t_dist

from . import h0_l_r2c as extraction
from . import h1_cov_dist as dist
from . import h1_cov_r as cov_r
from . import h1_cov_s as cov_s
from . import h1_multivariate as h1

ROOT = Path(__file__).resolve().parents[2]
DATA = h1.ROOT
PROTOCOL = DATA / "h1_cov_dist_rep_v1_protocol.json"
LOCK = DATA / "h1_cov_dist_rep_v1_execution_lock.json"
OUTPUT = DATA / "h1_cov_dist_rep_v1_results.json"

BASE_COVS = ("local", "corr_own", "corr_swap")
ALL_FAMILIES = (
    "gauss_raw",
    "gauss_cal_q90",
    "student_t_mle",
    "student_t_cov90",
    "hetero_local",
    "dir_spec_mle",
    "dir_spec_cov90",
    "dir_spec_wide_mle",
    "dir_spec_wide_cov90",
    "frozen_dir_spec_cov90",
    "frozen_student_t_cov90",
)
KEY_QC_FAMILIES = (
    "gauss_raw",
    "gauss_cal_q90",
    "student_t_cov90",
    "dir_spec_cov90",
    "dir_spec_wide_cov90",
    "frozen_dir_spec_cov90",
    "frozen_student_t_cov90",
)
Z90 = 1.6448536269514722
QC_CONFOUND_COLS = ("framewise_displacement", "std_dvars", "global_signal", "csf", "white_matter", "rmsd")


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _finite_float_or_none(val: float) -> float | None:
    return float(val) if np.isfinite(val) else None


def _safe_nanmean(arr: np.ndarray) -> float | None:
    fin = arr[np.isfinite(arr)]
    return float(np.mean(fin)) if fin.size > 0 else None


def _safe_nanpercentile(arr: np.ndarray, q: float) -> float | None:
    fin = arr[np.isfinite(arr)]
    return float(np.percentile(fin, q)) if fin.size > 0 else None


def _safe_nanstd(arr: np.ndarray) -> float | None:
    fin = arr[np.isfinite(arr)]
    return float(np.std(fin)) if fin.size > 1 else None


def _safe_nan_ar1(arr: np.ndarray) -> float | None:
    if arr.size < 3:
        return None
    x, y = arr[:-1], arr[1:]
    mask = np.isfinite(x) & np.isfinite(y)
    if np.sum(mask) < 3:
        return None
    xv, yv = x[mask], y[mask]
    vx, vy = np.var(xv), np.var(yv)
    if vx <= 1e-18 or vy <= 1e-18:
        return None
    return float(np.corrcoef(xv, yv)[0, 1])


def parse_confounds_qc(confounds_bytes: bytes) -> dict:
    """Parse NSS + FD identically to h0_l_r2c.parse_confounds plus extended QC columns."""
    nss, fd, n = extraction.parse_confounds(confounds_bytes)
    text = confounds_bytes.decode("utf-8")
    rdr = csv.DictReader(io.StringIO(text), delimiter="\t")
    rows = list(rdr)
    fieldnames = list(rdr.fieldnames or [])
    _require(len(rows) == n, "confounds row count mismatch")
    cols = {c: np.full(n, np.nan, dtype=np.float64) for c in QC_CONFOUND_COLS if c != "framewise_displacement"}
    cols["framewise_displacement"] = fd.copy()
    available = [c for c in QC_CONFOUND_COLS if c in fieldnames]
    for i, row in enumerate(rows):
        for col in cols:
            if col == "framewise_displacement" or col not in fieldnames:
                continue
            raw = row.get(col, "n/a")
            if raw not in ("n/a", "", None, "NaN", "nan"):
                cols[col][i] = float(raw)
    return {"nss": nss, "fd": fd, "n": n, "columns": cols, "available_columns": available}


def compute_qc_from_matrix_and_confounds(mat: np.ndarray, cf: dict, n_lead: int) -> dict:
    """Compute scan-level and per-origin window QC summaries on the renumbered axis."""
    renum_len = int(mat.shape[0])
    fd_renum = cf["fd"][n_lead:]
    _require(fd_renum.shape == (renum_len,), "fd length mismatch after NSS trim")
    win_mask = np.zeros(renum_len, dtype=bool)
    for t in h1.ORIGINS:
        win_mask[t - h1.WINDOW : t + h1.H] = True

    cols = cf["columns"]
    sdvars_renum = cols["std_dvars"][n_lead:]
    gs_renum = cols["global_signal"][n_lead:]
    csf_renum = cols["csf"][n_lead:]
    wm_renum = cols["white_matter"][n_lead:]
    rmsd_renum = cols["rmsd"][n_lead:]

    sdvars_fin = sdvars_renum[np.isfinite(sdvars_renum)]
    sdvars_gt_1p5 = float(np.mean(sdvars_fin > 1.5)) if sdvars_fin.size > 0 else None

    parcel_sd = np.maximum(mat.std(axis=0), 1e-12)
    tsnr = np.abs(mat.mean(axis=0)) / parcel_sd
    x_p, y_p = mat[:-1], mat[1:]
    xc = x_p - x_p.mean(axis=0, keepdims=True)
    yc = y_p - y_p.mean(axis=0, keepdims=True)
    denom = np.sqrt(np.maximum(np.sum(xc * xc, axis=0) * np.sum(yc * yc, axis=0), 1e-18))
    parcel_ar1 = np.sum(xc * yc, axis=0) / denom
    corr_mat = np.corrcoef(mat.T)
    iu = np.triu_indices(mat.shape[1], 1)
    global_corr_mean = float(np.mean(corr_mat[iu]))

    win_fd_mean, win_fd_max, win_fd_frac, hor_fd_max, win_sdvars_mean = [], [], [], [], []
    for t in h1.ORIGINS:
        w_fd = fd_renum[t - h1.WINDOW : t + h1.H]
        h_fd = fd_renum[t : t + h1.H]
        w_sd = sdvars_renum[t - h1.WINDOW : t + h1.H]
        win_fd_mean.append(float(np.mean(w_fd)))
        win_fd_max.append(float(np.max(w_fd)))
        win_fd_frac.append(float(np.mean(w_fd > 0.5)))
        hor_fd_max.append(float(np.max(h_fd)))
        win_sdvars_mean.append(_safe_nanmean(w_sd))

    return {
        "available_columns": cf["available_columns"],
        "fd_mean_mm": float(np.mean(fd_renum)),
        "fd_median_mm": float(np.median(fd_renum)),
        "fd_p95_mm": float(np.percentile(fd_renum, 95)),
        "fd_frac_gt_0p2": float(np.mean(fd_renum > 0.2)),
        "fd_frac_gt_0p5": float(np.mean(fd_renum > 0.5)),
        "fd_win_frac_gt_0p5": float(np.mean(fd_renum[win_mask] > 0.5)),
        "std_dvars_mean": _safe_nanmean(sdvars_renum),
        "std_dvars_p95": _safe_nanpercentile(sdvars_renum, 95),
        "std_dvars_frac_gt_1p5": sdvars_gt_1p5,
        "gs_std": _safe_nanstd(gs_renum),
        "gs_ar1": _safe_nan_ar1(gs_renum),
        "csf_std": _safe_nanstd(csf_renum),
        "wm_std": _safe_nanstd(wm_renum),
        "rmsd_mean": _safe_nanmean(rmsd_renum),
        "tsnr_median": float(np.median(tsnr)),
        "tsnr_mean": float(np.mean(tsnr)),
        "tsnr_p10": float(np.percentile(tsnr, 10)),
        "parcel_ar1_mean": float(np.mean(parcel_ar1)),
        "global_corr_mean": global_corr_mean,
        "window_qc": {
            "origins": list(h1.ORIGINS),
            "win_fd_mean_mm": win_fd_mean,
            "win_fd_max_mm": win_fd_max,
            "win_fd_frac_gt_0p5": win_fd_frac,
            "horizon_fd_max_mm": hor_fd_max,
            "win_std_dvars_mean": win_sdvars_mean,
        },
    }


def extract_scan_with_qc(dtseries_path: Path, confounds_bytes: bytes, labels: np.ndarray, min_len: int = 773) -> dict:
    """Bitwise-identical Schaefer-100 extraction plus extended scan & window QC."""
    ext = cov_r.extract_scan_general(dtseries_path, confounds_bytes, labels, min_len=min_len)
    if not ext.get("scorable"):
        return ext
    cf = parse_confounds_qc(confounds_bytes)
    qc = compute_qc_from_matrix_and_confounds(ext["matrix"], cf, int(ext["n_nss"]))
    # Verify exact FD parity with cov_r.extract_scan_general
    _require(abs(qc["fd_mean_mm"] - ext["fd_mean_mm"]) <= 1e-15, "FD mean parity mismatch")
    _require(abs(qc["fd_frac_gt_0p5"] - ext["fd_frac_gt_0p5"]) <= 1e-15, "FD frac parity mismatch")
    _require(abs(qc["fd_win_frac_gt_0p5"] - ext["fd_win_frac_gt_0p5"]) <= 1e-15, "FD win frac parity mismatch")
    ext["qc"] = qc
    return ext


def _absolute_student_t_fast(mean: np.ndarray, variance: np.ndarray, nu: float) -> np.ndarray:
    """Fast C-level Student-t folded absolute expectation matching scipy.stats.t.cdf."""
    if nu >= 1e5:
        return h1._absolute_normal(mean, variance)
    sd = np.sqrt(np.maximum(variance, 1e-18))
    z = mean / sd
    log_c = (
        np.log(2.0)
        + gammaln(0.5 * (nu + 1.0))
        - gammaln(0.5 * nu)
        + 0.5 * np.log(nu)
        - 0.5 * np.log(np.pi)
        - np.log(nu - 1.0)
    )
    term_scale = sd * np.exp(log_c - 0.5 * (nu - 1.0) * np.log1p((z * z) / nu))
    cdf = stdtr(nu, z)
    return term_scale + mean * (2.0 * cdf - 1.0)


def path_scores_student_t_fast(
    truth: np.ndarray,
    mean: np.ndarray,
    d: np.ndarray,
    q_base: np.ndarray,
    nu: float,
    scale: float,
    normals: np.ndarray,
    chi_draws: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    """Student-t path scoring using scipy.special.stdtr/stdtri for fast exact evaluation."""
    error = truth - mean
    h_len, p_len = truth.shape
    nll = dist._path_nll_student_t(truth, mean, d, q_base, nu, scale)

    chol_scaled = np.linalg.cholesky(scale * 0.5 * (q_base + q_base.T))
    paths = normals @ chol_scaled.T
    for h in range(1, h_len):
        paths[:, :, h] += paths[:, :, h - 1] * d
    inv_sqrt = 1.0 / np.sqrt(chi_draws)[:, :, None, None]
    paths = paths * inv_sqrt
    a_p, b_p = paths
    energy = float(np.linalg.norm(a_p - error, axis=(1, 2)).mean() - 0.5 * np.linalg.norm(a_p - b_p, axis=(1, 2)).mean())

    cov = np.empty((h_len, p_len, p_len), dtype=float)
    cov[0] = 0.5 * (q_base + q_base.T)
    decay = np.outer(d, d)
    for h in range(1, h_len):
        cov[h] = cov[0] + decay * cov[h - 1]
    var_scaled = scale * cov.diagonal(axis1=1, axis2=2)
    t_crit = float(student_t_dist.ppf(0.95, df=nu))
    cov90 = float(np.mean(np.abs(error) <= t_crit * np.sqrt(var_scaled)))

    i, j = np.triu_indices(p_len, 1)
    space = _absolute_student_t_fast(
        mean[:, i] - mean[:, j], scale * (cov[:, i, i] + cov[:, j, j] - 2.0 * cov[:, i, j]), nu
    )
    u, v = np.triu_indices(h_len, 1)
    var_base = cov.diagonal(axis1=1, axis2=2)
    lag_cov = var_base[u] * d ** (v - u)[:, None]
    time = _absolute_student_t_fast(
        mean[u] - mean[v], scale * (var_base[u] + var_base[v] - 2.0 * lag_cov), nu
    )

    pop_cov = (nu / (nu - 2.0)) * scale * cov.mean(0)
    gap = error.T @ error / h_len - pop_cov
    scores = {
        "joint_nll": float(nll),
        "energy": energy,
        "coverage_90": cov90,
        "variogram_space": float(np.mean((np.abs(truth[:, i] - truth[:, j]) - space) ** 2)),
        "variogram_time": float(np.mean((np.abs(truth[u] - truth[v]) - time) ** 2)),
    }
    return scores, gap


def _fit_spectral_arm(
    recs: list[dict],
    g_bounds: tuple[float, float],
    s_bounds: tuple[float, float],
    dim: float,
) -> tuple[dict, dict]:
    c_gauss = 0.5 * np.log(2.0 * np.pi)

    def _obj(theta: np.ndarray) -> float:
        gam, sc = float(theta[0]), float(theta[1])
        tot = 0.0
        for r in recs:
            lam_g = sc * np.power(r["eig_vals"], gam)
            q_f = float(np.sum((r["rot_innov"] ** 2) / lam_g[None, :]))
            ld = float(h1.H * 0.5 * np.sum(np.log(lam_g)))
            tot += c_gauss + (0.5 * q_f + ld) / dim
        return tot / float(len(recs))

    res = minimize(_obj, x0=np.array([1.0, 1.0]), bounds=[g_bounds, s_bounds], method="L-BFGS-B")
    gamma = float(res.x[0])
    scale_mle = float(res.x[1])

    abs_z_spec = []
    for r in recs:
        lam_g = np.power(r["eig_vals"], gamma)
        q_diag = np.square(r["eig_vecs"]) @ lam_g
        d2 = np.square(r["d"])
        v_mat = np.empty((h1.H, q_diag.shape[0]), dtype=float)
        v_mat[0] = q_diag
        for s_idx in range(1, h1.H):
            v_mat[s_idx] = q_diag + d2 * v_mat[s_idx - 1]
        abs_z_spec.append((np.abs(r["err"]) / np.sqrt(v_mat)).ravel())
    scale_cov90 = float(np.clip((np.quantile(np.concatenate(abs_z_spec), 0.90) / Z90) ** 2, s_bounds[0], s_bounds[1]))
    mle_dict = {
        "gamma": gamma,
        "scale": scale_mle,
        "hit_gamma_upper": bool(gamma >= g_bounds[1] - 1e-6),
        "hit_gamma_lower": bool(gamma <= g_bounds[0] + 1e-6),
        "optimizer_success": bool(res.success),
    }
    cov90_dict = {"gamma": gamma, "scale": scale_cov90}
    return mle_dict, cov90_dict


def fit_dist_rep_calibration(
    ctx_blocks: np.ndarray,
    tru_blocks: np.ndarray,
    bounds: dict,
    frozen_from_msc01_02: dict,
    recent_pairs: int = 6,
) -> dict[str, dict]:
    """Strictly causal leave-one-baseline-day-out CV inside receiver ses-func01..04."""
    alpha_lo, alpha_hi = [float(v) for v in bounds["alpha_q90"]]
    nu_lo, nu_hi = [float(v) for v in bounds["nu_bounds"]]
    s_lo, s_hi = [float(v) for v in bounds["scale_bounds"]]
    g_lo, g_hi = [float(v) for v in bounds["gamma_bounds"]]
    gw_lo, gw_hi = [float(v) for v in bounds["gamma_wide_bounds"]]
    sw_lo, sw_hi = [float(v) for v in bounds["scale_wide_bounds"]]
    a0_lo, a0_hi = [float(v) for v in bounds["hetero_a0_bounds"]]
    a1_lo, a1_hi = [float(v) for v in bounds["hetero_a1_bounds"]]

    cache: dict[str, list[dict]] = {"local": [], "corr_own": []}
    for held in range(len(ctx_blocks)):
        keep = [i for i in range(len(ctx_blocks)) if i != held]
        hx, hy = cov_r._pairs_from_ctx_blocks(ctx_blocks[keep])
        for w_idx in range(len(h1.ORIGINS)):
            blk = ctx_blocks[held, w_idx]
            mu, sd = blk.mean(0), blk.std(0)
            z = (blk - mu) / sd
            truth = (tru_blocks[held, w_idx] - mu) / sd
            mean, d, base = h1.covariance_forecasts(z, (hx, hy))
            c1, c2 = base["C1"], base["C2"]
            q_map = {"local": c1, "corr_own": 0.5 * (c1 + cov_s._project(c2, c1))}
            err = truth - mean
            innov = err.copy()
            innov[1:] -= d * err[:-1]
            decay = np.outer(d, d)
            rho = dist.causal_hetero_feature(z, recent_pairs=recent_pairs)
            for arm, q in q_map.items():
                cov_h = np.empty((h1.H, *q.shape))
                cov_h[0] = q
                for s_idx in range(1, h1.H):
                    cov_h[s_idx] = q + decay * cov_h[s_idx - 1]
                var = cov_h.diagonal(axis1=1, axis2=2)
                chol = np.linalg.cholesky(0.5 * (q + q.T))
                white = np.linalg.solve(chol, innov.T)
                vals, vecs = np.linalg.eigh(0.5 * (q + q.T))
                vals = np.maximum(vals, 1e-12)
                cache[arm].append(
                    {
                        "err": err,
                        "var": var,
                        "q_form": float(np.sum(white * white)),
                        "half_logdet": float(h1.H * np.sum(np.log(np.diag(chol)))),
                        "rho": rho,
                        "d": d,
                        "eig_vals": vals,
                        "eig_vecs": vecs,
                        "rot_innov": innov @ vecs,
                    }
                )

    calibrated: dict[str, dict] = {}
    dim = float(h1.H * h1.PLAN["parcels"])
    c_gauss = 0.5 * np.log(2.0 * np.pi)
    for arm in ("local", "corr_own"):
        recs = cache[arm]
        abs_z = np.concatenate([(np.abs(r["err"]) / np.sqrt(r["var"])).ravel() for r in recs])
        alpha_q90 = float(np.clip((np.quantile(abs_z, 0.90) / Z90) ** 2, alpha_lo, alpha_hi))

        def _st_obj(theta: np.ndarray) -> float:
            nu = float(np.clip(2.1 + np.exp(theta[0]), nu_lo, nu_hi))
            sc = float(np.clip(np.exp(theta[1]), s_lo, s_hi))
            tot = 0.0
            c0 = gammaln(0.5 * nu) - gammaln(0.5 * (nu + dim)) + 0.5 * dim * np.log(nu * np.pi)
            h_sc = 0.5 * dim * np.log(sc)
            for r in recs:
                tot += (c0 + r["half_logdet"] + h_sc + 0.5 * (nu + dim) * np.log1p((r["q_form"] / sc) / nu)) / dim
            return tot / float(len(recs))

        res_st = minimize(
            _st_obj,
            x0=np.array([np.log(12.0 - 2.1), 0.0]),
            bounds=[(np.log(nu_lo - 2.1), np.log(nu_hi - 2.1)), (np.log(s_lo), np.log(s_hi))],
            method="L-BFGS-B",
        )
        nu_mle = float(np.clip(2.1 + np.exp(res_st.x[0]), nu_lo, nu_hi))
        scale_t_mle = float(np.clip(np.exp(res_st.x[1]), s_lo, s_hi))
        t_crit = float(student_t_dist.ppf(0.95, df=nu_mle))
        scale_t_cov90 = float(np.clip((np.quantile(abs_z, 0.90) / t_crit) ** 2, s_lo, s_hi))

        def _het_obj(theta: np.ndarray) -> float:
            a0, a1 = float(theta[0]), float(theta[1])
            tot = 0.0
            for r in recs:
                st = float(np.clip(np.exp(a0 + a1 * r["rho"]), s_lo, s_hi))
                tot += c_gauss + (0.5 * (r["q_form"] / st) + r["half_logdet"] + 0.5 * dim * np.log(st)) / dim
            return tot / float(len(recs))

        res_het = minimize(_het_obj, x0=np.array([0.0, 0.2]), bounds=[(a0_lo, a0_hi), (a1_lo, a1_hi)], method="L-BFGS-B")

        spec_mle, spec_cov90 = _fit_spectral_arm(recs, (g_lo, g_hi), (s_lo, s_hi), dim)
        spec_wide_mle, spec_wide_cov90 = _fit_spectral_arm(recs, (gw_lo, gw_hi), (sw_lo, sw_hi), dim)

        calibrated[arm] = {
            "gauss_cal_q90": {"alpha_q90": alpha_q90},
            "student_t_mle": {
                "nu": nu_mle,
                "scale": scale_t_mle,
                "hit_nu_bound": bool(nu_mle <= nu_lo + 1e-6 or nu_mle >= nu_hi - 1e-6),
                "optimizer_success": bool(res_st.success),
            },
            "student_t_cov90": {"nu": nu_mle, "scale": scale_t_cov90},
            "hetero_local": {"a0": float(res_het.x[0]), "a1": float(res_het.x[1]), "optimizer_success": bool(res_het.success)},
            "dir_spec_mle": spec_mle,
            "dir_spec_cov90": spec_cov90,
            "dir_spec_wide_mle": spec_wide_mle,
            "dir_spec_wide_cov90": spec_wide_cov90,
            "frozen_dir_spec_cov90": {k: float(v) for k, v in frozen_from_msc01_02["dir_spec_cov90"][arm].items()},
            "frozen_student_t_cov90": {k: float(v) for k, v in frozen_from_msc01_02["student_t_cov90"][arm].items()},
        }
    return calibrated


def _spectral_from_eig(vals: np.ndarray, vecs: np.ndarray, gamma: float, scale: float) -> np.ndarray:
    trans = float(scale) * np.power(vals, float(gamma))
    out = (vecs * trans[None, :]) @ vecs.T
    return 0.5 * (out + out.T)


def score_target_day_dist_rep(
    day: np.ndarray,
    subject: str,
    target_session: str,
    day_index: int,
    own_pairs: tuple[np.ndarray, np.ndarray],
    donor_pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    cal: dict[str, dict],
    bounds: dict,
    seed: int,
    draw_pairs: int,
    recent_pairs: int = 6,
) -> dict:
    """Score all 11 families across local, corr_own, and all 6 individual corr_swap__<donor>."""
    donors = sorted(donor_pairs)
    s_lo, s_hi = [float(v) for v in bounds["scale_bounds"]]
    base_keys = ("local", "corr_own") + tuple(f"corr_swap__{don}" for don in donors)
    arm_names = [f"{bk}__{fam}" for bk in base_keys for fam in ALL_FAMILIES]
    win_scores: dict[str, list[dict[str, float]]] = {a: [] for a in arm_names}
    gaps: dict[str, np.ndarray] = {}
    dense_audit: dict[str, list[float]] = {"gauss": [], "dir_spec_wide": [], "student_t": []}

    for t in h1.ORIGINS:
        z, center, sd = h1._context(day, t)
        truth = (day[t : t + h1.H] - center) / sd
        _require(truth.shape == (h1.H, h1.PLAN["parcels"]) and np.isfinite(truth).all(), "invalid target truth")
        mean, d, base_own = h1.covariance_forecasts(z, own_pairs)
        c1, c2_own = base_own["C1"], base_own["C2"]
        base_mats: dict[str, np.ndarray] = {
            "local": c1,
            "corr_own": (c1 + cov_s._project(c2_own, c1)) / 2.0,
        }
        for don in donors:
            dx, dy = donor_pairs[don]
            c2_d = h1._regularize(dy - dx * d)[1]
            base_mats[f"corr_swap__{don}"] = (c1 + cov_s._project(c2_d, c1)) / 2.0

        rho = dist.causal_hetero_feature(z, recent_pairs=recent_pairs)
        normals = np.random.default_rng([seed, day_index, t]).standard_normal((2, draw_pairs, h1.H, len(d)))

        # Pre-generate chi-square draws once per distinct nu across local/corr_own/frozen
        chi_cache: dict[float, np.ndarray] = {}
        for ckey in ("local", "corr_own"):
            for fam in ("student_t_mle", "student_t_cov90", "frozen_student_t_cov90"):
                nu_v = float(cal[ckey][fam]["nu"])
                if nu_v not in chi_cache:
                    rng_chi = np.random.default_rng([seed + 17, day_index, t])
                    chi_cache[nu_v] = rng_chi.chisquare(df=nu_v, size=(2, draw_pairs)) / nu_v

        for bk in base_keys:
            q_base = base_mats[bk]
            par = cal["local" if bk == "local" else "corr_own"]

            # 1. gauss_raw
            sc_g, gp_g = h1.path_scores(truth, mean, d, q_base, normals)
            win_scores[f"{bk}__gauss_raw"].append(sc_g)
            gaps[f"{bk}__gauss_raw"] = gaps.get(f"{bk}__gauss_raw", 0.0) + gp_g
            if bk == "corr_own" and len(dense_audit["gauss"]) < 2:
                dn = dist._dense_path_nll_student_t(truth, mean, d, q_base, nu=None)
                dense_audit["gauss"].append(abs(dn - sc_g["joint_nll"]))

            # 2. gauss_cal_q90
            sc_q, gp_q = h1.path_scores(truth, mean, d, par["gauss_cal_q90"]["alpha_q90"] * q_base, normals)
            win_scores[f"{bk}__gauss_cal_q90"].append(sc_q)
            gaps[f"{bk}__gauss_cal_q90"] = gaps.get(f"{bk}__gauss_cal_q90", 0.0) + gp_q

            # 3-4, 11. student_t_mle, student_t_cov90, frozen_student_t_cov90
            for fam in ("student_t_mle", "student_t_cov90", "frozen_student_t_cov90"):
                nu_val = float(par[fam]["nu"])
                sc_val = float(par[fam]["scale"])
                sc_t, gp_t = path_scores_student_t_fast(
                    truth, mean, d, q_base, nu_val, sc_val, normals, chi_cache[nu_val]
                )
                win_scores[f"{bk}__{fam}"].append(sc_t)
                gaps[f"{bk}__{fam}"] = gaps.get(f"{bk}__{fam}", 0.0) + gp_t
                if bk == "corr_own" and fam == "student_t_mle" and len(dense_audit["student_t"]) < 2:
                    dn_t = dist._dense_path_nll_student_t(truth, mean, d, sc_val * q_base, nu=nu_val)
                    dense_audit["student_t"].append(abs(dn_t - sc_t["joint_nll"]))

            # 5. hetero_local
            het_s = float(np.clip(np.exp(par["hetero_local"]["a0"] + par["hetero_local"]["a1"] * rho), s_lo, s_hi))
            sc_h, gp_h = h1.path_scores(truth, mean, d, het_s * q_base, normals)
            win_scores[f"{bk}__hetero_local"].append(sc_h)
            gaps[f"{bk}__hetero_local"] = gaps.get(f"{bk}__hetero_local", 0.0) + gp_h

            # 6-10. spectral families (reuse eigh once per base_mat)
            vals, vecs = np.linalg.eigh(0.5 * (q_base + q_base.T))
            vals = np.maximum(vals, 1e-12)
            for fam in ("dir_spec_mle", "dir_spec_cov90", "dir_spec_wide_mle", "dir_spec_wide_cov90", "frozen_dir_spec_cov90"):
                q_spec = _spectral_from_eig(vals, vecs, par[fam]["gamma"], par[fam]["scale"])
                sc_s, gp_s = h1.path_scores(truth, mean, d, q_spec, normals)
                win_scores[f"{bk}__{fam}"].append(sc_s)
                gaps[f"{bk}__{fam}"] = gaps.get(f"{bk}__{fam}", 0.0) + gp_s
                if bk == "corr_own" and fam == "dir_spec_wide_cov90" and len(dense_audit["dir_spec_wide"]) < 2:
                    dn_w = dist._dense_path_nll_student_t(truth, mean, d, q_spec, nu=None)
                    dense_audit["dir_spec_wide"].append(abs(dn_w - sc_s["joint_nll"]))

    n_w = float(len(h1.ORIGINS))
    metrics = list(win_scores[arm_names[0]][0].keys())
    scores: dict[str, dict[str, float]] = {}
    for arm in arm_names:
        m_list = win_scores[arm]
        scores[arm] = {m: fmean([w[m] for w in m_list]) for m in metrics}
        scores[arm]["covariance_rmse"] = float(np.sqrt(np.mean(np.square(gaps[arm] / n_w))))

    # Equal-donor corr_swap__<fam> summary across all 6 donors
    for fam in ALL_FAMILIES:
        scores[f"corr_swap__{fam}"] = {
            m: fmean([scores[f"corr_swap__{don}__{fam}"][m] for don in donors])
            for m in (*metrics, "covariance_rmse")
        }

    # Compact per-origin joint_nll and coverage_90 for QC-1 low-motion window stratification
    origin_metrics: dict[str, dict[str, list[float]]] = {}
    for fam in ALL_FAMILIES:
        for base in ("local", "corr_own"):
            arm = f"{base}__{fam}"
            origin_metrics[arm] = {
                "joint_nll": [float(w["joint_nll"]) for w in win_scores[arm]],
                "coverage_90": [float(w["coverage_90"]) for w in win_scores[arm]],
            }
        origin_metrics[f"corr_swap__{fam}"] = {
            "joint_nll": [fmean([win_scores[f"corr_swap__{don}__{fam}"][w_i]["joint_nll"] for don in donors]) for w_i in range(len(h1.ORIGINS))],
            "coverage_90": [fmean([win_scores[f"corr_swap__{don}__{fam}"][w_i]["coverage_90"] for don in donors]) for w_i in range(len(h1.ORIGINS))],
        }

    max_dense = {k: float(max(v, default=0.0)) for k, v in dense_audit.items()}
    _require(all(val <= 1e-9 for val in max_dense.values()), f"dense NLL audit exceeded 1e-9: {max_dense}")

    return {
        "subject": subject,
        "session": target_session,
        "day_index": day_index,
        "donors": donors,
        "scores": scores,
        "origin_metrics": origin_metrics,
        "dense_audit_max_abs_diff": max_dense,
    }


def _arm_val_for_pool(day_row: dict, arm: str, donors_allowed: list[str], metric: str) -> float:
    if arm.startswith("corr_swap__"):
        fam = arm.split("__", 1)[1]
        keep_d = [d for d in donors_allowed if d != day_row["subject"]]
        return float(fmean([day_row["scores"][f"corr_swap__{d}__{fam}"][metric] for d in keep_d]))
    return float(day_row["scores"][arm][metric])


def _ols_confound_fit(y: np.ndarray, predictors: list[np.ndarray]) -> dict:
    """OLS y ~ 1 + X_centered with intercept SE/t and R^2."""
    n = len(y)
    x_cols = [np.ones(n, dtype=float)]
    for col in predictors:
        x_cols.append(col - np.mean(col))
    x_mat = np.column_stack(x_cols)
    p = x_mat.shape[1]
    beta, _, _, _ = np.linalg.lstsq(x_mat, y, rcond=None)
    resid = y - x_mat @ beta
    rss = float(np.sum(resid * resid))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    dof = max(n - p, 1)
    sigma2 = rss / dof
    cov_b = sigma2 * np.linalg.pinv(x_mat.T @ x_mat)
    se = np.sqrt(np.maximum(np.diag(cov_b), 0.0))
    int_se = float(se[0])
    int_t = float(beta[0] / int_se) if int_se > 1e-18 else None
    r2 = float(1.0 - rss / tss) if tss > 1e-18 else 0.0
    return {
        "n": int(n),
        "intercept": float(beta[0]),
        "intercept_se": int_se,
        "intercept_t": int_t,
        "slopes": [float(v) for v in beta[1:]],
        "r2": r2,
    }


def _spearman_pearson(x: np.ndarray, y: np.ndarray) -> dict:
    mask = np.isfinite(x) & np.isfinite(y)
    if np.sum(mask) < 3 or np.std(x[mask]) <= 1e-15 or np.std(y[mask]) <= 1e-15:
        return {"n": int(np.sum(mask)), "pearson_r": None, "spearman_rho": None}
    xv, yv = x[mask], y[mask]
    pr = float(np.corrcoef(xv, yv)[0, 1])
    sr = float(spearmanr(xv, yv).statistic)
    return {"n": int(xv.size), "pearson_r": _finite_float_or_none(pr), "spearman_rho": _finite_float_or_none(sr)}


def summarize_dist_rep_and_qc(days: list[dict], scan_meta: dict[str, dict], calibrations: dict, protocol: dict) -> dict:
    """Summarize full 7-subject, drop-MSC08, exact LOSO, and QC-1..QC-4 audits."""
    subjects = list(protocol["subjects"])
    baselines = list(protocol["baseline_sessions"])
    targets = list(protocol["target_sessions"])
    metrics = list(protocol["metrics"])
    by_key = {(d["subject"], d["session"]): d for d in days}

    summary_arms: dict[str, dict] = {}
    for base in BASE_COVS:
        for fam in ALL_FAMILIES:
            arm = f"{base}__{fam}"
            summary_arms[arm] = {}
            for m in metrics:
                sub_meds = {
                    s: float(median([by_key[s, t]["scores"][arm][m] for t in targets]))
                    for s in subjects
                }
                all_vals = [by_key[s, t]["scores"][arm][m] for s in subjects for t in targets]
                summary_arms[arm][m] = {
                    "subject_medians": sub_meds,
                    "equal_weight_mean": float(fmean(sub_meds.values())),
                    "balanced_day_mean": float(fmean(all_vals)),
                }

    pairs: list[tuple[str, str]] = []
    for fam in ALL_FAMILIES:
        pairs.append((f"corr_own__{fam}", f"corr_swap__{fam}"))
        pairs.append((f"corr_own__{fam}", f"local__{fam}"))
        if fam != "gauss_raw":
            pairs.append((f"corr_own__{fam}", "corr_own__gauss_raw"))
            pairs.append((f"local__{fam}", "local__gauss_raw"))

    def _eval_pool(cand: str, ref: str, sub_pool: list[str], m: str) -> dict:
        sub_meds = {
            s: float(median([_arm_val_for_pool(by_key[s, t], cand, sub_pool, m) - _arm_val_for_pool(by_key[s, t], ref, sub_pool, m) for t in targets]))
            for s in sub_pool
        }
        all_diffs = [
            _arm_val_for_pool(by_key[s, t], cand, sub_pool, m) - _arm_val_for_pool(by_key[s, t], ref, sub_pool, m)
            for s in sub_pool
            for t in targets
        ]
        return {
            "subject_medians": sub_meds,
            "equal_subject": float(fmean(sub_meds.values())),
            "balanced_day_mean": float(fmean(all_diffs)),
            "subject_wins": int(sum(v < 0 for v in sub_meds.values())),
            "day_wins": int(sum(v < 0 for v in all_diffs)),
            "n_subjects": len(sub_pool),
            "n_days": len(all_diffs),
            "all_subjects_negative": bool(max(sub_meds.values()) < 0),
        }

    contrasts: dict[str, dict] = {}
    pool_no_msc08 = [s for s in subjects if s != "sub-MSC08"]
    for cand, ref in pairs:
        ckey = f"{cand}__vs__{ref}"
        contrasts[ckey] = {}
        for m in metrics:
            full = _eval_pool(cand, ref, subjects, m)
            no8 = _eval_pool(cand, ref, pool_no_msc08, m)
            loso = {}
            for drop in subjects:
                sub_pool = [s for s in subjects if s != drop]
                loso[drop] = _eval_pool(cand, ref, sub_pool, m)["equal_subject"]
            contrasts[ckey][m] = {
                **full,
                "loso": loso,
                "loso_range": [float(min(loso.values())), float(max(loso.values()))],
                "loso_all_negative": bool(max(loso.values()) < 0),
                "drop_sub-MSC08": no8,
            }

    # Calibration & boundary-hit audit
    cal_audit: dict[str, dict] = {}
    subj_base_fd = {
        s: float(fmean([scan_meta[f"{s}_{ses}"]["qc"]["fd_mean_mm"] for ses in baselines]))
        for s in subjects
    }
    subj_base_tsnr = {
        s: float(fmean([scan_meta[f"{s}_{ses}"]["qc"]["tsnr_median"] for ses in baselines]))
        for s in subjects
    }
    for base in ("local", "corr_own"):
        gam_1p6 = [float(calibrations[s][base]["dir_spec_mle"]["gamma"]) for s in subjects]
        hit_1p6 = [s for s in subjects if calibrations[s][base]["dir_spec_mle"]["hit_gamma_upper"]]
        gam_wide = [float(calibrations[s][base]["dir_spec_wide_mle"]["gamma"]) for s in subjects]
        sc_wide_mle = [float(calibrations[s][base]["dir_spec_wide_mle"]["scale"]) for s in subjects]
        sc_wide_cov90 = [float(calibrations[s][base]["dir_spec_wide_cov90"]["scale"]) for s in subjects]
        hit_3p0 = [s for s in subjects if calibrations[s][base]["dir_spec_wide_mle"]["hit_gamma_upper"]]
        nu_vals = [float(calibrations[s][base]["student_t_mle"]["nu"]) for s in subjects]
        fd_arr = np.array([subj_base_fd[s] for s in subjects], dtype=float)
        tsnr_arr = np.array([subj_base_tsnr[s] for s in subjects], dtype=float)
        cal_audit[base] = {
            "dir_spec_gamma_mean": float(fmean(gam_1p6)),
            "dir_spec_gamma_hit_1p6_count": len(hit_1p6),
            "dir_spec_gamma_hit_1p6_subjects": hit_1p6,
            "dir_spec_wide_gamma_by_subject": {s: float(calibrations[s][base]["dir_spec_wide_mle"]["gamma"]) for s in subjects},
            "dir_spec_wide_gamma_mean": float(fmean(gam_wide)),
            "dir_spec_wide_scale_mle_mean": float(fmean(sc_wide_mle)),
            "dir_spec_wide_scale_cov90_mean": float(fmean(sc_wide_cov90)),
            "dir_spec_wide_gamma_hit_3p0_count": len(hit_3p0),
            "dir_spec_wide_gamma_hit_3p0_subjects": hit_3p0,
            "student_t_nu_by_subject": {s: float(calibrations[s][base]["student_t_mle"]["nu"]) for s in subjects},
            "student_t_nu_mean": float(fmean(nu_vals)),
            "corr_fd_vs_nu_mle": _spearman_pearson(fd_arr, np.array(nu_vals, dtype=float)),
            "corr_fd_vs_gamma_wide": _spearman_pearson(fd_arr, np.array(gam_wide, dtype=float)),
            "corr_tsnr_vs_gamma_wide": _spearman_pearson(tsnr_arr, np.array(gam_wide, dtype=float)),
        }

    # QC-0 Scan QC summary per subject
    qc_scan_summary: dict[str, dict] = {}
    qc_keys = ("fd_mean_mm", "fd_frac_gt_0p2", "fd_frac_gt_0p5", "std_dvars_mean", "tsnr_median", "global_corr_mean", "parcel_ar1_mean")
    for s in subjects:
        b_qcs = [scan_meta[f"{s}_{ses}"]["qc"] for ses in baselines]
        t_qcs = [scan_meta[f"{s}_{ses}"]["qc"] for ses in targets]
        a_qcs = b_qcs + t_qcs
        qc_scan_summary[s] = {}
        for qk in qc_keys:
            b_vals = [q[qk] for q in b_qcs if q[qk] is not None]
            t_vals = [q[qk] for q in t_qcs if q[qk] is not None]
            a_vals = [q[qk] for q in a_qcs if q[qk] is not None]
            qc_scan_summary[s][qk] = {
                "baseline_mean": float(fmean(b_vals)) if b_vals else None,
                "target_mean": float(fmean(t_vals)) if t_vals else None,
                "all_mean": float(fmean(a_vals)) if a_vals else None,
            }

    # QC-1: Low-motion window stratification across 336 windows
    qc1_strata: dict[str, dict] = {}
    for stratum in ("all_windows", "clean_fd_max_le_0p5", "strict_clean"):
        win_indices: list[tuple[dict, int]] = []
        per_subj_counts = {s: 0 for s in subjects}
        for d in days:
            wqc = scan_meta[f"{d['subject']}_{d['session']}"]["qc"]["window_qc"]
            for w_idx in range(len(h1.ORIGINS)):
                fd_max = wqc["win_fd_max_mm"][w_idx]
                fd_mean = wqc["win_fd_mean_mm"][w_idx]
                hor_max = wqc["horizon_fd_max_mm"][w_idx]
                keep = (
                    True
                    if stratum == "all_windows"
                    else (fd_max <= 0.5 if stratum == "clean_fd_max_le_0p5" else (fd_mean <= 0.2 and hor_max <= 0.5))
                )
                if keep:
                    win_indices.append((d, w_idx))
                    per_subj_counts[d["subject"]] += 1
        st_res: dict[str, dict] = {"n_windows": len(win_indices), "per_subject_windows": per_subj_counts, "contrasts": {}}
        qc1_pairs = []
        for fam in KEY_QC_FAMILIES:
            qc1_pairs.append((f"corr_own__{fam}", f"corr_swap__{fam}"))
            qc1_pairs.append((f"corr_own__{fam}", f"local__{fam}"))
            if fam != "gauss_raw":
                qc1_pairs.append((f"corr_own__{fam}", "corr_own__gauss_raw"))
        for cand, ref in qc1_pairs:
            ckey = f"{cand}__vs__{ref}"
            diffs = [d["origin_metrics"][cand]["joint_nll"][w_idx] - d["origin_metrics"][ref]["joint_nll"][w_idx] for d, w_idx in win_indices]
            cand_cov = [d["origin_metrics"][cand]["coverage_90"][w_idx] for d, w_idx in win_indices]
            subj_means = {}
            for s in subjects:
                sd_vals = [d["origin_metrics"][cand]["joint_nll"][w_idx] - d["origin_metrics"][ref]["joint_nll"][w_idx] for d, w_idx in win_indices if d["subject"] == s]
                if sd_vals:
                    subj_means[s] = float(fmean(sd_vals))
            st_res["contrasts"][ckey] = {
                "pooled_joint_nll_diff_mean": float(fmean(diffs)) if diffs else None,
                "pooled_joint_nll_diff_median": float(median(diffs)) if diffs else None,
                "pooled_win_rate_lt0": float(fmean([v < 0 for v in diffs])) if diffs else None,
                "equal_subject_mean": float(fmean(subj_means.values())) if subj_means else None,
                "n_active_subjects": len(subj_means),
                "cand_coverage_90_mean": float(fmean(cand_cov)) if cand_cov else None,
            }
        qc1_strata[stratum] = st_res

    # QC-3: Baseline QC-matched donor control
    match_feats = list(protocol["qc_design"]["qc3_donor_matching_features"])
    raw_feat_mat = np.array(
        [[qc_scan_summary[s][f]["baseline_mean"] if qc_scan_summary[s][f]["baseline_mean"] is not None else 0.0 for f in match_feats] for s in subjects],
        dtype=float,
    )
    feat_sd = np.maximum(raw_feat_mat.std(axis=0), 1e-12)
    z_feat = (raw_feat_mat - raw_feat_mat.mean(axis=0)) / feat_sd
    fd_idx = match_feats.index("fd_mean_mm")
    fd_nearest_donor: dict[str, str] = {}
    qc_nearest_donor: dict[str, str] = {}
    for i, s in enumerate(subjects):
        cands = [j for j in range(len(subjects)) if j != i]
        j_fd = min(cands, key=lambda j: abs(raw_feat_mat[j, fd_idx] - raw_feat_mat[i, fd_idx]))
        j_qc = min(cands, key=lambda j: float(np.linalg.norm(z_feat[j] - z_feat[i])))
        fd_nearest_donor[s] = subjects[j_fd]
        qc_nearest_donor[s] = subjects[j_qc]

    qc3_controls: dict[str, dict] = {}
    for fam in ("gauss_raw", "student_t_cov90", "dir_spec_cov90", "dir_spec_wide_cov90", "frozen_dir_spec_cov90"):
        qc3_controls[fam] = {}
        for mode, map_fn in (
            ("corr_swap_fd_nearest", fd_nearest_donor),
            ("corr_swap_qc_nearest", qc_nearest_donor),
        ):
            sub_meds = {}
            all_diffs = []
            for s in subjects:
                don = map_fn[s]
                s_diffs = [
                    by_key[s, t]["scores"][f"corr_own__{fam}"]["joint_nll"]
                    - by_key[s, t]["scores"][f"corr_swap__{don}__{fam}"]["joint_nll"]
                    for t in targets
                ]
                sub_meds[s] = float(median(s_diffs))
                all_diffs.extend(s_diffs)
            sub_meds_no8 = {s: v for s, v in sub_meds.items() if s != "sub-MSC08"}
            qc3_controls[fam][f"corr_own_minus_{mode}"] = {
                "subject_medians": sub_meds,
                "equal_subject": float(fmean(sub_meds.values())),
                "balanced_day_mean": float(fmean(all_diffs)),
                "subject_wins": int(sum(v < 0 for v in sub_meds.values())),
                "day_wins": int(sum(v < 0 for v in all_diffs)),
                "drop_sub-MSC08_equal_subject": float(fmean(sub_meds_no8.values())),
            }

    # QC-4: Confound correlation, OLS residualized intercept, session-order drift
    qc4_rows = []
    for d in days:
        q = scan_meta[f"{d['subject']}_{d['session']}"]["qc"]
        s_idx = targets.index(d["session"])
        qc4_rows.append((d, q, float(s_idx)))
    fd_vec = np.array([q["fd_mean_mm"] for _, q, _ in qc4_rows], dtype=float)
    sdv_vec = np.array([q["std_dvars_mean"] if q["std_dvars_mean"] is not None else np.nan for _, q, _ in qc4_rows], dtype=float)
    if np.isnan(sdv_vec).any():
        sdv_vec = np.where(np.isnan(sdv_vec), np.nanmean(sdv_vec) if np.isfinite(sdv_vec).any() else 1.0, sdv_vec)
    tsnr_vec = np.array([q["tsnr_median"] for _, q, _ in qc4_rows], dtype=float)
    ses_vec = np.array([si for _, _, si in qc4_rows], dtype=float)

    qc4_contrasts: dict[str, dict] = {}
    qc4_pairs = [
        ("corr_own__gauss_raw", "corr_swap__gauss_raw"),
        ("corr_own__dir_spec_cov90", "corr_swap__dir_spec_cov90"),
        ("corr_own__dir_spec_wide_cov90", "corr_swap__dir_spec_wide_cov90"),
        ("corr_own__student_t_cov90", "corr_swap__student_t_cov90"),
        ("corr_own__frozen_dir_spec_cov90", "corr_swap__frozen_dir_spec_cov90"),
        ("corr_own__dir_spec_cov90", "corr_own__gauss_raw"),
        ("corr_own__dir_spec_wide_cov90", "corr_own__gauss_raw"),
        ("corr_own__student_t_cov90", "corr_own__gauss_raw"),
    ]
    for cand, ref in qc4_pairs:
        ckey = f"{cand}__vs__{ref}"
        y = np.array([d["scores"][cand]["joint_nll"] - d["scores"][ref]["joint_nll"] for d, _, _ in qc4_rows], dtype=float)
        drift_by_ses = {
            ses: float(fmean([by_key[s, ses]["scores"][cand]["joint_nll"] - by_key[s, ses]["scores"][ref]["joint_nll"] for s in subjects]))
            for ses in targets
        }
        qc4_contrasts[ckey] = {
            "raw_mean": float(np.mean(y)),
            "corr_fd_mean_mm": _spearman_pearson(fd_vec, y),
            "corr_std_dvars_mean": _spearman_pearson(sdv_vec, y),
            "corr_tsnr_median": _spearman_pearson(tsnr_vec, y),
            "corr_session_idx": _spearman_pearson(ses_vec, y),
            "ols_adjusted": _ols_confound_fit(y, [fd_vec, sdv_vec, tsnr_vec, ses_vec]),
            "session_drift_means": drift_by_ses,
        }

    return {
        "summary_arms": summary_arms,
        "contrasts": contrasts,
        "calibration_audit": cal_audit,
        "qc_audit": {
            "scan_qc_summary": qc_scan_summary,
            "qc1_low_motion_strata": qc1_strata,
            "qc3_donor_matching": {
                "fd_nearest_donor": fd_nearest_donor,
                "qc_nearest_donor": qc_nearest_donor,
                "contrasts": qc3_controls,
            },
            "qc4_confound_regression_and_drift": qc4_contrasts,
        },
    }


def _evaluate_rep(protocol: dict, load_scan) -> dict:
    subjects = list(protocol["subjects"])
    baselines = list(protocol["baseline_sessions"])
    targets = list(protocol["target_sessions"])
    bounds = protocol["dist_arms"]["calibration_bounds"]
    frozen = protocol["dist_arms"]["frozen_from_msc01_02"]
    recent_pairs = int(bounds["hetero_recent_pairs"])
    seed = int(protocol["design"]["seed"])
    draw_pairs = int(protocol["design"]["draw_pairs"])

    scan_meta: dict[str, dict] = {}
    pairs_by_sub: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cal_by_sub: dict[str, dict] = {}

    for s in subjects:
        ctxs, trus = [], []
        for ses in baselines:
            ex, meta = load_scan((s, ses))
            scan_meta[f"{s}_{ses}"] = meta
            _require(bool(ex.get("scorable")), f"unscorable baseline scan {s} {ses}: {ex.get('reason')}")
            c_blk, t_blk = cov_r._extract_baseline_blocks(ex["matrix"])
            ctxs.append(c_blk)
            trus.append(t_blk)
        ctx_arr, tru_arr = np.stack(ctxs), np.stack(trus)
        pairs_by_sub[s] = cov_r._pairs_from_ctx_blocks(ctx_arr)
        cal_by_sub[s] = fit_dist_rep_calibration(ctx_arr, tru_arr, bounds, frozen, recent_pairs=recent_pairs)

    days: list[dict] = []
    day_idx = 0
    for s in subjects:
        donors = {d: pairs_by_sub[d] for d in subjects if d != s}
        for ses in targets:
            ex, meta = load_scan((s, ses))
            scan_meta[f"{s}_{ses}"] = meta
            _require(bool(ex.get("scorable")), f"unscorable target scan {s} {ses}: {ex.get('reason')}")
            scored = score_target_day_dist_rep(
                ex["matrix"],
                s,
                ses,
                day_idx,
                pairs_by_sub[s],
                donors,
                cal_by_sub[s],
                bounds,
                seed,
                draw_pairs,
                recent_pairs=recent_pairs,
            )
            days.append(scored)
            day_idx += 1

    max_dense = {
        k: float(max((d["dense_audit_max_abs_diff"][k] for d in days), default=0.0))
        for k in ("gauss", "dir_spec_wide", "student_t")
    }
    return {
        "scan_meta": scan_meta,
        "eligible_subjects": subjects,
        "calibration": cal_by_sub,
        "days": days,
        "max_dense_error": max_dense,
        "summary": summarize_dist_rep_and_qc(days, scan_meta, cal_by_sub, protocol),
    }


def _load_inputs(pin: str) -> tuple[dict, dict, dict]:
    lock_raw = LOCK.read_bytes()
    _require(sha256(lock_raw).hexdigest() == pin, "wrong execution lock")
    lock = json.loads(lock_raw)
    for path_rel, expected in lock["sha256"].items():
        _require(sha256((ROOT / path_rel).read_bytes()).hexdigest() == expected, f"pin changed: {path_rel}")
    runtime = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        nibabel=nib.__version__,
        architecture=platform.machine(),
    )
    _require(runtime == lock["runtime"], f"runtime changed: {runtime} != {lock['runtime']}")
    proto = json.loads(PROTOCOL.read_bytes())
    objects = proto["source"]["objects"]
    _require(len(objects) == 140 and sum(o["bytes"] for o in objects) == int(lock["total_bytes"]), "object manifest mismatch")
    scans = {}
    for o in objects:
        parts = o["key"].split("/")
        key = (parts[2], parts[3])
        kind = "dtseries" if o["key"].endswith(".dtseries.nii") else "confounds"
        scans.setdefault(key, {})[kind] = o
    _require(len(scans) == 70 and all(len(v) == 2 for v in scans.values()), "scan pairing mismatch")
    return proto, scans, lock


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", metavar="LOCK_SHA256")
    mode.add_argument("--execute-once", metavar="LOCK_SHA256")
    args = parser.parse_args()
    pin = args.preflight or args.execute_once
    proto, scans, lock = _load_inputs(pin)

    if args.preflight:
        rng = np.random.default_rng(20261214)

        def sim_load(key):
            s, ses = key
            mat = 1000.0 + rng.normal(scale=10.0, size=(814, 100))
            fd = rng.gamma(1.5, 0.12, size=818)
            sdv = 1.0 + rng.normal(scale=0.15, size=818)
            cf = {
                "nss": np.array([i < 4 for i in range(818)], dtype=bool),
                "fd": fd,
                "n": 818,
                "columns": {
                    "framewise_displacement": fd,
                    "std_dvars": sdv,
                    "global_signal": rng.normal(size=818),
                    "csf": rng.normal(size=818),
                    "white_matter": rng.normal(size=818),
                    "rmsd": fd * 0.7,
                },
                "available_columns": list(QC_CONFOUND_COLS),
            }
            qc = compute_qc_from_matrix_and_confounds(mat, cf, 4)
            ex = {
                "scorable": True,
                "matrix": mat,
                "digest": sha256(mat.tobytes()).hexdigest(),
                "L": 814,
                "n_nss": 4,
                "n_raw_frames": 818,
                "fd_mean_mm": qc["fd_mean_mm"],
                "fd_frac_gt_0p5": qc["fd_frac_gt_0p5"],
                "fd_win_frac_gt_0p5": qc["fd_win_frac_gt_0p5"],
                "qc": qc,
            }
            meta = {k: v for k, v in ex.items() if k != "matrix"}
            return ex, meta

        sim = _evaluate_rep(proto, sim_load)
        print(
            json.dumps(
                {
                    "schema": "magi_hg.h1_cov_dist_rep.preflight.v1",
                    "lock_sha256": pin,
                    "days": len(sim["days"]),
                    "max_dense_error": sim["max_dense_error"],
                    "ready": True,
                },
                indent=2,
                allow_nan=False,
            ),
            flush=True,
        )
        return

    _require(not OUTPUT.exists() and not OUTPUT.is_symlink(), f"Output already exists: {OUTPUT.name}")
    pinned_digests = lock["matrix_sha256"]
    result = {
        "schema": "magi_hg.h1_cov_dist_rep.results.v1",
        "protocol_path": str(PROTOCOL.relative_to(ROOT)),
        "protocol_sha256": lock["sha256"][str(PROTOCOL.relative_to(ROOT))],
        "execution_lock_sha256": pin,
        "atlas_receipt": None,
        "receipts": [],
        "status": "aborted",
        "scored": False,
        "promotion": "none",
        "retrospective": True,
        "prospective_specificity": None,
    }
    bucket_host = proto["source"]["bucket_host"]
    with OUTPUT.open("x", encoding="utf-8") as out:
        try:
            with TemporaryDirectory(prefix="magi_h1_cov_dist_rep_atlas_", dir="/tmp") as atlas_dir:
                atlas_path = Path(atlas_dir) / "atlas.dlabel.nii"
                result["atlas_receipt"] = cov_r._fetch_atlas(proto["source"]["atlas"], atlas_path)
                labels = np.asarray(nib.load(atlas_path).get_fdata()[0], dtype=np.int32)
            _require(labels.shape == (64984,) and np.array_equal(np.unique(labels), np.arange(101)), "atlas labels mismatch")

            def load_scan(key):
                objs = scans[key]
                m_key = f"{key[0]}_{key[1]}"
                with TemporaryDirectory(prefix="magi_h1_cov_dist_rep_scan_", dir="/tmp") as folder:
                    tmp = Path(folder)
                    conf = tmp / "confounds.tsv"
                    img = tmp / "rest.dtseries.nii"
                    cov_r._fetch_object(bucket_host, objs["confounds"], conf, result["receipts"])
                    cov_r._fetch_object(bucket_host, objs["dtseries"], img, result["receipts"])
                    ex = extract_scan_with_qc(img, conf.read_bytes(), labels, min_len=int(proto["design"]["min_renumbered_len"]))
                _require(bool(ex.get("scorable")), f"unscorable scan {m_key}: {ex.get('reason')}")
                _require(ex["digest"] == pinned_digests[m_key], f"matrix sha256 mismatch on {m_key}")
                meta = {k: v for k, v in ex.items() if k != "matrix"}
                print(f"[H1-Cov-Dist-Rep] completed {key[0]} {key[1]} L={ex['L']} fd_mean={ex['qc']['fd_mean_mm']:.4f}", flush=True)
                return ex, meta

            measured = _evaluate_rep(proto, load_scan)
            json.dumps(measured, allow_nan=False)
            result.update(measured, status="complete")
        except BaseException as err:
            result["failure"] = f"{type(err).__name__}: {err}"
            raise
        finally:
            result["body_bytes"] = sum(r["body_bytes"] for r in result["receipts"])
            json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n")


if __name__ == "__main__":
    main()