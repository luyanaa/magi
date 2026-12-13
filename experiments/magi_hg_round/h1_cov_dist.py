"""H1-Cov-Dist: Option A causal calibration vs heavy-tailed / heteroscedastic / directional-spectral comparison on MSC01/02."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import fmean, median
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import gammaln, ndtr
from scipy.stats import t as student_t_dist

from . import h0_l_r2c as extraction
from . import h1_cov_r as cov_r
from . import h1_cov_s as cov_s
from . import h1_multivariate as h1

ROOT = Path(__file__).resolve().parents[2]
DATA = h1.ROOT
PROTOCOL = DATA / "h1_cov_dist_v1_protocol.json"
LOCK = DATA / "h1_cov_dist_v1_execution_lock.json"
OUTPUT = DATA / "h1_cov_dist_v1_results.json"

FAMILIES = (
    "gauss_raw",
    "gauss_cal_q90",
    "student_t_mle",
    "student_t_cov90",
    "hetero_local",
    "dir_spec_mle",
    "dir_spec_cov90",
)
BASE_COVS = ("local", "corr_own", "corr_swap")
Z90 = 1.6448536269514722


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _pinned(path: Path, expected_sha256: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"Pinned digest mismatch: {path.name}")
    return raw


def _absolute_student_t(mean: np.ndarray, variance: np.ndarray, nu: float) -> np.ndarray:
    """Exact E[|mu + sigma * T|] for p=1.0 Variogram under non-zero-mean Student-t(df=nu)."""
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
    cdf = student_t_dist.cdf(z, df=nu)
    return term_scale + mean * (2.0 * cdf - 1.0)


def spectral_cov(q: np.ndarray, gamma: float, scale: float) -> np.ndarray:
    """Transform SPD covariance Q = U diag(lam) U^T to U diag(scale * lam^gamma) U^T."""
    q_sym = 0.5 * (q + q.T)
    vals, vecs = np.linalg.eigh(q_sym)
    vals = np.maximum(vals, 1e-12)
    trans = float(scale) * np.power(vals, float(gamma))
    out = (vecs * trans[None, :]) @ vecs.T
    return 0.5 * (out + out.T)


def causal_hetero_feature(z: np.ndarray, recent_pairs: int = 6) -> float:
    """Causal trailing short-vs-context innovation variance log-ratio inside [t-27, t)."""
    d = h1._diagonal(z)
    res = z[1:] - z[:-1] * d
    v_ctx = float(np.mean(np.square(res)))
    v_rec = float(np.mean(np.square(res[-int(recent_pairs) :])))
    return float(np.log((v_rec + 1e-6) / (v_ctx + 1e-6)))


def _path_innovations_and_nll_gauss(truth: np.ndarray, mean: np.ndarray, d: np.ndarray, q: np.ndarray) -> float:
    error = truth - mean
    innovations = error.copy()
    innovations[1:] -= d * error[:-1]
    chol = np.linalg.cholesky(0.5 * (q + q.T))
    white = np.linalg.solve(chol, innovations.T)
    return float(0.5 * (np.log(2.0 * np.pi) + np.mean(white * white)) + np.mean(np.log(np.diag(chol))))


def _path_nll_student_t(truth: np.ndarray, mean: np.ndarray, d: np.ndarray, q_base: np.ndarray, nu: float, scale: float) -> float:
    error = truth - mean
    innovations = error.copy()
    innovations[1:] -= d * error[:-1]
    dim = float(error.size)
    chol_base = np.linalg.cholesky(0.5 * (q_base + q_base.T))
    white_base = np.linalg.solve(chol_base, innovations.T)
    q_form = float(np.sum(white_base * white_base) / scale)
    half_logdet = error.shape[0] * (float(np.sum(np.log(np.diag(chol_base)))) + 0.5 * q_base.shape[0] * np.log(scale))
    nll_total = (
        gammaln(0.5 * nu)
        - gammaln(0.5 * (nu + dim))
        + 0.5 * dim * np.log(nu * np.pi)
        + half_logdet
        + 0.5 * (nu + dim) * np.log1p(q_form / nu)
    )
    return float(nll_total / dim)


def _dense_path_nll_student_t(truth: np.ndarray, mean: np.ndarray, d: np.ndarray, q: np.ndarray, nu: float | None) -> float:
    """Exact dense 400x400 Cholesky NLL check (Gaussian if nu is None, else Student-t) for audit."""
    h_len, p_len = truth.shape
    dim = float(h_len * p_len)
    powers = d ** np.arange(h_len + 1)[:, None]
    error = (truth - mean).ravel()
    prop = np.zeros((h_len * p_len, h_len * p_len), dtype=float)
    for i in range(h_len):
        for j in range(i + 1):
            prop[p_len * i : p_len * (i + 1), p_len * j : p_len * (j + 1)] = np.diag(powers[i - j])
    cov = prop @ np.kron(np.eye(h_len), 0.5 * (q + q.T)) @ prop.T
    cov = 0.5 * (cov + cov.T)
    chol = np.linalg.cholesky(cov)
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
    q_form = float(error @ np.linalg.solve(cov, error))
    if nu is None:
        return float(0.5 * (np.log(2.0 * np.pi) + (logdet + q_form) / dim))
    nll_total = (
        gammaln(0.5 * nu)
        - gammaln(0.5 * (nu + dim))
        + 0.5 * dim * np.log(nu * np.pi)
        + 0.5 * logdet
        + 0.5 * (nu + dim) * np.log1p(q_form / nu)
    )
    return float(nll_total / dim)


def path_scores_student_t(
    truth: np.ndarray,
    mean: np.ndarray,
    d: np.ndarray,
    q_base: np.ndarray,
    nu: float,
    scale: float,
    normals: np.ndarray,
    chi_draws: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    """All 6 path scores under multivariate Student-t_nu(mean, scale * Sigma_base)."""
    error = truth - mean
    h_len, p_len = truth.shape
    nll = _path_nll_student_t(truth, mean, d, q_base, nu, scale)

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
    space = _absolute_student_t(
        mean[:, i] - mean[:, j], scale * (cov[:, i, i] + cov[:, j, j] - 2.0 * cov[:, i, j]), nu
    )
    u, v = np.triu_indices(h_len, 1)
    var_base = cov.diagonal(axis1=1, axis2=2)
    lag_cov = var_base[u] * d ** (v - u)[:, None]
    time = _absolute_student_t(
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


def fit_dist_calibration_from_baseline(
    ctx_blocks: np.ndarray, tru_blocks: np.ndarray, bounds: dict, recent_pairs: int = 6
) -> dict[str, dict]:
    """Strictly causal leave-one-baseline-day-out CV inside receiver ses-func01..04."""
    alpha_lo, alpha_hi = [float(v) for v in bounds["alpha_q90"]]
    nu_lo, nu_hi = [float(v) for v in bounds["nu_bounds"]]
    s_lo, s_hi = [float(v) for v in bounds["scale_bounds"]]
    g_lo, g_hi = [float(v) for v in bounds["gamma_bounds"]]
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
            rho = causal_hetero_feature(z, recent_pairs=recent_pairs)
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
                rot_innov = innov @ vecs  # (H, P)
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
                        "rot_innov": rot_innov,
                        "rot_err": err @ vecs,
                    }
                )

    calibrated: dict[str, dict] = {}
    dim = float(h1.H * h1.PLAN["parcels"])
    for arm in ("local", "corr_own"):
        recs = cache[arm]
        # 1. gauss_cal_q90
        abs_z = np.concatenate([(np.abs(r["err"]) / np.sqrt(r["var"])).ravel() for r in recs])
        alpha_q90 = float(np.clip((np.quantile(abs_z, 0.90) / Z90) ** 2, alpha_lo, alpha_hi))

        # 2. student_t_mle over (log(nu - 2.1), log_scale)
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

        # 3. student_t_cov90 (fix nu = nu_mle, match 90% baseline coverage)
        t_crit = float(student_t_dist.ppf(0.95, df=nu_mle))
        scale_t_cov90 = float(np.clip((np.quantile(abs_z, 0.90) / t_crit) ** 2, s_lo, s_hi))

        # 4. hetero_local: s_t = clip(exp(a0 + a1 * rho_t), s_lo, s_hi)
        c_gauss = 0.5 * np.log(2.0 * np.pi)

        def _het_obj(theta: np.ndarray) -> float:
            a0, a1 = float(theta[0]), float(theta[1])
            tot = 0.0
            for r in recs:
                st = float(np.clip(np.exp(a0 + a1 * r["rho"]), s_lo, s_hi))
                tot += c_gauss + (0.5 * (r["q_form"] / st) + r["half_logdet"] + 0.5 * dim * np.log(st)) / dim
            return tot / float(len(recs))

        res_het = minimize(_het_obj, x0=np.array([0.0, 0.2]), bounds=[(a0_lo, a0_hi), (a1_lo, a1_hi)], method="L-BFGS-B")
        het_a0, het_a1 = float(res_het.x[0]), float(res_het.x[1])

        # 5. dir_spec_mle: U diag(c * lam^gamma) U^T via fast orthogonal innovation rotation
        def _spec_obj(theta: np.ndarray) -> float:
            gam, sc = float(theta[0]), float(theta[1])
            tot = 0.0
            for r in recs:
                lam_g = sc * np.power(r["eig_vals"], gam)
                inv_lam = 1.0 / lam_g
                q_f = float(np.sum((r["rot_innov"] ** 2) * inv_lam[None, :]))
                ld = float(h1.H * 0.5 * np.sum(np.log(lam_g)))
                tot += c_gauss + (0.5 * q_f + ld) / dim
            return tot / float(len(recs))

        res_spec = minimize(_spec_obj, x0=np.array([1.0, 1.0]), bounds=[(g_lo, g_hi), (s_lo, s_hi)], method="L-BFGS-B")
        spec_gamma = float(res_spec.x[0])
        spec_c_mle = float(res_spec.x[1])

        # 6. dir_spec_cov90: fix gamma = spec_gamma, calibrate scale_90 for marginal 90% coverage
        abs_z_spec = []
        for r in recs:
            lam_g = np.power(r["eig_vals"], spec_gamma)
            # Diag of rotated cov_h = U diag(lam^gamma) U^T -> Var_diag_step = (U^2) @ lam^gamma
            u_sq = np.square(r["eig_vecs"])
            q_diag = u_sq @ lam_g
            d2 = np.square(r["d"])
            v_mat = np.empty((h1.H, q_diag.shape[0]), dtype=float)
            v_mat[0] = q_diag
            for s_idx in range(1, h1.H):
                v_mat[s_idx] = q_diag + d2 * v_mat[s_idx - 1]
            abs_z_spec.append((np.abs(r["err"]) / np.sqrt(v_mat)).ravel())
        spec_c_cov90 = float(np.clip((np.quantile(np.concatenate(abs_z_spec), 0.90) / Z90) ** 2, s_lo, s_hi))

        calibrated[arm] = {
            "gauss_cal_q90": {"alpha_q90": alpha_q90},
            "student_t_mle": {"nu": nu_mle, "scale": scale_t_mle},
            "student_t_cov90": {"nu": nu_mle, "scale": scale_t_cov90},
            "hetero_local": {"a0": het_a0, "a1": het_a1},
            "dir_spec_mle": {"gamma": spec_gamma, "scale": spec_c_mle},
            "dir_spec_cov90": {"gamma": spec_gamma, "scale": spec_c_cov90},
        }
    return calibrated


def score_target_day_dist(
    day: np.ndarray,
    subject: str,
    target_session: str,
    day_index: int,
    own_pairs: tuple[np.ndarray, np.ndarray],
    other_pairs: tuple[np.ndarray, np.ndarray],
    cal: dict[str, dict],
    bounds: dict,
    seed: int,
    draw_pairs: int,
    recent_pairs: int = 6,
) -> dict:
    """Score all 3 base covs x 7 distributional/calibration families cleanly on one target day."""
    s_lo, s_hi = [float(v) for v in bounds["scale_bounds"]]
    arm_names = [f"{base}__{fam}" for base in BASE_COVS for fam in FAMILIES]
    win_scores: dict[str, list[dict[str, float]]] = {a: [] for a in arm_names}
    gaps: dict[str, np.ndarray] = {}
    dense_audit: dict[str, list[float]] = {"gauss": [], "student_t": []}

    for t in h1.ORIGINS:
        z, center, sd = h1._context(day, t)
        truth = (day[t : t + h1.H] - center) / sd
        _require(truth.shape == (h1.H, h1.PLAN["parcels"]) and np.isfinite(truth).all(), "invalid target truth")
        mean, d, base_own = h1.covariance_forecasts(z, own_pairs)
        c1, c2_own = base_own["C1"], base_own["C2"]
        c2_swap = h1._regularize(other_pairs[1] - other_pairs[0] * h1._diagonal(z))[1]
        base_mats = {
            "local": c1,
            "corr_own": 0.5 * (c1 + cov_s._project(c2_own, c1)),
            "corr_swap": 0.5 * (c1 + cov_s._project(c2_swap, c1)),
        }
        rho = causal_hetero_feature(z, recent_pairs=recent_pairs)
        rng = np.random.default_rng([seed, day_index, t])
        normals = rng.standard_normal((2, draw_pairs, h1.H, len(d)))

        for base in BASE_COVS:
            q_base = base_mats[base]
            # Symmetric receiver calibration: corr_swap uses corr_own's fitted params
            par = cal["local" if base == "local" else "corr_own"]

            # 1. gauss_raw
            sc, gp = h1.path_scores(truth, mean, d, q_base, normals)
            win_scores[f"{base}__gauss_raw"].append(sc)
            gaps[f"{base}__gauss_raw"] = gaps.get(f"{base}__gauss_raw", 0.0) + gp
            if base == "corr_own" and len(dense_audit["gauss"]) < 2:
                dn = _dense_path_nll_student_t(truth, mean, d, q_base, nu=None)
                dense_audit["gauss"].append(abs(dn - sc["joint_nll"]))

            # 2. gauss_cal_q90
            sc, gp = h1.path_scores(truth, mean, d, par["gauss_cal_q90"]["alpha_q90"] * q_base, normals)
            win_scores[f"{base}__gauss_cal_q90"].append(sc)
            gaps[f"{base}__gauss_cal_q90"] = gaps.get(f"{base}__gauss_cal_q90", 0.0) + gp

            # 3. student_t_mle & 4. student_t_cov90 (shared chi-square seed offset for parity)
            for fam_key in ("student_t_mle", "student_t_cov90"):
                nu_val = par[fam_key]["nu"]
                sc_val = par[fam_key]["scale"]
                rng_chi = np.random.default_rng([seed + 17, day_index, t])
                chi_draws = rng_chi.chisquare(df=nu_val, size=(2, draw_pairs)) / nu_val
                sc_t, gp_t = path_scores_student_t(truth, mean, d, q_base, nu_val, sc_val, normals, chi_draws)
                win_scores[f"{base}__{fam_key}"].append(sc_t)
                gaps[f"{base}__{fam_key}"] = gaps.get(f"{base}__{fam_key}", 0.0) + gp_t
                if base == "corr_own" and fam_key == "student_t_mle" and len(dense_audit["student_t"]) < 2:
                    dn_t = _dense_path_nll_student_t(truth, mean, d, sc_val * q_base, nu=nu_val)
                    dense_audit["student_t"].append(abs(dn_t - sc_t["joint_nll"]))

            # 5. hetero_local
            het_s = float(np.clip(np.exp(par["hetero_local"]["a0"] + par["hetero_local"]["a1"] * rho), s_lo, s_hi))
            sc_h, gp_h = h1.path_scores(truth, mean, d, het_s * q_base, normals)
            win_scores[f"{base}__hetero_local"].append(sc_h)
            gaps[f"{base}__hetero_local"] = gaps.get(f"{base}__hetero_local", 0.0) + gp_h

            # 6. dir_spec_mle & 7. dir_spec_cov90
            for fam_key in ("dir_spec_mle", "dir_spec_cov90"):
                q_spec = spectral_cov(q_base, par[fam_key]["gamma"], par[fam_key]["scale"])
                sc_s, gp_s = h1.path_scores(truth, mean, d, q_spec, normals)
                win_scores[f"{base}__{fam_key}"].append(sc_s)
                gaps[f"{base}__{fam_key}"] = gaps.get(f"{base}__{fam_key}", 0.0) + gp_s

    n_w = float(len(h1.ORIGINS))
    arms_out = {}
    for a_name in arm_names:
        m_list = win_scores[a_name]
        arms_out[a_name] = {m: fmean([w[m] for w in m_list]) for m in m_list[0]}
        arms_out[a_name]["covariance_rmse"] = float(np.sqrt(np.mean(np.square(gaps[a_name] / n_w))))
    return {
        "subject": subject,
        "session": target_session,
        "arms": arms_out,
        "dense_audit_max_abs_diff": {
            "gauss": max(dense_audit["gauss"], default=0.0),
            "student_t": max(dense_audit["student_t"], default=0.0),
        },
    }


def _aggregate(day_rows: list[dict], protocol: dict) -> dict:
    metrics = list(protocol["metrics"])
    subjects = list(protocol["subjects"])
    arm_names = [f"{b}__{f}" for b in BASE_COVS for f in FAMILIES]

    # Per-subject medians across target days 05..10 + equal-weight mean across MSC01/02
    summary_arms: dict[str, dict] = {}
    for arm in arm_names:
        summary_arms[arm] = {}
        for m in metrics:
            subj_meds = {
                s: float(median([r["arms"][arm][m] for r in day_rows if r["subject"] == s])) for s in subjects
            }
            summary_arms[arm][m] = {
                "subject_medians": subj_meds,
                "equal_weight_mean": float(fmean(subj_meds.values())),
            }

    contrasts: dict[str, dict] = {}
    pairs = []
    for fam in FAMILIES:
        pairs.append((f"corr_own__{fam}", f"corr_swap__{fam}"))
        pairs.append((f"corr_own__{fam}", f"local__{fam}"))
        if fam != "gauss_raw":
            pairs.append((f"corr_own__{fam}", "corr_own__gauss_raw"))
            pairs.append((f"local__{fam}", "local__gauss_raw"))
    for cand, ref in pairs:
        ckey = f"{cand}__vs__{ref}"
        contrasts[ckey] = {}
        for m in metrics:
            subj_meds = {}
            for s in subjects:
                diffs = [r["arms"][cand][m] - r["arms"][ref][m] for r in day_rows if r["subject"] == s]
                subj_meds[s] = float(median(diffs))
            contrasts[ckey][m] = {
                "subject_medians": subj_meds,
                "equal_weight_mean": float(fmean(subj_meds.values())),
            }
    return {"summary_arms": summary_arms, "contrasts": contrasts}


def run_preflight(lock_sha: str) -> dict:
    protocol = json.loads(PROTOCOL.read_bytes())
    lock_raw = LOCK.read_bytes()
    if sha256(lock_raw).hexdigest() != lock_sha:
        raise ValueError("Lock SHA-256 mismatch")
    lock = json.loads(lock_raw)
    _require(lock["protocol_sha256"] == sha256(PROTOCOL.read_bytes()).hexdigest(), "protocol hash mismatch in lock")
    _require(lock["runner_sha256"] == sha256(Path(__file__).read_bytes()).hexdigest(), "runner hash mismatch in lock")
    _require(lock["auditor_sha256"] == sha256((Path(__file__).parent / "h1_cov_dist_audit.py").read_bytes()).hexdigest(), "auditor hash mismatch in lock")
    for pinfo in protocol["parents"].values():
        _pinned(ROOT / pinfo["path"], pinfo["sha256"])
    _require(protocol["source"]["object_count"] == 40, "expected 40 MSC01/02 objects")
    _require(protocol["source"]["total_bytes"] == 3085721295, "expected 3085721295 bytes")
    return {
        "schema": "magi_hg.h1_cov_dist.preflight.v1",
        "lock_sha256": lock_sha,
        "protocol_sha256": lock["protocol_sha256"],
        "objects": protocol["source"]["object_count"],
        "total_bytes": protocol["source"]["total_bytes"],
        "ready": True,
    }


def execute_once(lock_sha: str) -> None:
    if OUTPUT.exists() or OUTPUT.is_symlink():
        raise FileExistsError(f"Output already exists: {OUTPUT.name}")
    run_preflight(lock_sha)
    protocol = json.loads(PROTOCOL.read_bytes())
    lock = json.loads(LOCK.read_bytes())
    pinned_matrices = lock["matrix_sha256"]
    bounds = protocol["dist_arms"]["calibration_bounds"]
    recent_pairs = int(bounds["hetero_recent_pairs"])
    design = protocol["design"]

    by_key = {}
    for obj in protocol["source"]["objects"]:
        parts = obj["key"].split("/")
        subj, ses = parts[2], parts[3]
        kind = "confounds" if obj["key"].endswith(".tsv") else "dtseries"
        by_key.setdefault((subj, ses), {})[kind] = obj

    receipts: list[dict] = []
    matrices_audit: dict[str, dict] = {}
    subjects = list(protocol["subjects"])
    baseline_ses = list(protocol["baseline_sessions"])
    target_ses = list(protocol["target_sessions"])

    with TemporaryDirectory(prefix="h1_cov_dist_", dir="/tmp") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        atlas_path = tmp_dir / "atlas.dlabel.nii"
        atlas_receipt = cov_r._fetch_atlas(protocol["source"]["atlas"], atlas_path)
        labels = np.asarray(nib.load(atlas_path).get_fdata()[0], dtype=np.int32)
        _require(labels.shape == (64984,), f"atlas shape {labels.shape} unexpected")
        counts = np.bincount(labels, minlength=101)
        _require(bool(counts[0] > 0 and (counts[1:] > 0).all() and len(np.unique(labels)) == 101), "atlas parcel coverage invalid")

        own_pairs_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        calibrations: dict[str, dict] = {}

        # Phase 1: Single pass over baseline sessions 01..04 (8 scans total, deleted immediately per scan)
        for subj in subjects:
            ctx_list, tru_list = [], []
            for ses in baseline_ses:
                pair_obj = by_key[(subj, ses)]
                ts_path = tmp_dir / f"{subj}_{ses}.dtseries.nii"
                cf_path = tmp_dir / f"{subj}_{ses}.confounds.tsv"
                try:
                    cov_r._fetch_object(protocol["source"]["bucket_host"], pair_obj["dtseries"], ts_path, receipts)
                    cov_r._fetch_object(protocol["source"]["bucket_host"], pair_obj["confounds"], cf_path, receipts)
                    ext = cov_r.extract_scan_general(ts_path, cf_path.read_bytes(), labels, min_len=773)
                finally:
                    ts_path.unlink(missing_ok=True)
                    cf_path.unlink(missing_ok=True)
                _require(bool(ext["scorable"]), f"unscorable scan {subj} {ses}: {ext.get('reason')}")
                m_key = f"{subj}/{ses}"
                _require(ext["digest"] == pinned_matrices[m_key], f"matrix sha256 mismatch on {m_key}")
                matrices_audit[m_key] = {"digest": ext["digest"], "L": ext["L"], "n_nss": ext["n_nss"]}
                c_b, t_b = cov_r._extract_baseline_blocks(ext["matrix"])
                ctx_list.append(c_b)
                tru_list.append(t_b)
                del ext
            ctx_arr, tru_arr = np.stack(ctx_list), np.stack(tru_list)
            own_pairs_map[subj] = cov_r._pairs_from_ctx_blocks(ctx_arr)
            calibrations[subj] = fit_dist_calibration_from_baseline(ctx_arr, tru_arr, bounds, recent_pairs=recent_pairs)
            del ctx_arr, tru_arr

        # Phase 2: Single pass over target sessions 05..10 (12 scans total, deleted immediately per scan)
        day_rows: list[dict] = []
        day_counter = 0
        for subj in subjects:
            other = [s for s in subjects if s != subj][0]
            for ses in target_ses:
                pair_obj = by_key[(subj, ses)]
                ts_path = tmp_dir / f"{subj}_{ses}.dtseries.nii"
                cf_path = tmp_dir / f"{subj}_{ses}.confounds.tsv"
                try:
                    cov_r._fetch_object(protocol["source"]["bucket_host"], pair_obj["dtseries"], ts_path, receipts)
                    cov_r._fetch_object(protocol["source"]["bucket_host"], pair_obj["confounds"], cf_path, receipts)
                    ext = cov_r.extract_scan_general(ts_path, cf_path.read_bytes(), labels, min_len=773)
                finally:
                    ts_path.unlink(missing_ok=True)
                    cf_path.unlink(missing_ok=True)
                _require(bool(ext["scorable"]), f"unscorable scan {subj} {ses}: {ext.get('reason')}")
                m_key = f"{subj}/{ses}"
                _require(ext["digest"] == pinned_matrices[m_key], f"matrix sha256 mismatch on {m_key}")
                matrices_audit[m_key] = {"digest": ext["digest"], "L": ext["L"], "n_nss": ext["n_nss"]}
                row = score_target_day_dist(
                    ext["matrix"],
                    subj,
                    ses,
                    day_counter,
                    own_pairs_map[subj],
                    own_pairs_map[other],
                    calibrations[subj],
                    bounds,
                    int(design["seed"]),
                    int(design["draw_pairs"]),
                    recent_pairs=recent_pairs,
                )
                day_rows.append(row)
                day_counter += 1
                del ext

    agg = _aggregate(day_rows, protocol)
    result = {
        "schema": "magi_hg.h1_cov_dist.results.v1",
        "protocol_path": str(PROTOCOL.relative_to(ROOT)),
        "protocol_sha256": sha256(PROTOCOL.read_bytes()).hexdigest(),
        "lock_sha256": lock_sha,
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "architecture": platform.machine(),
        },
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "atlas_receipt": atlas_receipt,
        "receipts": receipts,
        "matrices": matrices_audit,
        "calibration": calibrations,
        "day_rows": day_rows,
        "summary": agg,
    }
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with OUTPUT.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    print(f"[H1-Cov-Dist] days={len(day_rows)}; receipts={len(receipts)}; archived {OUTPUT.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pf = sub.add_parser("preflight")
    pf.add_argument("lock_sha256")
    ex = sub.add_parser("execute-once")
    ex.add_argument("lock_sha256")
    args = parser.parse_args()
    if args.command == "preflight":
        print(json.dumps(run_preflight(args.lock_sha256), ensure_ascii=False, allow_nan=False, indent=2))
    else:
        execute_once(args.lock_sha256)


if __name__ == "__main__":
    main()
