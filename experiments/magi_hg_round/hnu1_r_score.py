"""Phase 2.3 HNU1-R strictly offline formal confirmation scorer on extracted Schaefer-100 timeseries."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import norm, t as student_t_dist

from . import h1_cov_dist as dist
from . import h1_multivariate as h1

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = "results/magi_hg/hnu1_r_v1_protocol.json"
PROTOCOL_SHA256 = "ff0aad87103e4b3c34aa9162861569270fd1ffb2613c695fa12783fb139bc9af"
DEFAULT_CACHE_DIR = Path.home() / "Library/Caches/magi-hg/hnu1-r-schaefer100-v1"
Z90 = float(norm.ppf(0.95))
Z95 = float(norm.ppf(0.975))


def _pinned(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Frozen input differs: {path.name}")
    return raw


def read_protocol() -> dict:
    return json.loads(_pinned(ROOT / PROTOCOL_PATH, PROTOCOL_SHA256))


def _cov_to_corr_and_sd(cov: np.ndarray, shrink: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly SPD shrunk correlation matrix and per-parcel SD vector."""
    c_sym = 0.5 * (cov + cov.T)
    sd = np.sqrt(np.maximum(np.diag(c_sym), 1e-8))
    corr = c_sym / np.outer(sd, sd)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    p = corr.shape[0]
    corr_s = (1.0 - float(shrink)) * corr + float(shrink) * np.eye(p, dtype=np.float64)
    corr_s = 0.5 * (corr_s + corr_s.T)
    np.fill_diagonal(corr_s, 1.0)
    return corr_s, sd


def corr_only_spectral_cov(q: np.ndarray, gamma: float, scale: float) -> np.ndarray:
    """Apply spectral exponent gamma ONLY to correlation matrix R, renormalizing diag(R_gamma)=1: Q = scale * S R_gamma S."""
    q_sym = 0.5 * (q + q.T)
    sd = np.sqrt(np.maximum(np.diag(q_sym), 1e-12))
    r_mat = q_sym / np.outer(sd, sd)
    r_mat = 0.5 * (r_mat + r_mat.T)
    np.fill_diagonal(r_mat, 1.0)

    vals, vecs = np.linalg.eigh(r_mat)
    vals = np.maximum(vals, 1e-12)
    r_pow = (vecs * np.power(vals, float(gamma))[None, :]) @ vecs.T
    r_pow = 0.5 * (r_pow + r_pow.T)

    d_pow = np.sqrt(np.maximum(np.diag(r_pow), 1e-12))
    r_gam = r_pow / np.outer(d_pow, d_pow)
    r_gam = 0.5 * (r_gam + r_gam.T)
    np.fill_diagonal(r_gam, 1.0)

    q_out = float(scale) * (sd[:, None] * r_gam * sd[None, :])
    return 0.5 * (q_out + q_out.T)


def _fit_session_ar1_corr(ts_clean: np.ndarray, ridge: float = 1e-4, shrink: float = 0.1) -> np.ndarray:
    """Estimate full-history session AR(1) innovation correlation matrix."""
    mu = np.mean(ts_clean, axis=0)
    sd = np.maximum(np.std(ts_clean, axis=0, ddof=1), 1e-6)
    z = (ts_clean - mu[None, :]) / sd[None, :]
    x, y = z[:-1], z[1:]
    d = np.clip(np.sum(x * y, axis=0) / (np.sum(x * x, axis=0) + float(ridge)), -0.98, 0.98)
    innov = y - x * d[None, :]
    cov = np.cov(innov, rowvar=False, ddof=1)
    r_mat, _ = _cov_to_corr_and_sd(cov, shrink=shrink)
    return r_mat


def _fit_local_prefix_window(
    ts_clean: np.ndarray,
    o_t: int,
    budget_tr: int,
    ctx_tr: int = 27,
    h_tr: int = 4,
    ridge: float = 1e-4,
    shrink: float = 0.1,
) -> dict:
    """Strictly causal standardization, diag AR(1), local innovation R/S, and horizon error at origin o_t."""
    start = int(o_t) - int(budget_tr)
    if start < 0 or (o_t + h_tr) > ts_clean.shape[0]:
        raise ValueError(f"Invalid origin {o_t} for budget {budget_tr} and T={ts_clean.shape[0]}")

    win = ts_clean[start:o_t]
    mu = np.mean(win, axis=0)
    sd = np.maximum(np.std(win, axis=0, ddof=1), 1e-6)
    z_win = (win - mu[None, :]) / sd[None, :]

    x, y = z_win[:-1], z_win[1:]
    d = np.clip(np.sum(x * y, axis=0) / (np.sum(x * x, axis=0) + float(ridge)), -0.98, 0.98)
    innov_w = y - x * d[None, :]
    cov_loc = np.cov(innov_w, rowvar=False, ddof=1)
    r_loc, s_loc = _cov_to_corr_and_sd(cov_loc, shrink=shrink)

    # Context end state for AR(1) rollout: last frame before o_t (already inside win)
    z_last = z_win[-1]
    mean = np.empty((h_tr, ts_clean.shape[1]), dtype=np.float64)
    for h_i in range(h_tr):
        mean[h_i] = (d ** (h_i + 1)) * z_last
    truth = (ts_clean[o_t : o_t + h_tr] - mu[None, :]) / sd[None, :]
    err = truth - mean
    innov = err.copy()
    innov[1:] -= d * err[:-1]
    _ = ctx_tr
    return {
        "d": d,
        "r_loc": r_loc,
        "s_loc": s_loc,
        "truth": truth,
        "mean": mean,
        "err": err,
        "innov": innov,
    }


def _fit_h1_student_t_causal(
    hist_sessions_clean: list[np.ndarray],
    budget_tr: int,
    eval_origins: list[int],
    h_tr: int,
    nu_grid: list[float],
    scale_bounds: tuple[float, float],
    ridge: float,
    shrink: float,
) -> dict[str, dict[str, float]]:
    """Causal Student-t calibration inside receiver history sessions (LOO-session for K>=2; prefix split for K=1)."""
    k_hist = len(hist_sessions_clean)
    cache: dict[str, list[dict]] = {"local": [], "corr_own": []}

    if k_hist >= 2:
        hist_corrs = [_fit_session_ar1_corr(s, ridge=ridge, shrink=shrink) for s in hist_sessions_clean]
        for h_idx, s_clean in enumerate(hist_sessions_clean):
            r_own_loo = np.mean([hist_corrs[j] for j in range(k_hist) if j != h_idx], axis=0)
            for o_t in eval_origins:
                loc = _fit_local_prefix_window(s_clean, o_t, budget_tr, h_tr=h_tr, ridge=ridge, shrink=shrink)
                q_loc = (loc["s_loc"][:, None] * loc["r_loc"]) * loc["s_loc"][None, :]
                r_adapt = 0.5 * loc["r_loc"] + 0.5 * r_own_loo
                q_own = (loc["s_loc"][:, None] * r_adapt) * loc["s_loc"][None, :]
                for bkey, q_b in (("local", q_loc), ("corr_own", q_own)):
                    chol = np.linalg.cholesky(0.5 * (q_b + q_b.T) + 1e-8 * np.eye(q_b.shape[0]))
                    white = np.linalg.solve(chol, loc["innov"].T)
                    cache[bkey].append(
                        {
                            "q_form": float(np.sum(white * white)),
                            "half_logdet": float(h_tr * np.sum(np.log(np.diag(chol)))),
                        }
                    )
    else:
        # K=1: calibrate purely on early origins [60, 90, 120] inside the single history session ses-8
        s_clean = hist_sessions_clean[0]
        r_own_sub = _fit_session_ar1_corr(s_clean[:120], ridge=ridge, shrink=shrink)
        sub_b = min(budget_tr, 60)
        for o_t in (60, 90, 120):
            loc = _fit_local_prefix_window(s_clean, o_t, sub_b, h_tr=h_tr, ridge=ridge, shrink=shrink)
            q_loc = (loc["s_loc"][:, None] * loc["r_loc"]) * loc["s_loc"][None, :]
            r_adapt = 0.5 * loc["r_loc"] + 0.5 * r_own_sub
            q_own = (loc["s_loc"][:, None] * r_adapt) * loc["s_loc"][None, :]
            for bkey, q_b in (("local", q_loc), ("corr_own", q_own)):
                chol = np.linalg.cholesky(0.5 * (q_b + q_b.T) + 1e-8 * np.eye(q_b.shape[0]))
                white = np.linalg.solve(chol, loc["innov"].T)
                cache[bkey].append(
                    {
                        "q_form": float(np.sum(white * white)),
                        "half_logdet": float(h_tr * np.sum(np.log(np.diag(chol)))),
                    }
                )

    s_lo, s_hi = float(scale_bounds[0]), float(scale_bounds[1])
    p_len = hist_sessions_clean[0].shape[1]
    dim = float(h_tr * p_len)
    out: dict[str, dict[str, float]] = {}
    for bkey in ("local", "corr_own"):
        recs = cache[bkey]
        best_nll = float("inf")
        best_pair = (float(nu_grid[0]), 1.0)
        for nu_v in nu_grid:
            nu_f = float(nu_v)
            c0 = gammaln(0.5 * nu_f) - gammaln(0.5 * (nu_f + dim)) + 0.5 * dim * math.log(nu_f * math.pi)

            def _sc_obj(log_s: float) -> float:
                sc = float(np.clip(math.exp(float(log_s)), s_lo, s_hi))
                h_sc = 0.5 * dim * math.log(sc)
                tot = 0.0
                for r in recs:
                    tot += (c0 + r["half_logdet"] + h_sc + 0.5 * (nu_f + dim) * math.log1p((r["q_form"] / sc) / nu_f)) / dim
                return tot / float(len(recs))

            res = minimize(lambda x: _sc_obj(x[0]), x0=np.array([0.0]), bounds=[(math.log(s_lo), math.log(s_hi))], method="L-BFGS-B")
            if float(res.fun) < best_nll:
                best_nll = float(res.fun)
                best_pair = (nu_f, float(np.clip(math.exp(float(res.x[0])), s_lo, s_hi)))
        out[bkey] = {"nu": best_pair[0], "scale": best_pair[1]}
    return out


def score_path_metrics(
    truth: np.ndarray,
    mean: np.ndarray,
    d: np.ndarray,
    q_cov: np.ndarray,
    nu: float | None,
    scale: float,
    normals: np.ndarray,
    chi_draws: np.ndarray | None = None,
    compute_energy: bool = True,
) -> dict[str, float]:
    """Score joint_nll, coverage_90, coverage_95, interval_log_volume, point_mse, and optional CRN energy."""
    h_len, p_len = truth.shape
    error = truth - mean
    q_sym = 0.5 * (q_cov + q_cov.T)
    point_mse = float(np.mean(np.square(error)))

    # Marginal predictive variances across H steps
    cov = np.empty((h_len, p_len, p_len), dtype=np.float64)
    cov[0] = q_sym
    decay = np.outer(d, d)
    for h_i in range(1, h_len):
        cov[h_i] = q_sym + decay * cov[h_i - 1]
    var_scaled = float(scale) * cov.diagonal(axis1=1, axis2=2)
    sd_marg = np.sqrt(np.maximum(var_scaled, 1e-18))

    if nu is None:
        nll = dist._path_innovations_and_nll_gauss(truth, mean, d, float(scale) * q_sym)
        c90_crit, c95_crit = Z90, Z95
    else:
        nll = dist._path_nll_student_t(truth, mean, d, q_sym, float(nu), float(scale))
        c90_crit = float(student_t_dist.ppf(0.95, df=float(nu)))
        c95_crit = float(student_t_dist.ppf(0.975, df=float(nu)))

    cov90 = float(np.mean(np.abs(error) <= c90_crit * sd_marg))
    cov95 = float(np.mean(np.abs(error) <= c95_crit * sd_marg))
    int_log_vol = float(np.mean(np.log(2.0 * c90_crit * sd_marg)))

    out = {
        "joint_nll": float(nll),
        "coverage_90": cov90,
        "coverage_95": cov95,
        "interval_log_volume": int_log_vol,
        "point_mse": point_mse,
    }
    if compute_energy:
        chol_base = np.linalg.cholesky(q_sym + 1e-10 * np.eye(p_len))
        if nu is None:
            inv_sqrt = np.ones((2, normals.shape[1], 1, 1), dtype=np.float64)
        else:
            inv_sqrt = (1.0 / np.sqrt(np.maximum(chi_draws, 1e-6)))[:, :, None, None]
        chol_sc = math.sqrt(float(scale)) * chol_base
        paths = normals @ chol_sc.T
        for h_i in range(1, h_len):
            paths[:, :, h_i] += paths[:, :, h_i - 1] * d
        paths = paths * inv_sqrt
        a_p, b_p = paths[0], paths[1]
        out["energy"] = float(np.linalg.norm(a_p - error, axis=(1, 2)).mean() - 0.5 * np.linalg.norm(a_p - b_p, axis=(1, 2)).mean())
    return out


def _transform_q_for_family(
    family: str,
    base_cov: str,
    q_base: np.ndarray,
    protocol: dict,
    h1_sub_params: dict[str, dict[str, float]],
    spec_cache: dict[tuple, np.ndarray] | None = None,
) -> tuple[np.ndarray, float | None, float]:
    """Return (q_for_model, nu_or_none, scale) for each frozen MSC/causal family."""
    if family == "H0_gauss":
        return q_base, None, 1.0
    if family == "H1_student_t_cv":
        key = "local" if base_cov == "local" else "corr_own"
        hp = h1_sub_params[key]
        return q_base, float(hp["nu"]), float(hp["scale"])
    if family == "H2_frozen_student_t":
        fp = protocol["frozen_from_msc01_02"]["H2_frozen_student_t"][base_cov]
        return q_base, float(fp["nu"]), float(fp["scale"])

    def _get_sp(gamma: float, scale: float) -> np.ndarray:
        ck = (id(q_base), "sp", gamma, scale)
        if spec_cache is not None and ck in spec_cache:
            return spec_cache[ck]
        mat = dist.spectral_cov(q_base, gamma=gamma, scale=scale)
        if spec_cache is not None:
            spec_cache[ck] = mat
        return mat

    def _get_co_unit(gamma: float) -> np.ndarray:
        ck = (id(q_base), "co1", gamma)
        if spec_cache is not None and ck in spec_cache:
            return spec_cache[ck]
        mat = corr_only_spectral_cov(q_base, gamma=gamma, scale=1.0)
        if spec_cache is not None:
            spec_cache[ck] = mat
        return mat

    if family == "H3_frozen_dir_spec":
        fp = protocol["frozen_from_msc01_02"]["H3_frozen_dir_spec"][base_cov]
        return _get_sp(float(fp["gamma"]), float(fp["scale"])), None, 1.0
    if family == "H3_corr_frozen_spec":
        fp = protocol["frozen_from_msc01_02"]["H3_corr_frozen_spec"][base_cov]
        q_unit = _get_co_unit(float(fp["gamma"]))
        return float(fp["scale"]) * q_unit, None, 1.0
    if family == "H3_corr_trace_matched":
        fp = protocol["frozen_from_msc01_02"]["H3_corr_frozen_spec"][base_cov]
        q_sp = _get_sp(float(fp["gamma"]), float(fp["scale"]))
        q_unit = _get_co_unit(float(fp["gamma"]))
        sc_match = float(np.trace(q_sp) / max(np.trace(q_unit), 1e-12))
        return sc_match * q_unit, None, 1.0
    raise ValueError(f"Unknown HNU1-R family: {family}")


def _load_subject_cache(cache_dir: Path, subjects: list[str], expected_sessions: list[str]) -> dict[str, dict]:
    loaded: dict[str, dict] = {}
    for sub in subjects:
        npz_p = cache_dir / f"{sub}.npz"
        meta_p = cache_dir / f"{sub}_meta.json"
        if not npz_p.exists() or not meta_p.exists():
            raise FileNotFoundError(f"Missing extracted cache for {sub} in {cache_dir}")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if sha256(npz_p.read_bytes()).hexdigest() != meta["npz_sha256"]:
            raise ValueError(f"Corrupt .npz checksum for {sub}")
        with np.load(npz_p) as zf:
            ts_clean_map = {}
            fd_map = {}
            tsnr_map = {}
            for ses in expected_sessions:
                sm = meta["sessions"][ses]
                if int(sm["covered_parcels_ge5vox"]) < 95:
                    raise ValueError(f"Low parcel coverage for {sub} {ses}: {sm['covered_parcels_ge5vox']}")
                dtr = int(sm["dummy_trs"])
                ts_raw = np.asarray(zf[ses], dtype=np.float64)
                ts_clean_map[ses] = ts_raw[dtr:]
                fd_map[ses] = float(sm["fd_mean"])
                tsnr_map[ses] = float(sm["causal_tsnr_median"])
        loaded[sub] = {"ts": ts_clean_map, "fd": fd_map, "tsnr": tsnr_map}
    return loaded


def _bootstrap_ci_mean(vals: np.ndarray, seed: int, draws: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(draws, n))
    b_means = np.mean(vals[idx], axis=1)
    return float(np.quantile(b_means, 0.025)), float(np.quantile(b_means, 0.975))


def _evaluate_cohort_group(
    group_subs: list[str],
    sub_cache: dict[str, dict],
    protocol: dict,
    donor_pool_subs: list[str],
) -> dict:
    """Evaluate K x budget x family x base_cov matrix with strict LOO corr_swap over donor_pool_subs."""
    des = protocol["design"]
    k_grid = [int(k) for k in protocol["cohort"]["k_history_grid"]]
    k_slices = protocol["cohort"]["k_history_slices"]
    target_ses = list(protocol["cohort"]["target_sessions"])
    hist_all = list(protocol["cohort"]["history_sessions_ordered"])
    budgets_s = [int(b) for b in des["budget_s_grid"]]
    b_tr_map = {int(k): int(v) for k, v in des["budget_tr_map"].items()}
    eval_origins = [int(o) for o in des["shared_eval_origins"]]
    h_tr = int(des["horizon_tr"])
    ctx_tr = int(des["history_context_tr"])
    ridge = float(des["ar_ridge"])
    shrink = float(des["corr_shrinkage"])
    draw_pairs = int(des["draw_pairs"])
    seed_base = int(des["seed"])
    families = list(protocol["families"])
    base_covs = list(protocol["base_covs"])

    # Precompute AR(1) session history correlation matrices once per subject & session
    sess_corr = {
        sub: {ses: _fit_session_ar1_corr(sub_cache[sub]["ts"][ses], ridge=ridge, shrink=shrink) for ses in hist_all}
        for sub in sorted(set(group_subs) | set(donor_pool_subs))
    }

    # Precompute target window local statistics once per (sub, ses, budget_s, origin)
    target_locals: dict[tuple[str, str, int, int], dict] = {}
    for sub in group_subs:
        for ses in target_ses:
            ts_c = sub_cache[sub]["ts"][ses]
            for b_s in budgets_s:
                b_tr = b_tr_map[b_s]
                for o_t in eval_origins:
                    target_locals[(sub, ses, b_s, o_t)] = _fit_local_prefix_window(
                        ts_c, o_t, b_tr, ctx_tr=ctx_tr, h_tr=h_tr, ridge=ridge, shrink=shrink
                    )

    # Fixed CRN normals per (sub, ses, origin) so all budgets/families/K share identical noise realizations
    crn_normals: dict[tuple[str, str, int], np.ndarray] = {}
    for s_idx, sub in enumerate(group_subs):
        for t_idx, ses in enumerate(target_ses):
            for o_t in eval_origins:
                crn_normals[(sub, ses, o_t)] = np.random.default_rng([seed_base, s_idx, t_idx, o_t]).standard_normal(
                    (2, draw_pairs, h_tr, int(des["parcels"]))
                )

    per_sub_rows: dict[str, dict] = {}
    for s_idx, sub in enumerate(group_subs):
        donors = [d for d in donor_pool_subs if d != sub]
        # Deterministic 3-donor subset per subject? No! With ~25 donors and 6 origins x 2 sessions, use all 25 donors for linear/Gaussian or exact mean corr?
        # Wait: R_swap average over 25 donors vs per-donor score average: score per donor accurately!
        sub_tree: dict[str, dict] = {}
        for k_hist in k_grid:
            k_key = f"K{k_hist}"
            use_hist = list(k_slices[str(k_hist)])
            r_own_k = np.mean([sess_corr[sub][s] for s in use_hist], axis=0)
            r_donors_k = [np.mean([sess_corr[d][s] for s in use_hist], axis=0) for d in donors]

            sub_tree[k_key] = {}
            hist_ts_list = [sub_cache[sub]["ts"][s] for s in use_hist]
            for b_s in budgets_s:
                b_key = f"B{b_s}s"
                b_tr = b_tr_map[b_s]
                h1_params = _fit_h1_student_t_causal(
                    hist_ts_list, b_tr, eval_origins, h_tr,
                    protocol["h1_cv_bounds"]["nu_grid"], protocol["h1_cv_bounds"]["scale_bounds"], ridge, shrink,
                )

                cell_accum: dict[tuple[str, str], list[dict[str, float]]] = {
                    (fam, bc): [] for fam in families for bc in base_covs
                }
                for ses in target_ses:
                    for o_t in eval_origins:
                        loc = target_locals[(sub, ses, b_s, o_t)]
                        nrm = crn_normals[(sub, ses, o_t)]
                        s_loc, r_loc = loc["s_loc"], loc["r_loc"]
                        q_loc = (s_loc[:, None] * r_loc) * s_loc[None, :]
                        r_adapt_own = 0.5 * r_loc + 0.5 * r_own_k
                        q_own = (s_loc[:, None] * r_adapt_own) * s_loc[None, :]
                        q_sw_list = [
                            (s_loc[:, None] * (0.5 * r_loc + 0.5 * r_d_mat)) * s_loc[None, :]
                            for r_d_mat in r_donors_k
                        ]
                        spec_cache: dict[tuple, np.ndarray] = {}

                        for fam in families:
                            nu_h1 = h1_params["local"]["nu"] if fam == "H1_student_t_cv" else None
                            chi_rng_base = [seed_base + 500, s_idx, k_hist, b_s, o_t]
                            # local & corr_own
                            for bc, q_b in (("local", q_loc), ("corr_own", q_own)):
                                q_use, nu_u, sc_u = _transform_q_for_family(
                                    fam, bc, q_b, protocol, h1_params, spec_cache=spec_cache
                                )
                                chi_dr = (
                                    np.clip(np.random.default_rng(chi_rng_base).chisquare(df=nu_u, size=(2, draw_pairs)) / nu_u, 1e-6, 1e6)
                                    if nu_u is not None else None
                                )
                                sc_m = score_path_metrics(loc["truth"], loc["mean"], loc["d"], q_use, nu_u, sc_u, nrm, chi_dr)
                                cell_accum[(fam, bc)].append(sc_m)

                            # corr_swap: exact NLL/coverage over all LOO donors, strided CRN energy (every 5th donor)
                            donor_scores = []
                            for d_idx, q_sw in enumerate(q_sw_list):
                                do_energy = (d_idx % 5 == 0)
                                q_use, nu_u, sc_u = _transform_q_for_family(
                                    fam, "corr_swap", q_sw, protocol, h1_params, spec_cache=spec_cache
                                )
                                chi_dr = (
                                    np.clip(np.random.default_rng(chi_rng_base).chisquare(df=nu_u, size=(2, draw_pairs)) / nu_u, 1e-6, 1e6)
                                    if (nu_u is not None and do_energy) else None
                                )
                                donor_scores.append(
                                    score_path_metrics(
                                        loc["truth"], loc["mean"], loc["d"], q_use, nu_u, sc_u, nrm, chi_dr, compute_energy=do_energy
                                    )
                                )
                            cell_accum[(fam, "corr_swap")].append(
                                {mk: float(np.mean([ds[mk] for ds in donor_scores if mk in ds])) for mk in donor_scores[0]}
                            )
                            _ = nu_h1

                sub_tree[k_key][b_key] = {
                    fam: {
                        bc: {mk: float(np.mean([r[mk] for r in cell_accum[(fam, bc)]])) for mk in cell_accum[(fam, bc)][0]}
                        for bc in base_covs
                    }
                    for fam in families
                }
        per_sub_rows[sub] = {
            "fd_target_mean": float(np.mean([sub_cache[sub]["fd"][s] for s in target_ses])),
            "tsnr_target_mean": float(np.mean([sub_cache[sub]["tsnr"][s] for s in target_ses])),
            "cells": sub_tree,
        }
        print(f"[HNU1-R Score] {sub} done", flush=True)

    # Aggregate equal-weight subject summaries, contrasts, LOSO sensitivity, and QC stratification
    mks = ("joint_nll", "coverage_90", "coverage_95", "interval_log_volume", "point_mse", "energy")
    summary: dict[str, dict] = {}
    contrasts: dict[str, dict] = {}
    boot_draws = int(protocol["evaluation"]["bootstrap_draws"])
    boot_seed = int(protocol["evaluation"]["bootstrap_seed"])

    for k_hist in k_grid:
        k_key = f"K{k_hist}"
        summary[k_key] = {}
        for b_s in budgets_s:
            b_key = f"B{b_s}s"
            summary[k_key][b_key] = {}
            for fam in families:
                summary[k_key][b_key][fam] = {}
                for bc in base_covs:
                    summary[k_key][b_key][fam][bc] = {
                        mk: float(np.mean([per_sub_rows[s]["cells"][k_key][b_key][fam][bc][mk] for s in group_subs]))
                        for mk in mks
                    }

                # Subject-level contrasts for NLL: corr_own vs local, corr_own vs corr_swap
                v_own = np.array([per_sub_rows[s]["cells"][k_key][b_key][fam]["corr_own"]["joint_nll"] for s in group_subs])
                v_loc = np.array([per_sub_rows[s]["cells"][k_key][b_key][fam]["local"]["joint_nll"] for s in group_subs])
                v_swp = np.array([per_sub_rows[s]["cells"][k_key][b_key][fam]["corr_swap"]["joint_nll"] for s in group_subs])
                d_own_swp = v_own - v_swp
                d_own_loc = v_own - v_loc
                loso_own_swp = [float(np.mean(np.delete(d_own_swp, i))) for i in range(len(group_subs))] if len(group_subs) > 1 else [float(d_own_swp[0])]
                ci_lo, ci_hi = _bootstrap_ci_mean(d_own_swp, seed=boot_seed + k_hist * 10 + b_s, draws=boot_draws)
                contrasts[f"{k_key}::{b_key}::{fam}"] = {
                    "n_subjects": len(group_subs),
                    "own_minus_swap_nll_mean": float(np.mean(d_own_swp)),
                    "own_minus_swap_ci95": [ci_lo, ci_hi],
                    "own_beats_swap_wins": int(np.sum(d_own_swp < 0.0)),
                    "own_minus_swap_loso_range": [min(loso_own_swp), max(loso_own_swp)],
                    "own_minus_local_nll_mean": float(np.mean(d_own_loc)),
                    "own_beats_local_wins": int(np.sum(d_own_loc < 0.0)),
                }

    # FD and tSNR median stratification on reference cell Kmax :: Bmid
    k_ref = f"K{max(k_grid)}"
    b_ref = f"B{budgets_s[len(budgets_s) // 2]}s"
    qc_key = f"qc_stratification_{k_ref.lower()}_{b_ref.lower()}"
    qc_strat: dict[str, dict] = {}
    if len(group_subs) >= 4:
        fds = np.array([per_sub_rows[s]["fd_target_mean"] for s in group_subs])
        tsnrs = np.array([per_sub_rows[s]["tsnr_target_mean"] for s in group_subs])
        fd_med = float(np.median(fds))
        ts_med = float(np.median(tsnrs))
        strata = {
            "low_fd": [s for s in group_subs if per_sub_rows[s]["fd_target_mean"] <= fd_med],
            "high_fd": [s for s in group_subs if per_sub_rows[s]["fd_target_mean"] > fd_med],
            "high_tsnr": [s for s in group_subs if per_sub_rows[s]["tsnr_target_mean"] >= ts_med],
            "low_tsnr": [s for s in group_subs if per_sub_rows[s]["tsnr_target_mean"] < ts_med],
        }
        for st_name, st_subs in strata.items():
            if not st_subs:
                continue
            st_row: dict = {"n_subjects": len(st_subs)}
            for fam in families:
                st_row[fam] = {
                    "own_minus_swap_nll": float(np.mean([
                        per_sub_rows[s]["cells"][k_ref][b_ref][fam]["corr_own"]["joint_nll"]
                        - per_sub_rows[s]["cells"][k_ref][b_ref][fam]["corr_swap"]["joint_nll"]
                        for s in st_subs
                    ])),
                    "own_beats_swap_wins": int(sum(
                        per_sub_rows[s]["cells"][k_ref][b_ref][fam]["corr_own"]["joint_nll"]
                        < per_sub_rows[s]["cells"][k_ref][b_ref][fam]["corr_swap"]["joint_nll"]
                        for s in st_subs
                    )),
                    "own_cov90": float(np.mean([per_sub_rows[s]["cells"][k_ref][b_ref][fam]["corr_own"]["coverage_90"] for s in st_subs])),
                }
            qc_strat[st_name] = st_row

    return {
        "n_subjects": len(group_subs),
        "summary": summary,
        "contrasts": contrasts,
        qc_key: qc_strat,
        "subjects": per_sub_rows,
    }


def execute(cache_dir: Path = DEFAULT_CACHE_DIR, dry_run: bool = False) -> dict:
    """Run strictly offline HNU1-R scoring on the 26 unseen primary subjects (plus separate 4-dev check if cached)."""
    protocol = read_protocol()
    output = ROOT / protocol["artifacts"]["results"]
    if not dry_run and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Archive already exists: {output.name}")
    for rel, obj in protocol["parents"].items():
        _ = rel
        _pinned(ROOT / obj["path"], obj["sha256"])

    unseen = list(protocol["cohort"]["unseen_primary_subjects"])
    dev = list(protocol["cohort"]["dev_subjects_excluded_from_primary"])
    all_ses = list(protocol["cohort"]["history_sessions_ordered"]) + list(protocol["cohort"]["target_sessions"])
    started = datetime.now(timezone.utc).isoformat()
    have_dev = all((cache_dir / f"{sub}.npz").exists() and (cache_dir / f"{sub}_meta.json").exists() for sub in dev)
    sub_cache = _load_subject_cache(cache_dir, unseen + dev if have_dev else unseen, all_ses)

    # Primary independent cohort: 26 unseen subjects ONLY (LOO corr_swap strictly among the 26 unseen)
    primary = _evaluate_cohort_group(unseen, sub_cache, protocol, donor_pool_subs=unseen)
    # Dev check: 4 excluded dev subjects scored against the 26 unseen donor pool, archived separately when cached
    dev_check = _evaluate_cohort_group(dev, sub_cache, protocol, donor_pool_subs=unseen) if have_dev else None
    finished = datetime.now(timezone.utc).isoformat()

    result = {
        "schema": "magi_hg.hnu1_r.results.v1",
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": PROTOCOL_SHA256,
        "started_at_utc": started,
        "finished_at_utc": finished,
        "scored": True,
        "retrospective": True,
        "promotion": "none",
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": {name: version(name) for name in ("numpy", "scipy")},
        },
        "primary_unseen_26": primary,
        "dev_check_excluded_4": dev_check,
    }
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if not dry_run:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
        dev_n = dev_check["n_subjects"] if dev_check is not None else 0
        print(f"[HNU1-R] primary_unseen={primary['n_subjects']}, dev_check={dev_n}; archived {output.name}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    execute(cache_dir=args.cache_dir, dry_run=bool(args.dry_run))


if __name__ == "__main__":
    main()
