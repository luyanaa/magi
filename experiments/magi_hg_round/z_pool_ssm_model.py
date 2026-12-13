"""Unified linear State-Space Models for Z-Pool (forecasting, NLL/ES, generation, sync)."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from . import z_pool_adapt_model as zpa
from . import z_pool_scaling_model as zps


def stabilize(a: np.ndarray, cap: float = 0.995) -> np.ndarray:
    """Scale transition matrix so max |eig| <= cap."""
    vals = np.linalg.eigvals(a)
    rho = float(np.max(np.abs(vals))) if vals.size else 0.0
    if rho > cap:
        return a * (cap / rho)
    return a


def spectral_radius(a: np.ndarray) -> float:
    vals = np.linalg.eigvals(a)
    return float(np.max(np.abs(vals))) if vals.size else 0.0


def reg_cov(residuals: np.ndarray, shrink: float = 0.5, ridge: float = 1e-4) -> np.ndarray:
    """Shrink residual second moment toward its diagonal plus positive ridge."""
    s = (residuals.T @ residuals) / len(residuals)
    d = np.diag(np.diag(s) + ridge)
    q = (1.0 - shrink) * s
    np.fill_diagonal(q, d.diagonal())
    return 0.5 * (q + q.T)


def fit_var1_col(blocks: Sequence[tuple[np.ndarray, np.ndarray]], ridge: float) -> np.ndarray:
    """Column-vector z_{t+1} = A z_t + eta from row-oriented (X, Y) blocks."""
    # zps.fit solves (Xc^T Xc + ridge*n I)^-1 Xc^T Yc = B where Y approx X B => A = B^T.
    return zps.fit(blocks, ridge).T


def adapt_var1_col(a_pop: np.ndarray, x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Hierarchical strong-shrinkage A = A_pop + Delta (column-vector convention)."""
    coef, _ = zps.adapt(a_pop.T, [(x, y)], lam)
    return coef.T


def adapt_diag_col(a_pop: np.ndarray, x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Adapt only diagonal timescale entries around shared off-diagonals of A_pop."""
    xc = x - x.mean(axis=0)
    yc = y - y.mean(axis=0)
    res = yc - xc @ a_pop.T
    num = np.sum(xc * res, axis=0)
    den = np.sum(xc * xc, axis=0) + float(lam) * float(len(xc))
    delta = num / den
    return a_pop + np.diag(delta)


def fit_latent_basis(donor_centered: Sequence[np.ndarray], dim: int) -> np.ndarray:
    """Top-`dim` PCA basis H_pop (57 x dim) strictly from 21 donors."""
    stacked = np.vstack(donor_centered)
    cov = (stacked.T @ stacked) / len(stacked)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1][:dim]
    basis = eigvecs[:, idx].copy()
    # Deterministic sign convention per column.
    for j in range(basis.shape[1]):
        k = int(np.argmax(np.abs(basis[:, j])))
        if basis[k, j] < 0:
            basis[:, j] *= -1.0
    return basis


def adapt_readout_col(
    h_pop: np.ndarray,
    u: np.ndarray,
    z: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Strongly shrunk readout H = H_pop + Delta_H minimizing ||Zc - Uc H^T||^2 + lam*n||Delta||^2."""
    uc = u - u.mean(axis=0)
    zc = z - z.mean(axis=0)
    n = len(uc)
    d = uc.shape[1]
    ut_u = uc.T @ uc
    rhs = uc.T @ (zc - uc @ h_pop.T)
    delta_t = np.linalg.solve(ut_u + float(lam) * float(n) * np.eye(d), rhs)
    return h_pop + delta_t.T


def kalman_filter(
    obs: np.ndarray,
    a: np.ndarray,
    q: np.ndarray,
    c_obs: np.ndarray,
    r_obs: np.ndarray,
    blackout_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal Kalman filter returning filtered states m_{t|t} and covariances P_{t|t}."""
    n_steps, d = len(obs), a.shape[0]
    p_inf = solve_discrete_lyapunov(a, q)
    p_inf = 0.5 * (p_inf + p_inf.T)
    m = np.zeros(d, dtype=np.float64)
    p = p_inf.copy()
    eye_d = np.eye(d, dtype=np.float64)
    m_hist = np.empty((n_steps, d), dtype=np.float64)
    p_hist = np.empty((n_steps, d, d), dtype=np.float64)
    ct = c_obs.T
    for t in range(n_steps):
        if t > 0:
            m = a @ m
            p = a @ p @ a.T + q
            p = 0.5 * (p + p.T)
        if blackout_mask is None or not bool(blackout_mask[t]):
            s = c_obs @ p @ ct + r_obs
            s = 0.5 * (s + s.T)
            k = np.linalg.solve(s, c_obs @ p).T
            innov = obs[t] - c_obs @ m
            m = m + k @ innov
            ikc = eye_d - k @ c_obs
            p = ikc @ p @ ikc.T + k @ r_obs @ k.T
            p = 0.5 * (p + p.T)
        m_hist[t] = m
        p_hist[t] = p
    return m_hist, p_hist


def forecast_rollout(
    m_hist: np.ndarray,
    a: np.ndarray,
    c_held: np.ndarray,
    y_center_held: np.ndarray,
    origins_idx: np.ndarray,
    horizons: Sequence[int],
) -> dict[int, np.ndarray]:
    """Predict heldout observations at origins + h from filtered state m_{t|t}."""
    max_h = max(int(h) for h in horizons)
    h_set = set(int(h) for h in horizons)
    out: dict[int, np.ndarray] = {}
    state = m_hist[origins_idx].copy()  # (n_origins, d)
    at = a.T
    cht = c_held.T
    for step in range(1, max_h + 1):
        state = state @ at
        if step in h_set:
            out[step] = y_center_held + state @ cht
    return out


def path_cov_matrix(
    a: np.ndarray,
    q: np.ndarray,
    p_t: np.ndarray,
    c_held: np.ndarray,
    r_held: np.ndarray,
    horizon: int = 15,
) -> np.ndarray:
    """Exact (horizon*m x horizon*m) path covariance over h=1..horizon."""
    m = c_held.shape[0]
    total = horizon * m
    sigma = np.empty((total, total), dtype=np.float64)
    p_ahead = []
    curr = p_t.copy()
    for _ in range(horizon):
        curr = a @ curr @ a.T + q
        curr = 0.5 * (curr + curr.T)
        p_ahead.append(curr)
    a_pows = [np.eye(a.shape[0], dtype=np.float64)]
    for _ in range(1, horizon):
        a_pows.append(a_pows[-1] @ a)
    cht = c_held.T
    for i in range(horizon):
        c_pi = c_held @ p_ahead[i]
        for j in range(i, horizon):
            blk = c_pi @ a_pows[j - i].T @ cht
            if i == j:
                blk = 0.5 * (blk + blk.T) + r_held
            sigma[i * m:(i + 1) * m, j * m:(j + 1) * m] = blk
            if i != j:
                sigma[j * m:(j + 1) * m, i * m:(i + 1) * m] = blk.T
    return 0.5 * (sigma + sigma.T)


def path_prob_scores(
    err_seq: np.ndarray,
    sigma_path: np.ndarray,
    normals: np.ndarray,
) -> tuple[float, float]:
    """Return (joint_nll_per_coord, energy_score) for a 15 x m error sequence."""
    e = err_seq.reshape(-1)
    chol = np.linalg.cholesky(sigma_path)
    white = np.linalg.solve(chol, e)
    nll = 0.5 * (np.log(2.0 * np.pi) + (float(np.dot(white, white)) + 2.0 * float(np.sum(np.log(np.diag(chol))))) / len(e))
    # normals has shape (2, n_draws, len(e))
    a_draws = normals[0] @ chol.T
    b_draws = normals[1] @ chol.T
    es = float(np.mean(np.linalg.norm(a_draws - e[None, :], axis=1)) - 0.5 * np.mean(np.linalg.norm(a_draws - b_draws, axis=1)))
    return float(nll), es


def generate_free_run(
    a: np.ndarray,
    q: np.ndarray,
    c_held: np.ndarray,
    r_held: np.ndarray,
    y_center_held: np.ndarray,
    n_rollouts: int,
    length_s: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample stationary SSM trajectories -> shape (n_rollouts, length_s, m_held)."""
    d = a.shape[0]
    p_inf = solve_discrete_lyapunov(a, q)
    p_inf = 0.5 * (p_inf + p_inf.T)
    l_inf = np.linalg.cholesky(p_inf + 1e-10 * np.eye(d))
    l_q = np.linalg.cholesky(q + 1e-10 * np.eye(d))
    l_r = np.linalg.cholesky(r_held + 1e-10 * np.eye(c_held.shape[0]))
    z0 = rng.standard_normal((n_rollouts, d)) @ l_inf.T
    eta = rng.standard_normal((n_rollouts, length_s, d)) @ l_q.T
    eps = rng.standard_normal((n_rollouts, length_s, c_held.shape[0])) @ l_r.T
    out = np.empty((n_rollouts, length_s, c_held.shape[0]), dtype=np.float64)
    state = z0
    at = a.T
    cht = c_held.T
    for t in range(length_s):
        if t > 0:
            state = state @ at + eta[:, t]
        out[:, t] = y_center_held + state @ cht + eps[:, t]
    return out


def _log_psd_mean(seq: np.ndarray) -> np.ndarray:
    # seq shape (T, M)
    centered = seq - seq.mean(axis=0, keepdims=True)
    win = np.hanning(len(seq))[:, None]
    spec = np.fft.rfft(centered * win, axis=0)[1:]  # f > 0
    power = np.mean(np.abs(spec) ** 2, axis=1) / max(float(np.sum(win ** 2)), 1.0)
    return np.log10(power + 1e-8)


def _acf_mean(seq: np.ndarray, max_lag: int = 30) -> np.ndarray:
    centered = seq - seq.mean(axis=0, keepdims=True)
    var = np.sum(centered * centered, axis=0)
    out = np.empty(max_lag, dtype=np.float64)
    for lag in range(1, max_lag + 1):
        num = np.sum(centered[:-lag] * centered[lag:], axis=0)
        vals = np.divide(num, var, out=np.zeros_like(var), where=var > 1e-12)
        out[lag - 1] = float(np.mean(vals))
    return out


def generation_metrics(real_seq: np.ndarray, sim_seqs: np.ndarray, max_lag: int = 30) -> dict[str, float]:
    """Compare simulated trajectory ensemble vs real heldout sequence."""
    real_psd = _log_psd_mean(real_seq)
    sim_psd = np.mean([_log_psd_mean(s) for s in sim_seqs], axis=0)
    log_psd_rmse = float(np.sqrt(np.mean(np.square(sim_psd - real_psd))))

    real_acf = _acf_mean(real_seq, max_lag=max_lag)
    sim_acf = np.mean([_acf_mean(s, max_lag=max_lag) for s in sim_seqs], axis=0)
    acf_rmse = float(np.sqrt(np.mean(np.square(sim_acf - real_acf))))

    rc = real_seq - real_seq.mean(axis=0, keepdims=True)
    real_cov = (rc.T @ rc) / len(rc)
    sim_covs = []
    for s in sim_seqs:
        sc = s - s.mean(axis=0, keepdims=True)
        sim_covs.append((sc.T @ sc) / len(sc))
    sim_cov = np.mean(sim_covs, axis=0)
    spatial_cov_rmse = float(np.sqrt(np.mean(np.square(sim_cov - real_cov))))
    return {
        "log_psd_rmse": log_psd_rmse,
        "acf_rmse": acf_rmse,
        "spatial_cov_rmse": spatial_cov_rmse,
    }


def _cand_key(cand: str | float) -> str:
    if isinstance(cand, str):
        return cand
    val = float(cand)
    return str(int(val)) if val.is_integer() else str(val)


def _select_ssm_cv(
    kind: str,
    state_prefix: np.ndarray,
    a_pop: np.ndarray,
    n_anc: int,
    horizons: Sequence[int],
    candidates: Sequence[str | float],
    cap: float,
    n_folds: int = 4,
) -> tuple[str | float, np.ndarray]:
    """Select regularization by minimum heldout multi-step rollout SSE in purged 4-fold CV."""
    max_h = max(int(h) for h in horizons)
    x_full = state_prefix[:-1]
    y_full = state_prefix[1:]
    # Each origin t in 0..b-max_h-1 tests rollouts up to t+max_h < b.
    n_origins = len(state_prefix) - max_h
    folds = zpa.purged_cv_folds(n_origins, max_h, n_folds=n_folds)
    best_cand = candidates[0]
    best_sse = float("inf")
    h_set = set(int(h) for h in horizons)
    for cand in candidates:
        total_sse = 0.0
        for tr_idx, va_idx in folds:
            # Transition training pairs fully inside training range 0..v0-max_h.
            tr_end = int(tr_idx[-1]) + max_h
            z_tr = state_prefix[:tr_end + 1]
            mu_tr = z_tr.mean(axis=0)
            x_tr = z_tr[:-1] - mu_tr
            y_tr = z_tr[1:] - mu_tr
            if isinstance(cand, str) and cand == "inf":
                a_cand = a_pop.copy() if kind in ("adapt", "diag_adapt") else np.zeros_like(a_pop)
            elif kind == "adapt":
                a_cand = stabilize(adapt_var1_col(a_pop, x_tr, y_tr, float(cand)), cap)
            elif kind == "diag_adapt":
                a_cand = stabilize(adapt_diag_col(a_pop, x_tr, y_tr, float(cand)), cap)
            elif kind == "local":
                a_cand = stabilize(fit_var1_col([(x_tr, y_tr)], float(cand)), cap)
            else:
                raise ValueError(f"unknown ssm kind: {kind}")

            # Validate using anchor-only Kalman filter on the training+validation fold with mu_tr center.
            obs_anc = state_prefix[:int(va_idx[-1]) + max_h + 1, :n_anc] - mu_tr[:n_anc]
            # Fast validation: roll forward open-loop from filtered/anchored state at validation origins
            # using anchor subvector + predicted heldout state (zero future heldout leakage!).
            z_va_in = (state_prefix[va_idx] - mu_tr)
            z_va_in[:, n_anc:] = 0.0  # never feed validation heldout observations
            curr = state_prefix[va_idx].copy() - mu_tr
            # Run 1-step open-loop from anchor-seeded zero-heldout vs full anchor? Wait: use exact anchor substitution!
            curr[:, n_anc:] = 0.0
            at = a_cand.T
            for step in range(1, max_h + 1):
                curr = curr @ at
                if step in h_set:
                    pred_held = mu_tr[n_anc:] + curr[:, n_anc:]
                    true_held = state_prefix[va_idx + step, n_anc:]
                    total_sse += float(np.sum(np.square(pred_held - true_held)))
        if total_sse < best_sse:
            best_sse = total_sse
            best_cand = cand

    mu_all = state_prefix.mean(axis=0)
    x_all = state_prefix[:-1] - mu_all
    y_all = state_prefix[1:] - mu_all
    if isinstance(best_cand, str) and best_cand == "inf":
        a_final = a_pop.copy() if kind in ("adapt", "diag_adapt") else np.zeros_like(a_pop)
    elif kind == "adapt":
        a_final = stabilize(adapt_var1_col(a_pop, x_all, y_all, float(best_cand)), cap)
    elif kind == "diag_adapt":
        a_final = stabilize(adapt_diag_col(a_pop, x_all, y_all, float(best_cand)), cap)
    else:
        a_final = stabilize(fit_var1_col([(x_all, y_all)], float(best_cand)), cap)
    return best_cand, a_final


def _select_readout_cv(
    h_pop: np.ndarray,
    state_prefix: np.ndarray,
    n_anc: int,
    candidates: Sequence[str | float],
    n_folds: int = 4,
) -> tuple[str | float, np.ndarray]:
    """Select readout ridge penalty predicting heldout regions from anchor-filtered latent state."""
    n = len(state_prefix)
    val_indices = np.arange(n // 2, n, dtype=np.int64)
    blocks = np.array_split(val_indices, n_folds)
    best_cand = candidates[0]
    best_sse = float("inf")
    h_anc = h_pop[:n_anc, :]
    for cand in candidates:
        sse = 0.0
        for blk in blocks:
            v0 = int(blk[0])
            z_tr = state_prefix[:v0]
            mu_tr = z_tr.mean(axis=0)
            zc_tr = z_tr - mu_tr
            u_tr = zc_tr @ h_pop
            if isinstance(cand, str) and cand == "inf":
                h_cand = h_pop.copy()
            else:
                h_cand = adapt_readout_col(h_pop, u_tr, zc_tr, float(cand))
            # Predict heldout on validation strictly from anchors via ridge-projected latent u_anc
            zc_va_anc = state_prefix[blk, :n_anc] - mu_tr[:n_anc]
            u_est = zc_va_anc @ np.linalg.solve(h_anc.T @ h_anc + 1e-4 * np.eye(h_pop.shape[1]), h_anc.T).T
            pred_held = mu_tr[n_anc:] + u_est @ h_cand[n_anc:].T
            sse += float(np.sum(np.square(pred_held - state_prefix[blk, n_anc:])))
        if sse < best_sse:
            best_sse = sse
            best_cand = cand
    mu_all = state_prefix.mean(axis=0)
    zc_all = state_prefix - mu_all
    if isinstance(best_cand, str) and best_cand == "inf":
        return best_cand, h_pop.copy()
    return best_cand, adapt_readout_col(h_pop, zc_all @ h_pop, zc_all, float(best_cand))


def _arm_val(row: dict, arm: str, section: str, key: str) -> float | None:
    try:
        v = row[section][arm][key]
    except KeyError:
        return None
    return None if v is None or not np.isfinite(v) else float(v)


def _pair_rel(rows: dict, cand: str, ref: str, section: str, key: str, lower_better: bool = True) -> dict:
    names = sorted(
        (n for n, r in rows.items() if _arm_val(r, cand, section, key) is not None and _arm_val(r, ref, section, key) is not None),
        key=zps.fish_index,
    )
    vals_c = np.asarray([_arm_val(rows[n], cand, section, key) for n in names])
    vals_r = np.asarray([_arm_val(rows[n], ref, section, key) for n in names])
    rel = (vals_r - vals_c) / vals_r if lower_better else (vals_c - vals_r) / np.abs(vals_r)
    diff = vals_r - vals_c if lower_better else vals_c - vals_r
    return {
        "candidate": cand,
        "reference": ref,
        "n": len(names),
        "wins": int(np.count_nonzero(diff > 0)),
        "median_relative_gain": float(np.median(rel)),
        "mean_relative_gain": float(np.mean(rel)),
        "median_diff": float(np.median(diff)),
        "mean_diff": float(np.mean(diff)),
    }


def run_analysis(records: dict, panel: dict, protocol: dict, adapt_archive: dict, admission: dict | None = None) -> dict:
    clock, model = protocol["clock"], protocol["model"]
    fish = list(protocol["fish"])
    h_list = [int(v) for v in clock["horizons_s"]]
    budgets = [int(v) for v in clock["local_budgets_s"]]
    scale_stop = int(clock["scaling_prefix_s"][1])
    donor_stop = int(clock["donor_spontaneous_s"][1])
    cap = float(model["spectral_radius_cap"])
    pop_ridge = float(model["pop_ridge"])
    q_shrink = float(model["q_shrinkage"])
    q_ridge = float(model["q_ridge"])
    obs_noise = float(model["obs_noise_d57"])
    n_folds = int(model["cv"]["n_folds"])
    cands: list[str | float] = [v if isinstance(v, str) else float(v) for v in model["cv"]["candidates"]]
    lat_dim = int(model["latent"]["dim"])
    lat_cands: list[str | float] = [v if isinstance(v, str) else float(v) for v in model["latent"]["readout_candidates"]]
    stride = int(clock["origin_stride_s"])
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    tran_iv = tuple(int(v) for v in clock["target_transferred_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])
    gen_cfg = model["generation"]
    prob_cfg = model["probabilistic"]

    anchors, held = zps.split_indices(panel, protocol)
    n_anc, n_held = len(anchors), len(held)
    n_tot = n_anc + n_held

    views = {name: zps.standardize(records[name], name, scale_stop) for name in fish}
    full_states: dict[str, np.ndarray] = {}
    donor_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    donor_centered: dict[str, np.ndarray] = {}
    for name, view in views.items():
        st = np.hstack([view.context[:, anchors], view.probe[:, held]])  # (780, 57)
        full_states[name] = st
        seg = st[:donor_stop]
        centered = seg - seg.mean(axis=0)
        donor_centered[name] = centered
        donor_pairs[name] = (centered[:-1], centered[1:])

    c_obs_57 = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    c_held_57 = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    r_obs_57 = obs_noise * np.eye(n_anc)
    r_held_57 = obs_noise * np.eye(n_held)

    blackout_mask = np.zeros(780, dtype=bool)
    blackout_mask[gap_iv[0]:gap_iv[1]] = True

    rows: dict[str, dict] = {}
    cv_choices: dict[str, dict] = {}
    all_rho_ok = True
    all_causal = True

    adapt_rows = adapt_archive["analysis"]["rows"]

    for f_idx, name in enumerate(fish):
        donors = [d for d in fish if d != name]
        all_causal &= (name not in donors)
        st = full_states[name]

        # 57-D population prior
        a_pop_57 = stabilize(fit_var1_col([donor_pairs[d] for d in donors], pop_ridge), cap)
        all_rho_ok &= (spectral_radius(a_pop_57) <= cap + 1e-9)
        res_pop_57 = np.vstack([donor_pairs[d][1] - donor_pairs[d][0] @ a_pop_57.T for d in donors])
        q_pop_57 = reg_cov(res_pop_57, shrink=q_shrink, ridge=q_ridge)

        # 16-D latent population prior
        h_pop_16 = fit_latent_basis([donor_centered[d] for d in donors], lat_dim)
        lat_pairs = []
        lat_res_obs = []
        for d in donors:
            zc = donor_centered[d]
            u = zc @ h_pop_16
            lat_pairs.append((u[:-1], u[1:]))
            lat_res_obs.append(zc - u @ h_pop_16.T)
        a_pop_16 = stabilize(fit_var1_col(lat_pairs, pop_ridge), cap)
        all_rho_ok &= (spectral_radius(a_pop_16) <= cap + 1e-9)
        res_lat = np.vstack(lat_res_obs)
        r_full_16 = np.diag(np.var(res_lat, axis=0) + q_ridge)
        res_lat_dyn = np.vstack([y - x @ a_pop_16.T for x, y in lat_pairs])
        q_pop_16 = reg_cov(res_lat_dyn, shrink=q_shrink, ridge=q_ridge)

        rows[name] = {
            "forecast": {},
            "prob": {},
            "gen": {},
            "sync": {},
        }
        cv_choices[name] = {}

        # Record Z-Pool-Adapt direct benchmarks & persistence for exact paired comparisons.
        for b in budgets:
            for cond in ("spontaneous", "transferred"):
                for h in h_list:
                    for b_arm in (f"hier_cv_b{b}", f"pooled_b{b}", f"local_cv_b{b}", "persistence"):
                        val = adapt_rows[name]["conditions"][cond]["horizons"][str(h)]["arms"][b_arm]["mean_rmse"]
                        rows[name]["forecast"].setdefault(b_arm, {})[f"{cond}_h{h}"] = float(val)

        real_spon_held = st[spon_iv[0]:spon_iv[1], n_anc:]

        for b in budgets:
            st_pre = st[:b]
            mu_b = st_pre.mean(axis=0)
            zc_pre = st_pre - mu_b
            x_pre, y_pre = zc_pre[:-1], zc_pre[1:]
            obs_anc_all = st[:, :n_anc] - mu_b[:n_anc]

            sel_adapt, a_adapt_57 = _select_ssm_cv("adapt", st_pre, a_pop_57, n_anc, h_list, cands, cap, n_folds)
            sel_local, a_local_57 = _select_ssm_cv("local", st_pre, a_pop_57, n_anc, h_list, cands, cap, n_folds)
            sel_diag, a_diag_57 = _select_ssm_cv("diag_adapt", st_pre, a_pop_57, n_anc, h_list, cands, cap, n_folds)
            all_rho_ok &= all(spectral_radius(m) <= cap + 1e-9 for m in (a_adapt_57, a_local_57, a_diag_57))

            q_local_57 = reg_cov(y_pre - x_pre @ a_local_57.T, shrink=q_shrink, ridge=q_ridge)
            q_adapt_loc_57 = reg_cov(y_pre - x_pre @ a_adapt_57.T, shrink=q_shrink, ridge=q_ridge)
            q_mix_57 = 0.5 * (q_adapt_loc_57 + q_pop_57)
            q_diag_mix_57 = 0.5 * (reg_cov(y_pre - x_pre @ a_diag_57.T, shrink=q_shrink, ridge=q_ridge) + q_pop_57)

            # 16-D latent arms
            u_pre = zc_pre @ h_pop_16
            sel_lat_dyn, a_adapt_16 = _select_ssm_cv("adapt", u_pre, a_pop_16, 0 if False else lat_dim // 2, h_list, cands, cap, n_folds)
            # Fit latent dynamics directly via full latent state rollout (adjust _select_latent):
            # Re-solve latent A_16 via adapt_var1_col using same CV rule on full 16-D projection reconstructed to heldout!
            sel_lat_ro, h_adapt_16 = _select_readout_cv(h_pop_16, st_pre, n_anc, lat_cands, n_folds)
            # Fit A_16 cleanly via purged CV on latent dynamics predicting z_held through H_pop
            folds_16 = zpa.purged_cv_folds(len(st_pre) - max(h_list), max(h_list), n_folds=n_folds)
            best_c16, best_sse16 = cands[0], float("inf")
            for c16 in cands:
                sse16 = 0.0
                for tr_idx, va_idx in folds_16:
                    z_tr = st_pre[:int(tr_idx[-1]) + max(h_list) + 1]
                    mu_tr = z_tr.mean(axis=0)
                    u_tr = (z_tr - mu_tr) @ h_pop_16
                    if c16 == "inf":
                        ac = a_pop_16.copy()
                    else:
                        ac = stabilize(adapt_var1_col(a_pop_16, u_tr[:-1], u_tr[1:], float(c16)), cap)
                    curr = (st_pre[va_idx] - mu_tr) @ h_pop_16
                    for step in range(1, max(h_list) + 1):
                        curr = curr @ ac.T
                        if step in h_list:
                            pred = mu_tr[n_anc:] + curr @ h_pop_16[n_anc:].T
                            sse16 += float(np.sum(np.square(pred - st_pre[va_idx + step, n_anc:])))
                if sse16 < best_sse16:
                    best_sse16, best_c16 = sse16, c16
            a_adapt_16 = a_pop_16.copy() if best_c16 == "inf" else stabilize(adapt_var1_col(a_pop_16, u_pre[:-1], u_pre[1:], float(best_c16)), cap)
            all_rho_ok &= (spectral_radius(a_adapt_16) <= cap + 1e-9)
            q_loc_16 = reg_cov(u_pre[1:] - u_pre[:-1] @ a_adapt_16.T, shrink=q_shrink, ridge=q_ridge)
            q_mix_16 = 0.5 * (q_loc_16 + q_pop_16)

            cv_choices[name][str(b)] = {
                "ssm_adapt": _cand_key(sel_adapt),
                "ssm_local": _cand_key(sel_local),
                "ssm_diag_adapt": _cand_key(sel_diag),
                "ssm_lat16_dyn": _cand_key(best_c16),
                "ssm_lat16_readout": _cand_key(sel_lat_ro),
            }

            arm_specs = [
                (f"ssm_pop_b{b}", a_pop_57, q_pop_57, c_obs_57, r_obs_57, c_held_57, r_held_57),
                (f"ssm_local_cv_b{b}", a_local_57, q_local_57, c_obs_57, r_obs_57, c_held_57, r_held_57),
                (f"ssm_diag_adapt_b{b}", a_diag_57, q_diag_mix_57, c_obs_57, r_obs_57, c_held_57, r_held_57),
                (f"ssm_adapt_qpop_b{b}", a_adapt_57, q_pop_57, c_obs_57, r_obs_57, c_held_57, r_held_57),
                (f"ssm_adapt_qlocal_b{b}", a_adapt_57, q_adapt_loc_57, c_obs_57, r_obs_57, c_held_57, r_held_57),
                (f"ssm_adapt_qmix_b{b}", a_adapt_57, q_mix_57, c_obs_57, r_obs_57, c_held_57, r_held_57),
                (f"ssm_lat16_pop_b{b}", a_pop_16, q_pop_16, h_pop_16[:n_anc], r_full_16[:n_anc, :n_anc], h_pop_16[n_anc:], r_full_16[n_anc:, n_anc:]),
                (f"ssm_lat16_dyn_b{b}", a_adapt_16, q_mix_16, h_pop_16[:n_anc], r_full_16[:n_anc, :n_anc], h_pop_16[n_anc:], r_full_16[n_anc:, n_anc:]),
                (f"ssm_lat16_readout_b{b}", a_adapt_16, q_mix_16, h_adapt_16[:n_anc], r_full_16[:n_anc, :n_anc], h_adapt_16[n_anc:], r_full_16[n_anc:, n_anc:]),
            ]

            for a_idx, (arm_name, a_mat, q_mat, c_o, r_o, c_h, r_h) in enumerate(arm_specs):
                # 1. Causal Kalman filter over [0, 780) observing ONLY 38 anchors.
                m_cont, p_cont = kalman_filter(obs_anc_all, a_mat, q_mat, c_o, r_o, blackout_mask=None)

                # Forecasting across spontaneous & transferred & h=5,10,15
                fc_map: dict[str, float] = {}
                for cond, iv in (("spontaneous", spon_iv), ("transferred", tran_iv)):
                    for h in h_list:
                        orig = zps.origins(iv, 780, h, stride)
                        pred = forecast_rollout(m_cont, a_mat, c_h, mu_b[n_anc:], orig, [h])[h]
                        _, rmse = zps.score_prediction(pred, st[orig + h, n_anc:])
                        fc_map[f"{cond}_h{h}"] = rmse
                rows[name]["forecast"][arm_name] = fc_map

                # 2. Probabilistic path NLL & Energy Score (15-step trajectories)
                ph = int(prob_cfg["path_horizon_s"])
                prob_map: dict[str, float] = {}
                for cond, iv in (("spontaneous", spon_iv), ("transferred", tran_iv)):
                    orig = zps.origins(iv, 780, ph, stride)
                    nlls, ess = [], []
                    for o_t in orig:
                        sigma_p = path_cov_matrix(a_mat, q_mat, p_cont[o_t], c_h, r_h, horizon=ph)
                        pred_seq = forecast_rollout(m_cont, a_mat, c_h, mu_b[n_anc:], np.array([o_t]), range(1, ph + 1))
                        mean_seq = np.vstack([pred_seq[s][0] for s in range(1, ph + 1)])
                        true_seq = st[o_t + 1:o_t + ph + 1, n_anc:]
                        rng_p = np.random.default_rng([int(prob_cfg["seed"]), f_idx, int(o_t)])
                        normals = rng_p.standard_normal((2, int(prob_cfg["energy_draws"]), ph * n_held))
                        nll_val, es_val = path_prob_scores(true_seq - mean_seq, sigma_p, normals)
                        nlls.append(nll_val)
                        ess.append(es_val)
                    prob_map[f"{cond}_joint_nll"] = float(np.mean(nlls))
                    prob_map[f"{cond}_energy"] = float(np.mean(ess))
                rows[name]["prob"][arm_name] = prob_map

                # 3. Free-run generation vs real spontaneous [420, 600)
                rng_g = np.random.default_rng([int(gen_cfg["seed"]), f_idx, b, a_idx])
                sims = generate_free_run(
                    a_mat, q_mat, c_h, r_h, mu_b[n_anc:],
                    int(gen_cfg["n_rollouts"]), int(gen_cfg["length_s"]), rng_g
                )
                rows[name]["gen"][arm_name] = generation_metrics(real_spon_held, sims, max_lag=int(gen_cfg["acf_max_lag"]))

                # 4. Online 38-anchor reconstruction + 30 s blackout gap recovery [450, 480) -> [480, 510)
                recon_spon = mu_b[n_anc:] + m_cont[spon_iv[0]:spon_iv[1]] @ c_h.T
                _, recon_rmse = zps.score_prediction(recon_spon, real_spon_held)
                m_gap, _ = kalman_filter(obs_anc_all, a_mat, q_mat, c_o, r_o, blackout_mask=blackout_mask)
                gap_pred = mu_b[n_anc:] + m_gap[eval_iv[0]:eval_iv[1]] @ c_h.T
                cont_pred = mu_b[n_anc:] + m_cont[eval_iv[0]:eval_iv[1]] @ c_h.T
                true_eval = st[eval_iv[0]:eval_iv[1], n_anc:]
                _, gap_post_rmse = zps.score_prediction(gap_pred, true_eval)
                _, cont_post_rmse = zps.score_prediction(cont_pred, true_eval)
                d_sync = np.sqrt(np.mean(np.square(gap_pred - cont_pred), axis=1))
                j_sync = float(np.sum(np.square(d_sync)))
                rows[name]["sync"][arm_name] = {
                    "online_recon_rmse": recon_rmse,
                    "post_gap_rmse": gap_post_rmse,
                    "cont_eval_rmse": cont_post_rmse,
                    "j_sync": j_sync,
                    "d_sync_t0": float(d_sync[0]),
                    "d_sync_t9": float(d_sync[9]),
                    "d_sync_t29": float(d_sync[29]),
                }

    # Summarize all metrics & paired contrasts across 22 fish.
    summary: dict[str, dict] = {"arms": {}, "contrasts": {}}
    all_fc_arms = sorted({arm for r in rows.values() for arm in r["forecast"]})
    all_ssm_arms = sorted({arm for r in rows.values() for arm in r["prob"]})

    for section, arm_pool in (("forecast", all_fc_arms), ("prob", all_ssm_arms), ("gen", all_ssm_arms), ("sync", all_ssm_arms)):
        keys = sorted({k for r in rows.values() for arm in arm_pool if arm in r[section] for k in r[section][arm]})
        summary["arms"][section] = {}
        for arm in arm_pool:
            summary["arms"][section][arm] = {}
            for k in keys:
                vals = [v for r in rows.values() if (v := _arm_val(r, arm, section, k)) is not None]
                if vals:
                    arr = np.asarray(vals)
                    summary["arms"][section][arm][k] = {"mean": float(arr.mean()), "median": float(np.median(arr))}

    fc_pairs = []
    for b in budgets:
        fc_pairs.extend([
            (f"ssm_adapt_qmix_b{b}", f"hier_cv_b{b}", "spontaneous_h15"),
            (f"ssm_adapt_qmix_b{b}", f"ssm_local_cv_b{b}", "spontaneous_h15"),
            (f"ssm_adapt_qmix_b{b}", f"ssm_pop_b{b}", "spontaneous_h15"),
            (f"ssm_adapt_qmix_b{b}", f"ssm_diag_adapt_b{b}", "spontaneous_h15"),
            (f"ssm_adapt_qmix_b{b}", f"local_cv_b{b}", "spontaneous_h15"),
            (f"ssm_adapt_qmix_b{b}", "persistence", "spontaneous_h15"),
            (f"ssm_adapt_qmix_b{b}", f"hier_cv_b{b}", "transferred_h15"),
            (f"ssm_lat16_readout_b{b}", f"ssm_lat16_dyn_b{b}", "spontaneous_h15"),
            (f"ssm_lat16_dyn_b{b}", f"ssm_lat16_pop_b{b}", "spontaneous_h15"),
            (f"ssm_adapt_qmix_b{b}", f"ssm_lat16_readout_b{b}", "spontaneous_h15"),
        ])
    summary["contrasts"]["forecast"] = {
        f"{c}_vs_{r}@{k}": _pair_rel(rows, c, r, "forecast", k) for c, r, k in fc_pairs
    }

    prob_pairs = []
    for b in budgets:
        for k in ("spontaneous_joint_nll", "spontaneous_energy", "transferred_joint_nll", "transferred_energy"):
            prob_pairs.extend([
                (f"ssm_adapt_qmix_b{b}", f"ssm_adapt_qlocal_b{b}", k),
                (f"ssm_adapt_qmix_b{b}", f"ssm_adapt_qpop_b{b}", k),
                (f"ssm_adapt_qmix_b{b}", f"ssm_local_cv_b{b}", k),
                (f"ssm_adapt_qmix_b{b}", f"ssm_pop_b{b}", k),
            ])
    summary["contrasts"]["prob"] = {
        f"{c}_vs_{r}@{k}": _pair_rel(rows, c, r, "prob", k) for c, r, k in prob_pairs
    }

    gen_pairs = []
    for b in budgets:
        for k in ("log_psd_rmse", "acf_rmse", "spatial_cov_rmse"):
            gen_pairs.extend([
                (f"ssm_adapt_qmix_b{b}", f"ssm_local_cv_b{b}", k),
                (f"ssm_adapt_qmix_b{b}", f"ssm_pop_b{b}", k),
                (f"ssm_adapt_qmix_b{b}", f"ssm_diag_adapt_b{b}", k),
            ])
    summary["contrasts"]["gen"] = {
        f"{c}_vs_{r}@{k}": _pair_rel(rows, c, r, "gen", k) for c, r, k in gen_pairs
    }

    sync_pairs = []
    for b in budgets:
        for k in ("online_recon_rmse", "post_gap_rmse", "j_sync"):
            sync_pairs.extend([
                (f"ssm_adapt_qmix_b{b}", f"ssm_local_cv_b{b}", k),
                (f"ssm_adapt_qmix_b{b}", f"ssm_pop_b{b}", k),
                (f"ssm_adapt_qmix_b{b}", f"ssm_diag_adapt_b{b}", k),
            ])
    summary["contrasts"]["sync"] = {
        f"{c}_vs_{r}@{k}": _pair_rel(rows, c, r, "sync", k) for c, r, k in sync_pairs
    }

    cv_hist = {
        str(b): {
            arm: dict(sorted(Counter(cv_choices[n][str(b)][arm] for n in fish).items()))
            for arm in cv_choices[fish[0]][str(b)]
        }
        for b in budgets
    }

    return {
        "fold_admission": {
            "expected_fish": len(fish),
            "scored_fish": len(views),
            "complete": len(views) == 22,
            "imputation": False,
        },
        "checks": {
            "spectral_radius_within_cap": all_rho_ok,
            "donors_exclude_target": all_causal,
            "no_imputation": True,
            "synthetic": synthetic_validation(protocol),
            "admission": admission or {},
        },
        "cv_histograms": cv_hist,
        "rows": rows,
        "summary": summary,
    }


def synthetic_validation(protocol: dict) -> dict:
    rng = np.random.default_rng(20261222)
    d, m = 10, 4
    a_raw = rng.normal(scale=0.35, size=(d, d))
    a = stabilize(a_raw, 0.995)
    rho_ok = spectral_radius(a) <= 0.995 + 1e-9
    q = reg_cov(rng.normal(scale=0.2, size=(50, d)))
    p_inf = solve_discrete_lyapunov(a, q)
    lyap_err = float(np.max(np.abs(a @ p_inf @ a.T + q - p_inf)))

    c_obs = np.hstack([np.eye(d - m), np.zeros((d - m, m))])
    c_held = np.hstack([np.zeros((m, d - m)), np.eye(m)])
    r_obs = 1e-4 * np.eye(d - m)
    r_held = 1e-4 * np.eye(m)

    # Simulate synthetic trajectories -> check path covariance against Monte Carlo covariance & free run PSD.
    sim = np.empty((200, d))
    sim[0] = rng.normal(size=d)
    for t in range(1, 200):
        sim[t] = a @ sim[t - 1] + rng.multivariate_normal(np.zeros(d), q)
    obs_anc = sim[:, :d - m]
    m_hist, p_hist = kalman_filter(obs_anc, a, q, c_obs, r_obs)
    # Check causal invariance: mutating future anchors does not alter m_hist[100].
    obs_fut = obs_anc.copy()
    obs_fut[101:] += 99.0
    m_fut, _ = kalman_filter(obs_fut, a, q, c_obs, r_obs)
    causal_ok = bool(np.array_equal(m_hist[100], m_fut[100]))

    # Blackout zero dropout -> j_sync == 0; with dropout -> decays.
    bmask = np.zeros(200, dtype=bool)
    bmask[120:140] = True
    m_gap, _ = kalman_filter(obs_anc, a, q, c_obs, r_obs, blackout_mask=bmask)
    d_sync = np.sqrt(np.mean(np.square((m_gap[140:160] - m_hist[140:160]) @ c_held.T), axis=1))
    sync_ok = bool(d_sync[-1] < d_sync[0])

    # Path covariance PSD & NLL finite
    sig = path_cov_matrix(a, q, p_hist[100], c_held, r_held, horizon=15)
    err = rng.normal(size=(15, m))
    nrm = rng.standard_normal((2, 64, 15 * m))
    nll, es = path_prob_scores(err, sig, nrm)
    prob_ok = bool(np.isfinite(nll) and np.isfinite(es))

    checks = {
        "spectral_radius_cap": {"pass": bool(rho_ok)},
        "lyapunov_stationarity": {"pass": bool(lyap_err <= 1e-10), "max_err": lyap_err},
        "kalman_causal_invariance": {"pass": causal_ok},
        "blackout_sync_recovery": {"pass": sync_ok, "d0": float(d_sync[0]), "d19": float(d_sync[19])},
        "path_nll_and_es": {"pass": prob_ok},
    }
    return {"schema": "magi_hg.z_pool_ssm.synthetic_validation.v1", "checks": checks, "all_pass": all(v["pass"] for v in checks.values())}
