"""Sealed Z-Pool-Realization model: S0 (1-step SSM), S1 (multi-horizon dynamics), S2 (AR(p) companion), S3 (Ho-Kalman Hankel), S4 (matched direct)."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize

from . import z_pool_adapt_model as zpa
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm


def _pair_rel(rows: dict, cand: str, ref: str, cond: str, h: int) -> dict:
    key = f"{cond}_h{h}"
    vals_c = np.array([float(rows[f]["forecast"][cand][key]) for f in rows], dtype=float)
    vals_r = np.array([float(rows[f]["forecast"][ref][key]) for f in rows], dtype=float)
    diffs = vals_r - vals_c
    pcts = np.where(vals_r > 1e-12, 100.0 * diffs / vals_r, np.nan)
    valid_pct = np.all(np.isfinite(pcts))
    return {
        "n_fish": int(len(rows)),
        "wins": int(np.sum(diffs > 0.0)),
        "mean_cand": float(np.mean(vals_c)),
        "mean_ref": float(np.mean(vals_r)),
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "mean_rel_pct": float(np.mean(pcts)) if valid_pct else None,
        "median_rel_pct": float(np.median(pcts)) if valid_pct else None,
    }


def sufficient_stats_multihorizon(
    blocks: Sequence[np.ndarray], horizons: Sequence[int], weight_norm: bool = True
) -> tuple[np.ndarray, dict[int, np.ndarray], float]:
    """Compute common-origin second-moment statistics X^T X and Y_h^T X across blocks."""
    h_max = max(int(h) for h in horizons)
    xs = []
    ys: dict[int, list[np.ndarray]] = {int(h): [] for h in horizons}
    for blk in blocks:
        if blk.shape[0] <= h_max:
            continue
        xs.append(blk[: blk.shape[0] - h_max])
        for h in horizons:
            hi = int(h)
            ys[hi].append(blk[hi : blk.shape[0] - h_max + hi])
    if not xs:
        raise ValueError("Insufficient sequence length for multi-horizon statistics.")
    x_all = np.vstack(xs)
    n = float(x_all.shape[0])
    denom = n if weight_norm else 1.0
    s_xx = (x_all.T @ x_all) / denom
    s_yx: dict[int, np.ndarray] = {}
    y_energy = 0.0
    for h in horizons:
        hi = int(h)
        y_all = np.vstack(ys[hi])
        s_yx[hi] = (y_all.T @ x_all) / denom
        y_energy += float(np.sum(np.square(y_all))) / denom
    return s_xx, s_yx, y_energy / float(len(horizons))


def s1_loss_and_grad(
    a_flat: np.ndarray,
    dim: int,
    s_xx: np.ndarray,
    s_yx: dict[int, np.ndarray],
    horizons: Sequence[int],
    y_energy: float,
    ridge: float,
    prior_a: np.ndarray | None,
) -> tuple[float, np.ndarray]:
    """Exact analytical objective and gradient for multi-horizon MSE + Frobenius ridge."""
    a = a_flat.reshape(dim, dim)
    h_list = sorted(int(h) for h in horizons)
    h_max = h_list[-1]
    h_set = set(h_list)
    inv_nh = 1.0 / float(len(h_list))

    # Forward powers: p_mats[k] = A^k
    p_mats = [np.eye(dim, dtype=float)]
    for _ in range(1, h_max + 1):
        p_mats.append(p_mats[-1] @ a)

    loss = float(y_energy) * inv_nh
    g_mats: dict[int, np.ndarray] = {}
    for h in h_list:
        p_h = p_mats[h]
        ps = p_h @ s_xx
        syx = s_yx[h]
        term = float(np.sum(p_h * ps) - 2.0 * np.sum(p_h * syx))
        loss += inv_nh * term
        g_mats[h] = 2.0 * inv_nh * (ps - syx)

    # Reverse adjoint sweep
    grad = np.zeros((dim, dim), dtype=float)
    adj = np.zeros((dim, dim), dtype=float)
    for step in range(h_max, 0, -1):
        if step in h_set:
            adj = adj + g_mats[step]
        grad = grad + p_mats[step - 1].T @ adj
        if step > 1:
            adj = adj @ a.T

    if ridge > 0.0:
        diff = a if prior_a is None else (a - prior_a)
        loss += ridge * float(np.sum(np.square(diff)))
        grad += 2.0 * ridge * diff
    return float(loss), grad.ravel()


def fit_s1_multi_horizon(
    s_xx: np.ndarray,
    s_yx: dict[int, np.ndarray],
    horizons: Sequence[int],
    init_a: np.ndarray,
    ridge: float,
    prior_a: np.ndarray | None = None,
    maxiter: int = 120,
    cap: float = 0.995,
) -> np.ndarray:
    """Optimize full-state multi-horizon transition matrix A via analytical L-BFGS-B."""
    dim = init_a.shape[0]
    res = minimize(
        lambda x: s1_loss_and_grad(x, dim, s_xx, s_yx, horizons, 0.0, ridge, prior_a),
        init_a.ravel().copy(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": int(maxiter), "ftol": 1e-10, "gtol": 1e-7},
    )
    a_opt = res.x.reshape(dim, dim)
    return zsm.stabilize(a_opt, cap=cap)


def fit_arp_companion(
    blocks: Sequence[np.ndarray],
    p: int,
    ridge: float,
    prior_top: np.ndarray | None = None,
    cap: float = 0.995,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit AR(p) block [z_t; ...; z_{t-p+1}] transition and build stabilized companion (57*p, 57*p)."""
    dim = blocks[0].shape[1]
    xs, ys = [], []
    for blk in blocks:
        if blk.shape[0] <= p:
            continue
        lag_cols = [blk[p - 1 - k : blk.shape[0] - 1 - k] for k in range(p)]
        xs.append(np.hstack(lag_cols))
        ys.append(blk[p:])
    x_all = np.vstack(xs)
    y_all = np.vstack(ys)
    xtx = x_all.T @ x_all + ridge * np.eye(dim * p)
    xty = x_all.T @ y_all
    if prior_top is not None:
        # prior_top has shape (dim, dim * p)
        xty = xty + ridge * prior_top.T
    w_top = np.linalg.solve(xtx, xty).T  # (dim, dim * p)
    a_comp = np.zeros((dim * p, dim * p), dtype=float)
    a_comp[:dim, :] = w_top
    if p > 1:
        a_comp[dim:, :-dim] = np.eye(dim * (p - 1), dtype=float)
    a_comp = zsm.stabilize(a_comp, cap=cap)
    w_top_stab = a_comp[:dim, :]
    res = y_all - x_all @ w_top_stab.T
    q_top = zsm.reg_cov(res, shrink=0.5, ridge=1e-4)
    return w_top_stab, a_comp, q_top


def kalman_filter_arp(
    obs_anc: np.ndarray,
    a_comp: np.ndarray,
    q_top: np.ndarray,
    dim: int,
    n_anc: int,
    r_obs: np.ndarray,
) -> np.ndarray:
    """Causal Kalman filter for lag-augmented AR(p) companion model observing only first n_anc coords."""
    t_len = obs_anc.shape[0]
    state_dim = a_comp.shape[0]
    p = state_dim // dim
    q_full = np.zeros((state_dim, state_dim), dtype=float)
    q_full[:dim, :dim] = q_top
    p_cov = solve_discrete_lyapunov(a_comp, q_full)
    p_cov = 0.5 * (p_cov + p_cov.T)
    w_top = a_comp[:dim, :]
    m = np.zeros(state_dim, dtype=float)
    means = np.zeros((t_len, state_dim), dtype=float)
    for t in range(t_len):
        if t > 0:
            m_next = np.empty_like(m)
            m_next[:dim] = w_top @ m
            if p > 1:
                m_next[dim:] = m[:-dim]
            m = m_next

            # Sparse companion covariance prediction: A P A^T + blkdiag(Q_top, 0)
            wp = w_top @ p_cov  # (dim, state_dim)
            p_next = np.empty_like(p_cov)
            p_next[:dim, :dim] = wp @ w_top.T + q_top
            if p > 1:
                shift_top = wp[:, :-dim]  # (dim, (p-1)*dim)
                p_next[:dim, dim:] = shift_top
                p_next[dim:, :dim] = shift_top.T
                p_next[dim:, dim:] = p_cov[:-dim, :-dim]
            p_cov = 0.5 * (p_next + p_next.T)

        s_mat = p_cov[:n_anc, :n_anc] + r_obs
        s_mat = 0.5 * (s_mat + s_mat.T)
        k_gain = np.linalg.solve(s_mat, p_cov[:n_anc, :]).T
        innov = obs_anc[t] - m[:n_anc]
        m = m + k_gain @ innov
        # Joseph form without dense (state_dim x state_dim)^2 matmuls:
        # U = (I - K C) P = P - K @ P[:n_anc, :]
        u_cov = p_cov - k_gain @ p_cov[:n_anc, :]
        p_cov = u_cov - u_cov[:, :n_anc] @ k_gain.T + k_gain @ (r_obs @ k_gain.T)
        p_cov = 0.5 * (p_cov + p_cov.T)
        means[t] = m
    return means


def estimate_markov_common(
    blocks: Sequence[np.ndarray],
    n_anc: int,
    max_h: int,
    ridge: float,
    prior_markov: Sequence[np.ndarray] | None = None,
) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray]]:
    """Estimate matched common-origin Markov parameters M_h: R^{n_anc} -> R^{n_held} for h=1..max_h."""
    xs = []
    ys_h: list[list[np.ndarray]] = [[] for _ in range(max_h)]
    for blk in blocks:
        if blk.shape[0] <= max_h:
            continue
        xs.append(blk[: blk.shape[0] - max_h, :n_anc])
        for h in range(1, max_h + 1):
            ys_h[h - 1].append(blk[h : blk.shape[0] - max_h + h, n_anc:])
    x_all = np.vstack(xs)
    s_uu = x_all.T @ x_all
    sys_reg = s_uu + ridge * np.eye(n_anc)
    markovs: list[np.ndarray] = []
    s_yu_list: list[np.ndarray] = []
    for h_idx in range(max_h):
        y_all = np.vstack(ys_h[h_idx])
        s_yu = y_all.T @ x_all  # (n_held, n_anc)
        s_yu_list.append(s_yu)
        rhs = s_yu.T
        if prior_markov is not None:
            rhs = rhs + ridge * prior_markov[h_idx].T
        m_h = np.linalg.solve(sys_reg, rhs).T  # (n_held, n_anc)
        markovs.append(m_h)
    return markovs, s_uu, s_yu_list


def ho_kalman_realization(
    markov_seq: Sequence[np.ndarray],
    block_rows: int,
    block_cols: int,
    rank: int,
    cap: float = 0.995,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Ho-Kalman realization on M_1..M_L (needs L >= block_rows + block_cols - 1).

    Uses shift-invariance on observability matrix O_r so only M_1..M_{p+q-1} are needed.
    """
    n_y, n_u = markov_seq[0].shape
    needed = block_rows + block_cols - 1
    if len(markov_seq) < needed:
        raise ValueError(f"Need at least {needed} Markov blocks, got {len(markov_seq)}")

    h0 = np.zeros((block_rows * n_y, block_cols * n_u), dtype=float)
    for i in range(block_rows):
        for j in range(block_cols):
            h0[i * n_y : (i + 1) * n_y, j * n_u : (j + 1) * n_u] = markov_seq[i + j]

    u, s, vt = np.linalg.svd(h0, full_matrices=False)
    r_eff = min(int(rank), len(s))
    s_r = np.maximum(s[:r_eff], 1e-12)
    sqrt_s = np.sqrt(s_r)
    obs_mat = u[:, :r_eff] * sqrt_s[None, :]
    ctrl_mat = sqrt_s[:, None] * vt[:r_eff, :]

    h_out = obs_mat[:n_y, :]
    g_in = ctrl_mat[:, :n_u]
    o_up = obs_mat[:-n_y, :]
    o_down = obs_mat[n_y:, :]
    a_r = np.linalg.pinv(o_up) @ o_down
    a_r = zsm.stabilize(a_r, cap=cap)

    recon: list[np.ndarray] = []
    a_pow = np.eye(r_eff, dtype=float)
    for h_idx in range(len(markov_seq)):
        if h_idx > 0:
            a_pow = a_pow @ a_r
        recon.append(h_out @ a_pow @ g_in)
    return h_out, a_r, g_in, s, recon


def _eval_markov_rollout(
    st: np.ndarray,
    mu_b: np.ndarray,
    n_anc: int,
    markovs: Sequence[np.ndarray],
    horizons: Sequence[int],
    spon_iv: tuple[int, int],
    tran_iv: tuple[int, int],
    stride: int,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for cond, iv in (("spontaneous", spon_iv), ("transferred", tran_iv)):
        for h in horizons:
            orig = zps.origins(iv, st.shape[0], h, stride)
            u = st[orig, :n_anc] - mu_b[:n_anc]
            pred = mu_b[n_anc:] + u @ markovs[h - 1].T
            _, rmse = zps.score_prediction(pred, st[orig + h, n_anc:])
            out[f"{cond}_h{h}"] = rmse
    return out


def _eval_kalman_rollout(
    st: np.ndarray,
    mu_b: np.ndarray,
    n_anc: int,
    m_cont: np.ndarray,
    a_mat: np.ndarray,
    c_held: np.ndarray,
    horizons: Sequence[int],
    spon_iv: tuple[int, int],
    tran_iv: tuple[int, int],
    stride: int,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for cond, iv in (("spontaneous", spon_iv), ("transferred", tran_iv)):
        for h in horizons:
            orig = zps.origins(iv, st.shape[0], h, stride)
            preds = zsm.forecast_rollout(m_cont, a_mat, c_held, mu_b[n_anc:], orig, [h])[h]
            _, rmse = zps.score_prediction(preds, st[orig + h, n_anc:])
            out[f"{cond}_h{h}"] = rmse
    return out


def _select_s1_cv(
    st_pre: np.ndarray,
    a_pop: np.ndarray,
    n_anc: int,
    train_horizons: Sequence[int],
    eval_horizons: Sequence[int],
    candidates: Sequence[str | float],
    cap: float,
    n_folds: int,
    maxiter: int,
) -> tuple[str | float, np.ndarray]:
    h_max = max(eval_horizons)
    folds = zpa.purged_cv_folds(len(st_pre) - h_max, h_max, n_folds=n_folds)
    best_cand, best_sse = candidates[0], float("inf")
    for cand in candidates:
        sse = 0.0
        for tr_idx, va_idx in folds:
            # Causal inner training segment up to last training pair end + h_max
            z_tr = st_pre[: int(tr_idx[-1]) + h_max + 1]
            mu_tr = z_tr.mean(axis=0)
            zc_tr = z_tr - mu_tr
            if cand == "inf":
                ac = a_pop.copy()
            else:
                s_xx, s_yx, _ = sufficient_stats_multihorizon([zc_tr], train_horizons)
                ac = fit_s1_multi_horizon(
                    s_xx, s_yx, train_horizons, a_pop, float(cand), prior_a=a_pop, maxiter=maxiter, cap=cap
                )
            # Evaluate from causal filter state observing only 38 anchors inside fold
            q_tr = zsm.reg_cov(zc_tr[1:] - zc_tr[:-1] @ ac.T, shrink=0.5, ridge=1e-4)
            c_o = np.hstack([np.eye(n_anc), np.zeros((n_anc, st_pre.shape[1] - n_anc))])
            c_h = np.hstack([np.zeros((st_pre.shape[1] - n_anc, n_anc)), np.eye(st_pre.shape[1] - n_anc)])
            m_tr, _ = kalman_filter_fast(st_pre[: int(va_idx[-1]) + 1, :n_anc] - mu_tr[:n_anc], ac, q_tr, c_o, 1e-4 * np.eye(n_anc))
            curr = m_tr[va_idx]
            for step in range(1, h_max + 1):
                curr = curr @ ac.T
                if step in eval_horizons:
                    pred = mu_tr[n_anc:] + curr @ c_h.T
                    sse += float(np.sum(np.square(pred - st_pre[va_idx + step, n_anc:])))
        if sse < best_sse:
            best_sse, best_cand = sse, cand

    mu_b = st_pre.mean(axis=0)
    zc_b = st_pre - mu_b
    if best_cand == "inf":
        return best_cand, a_pop.copy()
    s_xx_b, s_yx_b, _ = sufficient_stats_multihorizon([zc_b], train_horizons)
    return best_cand, fit_s1_multi_horizon(
        s_xx_b, s_yx_b, train_horizons, a_pop, float(best_cand), prior_a=a_pop, maxiter=maxiter, cap=cap
    )


def kalman_filter_fast(
    obs_anc: np.ndarray,
    a_mat: np.ndarray,
    q_mat: np.ndarray,
    c_obs: np.ndarray,
    r_obs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Thin alias to zsm.kalman_filter without blackout."""
    return zsm.kalman_filter(obs_anc, a_mat, q_mat, c_obs, r_obs, blackout_mask=None)


def _select_arp_cv(
    st_pre: np.ndarray,
    w_pop: np.ndarray,
    p: int,
    n_anc: int,
    eval_horizons: Sequence[int],
    candidates: Sequence[str | float],
    cap: float,
    n_folds: int,
) -> tuple[str | float, np.ndarray, np.ndarray, np.ndarray]:
    h_max = max(eval_horizons)
    dim = st_pre.shape[1]
    n_held = dim - n_anc
    folds = zpa.purged_cv_folds(len(st_pre) - h_max, h_max, n_folds=n_folds)
    r_obs = 1e-4 * np.eye(n_anc)
    c_held = np.zeros((n_held, dim * p), dtype=float)
    c_held[:, n_anc:dim] = np.eye(n_held)

    best_cand, best_sse = candidates[0], float("inf")
    for cand in candidates:
        sse = 0.0
        for tr_idx, va_idx in folds:
            z_tr = st_pre[: int(tr_idx[-1]) + h_max + 1]
            mu_tr = z_tr.mean(axis=0)
            zc_tr = z_tr - mu_tr
            if cand == "inf":
                a_c = np.zeros((dim * p, dim * p), dtype=float)
                a_c[:dim, :] = w_pop
                if p > 1:
                    a_c[dim:, :-dim] = np.eye(dim * (p - 1), dtype=float)
                a_c = zsm.stabilize(a_c, cap=cap)
                # Build innovation cov from empirical zc_tr residuals using population prior
                xs_tr = np.hstack([zc_tr[p - 1 - k : len(zc_tr) - 1 - k] for k in range(p)])
                q_c = zsm.reg_cov(zc_tr[p:] - xs_tr @ a_c[:dim, :].T, shrink=0.5, ridge=1e-4)
            else:
                _, a_c, q_c = fit_arp_companion([zc_tr], p=p, ridge=float(cand), prior_top=w_pop, cap=cap)
            m_tr = kalman_filter_arp(st_pre[: int(va_idx[-1]) + 1, :n_anc] - mu_tr[:n_anc], a_c, q_c, dim, n_anc, r_obs)
            curr = m_tr[va_idx]
            for step in range(1, h_max + 1):
                curr = curr @ a_c.T
                if step in eval_horizons:
                    pred = mu_tr[n_anc:] + curr @ c_held.T
                    sse += float(np.sum(np.square(pred - st_pre[va_idx + step, n_anc:])))
        if sse < best_sse:
            best_sse, best_cand = sse, cand

    mu_b = st_pre.mean(axis=0)
    zc_b = st_pre - mu_b
    if best_cand == "inf":
        a_b = np.zeros((dim * p, dim * p), dtype=float)
        a_b[:dim, :] = w_pop
        if p > 1:
            a_b[dim:, :-dim] = np.eye(dim * (p - 1), dtype=float)
        a_b = zsm.stabilize(a_b, cap=cap)
        xs_b = np.hstack([zc_b[p - 1 - k : len(zc_b) - 1 - k] for k in range(p)])
        q_b = zsm.reg_cov(zc_b[p:] - xs_b @ a_b[:dim, :].T, shrink=0.5, ridge=1e-4)
        return best_cand, w_pop.copy(), a_b, q_b
    w_b, a_b, q_b = fit_arp_companion([zc_b], p=p, ridge=float(best_cand), prior_top=w_pop, cap=cap)
    return best_cand, w_b, a_b, q_b


def _select_markov_and_hankel_cv(
    st_pre: np.ndarray,
    m_pop: Sequence[np.ndarray],
    n_anc: int,
    max_h: int,
    eval_horizons: Sequence[int],
    candidates: Sequence[str | float],
    block_rows: int,
    block_cols: int,
    ranks: Sequence[int],
    cap: float,
    n_folds: int,
) -> tuple[str | float, list[np.ndarray], dict[int, tuple[str | float, list[np.ndarray]]]]:
    """Select direct Markov shrinkage (S4) and per-rank Hankel realization shrinkage (S3) inside purged 4-fold CV."""
    folds = zpa.purged_cv_folds(len(st_pre) - max_h, max_h, n_folds=n_folds)
    direct_sse: dict[str, float] = {zsm._cand_key(c): 0.0 for c in candidates}
    hankel_sse: dict[int, dict[str, float]] = {int(r): {zsm._cand_key(c): 0.0 for c in candidates} for r in ranks}

    for tr_idx, va_idx in folds:
        z_tr = st_pre[: int(tr_idx[-1]) + max_h + 1]
        mu_tr = z_tr.mean(axis=0)
        zc_tr = z_tr - mu_tr
        u_va = st_pre[va_idx, :n_anc] - mu_tr[:n_anc]
        for cand in candidates:
            ckey = zsm._cand_key(cand)
            if cand == "inf":
                m_cand = list(m_pop)
            else:
                m_cand, _, _ = estimate_markov_common([zc_tr], n_anc=n_anc, max_h=max_h, ridge=float(cand), prior_markov=m_pop)
            for h in eval_horizons:
                pred = mu_tr[n_anc:] + u_va @ m_cand[h - 1].T
                direct_sse[ckey] += float(np.sum(np.square(pred - st_pre[va_idx + h, n_anc:])))
            for r in ranks:
                ri = int(r)
                _, _, _, _, recon = ho_kalman_realization(m_cand, block_rows, block_cols, ri, cap=cap)
                for h in eval_horizons:
                    pred = mu_tr[n_anc:] + u_va @ recon[h - 1].T
                    hankel_sse[ri][ckey] += float(np.sum(np.square(pred - st_pre[va_idx + h, n_anc:])))

    best_direct = min(candidates, key=lambda c: direct_sse[zsm._cand_key(c)])
    mu_b = st_pre.mean(axis=0)
    zc_b = st_pre - mu_b
    if best_direct == "inf":
        m_direct_b = list(m_pop)
    else:
        m_direct_b, _, _ = estimate_markov_common([zc_b], n_anc=n_anc, max_h=max_h, ridge=float(best_direct), prior_markov=m_pop)

    hankel_out: dict[int, tuple[str | float, list[np.ndarray]]] = {}
    for r in ranks:
        ri = int(r)
        best_r = min(candidates, key=lambda c: hankel_sse[ri][zsm._cand_key(c)])
        if best_r == "inf":
            m_src = list(m_pop)
        else:
            m_src, _, _ = estimate_markov_common([zc_b], n_anc=n_anc, max_h=max_h, ridge=float(best_r), prior_markov=m_pop)
        _, _, _, _, recon_b = ho_kalman_realization(m_src, block_rows, block_cols, ri, cap=cap)
        hankel_out[ri] = (best_r, recon_b)

    return best_direct, m_direct_b, hankel_out


def run_analysis(records: dict, panel: dict, protocol: dict, adapt_archive: dict, admission: dict | None = None) -> dict:
    clock, model = protocol["clock"], protocol["model"]
    fish = list(protocol["fish"])
    h_list = [int(v) for v in clock["horizons_s"]]
    budgets = [int(v) for v in clock["local_budgets_s"]]
    scale_stop = int(clock["scaling_prefix_s"][1])
    donor_stop = int(clock["donor_spontaneous_s"][1])
    cap = float(model["spectral_radius_cap"])
    pop_ridge = float(model["pop_ridge"])
    obs_noise = float(model["obs_noise_d57"])
    n_folds = int(model["cv"]["n_folds"])
    cands: list[str | float] = [v if isinstance(v, str) else float(v) for v in model["cv"]["candidates"]]
    s1_cfg = model["s1_multi_horizon"]
    s1_horizons = [int(v) for v in s1_cfg["train_horizons_s"]]
    s1_maxiter = int(s1_cfg["maxiter"])
    s2_lags = [int(v) for v in model["s2_lag_companion"]["lags"]]
    s3_cfg = model["s3_hankel"]
    s3_max_h = max(int(v) for v in s3_cfg["markov_horizons_s"])
    block_rows = int(s3_cfg["block_rows"])
    block_cols = int(s3_cfg["block_cols"])
    s3_ranks = [int(v) for v in s3_cfg["ranks"]]
    stride = int(clock["origin_stride_s"])
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    tran_iv = tuple(int(v) for v in clock["target_transferred_s"])

    anchors, held = zps.split_indices(panel, protocol)
    n_anc, n_held = len(anchors), len(held)
    n_tot = n_anc + n_held

    views = {name: zps.standardize(records[name], name, scale_stop) for name in fish}
    full_states: dict[str, np.ndarray] = {}
    donor_centered: dict[str, np.ndarray] = {}
    donor_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, view in views.items():
        st = np.hstack([view.context[:, anchors], view.probe[:, held]])
        full_states[name] = st
        seg = st[:donor_stop]
        centered = seg - seg.mean(axis=0)
        donor_centered[name] = centered
        donor_pairs[name] = (centered[:-1], centered[1:])

    c_obs_57 = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    c_held_57 = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    r_obs_57 = obs_noise * np.eye(n_anc)

    adapt_rows = adapt_archive["analysis"]["rows"]
    rows: dict[str, dict] = {}
    cv_choices: dict[str, dict] = {}
    hankel_spectra: dict[str, dict] = {}
    all_rho_ok = True
    all_causal = True

    for name in fish:
        donors = [d for d in fish if d != name]
        all_causal &= (name not in donors)
        st = full_states[name]
        donor_blks = [donor_centered[d] for d in donors]

        # S0: 1-step population
        a_s0_pop = zsm.stabilize(zsm.fit_var1_col([donor_pairs[d] for d in donors], pop_ridge), cap)
        res_s0_pop = np.vstack([donor_pairs[d][1] - donor_pairs[d][0] @ a_s0_pop.T for d in donors])
        q_s0_pop = zsm.reg_cov(res_s0_pop, shrink=0.5, ridge=1e-4)

        # S1: Multi-horizon population initialized from S0 population
        s_xx_pop, s_yx_pop, _ = sufficient_stats_multihorizon(donor_blks, s1_horizons)
        a_s1_pop = fit_s1_multi_horizon(
            s_xx_pop, s_yx_pop, s1_horizons, a_s0_pop, ridge=pop_ridge, prior_a=None, maxiter=s1_maxiter, cap=cap
        )
        res_s1_pop = np.vstack([donor_pairs[d][1] - donor_pairs[d][0] @ a_s1_pop.T for d in donors])
        q_s1_pop = zsm.reg_cov(res_s1_pop, shrink=0.5, ridge=1e-4)
        all_rho_ok &= (zsm.spectral_radius(a_s0_pop) <= cap + 1e-9) and (zsm.spectral_radius(a_s1_pop) <= cap + 1e-9)

        # S2: AR(p) population companion models
        s2_pop: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for p in s2_lags:
            w_p, a_p, q_p = fit_arp_companion(donor_blks, p=p, ridge=pop_ridge, prior_top=None, cap=cap)
            s2_pop[p] = (w_p, a_p, q_p)
            all_rho_ok &= (zsm.spectral_radius(a_p) <= cap + 1e-9)

        # S3/S4: Matched common-origin Markov parameters M_1..M_15
        m_pop, _, _ = estimate_markov_common(donor_blks, n_anc=n_anc, max_h=s3_max_h, ridge=pop_ridge, prior_markov=None)
        s3_pop_recon: dict[int, list[np.ndarray]] = {}
        sv_ref = None
        for r in s3_ranks:
            _, a_r, _, svs, recon_r = ho_kalman_realization(m_pop, block_rows, block_cols, r, cap=cap)
            s3_pop_recon[r] = recon_r
            sv_ref = svs
            all_rho_ok &= (zsm.spectral_radius(a_r) <= cap + 1e-9)

        sv_sq = np.square(sv_ref)
        sv_tot = float(np.sum(sv_sq)) + 1e-12
        hankel_spectra[name] = {
            "top_16_sv": [float(v) for v in sv_ref[:16]],
            "top_32_norm_sv": [float(v / (sv_ref[0] + 1e-12)) for v in sv_ref[:32]],
            "energy_ratio_r8": float(np.sum(sv_sq[:8]) / sv_tot),
            "energy_ratio_r16": float(np.sum(sv_sq[:16]) / sv_tot),
            "energy_ratio_r32": float(np.sum(sv_sq[:32]) / sv_tot),
        }

        rows[name] = {"forecast": {}}
        cv_choices[name] = {}

        # Copy archived hier_cv benchmarks for exact paired comparisons
        for b in budgets:
            for cond in ("spontaneous", "transferred"):
                for h in h_list:
                    for b_arm in (f"hier_cv_b{b}", f"pooled_b{b}", "persistence"):
                        val = adapt_rows[name]["conditions"][cond]["horizons"][str(h)]["arms"][b_arm]["mean_rmse"]
                        rows[name]["forecast"].setdefault(b_arm, {})[f"{cond}_h{h}"] = float(val)

        for b in budgets:
            st_pre = st[:b]
            mu_b = st_pre.mean(axis=0)
            zc_pre = st_pre - mu_b
            obs_anc_all = st[:, :n_anc] - mu_b[:n_anc]

            # S0 CV
            sel_s0, a_s0_adapt = zsm._select_ssm_cv("adapt", st_pre, a_s0_pop, n_anc, h_list, cands, cap, n_folds)
            sel_s0_loc, a_s0_local = zsm._select_ssm_cv("local", st_pre, a_s0_pop, n_anc, h_list, cands, cap, n_folds)
            q_s0_mix = 0.5 * (zsm.reg_cov(zc_pre[1:] - zc_pre[:-1] @ a_s0_adapt.T, 0.5, 1e-4) + q_s0_pop)
            q_s0_local = zsm.reg_cov(zc_pre[1:] - zc_pre[:-1] @ a_s0_local.T, 0.5, 1e-4)

            # S1 CV
            sel_s1, a_s1_adapt = _select_s1_cv(st_pre, a_s1_pop, n_anc, s1_horizons, h_list, cands, cap, n_folds, s1_maxiter)
            q_s1_mix = 0.5 * (zsm.reg_cov(zc_pre[1:] - zc_pre[:-1] @ a_s1_adapt.T, 0.5, 1e-4) + q_s1_pop)
            all_rho_ok &= (zsm.spectral_radius(a_s0_adapt) <= cap + 1e-9) and (zsm.spectral_radius(a_s1_adapt) <= cap + 1e-9)

            # Evaluate 57-D Kalman arms (S0 & S1)
            for arm_name, a_m, q_m in (
                (f"s0_pop_b{b}", a_s0_pop, q_s0_pop),
                (f"s0_adapt_cv_b{b}", a_s0_adapt, q_s0_mix),
                (f"s0_local_b{b}", a_s0_local, q_s0_local),
                (f"s1_pop_b{b}", a_s1_pop, q_s1_pop),
                (f"s1_adapt_cv_b{b}", a_s1_adapt, q_s1_mix),
            ):
                m_c, _ = kalman_filter_fast(obs_anc_all, a_m, q_m, c_obs_57, r_obs_57)
                rows[name]["forecast"][arm_name] = _eval_kalman_rollout(
                    st, mu_b, n_anc, m_c, a_m, c_held_57, h_list, spon_iv, tran_iv, stride
                )

            # S2: AR(p) companion arms
            s2_cv = {}
            for p in s2_lags:
                w_pop_p, a_pop_p, q_pop_p = s2_pop[p]
                sel_p, _, a_adapt_p, q_loc_p = _select_arp_cv(st_pre, w_pop_p, p, n_anc, h_list, cands, cap, n_folds)
                all_rho_ok &= (zsm.spectral_radius(a_adapt_p) <= cap + 1e-9)
                q_mix_p = 0.5 * (q_loc_p + q_pop_p)
                s2_cv[f"p{p}"] = zsm._cand_key(sel_p)
                c_held_p = np.zeros((n_held, n_tot * p), dtype=float)
                c_held_p[:, n_anc:n_tot] = np.eye(n_held)
                for arm_name, a_p, q_p in (
                    (f"s2_p{p}_pop_b{b}", a_pop_p, q_pop_p),
                    (f"s2_p{p}_adapt_b{b}", a_adapt_p, q_mix_p),
                ):
                    m_p = kalman_filter_arp(obs_anc_all, a_p, q_p, n_tot, n_anc, r_obs_57)
                    rows[name]["forecast"][arm_name] = _eval_kalman_rollout(
                        st, mu_b, n_anc, m_p, a_p, c_held_p, h_list, spon_iv, tran_iv, stride
                    )

            # S3 & S4: Markov / Hankel arms
            sel_direct, m_direct_adapt, hankel_cv_res = _select_markov_and_hankel_cv(
                st_pre, m_pop, n_anc, s3_max_h, h_list, cands, block_rows, block_cols, s3_ranks, cap, n_folds
            )
            rows[name]["forecast"][f"s4_direct_pop_b{b}"] = _eval_markov_rollout(
                st, mu_b, n_anc, m_pop, h_list, spon_iv, tran_iv, stride
            )
            rows[name]["forecast"][f"s4_direct_adapt_cv_b{b}"] = _eval_markov_rollout(
                st, mu_b, n_anc, m_direct_adapt, h_list, spon_iv, tran_iv, stride
            )
            s3_cv = {}
            for r in s3_ranks:
                sel_r, recon_adapt = hankel_cv_res[r]
                s3_cv[f"r{r}"] = zsm._cand_key(sel_r)
                rows[name]["forecast"][f"s3_r{r}_pop_b{b}"] = _eval_markov_rollout(
                    st, mu_b, n_anc, s3_pop_recon[r], h_list, spon_iv, tran_iv, stride
                )
                rows[name]["forecast"][f"s3_r{r}_adapt_b{b}"] = _eval_markov_rollout(
                    st, mu_b, n_anc, recon_adapt, h_list, spon_iv, tran_iv, stride
                )

            cv_choices[name][str(b)] = {
                "s0_adapt": zsm._cand_key(sel_s0),
                "s0_local": zsm._cand_key(sel_s0_loc),
                "s1_adapt": zsm._cand_key(sel_s1),
                "s2_arp": s2_cv,
                "s3_hankel": s3_cv,
                "s4_direct": zsm._cand_key(sel_direct),
            }

    # Summary & paired gap-closure statistics
    summary_arms: dict[str, dict] = {}
    all_arms = sorted({k for r in rows.values() for k in r["forecast"]})
    for arm in all_arms:
        summary_arms[arm] = {}
        for cond in ("spontaneous", "transferred"):
            for h in h_list:
                key = f"{cond}_h{h}"
                vals = [float(rows[f]["forecast"][arm][key]) for f in fish]
                summary_arms[arm][key] = {
                    "mean": float(np.mean(vals)),
                    "median": float(np.median(vals)),
                }

    gap_closure: dict[str, dict] = {}
    for b in budgets:
        gap_closure[str(b)] = {}
        s0_ref = f"s0_adapt_cv_b{b}"
        s4_ref = f"hier_cv_b{b}"
        for cond in ("spontaneous", "transferred"):
            for h in h_list:
                s0_m = summary_arms[s0_ref][f"{cond}_h{h}"]["mean"]
                s4_m = summary_arms[s4_ref][f"{cond}_h{h}"]["mean"]
                gap_abs = s0_m - s4_m
                comp_map: dict[str, dict] = {}
                for cand in (
                    f"s1_pop_b{b}",
                    f"s1_adapt_cv_b{b}",
                    f"s2_p2_pop_b{b}",
                    f"s2_p2_adapt_b{b}",
                    f"s2_p3_pop_b{b}",
                    f"s2_p3_adapt_b{b}",
                    f"s2_p5_pop_b{b}",
                    f"s2_p5_adapt_b{b}",
                    f"s3_r8_adapt_b{b}",
                    f"s3_r16_adapt_b{b}",
                    f"s3_r32_adapt_b{b}",
                    f"s4_direct_pop_b{b}",
                    f"s4_direct_adapt_cv_b{b}",
                ):
                    c_m = summary_arms[cand][f"{cond}_h{h}"]["mean"]
                    closed_frac = float((s0_m - c_m) / gap_abs) if abs(gap_abs) > 1e-12 else None
                    comp_map[cand] = {
                        "mean_rmse": c_m,
                        "gap_closed_fraction_vs_s0_to_hier_cv": closed_frac,
                        "vs_s0": _pair_rel(rows, cand, s0_ref, cond, h),
                        "vs_hier_cv": _pair_rel(rows, cand, s4_ref, cond, h),
                    }
                gap_closure[str(b)][f"{cond}_h{h}"] = {
                    "s0_mean": s0_m,
                    "hier_cv_mean": s4_m,
                    "gap_s0_minus_hier": float(gap_abs),
                    "candidates": comp_map,
                }

    mean_energy_r8 = float(np.mean([v["energy_ratio_r8"] for v in hankel_spectra.values()]))
    mean_energy_r16 = float(np.mean([v["energy_ratio_r16"] for v in hankel_spectra.values()]))
    mean_energy_r32 = float(np.mean([v["energy_ratio_r32"] for v in hankel_spectra.values()]))

    return {
        "fold_admission": {
            "scored_fish": len(fish),
            "complete": len(rows) == len(fish),
            "strict_causal_donor_isolation": all_causal,
            "all_spectral_radii_bounded": all_rho_ok,
        },
        "admission": admission or {},
        "summary_arms": summary_arms,
        "gap_closure": gap_closure,
        "hankel_summary": {
            "mean_energy_ratio_r8": mean_energy_r8,
            "mean_energy_ratio_r16": mean_energy_r16,
            "mean_energy_ratio_r32": mean_energy_r32,
        },
        "hankel_spectra": hankel_spectra,
        "cv_choices": cv_choices,
        "rows": rows,
    }


def synthetic_validation(protocol: dict) -> dict:
    """In-memory synthetic end-to-end smoke check on 4 synthetic fish."""
    rng = np.random.default_rng(20261220)
    n_anc = int(protocol["panel"]["anchor_count"])
    n_held = int(protocol["panel"]["heldout_count"])
    n_tot = n_anc + n_held

    # Build true rank-4 system for Ho-Kalman test
    a_true = np.diag([0.92, 0.85, 0.70, 0.55])
    g_true = rng.normal(0.0, 0.2, size=(4, n_anc))
    h_true = rng.normal(0.0, 0.2, size=(n_held, 4))
    markov_exact = []
    p_pow = np.eye(4)
    for k in range(15):
        if k > 0:
            p_pow = p_pow @ a_true
        markov_exact.append(h_true @ p_pow @ g_true)
    _, _, _, _, recon = ho_kalman_realization(markov_exact, 8, 8, 4, cap=0.995)
    hankel_err = float(max(np.max(np.abs(m - r)) for m, r in zip(markov_exact, recon)))

    # Gradient check on synthetic stats
    blk = rng.normal(0.0, 1.0, size=(200, n_tot))
    s_xx, s_yx, y_e = sufficient_stats_multihorizon([blk], [1, 2, 3, 5])
    a0 = 0.05 * rng.normal(size=(n_tot, n_tot))
    prior = 0.02 * rng.normal(size=(n_tot, n_tot))
    _, g_ana = s1_loss_and_grad(a0.ravel(), n_tot, s_xx, s_yx, [1, 2, 3, 5], y_e, 0.5, prior)
    eps = 1e-6
    grad_err = 0.0
    for idx in (0, 17, n_tot + 3, n_tot * n_tot - 1):
        dp = np.zeros_like(a0.ravel())
        dp[idx] = eps
        lp, _ = s1_loss_and_grad(a0.ravel() + dp, n_tot, s_xx, s_yx, [1, 2, 3, 5], y_e, 0.5, prior)
        lm, _ = s1_loss_and_grad(a0.ravel() - dp, n_tot, s_xx, s_yx, [1, 2, 3, 5], y_e, 0.5, prior)
        g_num = (lp - lm) / (2.0 * eps)
        grad_err = max(grad_err, abs(g_ana[idx] - g_num))

    return {
        "hankel_exact_rank4_max_abs_err": hankel_err,
        "s1_gradient_max_abs_err": float(grad_err),
    }
