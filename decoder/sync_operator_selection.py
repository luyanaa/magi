"""Synchronization contraction operator (M_T) and gain-mismatch selection primitives."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular

MODES = ("est", "sync_op", "sync_worst", "joint")


def _matrix_half(mat: np.ndarray) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    return (vecs * np.sqrt(np.maximum(vals, 0.0))) @ vecs.T


def _kalman_step(scale: np.ndarray, Q: np.ndarray, P_prev: np.ndarray,
                 info: np.ndarray, identity: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance one Kalman covariance step and return (P_post, I - P_post @ info, P_prior)."""
    P_prior = 0.5 * (scale * P_prev + Q + (scale * P_prev + Q).T)
    L = np.linalg.cholesky(P_prior)
    Lt = L.swapaxes(-1, -2)
    factor = np.linalg.cholesky(identity + Lt @ info @ L)
    root_t = solve_triangular(factor, Lt, lower=True, check_finite=False)
    P_post = root_t.swapaxes(-1, -2) @ root_t
    P_post = 0.5 * (P_post + P_post.T)
    gain_comp = identity - P_post @ info
    return P_post, gain_comp, P_prior


def rollout_filter_operators(decay: np.ndarray, Q: np.ndarray, white: np.ndarray,
                             W: np.ndarray, P0_gap: np.ndarray, P0_ref: np.ndarray,
                             plan: np.ndarray, *, weights: np.ndarray | None = None,
                             verify_identities: bool = False) -> dict:
    """Compute exact nested filter covariances, cumulative operator M_t, and gain-mismatch decomposition."""
    d = len(decay)
    frames = len(plan)
    scale = decay[:, None] * decay
    A = np.diag(decay)
    I = np.eye(d)
    W_half = _matrix_half(W)
    C0 = 0.5 * ((P0_gap - P0_ref) + (P0_gap - P0_ref).T)
    C0_half = _matrix_half(C0)

    w = np.full(frames, 1.0 / frames) if weights is None else np.asarray(weights, dtype=np.float64)
    P_g = 0.5 * (P0_gap + P0_gap.T)
    P_r = 0.5 * (P0_ref + P0_ref.T)
    M = np.eye(d)
    Sigma_gain = np.zeros((d, d), dtype=np.float64)

    est_curve = np.empty(frames)
    sync_op_curve = np.empty(frames)
    sync_exact_curve = np.empty(frames)
    gain_curve = np.empty(frames)
    worst_curve = np.empty(frames)
    spectral_radius_curve = np.empty(frames)

    for t in range(frames):
        U = white[plan[t]]
        J = U.T @ U
        P_g, comp_g, _ = _kalman_step(scale, Q, P_g, J, I)
        P_r, _, P_r_prior = _kalman_step(scale, Q, P_r, J, I)

        Phi_g = comp_g @ A
        M = Phi_g @ M
        Sigma_init = M @ C0 @ M.T
        Sigma_exact = P_g - P_r

        # Explicit recursive gain-mismatch covariance: DeltaK_t S_ref_t DeltaK_t^T
        dK = (P_g - P_r) @ U.T
        S_ref = np.eye(len(U)) + U @ P_r_prior @ U.T
        Sigma_gain = Phi_g @ Sigma_gain @ Phi_g.T + dK @ S_ref @ dK.T
        if verify_identities:
            np.testing.assert_allclose(Sigma_exact, Sigma_init + Sigma_gain, atol=1e-10, rtol=1e-9)

        est_curve[t] = float(np.einsum("ij,ji->", W, P_g))
        sync_op_curve[t] = float(np.einsum("ij,ji->", W, Sigma_init))
        sync_exact_curve[t] = float(np.einsum("ij,ji->", W, Sigma_exact))
        gain_curve[t] = float(np.einsum("ij,ji->", W, Sigma_exact - Sigma_init))
        sv = np.linalg.svd(W_half @ M @ C0_half, compute_uv=False)
        worst_curve[t] = float(sv[0] ** 2)
        spectral_radius_curve[t] = float(np.max(np.abs(np.linalg.eigvals(Phi_g))))

    return {
        "J_est": float(w @ est_curve),
        "J_sync_op": float(w @ sync_op_curve),
        "J_sync_exact": float(w @ sync_exact_curve),
        "J_gain": float(w @ gain_curve),
        "J_worst": float(w @ worst_curve),
        "est_curve": est_curve,
        "sync_op_curve": sync_op_curve,
        "sync_exact_curve": sync_exact_curve,
        "gain_curve": gain_curve,
        "worst_curve": worst_curve,
        "phi_spectral_radius_curve": spectral_radius_curve,
        "final_P_gap": P_g,
        "final_M": M,
    }


def greedy_frame_select(P_prior: np.ndarray, B_prior: np.ndarray, white: np.ndarray,
                        W: np.ndarray, W_half: np.ndarray, budget: int, *,
                        mode: str = "est", alpha: float = 0.5, est_scale: float = 1.0,
                        sync_scale: float = 1.0, shortlist_worst: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select `budget` channels greedily within one frame under est / sync_op / sync_worst / joint."""
    if mode not in MODES:
        raise ValueError(f"Unknown selection mode: {mode}")
    P = 0.5 * (P_prior + P_prior.T)
    B = B_prior.copy()
    G_B = W_half @ B  # (d, d)
    C = white.shape[0]
    selected = np.empty(budget, dtype=int)
    chosen = np.zeros(C, dtype=bool)

    for step in range(budget):
        UP = white @ P  # (C, d)
        denom = 1.0 + np.einsum("ij,ij->i", white, UP)
        Z = UP @ W_half  # (C, d)
        w_norm2 = np.einsum("ij,ij->i", Z, Z)
        gain_est = w_norm2 / denom

        if mode == "est":
            score = gain_est
        else:
            S_B = white @ B  # (C, d)
            s_norm2 = np.einsum("ij,ij->i", S_B, S_B)
            ZS_dot = np.einsum("ij,ij->i", Z @ G_B, S_B)
            gain_sync = (2.0 / denom) * ZS_dot - (w_norm2 / (denom * denom)) * s_norm2
            if mode == "sync_op":
                score = gain_sync
            elif mode == "joint":
                score = ((1.0 - alpha) / est_scale) * gain_est + (alpha / sync_scale) * gain_sync
            elif mode == "sync_worst":
                # Screen by top singular direction + sync_op trace, then evaluate exact sv[0]**2 on shortlist
                u1, sv1, vh1 = np.linalg.svd(G_B, full_matrices=False)
                z1 = Z @ u1[:, 0]
                s1 = S_B @ vh1[0]
                proxy = (2.0 / denom) * (z1 * s1) * sv1[0] - ((z1 * z1) * (s1 * s1)) / (denom * denom) + 1e-4 * gain_sync
                proxy[chosen] = -np.inf
                cands = np.argsort(-proxy, kind="stable")[:min(shortlist_worst, C - step)]
                best_j = int(cands[0])
                best_sv = np.inf
                for c in cands:
                    G_cand = G_B - np.outer(Z[c] / denom[c], S_B[c])
                    sv_c = float(np.linalg.svd(G_cand, compute_uv=False)[0] ** 2)
                    if sv_c < best_sv:
                        best_sv = sv_c
                        best_j = int(c)
                j = best_j
            else:
                raise AssertionError(mode)

        if mode != "sync_worst":
            score[chosen] = -np.inf
            j = int(np.argmax(score))

        selected[step] = j
        chosen[j] = True
        v_j = UP[j]
        den_j = denom[j]
        B = B - np.outer(v_j / den_j, white[j] @ B)
        G_B = W_half @ B
        P = P - np.outer(v_j, v_j / den_j)
        P = 0.5 * (P + P.T)

    return np.sort(selected), P, B


def rollout_policy_schedule(decay: np.ndarray, Q: np.ndarray, white: np.ndarray, W: np.ndarray,
                            P0_gap: np.ndarray, P0_ref: np.ndarray, frames: int, budget: int,
                            *, mode: str = "est", alpha: float = 0.5) -> np.ndarray:
    """Build a causal dynamic schedule over `frames` for the specified objective."""
    scale = decay[:, None] * decay
    W_half = _matrix_half(W)
    C0_half = _matrix_half(0.5 * ((P0_gap - P0_ref) + (P0_gap - P0_ref).T))
    est_scale = max(float(np.einsum("ij,ji->", W, scale * P0_gap + Q)), 1e-12)
    B0 = decay[:, None] * C0_half
    sync_scale = max(float(np.sum((W_half @ B0) ** 2)), 1e-12)

    P = 0.5 * (P0_gap + P0_gap.T)
    B = C0_half.copy()
    plan = np.empty((frames, budget), dtype=int)
    for t in range(frames):
        P_prior = 0.5 * (scale * P + Q + (scale * P + Q).T)
        B_prior = decay[:, None] * B
        if mode == "joint":
            est_scale = max(float(np.einsum("ij,ji->", W, P_prior)), 1e-12)
            sync_scale = max(float(np.sum((W_half @ B_prior) ** 2)), 1e-12)
        plan[t], P, B = greedy_frame_select(
            P_prior, B_prior, white, W, W_half, budget,
            mode=mode, alpha=alpha, est_scale=est_scale, sync_scale=sync_scale,
        )
    return plan


def select_static_mask(decay: np.ndarray, Q: np.ndarray, white: np.ndarray, W: np.ndarray,
                       P0_gap: np.ndarray, P0_ref: np.ndarray, horizon: int, budget: int,
                       *, mode: str = "est", alpha: float = 0.5, shortlist: int = 8) -> np.ndarray:
    """Select a fixed `budget`-channel static mask by greedy margin screen + exact horizon rollout."""
    if mode not in MODES:
        raise ValueError(f"Unknown selection mode: {mode}")
    scale = decay[:, None] * decay
    W_half = _matrix_half(W)
    C0_half = _matrix_half(0.5 * ((P0_gap - P0_ref) + (P0_gap - P0_ref).T))
    I = np.eye(len(decay))
    C = white.shape[0]
    selected = np.empty(budget, dtype=int)
    chosen = np.zeros(C, dtype=bool)
    plan_buf = np.empty((horizon, budget), dtype=int)

    # Reference scales from empty horizon rollout
    empty_metrics = rollout_filter_operators(decay, Q, white, W, P0_gap, P0_ref, np.empty((horizon, 0), dtype=int))
    est0 = max(empty_metrics["J_est"], 1e-12)
    sync0 = max(empty_metrics["J_sync_op"], 1e-12)

    J_cur = np.zeros((len(decay), len(decay)), dtype=np.float64)
    P_cur = 0.5 * (P0_gap + P0_gap.T)
    B_cur = C0_half.copy()
    for t in range(min(3, horizon)):
        P_cur = 0.5 * (scale * P_cur + Q + (scale * P_cur + Q).T)
        B_cur = decay[:, None] * B_cur
    # Pre-roll P_cur, B_cur under current J at each step using exact horizon objective on shortlist
    for step in range(budget):
        # Compute mid-horizon state under current fixed J_cur for gradient screening
        P_mid = 0.5 * (P0_gap + P0_gap.T)
        M_mid = I.copy()
        A = np.diag(decay)
        for _ in range(horizon):
            P_mid, comp, _ = _kalman_step(scale, Q, P_mid, J_cur, I)
            M_mid = (comp @ A) @ M_mid
        B_mid = M_mid @ C0_half
        UP = white @ P_mid
        denom = 1.0 + np.einsum("ij,ij->i", white, UP)
        Z = UP @ W_half
        g_est = np.einsum("ij,ij->i", Z, Z) / denom
        S_B = white @ B_mid
        G_B = W_half @ B_mid
        g_sync = (2.0 / denom) * np.einsum("ij,ij->i", Z @ G_B, S_B) - (
            np.einsum("ij,ij->i", Z, Z) / (denom * denom)
        ) * np.einsum("ij,ij->i", S_B, S_B)
        if mode == "est":
            screen = g_est
        elif mode == "sync_op":
            screen = g_sync
        elif mode == "joint":
            screen = ((1.0 - alpha) / est0) * g_est + (alpha / sync0) * g_sync
        else:
            screen = 0.5 * g_sync / sync0 + 0.5 * g_est / est0
        screen[chosen] = -np.inf
        cands = np.argsort(-screen, kind="stable")[:min(shortlist, C - step)]

        best_c = int(cands[0])
        best_val = np.inf
        for c in cands:
            selected[step] = int(c)
            plan_buf[:, :step + 1] = selected[:step + 1]
            res = rollout_filter_operators(decay, Q, white, W, P0_gap, P0_ref, plan_buf[:, :step + 1])
            if mode == "est":
                val = res["J_est"]
            elif mode == "sync_op":
                val = res["J_sync_op"]
            elif mode == "sync_worst":
                val = res["J_worst"]
            else:
                val = (1.0 - alpha) * (res["J_est"] / est0) + alpha * (res["J_sync_op"] / sync0)
            if val < best_val:
                best_val = val
                best_c = int(c)

        selected[step] = best_c
        chosen[best_c] = True
        u_c = white[best_c]
        J_cur = J_cur + np.outer(u_c, u_c)

    return np.sort(selected)


def _switched(prev: np.ndarray, nxt: np.ndarray) -> int:
    return int(len(nxt) - np.intersect1d(prev, nxt, assume_unique=True).size)


def optimize_pareto_schedule(decay: np.ndarray, Q: np.ndarray, white: np.ndarray, W: np.ndarray,
                             P0_gap: np.ndarray, P0_ref: np.ndarray, initial_plan: np.ndarray,
                             menu_plans: np.ndarray, weights: np.ndarray, *,
                             alpha: float = 0.5, switch_weight: float = 0.0,
                             max_sweeps: int = 4) -> np.ndarray:
    """Coordinate sweeps over candidate masks minimizing (1-alpha)*J_est/J_est0 + alpha*J_sync/J_sync0 + switch*sw."""
    frames, budget = initial_plan.shape
    full = np.concatenate((initial_plan[None], menu_plans))
    masks, labels = np.unique(full.reshape(-1, budget), axis=0, return_inverse=True)
    labels = labels.reshape(full.shape[:2])
    plan = labels[0].copy()
    alts = labels[1:]

    base = rollout_filter_operators(decay, Q, white, W, P0_gap, P0_ref, masks[plan], weights=weights)
    est0 = max(base["J_est"], 1e-12)
    sync0 = max(base["J_sync_op"], 1e-12)

    def eval_obj(cur_labels: np.ndarray) -> float:
        p = masks[cur_labels]
        res = rollout_filter_operators(decay, Q, white, W, P0_gap, P0_ref, p, weights=weights)
        obj = (1.0 - alpha) * (res["J_est"] / est0) + alpha * (res["J_sync_op"] / sync0)
        if switch_weight:
            sw = sum(_switched(p[t - 1], p[t]) for t in range(1, frames)) / float(budget * max(1, frames - 1))
            obj += switch_weight * sw
        return float(obj)

    cur_score = eval_obj(plan)
    for _ in range(max_sweeps):
        changed = False
        for t in reversed(range(frames)):
            neighbors = plan[max(0, t - 1):min(frames, t + 2)]
            options = np.unique(np.concatenate((neighbors, alts[:, t])))
            best_opt = int(plan[t])
            best_score = cur_score
            for opt in options:
                if opt == plan[t]:
                    continue
                cand = plan.copy()
                cand[t] = opt
                sc = eval_obj(cand)
                if sc < best_score - 1e-12:
                    best_score = sc
                    best_opt = int(opt)
            if best_opt != plan[t]:
                plan[t] = best_opt
                cur_score = best_score
                changed = True
        if not changed:
            break
    return masks[plan]


def decompose_empirical_sync_step(decay: np.ndarray, Q: np.ndarray, loading: np.ndarray,
                                  inv_noise: np.ndarray, obs_window: np.ndarray,
                                  init_means: np.ndarray, init_covs: np.ndarray,
                                  plan: np.ndarray, readout: np.ndarray, *,
                                  arrivals: np.ndarray | None = None,
                                  verify_recursion: bool = True) -> dict:
    """Decompose empirical path discrepancy d_t = Phi_t d_{t-1} + DeltaK_t nu_ref_t step-by-step."""
    frames, _ = plan.shape
    d = len(decay)
    scale = decay[:, None] * decay
    A = np.diag(decay)
    I = np.eye(d)
    P_g = 0.5 * (init_covs[0] + init_covs[0].T)
    P_r = 0.5 * (init_covs[1] + init_covs[1].T)
    m_g = init_means[0].copy()  # (n_win, d)
    m_r = init_means[1].copy()  # (n_win, d)

    W = readout.T @ readout / len(readout)
    white = loading * np.sqrt(inv_noise[:, None])
    C0 = 0.5 * ((P_g - P_r) + (P_g - P_r).T)
    M = np.eye(d)
    Sigma_gain = np.zeros((d, d), dtype=np.float64)

    empirical_d_sync_sq = np.empty(frames)
    nominal_sync_op_sq = np.empty(frames)
    nominal_gain_sq = np.empty(frames)
    nominal_exact_sq = np.empty(frames)
    empirical_contraction_sq = np.empty(frames)
    empirical_gain_inj_sq = np.empty(frames)
    cross_term_sq = np.empty(frames)
    path_g = np.empty((len(m_g), frames, d))
    path_r = np.empty((len(m_r), frames, d))

    for t in range(frames):
        cells = plan[t]
        H_t = loading[cells]
        U_t = white[cells]
        J_t = U_t.T @ U_t
        arrived = True if arrivals is None else bool(arrivals[t])

        m_r_prior = m_r * decay
        P_r, _, _ = _kalman_step(scale, Q, P_r, J_t, I)
        K_r = P_r @ (H_t.T * inv_noise[cells])
        nu_r = obs_window[:, t, cells] - (m_r_prior @ H_t.T)
        m_r_next = m_r_prior + nu_r @ K_r.T

        if arrived:
            m_g_prior = m_g * decay
            P_g, comp_g, P_r_prior_unused = _kalman_step(scale, Q, P_g, J_t, I)
            K_g = P_g @ (H_t.T * inv_noise[cells])
            nu_g = obs_window[:, t, cells] - (m_g_prior @ H_t.T)
            m_g_next = m_g_prior + nu_g @ K_g.T
            Phi_g = comp_g @ A
            dK = K_g - K_r
            inj = nu_r @ dK.T
            # Analytical identity when arrived: d_t = (I - K_g H_t) A d_{t-1} + (K_g - K_r) nu_r
            d_prev = m_g - m_r
            contr = d_prev @ Phi_g.T
            d_next = m_g_next - m_r_next
            if verify_recursion:
                np.testing.assert_allclose(d_next, contr + inj, atol=1e-11, rtol=1e-10)
            M = Phi_g @ M
            Sigma_init = M @ C0 @ M.T
            Sigma_gain = P_g - P_r - Sigma_init
        else:
            P_g = 0.5 * (scale * P_g + Q + (scale * P_g + Q).T)
            m_g_next = m_g * decay
            Phi_g = A
            contr = (m_g - m_r) @ A.T
            inj = -(nu_r @ K_r.T)
            d_next = m_g_next - m_r_next
            if verify_recursion:
                np.testing.assert_allclose(d_next, contr + inj, atol=1e-11, rtol=1e-10)
            M = A @ M
            Sigma_init = M @ C0 @ M.T
            Sigma_gain = np.full_like(Sigma_init, np.nan)

        m_g, m_r = m_g_next, m_r_next
        path_g[:, t, :] = m_g
        path_r[:, t, :] = m_r

        proj_d = d_next @ readout.T
        proj_c = contr @ readout.T
        proj_i = inj @ readout.T
        empirical_d_sync_sq[t] = float(np.mean(proj_d ** 2))
        empirical_contraction_sq[t] = float(np.mean(proj_c ** 2))
        empirical_gain_inj_sq[t] = float(np.mean(proj_i ** 2))
        cross_term_sq[t] = float(2.0 * np.mean(proj_c * proj_i))
        nominal_sync_op_sq[t] = float(np.einsum("ij,ji->", W, Sigma_init))
        nominal_exact_sq[t] = float(np.einsum("ij,ji->", W, P_g - P_r)) if arrived else float("nan")
        nominal_gain_sq[t] = float(np.einsum("ij,ji->", W, Sigma_gain)) if arrived else float("nan")

    return {
        "path_gap": path_g,
        "path_ref": path_r,
        "empirical_d_sync_sq": empirical_d_sync_sq,
        "empirical_contraction_sq": empirical_contraction_sq,
        "empirical_gain_inj_sq": empirical_gain_inj_sq,
        "empirical_cross_sq": cross_term_sq,
        "nominal_sync_op_sq": nominal_sync_op_sq,
        "nominal_gain_sq": nominal_gain_sq,
        "nominal_exact_sq": nominal_exact_sq,
    }
