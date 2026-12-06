"""MAGI-D D8.5: Digital Twin Observability, Synchronizability, and Controllability Diagnostics."""
from __future__ import annotations

from typing import Any, Optional, Sequence
import numpy as np

from .belief_state import MAGIDDigitalTwin, _sym_psd
from .functional_graph import causal_lag_basis
from .integrated_magi_d import IntegratedMAGIDGenerator


def _masked_macro_obs_model(
    twin: MAGIDDigitalTwin,
    obs_channel_mask: Optional[np.ndarray] = None,
) -> tuple[bool, Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    """Build exact masked endpoint macro observation matrix H_obs (d, 5d) and R_macro (d, d)."""
    C, d = twin.C, twin.d
    if obs_channel_mask is None:
        end_obs = np.arange(C, dtype=np.int64)
        L_obs = twin.V.T
    else:
        m = np.asarray(obs_channel_mask, dtype=bool)
        if m.ndim == 2:
            m = m[-1]
        if m.shape != (C,):
            raise ValueError(f"Expected 1D channel mask of shape ({C},), got {m.shape}")
        end_obs = np.flatnonzero(m)
        if end_obs.size == 0:
            return False, None, None, np.empty(0, dtype=np.int64)
        V_obs = twin.V[end_obs, :]
        L_obs = np.linalg.solve(V_obs.T @ V_obs + np.eye(d, dtype=np.float64) * 1e-4, V_obs.T)

    Hm_k = L_obs @ twin._r_map_m0[-1, end_obs, :]
    H_xi = L_obs @ twin._r_map_m1[-1, end_obs, :]
    G_y_m = Hm_k + H_xi @ twin.F_macro

    Sigma_e_res = np.diag(twin.eps_var_tot + twin.sig_nu ** 2) + twin.B_eps @ twin.B_eps.T
    R_macro = L_obs @ Sigma_e_res[np.ix_(end_obs, end_obs)] @ L_obs.T + np.eye(d, dtype=np.float64) * 1e-5
    R_macro = _sym_psd(R_macro, min_eig=1e-6)
    return True, G_y_m, R_macro, end_obs


def _solve_macro_riccati(
    twin: MAGIDDigitalTwin,
    obs_channel_mask: Optional[np.ndarray] = None,
    max_iters: int = 80,
) -> dict[str, Any]:
    """Iterate the exact block-endpoint Kalman Riccati equation to steady state."""
    ok, G_y_m, R_macro, end_obs = _masked_macro_obs_model(twin, obs_channel_mask)
    m_dim = 5 * twin.d
    if not ok or G_y_m is None or R_macro is None:
        return {
            "observable": False,
            "P_post": np.full((m_dim, m_dim), np.nan),
            "P_prior": np.full((m_dim, m_dim), np.nan),
            "K": None,
            "A_cl": twin.F_macro.copy(),
            "G_y_m": None,
        }

    F = twin.F_macro
    Q = twin.Q_macro
    if obs_channel_mask is None or end_obs.size == twin.C:
        H_xi = twin.V.T @ twin._r_map_m1[-1]
    else:
        V_obs = twin.V[end_obs, :]
        L_obs = np.linalg.solve(V_obs.T @ V_obs + np.eye(twin.d, dtype=np.float64) * 1e-4, V_obs.T)
        H_xi = L_obs @ twin._r_map_m1[-1, end_obs, :]

    P = np.eye(m_dim, dtype=np.float64)
    K_last = np.zeros((m_dim, twin.d), dtype=np.float64)
    P_prior_last = P.copy()
    for _ in range(int(max_iters)):
        P_prior = _sym_psd(F @ P @ F.T + Q, min_eig=1e-10)
        S = _sym_psd(G_y_m @ P @ G_y_m.T + H_xi @ Q @ H_xi.T + R_macro, min_eig=1e-7)
        cross = F @ P @ G_y_m.T + Q @ H_xi.T
        K = np.linalg.solve(S, cross.T).T
        P_next = _sym_psd(P_prior - K @ S @ K.T, min_eig=1e-9)
        diff = float(np.max(np.abs(P_next - P)))
        P = P_next
        P_prior_last = P_prior
        K_last = K
        if diff < 1e-9:
            break

    A_cl = F - K_last @ G_y_m
    return {
        "observable": True,
        "P_post": P,
        "P_prior": P_prior_last,
        "K": K_last,
        "A_cl": A_cl,
        "G_y_m": G_y_m,
    }


def compute_observability_diagnostics(
    twin: MAGIDDigitalTwin,
    obs_channel_mask: Optional[np.ndarray] = None,
    horizon_blocks: int = 6,
) -> dict[str, Any]:
    """Compute masked macro observability Gramian W_o(L) and steady-state Riccati uncertainty."""
    ok, H_obs, R_macro, end_obs = _masked_macro_obs_model(twin, obs_channel_mask)
    d = twin.d
    if not ok or H_obs is None or R_macro is None:
        return {
            "observable": False,
            "n_observed_channels": 0,
            "obs_fraction": 0.0,
            "min_eig_Wo_x": 0.0,
            "max_eig_Wo_x": 0.0,
            "cond_Wo_x": float("inf"),
            "trace_Wo_x": 0.0,
            "logdet_Wo_x": float("-inf"),
            "steady_riccati_trace_x": float("inf"),
            "steady_riccati_trace_5d": float("inf"),
        }

    R_inv = np.linalg.inv(R_macro)
    Info = H_obs.T @ R_inv @ H_obs
    F = twin.F_macro
    W_o = np.zeros_like(F)
    Fk = np.eye(5 * d, dtype=np.float64)
    for _ in range(max(int(horizon_blocks), 1)):
        W_o += Fk.T @ Info @ Fk
        Fk = F @ Fk
    W_o = 0.5 * (W_o + W_o.T)

    W_x = 0.5 * (W_o[0:d, 0:d] + W_o[0:d, 0:d].T)
    eigs_x = np.maximum(np.linalg.eigvalsh(W_x), 0.0)
    min_e = float(np.min(eigs_x))
    max_e = float(np.max(eigs_x))
    _, ld_x = np.linalg.slogdet(W_x + np.eye(d, dtype=np.float64) * 1e-9)

    ric = _solve_macro_riccati(twin, obs_channel_mask=obs_channel_mask)
    P_inf = ric["P_post"]
    return {
        "observable": bool(min_e > 1e-8),
        "n_observed_channels": int(end_obs.size),
        "obs_fraction": float(end_obs.size) / float(max(twin.C, 1)),
        "min_eig_Wo_x": min_e,
        "max_eig_Wo_x": max_e,
        "cond_Wo_x": float(max_e / max(min_e, 1e-12)),
        "trace_Wo_x": float(np.trace(W_x)),
        "logdet_Wo_x": float(ld_x),
        "steady_riccati_trace_x": float(np.trace(P_inf[0:d, 0:d])),
        "steady_riccati_trace_5d": float(np.trace(P_inf)),
    }


def compute_synchronizability_diagnostics(
    twin: MAGIDDigitalTwin,
    obs_channel_mask: Optional[np.ndarray] = None,
    max_riccati_iters: int = 80,
) -> dict[str, Any]:
    """Evaluate closed-loop Kalman error contraction (spectral radius of F - K G_y)."""
    ric = _solve_macro_riccati(twin, obs_channel_mask=obs_channel_mask, max_iters=max_riccati_iters)
    A_cl = ric["A_cl"]
    sr = float(np.max(np.abs(np.linalg.eigvals(A_cl))))
    d = twin.d
    tr_post = float(np.trace(ric["P_post"][0:d, 0:d]))
    tr_pri = float(np.trace(ric["P_prior"][0:d, 0:d]))
    half_life_blocks = float(-np.log(2.0) / np.log(sr)) if 1e-9 < sr < 1.0 else (0.0 if sr <= 1e-9 else float("inf"))
    return {
        "spectral_radius_F_minus_KH": sr,
        "is_contractive": bool(sr < 1.0),
        "resync_half_life_blocks": half_life_blocks,
        "resync_half_life_s": half_life_blocks * twin.H * twin.dt if np.isfinite(half_life_blocks) else float("inf"),
        "steady_macro_trace_post": tr_post,
        "steady_macro_trace_prior": tr_pri,
        "contraction_ratio": float(tr_post / max(tr_pri, 1e-12)),
    }


def compute_controllability_diagnostics(
    twin: MAGIDDigitalTwin,
    B_stim: np.ndarray,
    horizon_blocks: int = 6,
    top_k_list: Sequence[int] = (1, 3, 5, 10),
    B_stim_members: Optional[np.ndarray] = None,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Audit macro PCA3 controllability Gramian, orthogonal leakage, top-k drivers, and epistemic steering."""
    B_arr = np.asarray(B_stim, dtype=np.float64)
    C, d = twin.C, twin.d
    if B_arr.shape != (C, C):
        raise ValueError(f"Expected B_stim shape {(C, C)}, got {B_arr.shape}")

    V = twin.V
    B_macro = V.T @ B_arr  # (d, C)
    B_perp = B_arr - V @ B_macro
    total_energy = float(np.sum(B_arr * B_arr))
    orth_energy = float(np.sum(B_perp * B_perp))
    orth_leak_frac = float(orth_energy / max(total_energy, 1e-12))

    # Embed macro stimulation effect onto fast/current macro state (x and s blocks)
    G_ctrl = np.zeros((5 * d, C), dtype=np.float64)
    G_ctrl[0:d, :] = B_macro
    G_ctrl[2 * d : 3 * d, :] = B_macro

    # Precompute per-neuron (C, d, d) finite-horizon controllability Gramian contributions
    F = twin.F_macro
    Fk = np.eye(5 * d, dtype=np.float64)
    W_neurons = np.zeros((C, d, d), dtype=np.float64)
    for _ in range(max(int(horizon_blocks), 1)):
        R_step = (Fk @ G_ctrl)[0:d, :]  # (d, C)
        W_neurons += R_step.T[:, :, None] * R_step.T[:, None, :]
        Fk = F @ Fk

    W_all = np.sum(W_neurons, axis=0)
    W_all = 0.5 * (W_all + W_all.T)
    eigs_desc = np.sort(np.maximum(np.linalg.eigvalsh(W_all), 0.0))[::-1]
    pc_diag = np.diag(W_all)

    # Greedy submodular maximization of logdet(W_c(S) + eps I) vs random-k baseline
    rng = np.random.default_rng(int(seed))
    max_k = min(max(int(k) for k in top_k_list), C)
    reg_I = np.eye(d, dtype=np.float64) * 1e-5
    selected: list[int] = []
    W_cur = reg_I.copy()
    remaining = set(range(C))
    for _ in range(max_k):
        best_j = -1
        best_ld = -float("inf")
        for j in remaining:
            _, ld = np.linalg.slogdet(W_cur + W_neurons[j])
            if ld > best_ld:
                best_ld = float(ld)
                best_j = int(j)
        selected.append(best_j)
        remaining.remove(best_j)
        W_cur = W_cur + W_neurons[best_j]

    driver_curve = {}
    for k in top_k_list:
        kk = min(int(k), C)
        if kk <= 0:
            continue
        W_g = reg_I + np.sum(W_neurons[selected[:kk]], axis=0)
        _, ld_g = np.linalg.slogdet(W_g)
        rand_lds = []
        for _ in range(25):
            idx_r = rng.choice(C, size=kk, replace=False)
            _, ld_r = np.linalg.slogdet(reg_I + np.sum(W_neurons[idx_r], axis=0))
            rand_lds.append(float(ld_r))
        driver_curve[str(int(k))] = {
            "greedy_drivers": selected[:kk],
            "greedy_logdet_Wc": float(ld_g),
            "greedy_trace_Wc": float(np.trace(W_g - reg_I)),
            "random_mean_logdet_Wc": float(np.mean(rand_lds)),
            "greedy_gain_over_random": float(ld_g - np.mean(rand_lds)),
        }

    # Optional M-member epistemic steering robustness (steer along PC1, PC2, PC3)
    epistemic_steering = None
    if B_stim_members is not None:
        Bm_arr = np.asarray(B_stim_members, dtype=np.float64)  # (M, C, C)
        M_ens = Bm_arr.shape[0]
        Bm_mean = V.T @ np.mean(Bm_arr, axis=0)  # (d, C)
        # Minimum-norm pseudoinverse steering for unit targets +e_1..+e_d
        BBt = Bm_mean @ Bm_mean.T + np.eye(d, dtype=np.float64) * 1e-6
        U_steer = Bm_mean.T @ np.linalg.solve(BBt, np.eye(d, dtype=np.float64))  # (C, d)

        cos_list = []
        gain_cvs = []
        per_pc = {}
        for pc in range(d):
            u_t = U_steer[:, pc]
            v_tgt = np.zeros(d, dtype=np.float64)
            v_tgt[pc] = 1.0
            realized = np.stack([(V.T @ Bm_arr[m]) @ u_t for m in range(M_ens)], axis=0)  # (M, d)
            norms = np.maximum(np.linalg.norm(realized, axis=1), 1e-12)
            cos_pc = (realized @ v_tgt) / norms
            cv_pc = float(np.std(norms) / max(float(np.mean(norms)), 1e-12))
            cos_list.extend(cos_pc.tolist())
            gain_cvs.append(cv_pc)
            per_pc[f"PC{pc+1}"] = {
                "mean_cos_align": float(np.mean(cos_pc)),
                "min_cos_align": float(np.min(cos_pc)),
                "gain_cv": cv_pc,
            }
        epistemic_steering = {
            "mean_cos_align": float(np.mean(cos_list)),
            "min_cos_align": float(np.min(cos_list)),
            "mean_gain_cv": float(np.mean(gain_cvs)),
            "per_pc": per_pc,
        }

    return {
        "orth_leakage_fraction": orth_leak_frac,
        "macro_reach_fraction": float(1.0 - orth_leak_frac),
        "eigvals_Wc_desc": [float(v) for v in eigs_desc],
        "pc_diag_Wc": [float(v) for v in pc_diag],
        "cond_Wc": float(eigs_desc[0] / max(eigs_desc[-1], 1e-12)) if eigs_desc.size > 0 else float("inf"),
        "trace_Wc": float(np.trace(W_all)),
        "driver_curve": driver_curve,
        "epistemic_steering": epistemic_steering,
    }


def extract_evoked_coupling_matrix(
    gen: IntegratedMAGIDGenerator,
    prior_members_by_ch: Optional[Sequence[np.ndarray]] = None,
    nbrs_by_ch: Optional[Sequence[np.ndarray]] = None,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Build single-step unit-pulse evoked Jacobian B_stim (C, C) and optional ensemble (M, C, C)."""
    C, B = int(gen.C_), int(gen.B)
    assert gen.decoder is not None
    tau_ch = np.asarray(gen.decoder.stateful.tau_per_channel_, dtype=np.float64)
    decay = np.where(tau_ch > 0.0, np.exp(-gen.dt_ / np.maximum(tau_ch, 1e-6)), 0.0)
    om = 1.0 - decay

    # Unit-pulse cumulative kernel weights on lag basis across 1 block of H frames
    B_mean = np.zeros((C, C), dtype=np.float64)
    if gen.evoked_shared is not None:
        fg = gen.evoked_shared
        assert fg.theta_self_shared_ is not None and fg.W_self_delta_ is not None
        assert fg.A_gap_norm_ is not None and fg.A_chem_norm_ is not None and fg.theta_shared_graph_ is not None
        w_self = fg.theta_self_shared_[None, :] + fg.W_self_delta_
        # Compute directly from 1-frame impulse basis weights psi_unit (H, B)
        psi_unit = causal_lag_basis(np.vstack([np.ones((1, 1)), np.zeros((gen.step_frames_ - 1, 1))]), dt=gen.dt_, tau_bins_s=gen.tau_bins_s)[:, 0, :]  # (H, B)
        # Filter scalar lag response per channel decay -> eff_lag (C, B)
        eff_lag = np.zeros((C, B), dtype=np.float64)
        curr = np.zeros((C, B), dtype=np.float64)
        for t in range(gen.step_frames_):
            curr = decay[:, None] * curr + om[:, None] * psi_unit[t][None, :]
            eff_lag += curr
        eff_lag /= float(max(gen.step_frames_, 1))

        # Diagonal self terms
        for i in range(C):
            B_mean[i, i] = float(np.sum(w_self[i] * eff_lag[i]))
        # 1-hop terms: A_gap_norm_[i, j] * theta_gap + A_chem_norm_[i, j] * theta_chem
        B_mean += (fg.A_gap_norm_ * (eff_lag @ fg.theta_shared_graph_[:B])[:, None])
        B_mean += (fg.A_chem_norm_ * (eff_lag @ fg.theta_shared_graph_[B:])[:, None])
        return B_mean, None

    if gen.evoked_bayes is not None:
        bd = gen.evoked_bayes
        assert bd.self_decoder_ is not None
        sd = bd.self_decoder_
        w_self = sd.theta_self_shared_[None, :] + sd.W_self_delta_
        psi_unit = causal_lag_basis(np.vstack([np.ones((1, 1)), np.zeros((gen.step_frames_ - 1, 1))]), dt=gen.dt_, tau_bins_s=gen.tau_bins_s)[:, 0, :]
        eff_lag = np.zeros((C, B), dtype=np.float64)
        curr = np.zeros((C, B), dtype=np.float64)
        for t in range(gen.step_frames_):
            curr = decay[:, None] * curr + om[:, None] * psi_unit[t][None, :]
            eff_lag += curr
        eff_lag /= float(max(gen.step_frames_, 1))

        B_base = np.zeros((C, C), dtype=np.float64)
        for i in range(C):
            B_base[i, i] = float(np.sum(w_self[i] * eff_lag[i]))
        if bd.shared_decoder_ is not None and bd.shared_decoder_.theta_shared_graph_ is not None:
            sh = bd.shared_decoder_
            B_base += sh.A_gap_norm_ * (eff_lag @ sh.theta_shared_graph_[:B])[:, None]
            B_base += sh.A_chem_norm_ * (eff_lag @ sh.theta_shared_graph_[B:])[:, None]

        M_ens = int(bd.M_)
        B_mems = np.repeat(B_base[None, :, :], M_ens, axis=0)
        for i in range(C):
            nbrs = bd.nbrs_by_ch_[i] if nbrs_by_ch is None else nbrs_by_ch[i]
            W_i = bd.W_members_[i] if prior_members_by_ch is None else prior_members_by_ch[i]
            if nbrs.size > 0 and W_i.size > 0:
                W_rs = W_i.reshape(nbrs.size, B, M_ens)
                # contrib[m, j] = sum_b eff_lag[i, b] * W_rs[j_idx, b, m]
                contrib = np.einsum("b,jbm->mj", eff_lag[i], W_rs)
                B_mems[:, i, nbrs] += contrib
        return np.mean(B_mems, axis=0), B_mems

    return np.zeros((C, C), dtype=np.float64), None


def select_channels_by_strategy(
    twin: MAGIDDigitalTwin,
    n_select: int,
    strategy: str,
    horizon_blocks: int = 6,
    seed: int = 0,
) -> np.ndarray:
    """Select ``k`` observed channels via 'random', 'pca_loading', or 'gramian_greedy'."""
    C, d = twin.C, twin.d
    k = max(min(int(n_select), C), 1)
    mask = np.zeros(C, dtype=bool)
    if k >= C:
        mask[:] = True
        return mask

    if strategy == "random":
        idx = np.random.default_rng(int(seed)).choice(C, size=k, replace=False)
        mask[idx] = True
        return mask

    if strategy == "pca_loading":
        scores = np.sum(twin.V * twin.V, axis=1)
        idx = np.argsort(scores)[::-1][:k]
        mask[idx] = True
        return mask

    if strategy == "gramian_greedy":
        # Precompute per-channel additive multi-step macro observability Gramian W_i in S_+^d
        F = twin.F_macro
        L_h = max(int(horizon_blocks), 1)
        F_pows = [np.eye(5 * d, dtype=np.float64)]
        for _ in range(1, L_h):
            F_pows.append(F @ F_pows[-1])

        G_all = twin._r_map_m0[-1] + twin._r_map_m1[-1] @ F  # (C, 5d)
        r_var = np.maximum(twin.eps_var_tot + twin.nu_var + twin.d_zeta ** 2, 1e-5)

        W_x_list = np.empty((C, d, d), dtype=np.float64)
        for i in range(C):
            g_i = G_all[i]
            w_full = np.zeros((5 * d, 5 * d), dtype=np.float64)
            info_i = np.outer(g_i, g_i) / float(r_var[i])
            for Fp in F_pows:
                w_full += Fp.T @ info_i @ Fp
            wx = 0.5 * (w_full[0:d, 0:d] + w_full[0:d, 0:d].T)
            W_x_list[i] = wx

        W_cur = np.eye(d, dtype=np.float64) * 1e-4
        remaining = list(range(C))
        for _ in range(k):
            best_i = remaining[0]
            best_ld = float("-inf")
            for ci in remaining:
                _, ld = np.linalg.slogdet(W_cur + W_x_list[ci])
                if float(ld) > best_ld:
                    best_ld = float(ld)
                    best_i = ci
            mask[best_i] = True
            W_cur = W_cur + W_x_list[best_i]
            remaining.remove(best_i)
        return mask

    raise ValueError(f"Unknown channel selection strategy: {strategy!r}")


def static_matched_filter_predict(
    V: np.ndarray,
    y_obs_seq: np.ndarray,
    obs_channel_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Static zero-memory least-squares matched filter on masked channels."""
    V_arr = np.asarray(V, dtype=np.float64)
    y_arr = np.asarray(y_obs_seq, dtype=np.float64)
    m = np.asarray(obs_channel_mask, dtype=bool)
    d = int(V_arr.shape[1])
    V_obs = V_arr[m, :]
    if V_obs.shape[0] == 0:
        T = int(y_arr.shape[0])
        return np.zeros_like(y_arr), np.zeros((T, d), dtype=np.float64)
    L_obs = np.linalg.solve(V_obs.T @ V_obs + np.eye(d, dtype=np.float64) * 1e-4, V_obs.T)
    x_hat = y_arr[:, m] @ L_obs.T
    y_hat = x_hat @ V_arr.T
    return y_hat, x_hat
