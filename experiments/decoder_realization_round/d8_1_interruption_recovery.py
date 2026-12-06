"""D8.1: Observation Interruption & Recovery Benchmark (D0-spontaneous + 41 dev records).

Data firewall guarantee:
  Evaluates ONLY D0-spontaneous synthetic worlds (with known latent truth X_t*)
  and the 41 development records (Toyoshima_Benchmark5 n=5, HF_Venkatachalam2024
  n=22, RawRandi_clean14 n=14). Never touches the 136 external records from D5.4.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for _p in (REPO_ROOT, ROUND_DIR, H6_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import (  # noqa: E402
    BeliefState,
    CausalHuberDecomposer,
    CausalPCAChart,
    IntegratedMAGIDGenerator,
    MAGIDDigitalTwin,
)
from decoder.autonomous_realization import _norm_es, _safe_cholesky_cov, _stabilize_var2  # noqa: E402
from decoder.belief_state import _sym_psd  # noqa: E402
import d0_spontaneous_world as d0s  # noqa: E402
import d2_orthogonal_coupled_residual as d2  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d8_1_interruption_recovery_results.json"


class StandardMacroAR1KF:
    """Control baseline: PCA3 VAR(2) + direct linear readout + diag AR(1) KF (NO slow-fast or o_perp)."""

    def __init__(self, step_frames: int, ridge: float = 1e-2):
        self.step_frames = int(step_frames)
        self.ridge = float(ridge)
        self.chart: CausalPCAChart | None = None
        self.A1: np.ndarray | None = None
        self.A2: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.Q_macro: np.ndarray | None = None
        self.W_readout: np.ndarray | None = None
        self.b_readout: np.ndarray | None = None
        self.phi_e: np.ndarray | None = None
        self.eps_var: np.ndarray | None = None
        self.nu_var: np.ndarray | None = None

    def fit(
        self,
        chart: CausalPCAChart,
        y_std_fit: np.ndarray,
        x_fit: np.ndarray,
        y_std_cal: np.ndarray,
        x_cal: np.ndarray,
    ) -> "StandardMacroAR1KF":
        self.chart = chart
        H = self.step_frames
        d = x_fit.shape[1]
        C = y_std_fit.shape[1]

        # Standard VAR(2) on raw PCA3 coordinates without slow-fast decomposition
        T_f = x_fit.shape[0]
        if T_f > 2 * H + 4:
            idx = np.arange(H, T_f - H, dtype=np.int64)
            X_des = np.concatenate([x_fit[idx], x_fit[idx - H], np.ones((idx.size, 1), dtype=np.float64)], axis=1)
            Y_tgt = x_fit[idx + H]
            reg = np.eye(X_des.shape[1], dtype=np.float64) * self.ridge
            reg[-1, -1] = 0.0
            coef = np.linalg.solve(X_des.T @ X_des + reg, X_des.T @ Y_tgt)
            A1, A2 = _stabilize_var2(coef[0:d].T, coef[d : 2 * d].T, max_radius=0.98)
            b = coef[2 * d]
            res = Y_tgt - (x_fit[idx] @ A1.T + x_fit[idx - H] @ A2.T + b[None, :])
            cov_m = (res.T @ res) / float(max(res.shape[0] - 1, 1))
        else:
            A1 = np.eye(d, dtype=np.float64) * 0.8
            A2 = np.zeros((d, d), dtype=np.float64)
            b = np.zeros(d, dtype=np.float64)
            cov_m = np.eye(d, dtype=np.float64) * 0.05
        self.A1, self.A2, self.b = A1, A2, b

        F = np.zeros((2 * d, 2 * d), dtype=np.float64)
        F[0:d, 0:d] = A1
        F[0:d, d : 2 * d] = A2
        F[d : 2 * d, 0:d] = np.eye(d, dtype=np.float64)
        self.F_macro = F
        self.c_macro = np.concatenate([b, np.zeros(d, dtype=np.float64)], axis=0)
        Q_m = np.zeros((2 * d, 2 * d), dtype=np.float64)
        Q_m[0:d, 0:d] = cov_m
        self.Q_macro = _sym_psd(Q_m, min_eig=1e-6)

        # Direct linear readout from PCA3 x to all channels (no calcium reporter state, no orthogonal anchor)
        assert chart.components_ is not None
        self.W_readout = chart.components_.T.copy()  # (d, C) since x = y_std @ V -> y_hat = x @ V.T
        self.b_readout = np.zeros(C, dtype=np.float64)

        # Diagonal AR(1) + white residual via MoM on non-macro orthogonal residual
        w_fit = y_std_fit - x_fit @ self.W_readout
        wc = w_fit - np.mean(w_fit, axis=0, keepdims=True)
        g0 = np.mean(wc * wc, axis=0)
        if T_f >= 5:
            g1 = np.mean(wc[1:] * wc[:-1], axis=0)
            g2 = np.mean(wc[2:] * wc[:-2], axis=0)
            pos = g1 > 1e-8
            phi = np.where(pos, np.clip(g2 / np.maximum(g1, 1e-8), 0.0, 0.96), 0.0)
            sig_e2 = np.where(pos, np.clip(g1 / np.maximum(phi, 0.15), 0.0, 0.95 * g0), 0.0)
            sig_nu2 = np.maximum(g0 - sig_e2, 1e-5)
            sig_eps2 = np.maximum(sig_e2 * (1.0 - phi * phi), 1e-6)
        else:
            phi = np.zeros(C, dtype=np.float64)
            sig_eps2 = np.zeros(C, dtype=np.float64)
            sig_nu2 = np.maximum(g0, 1e-5)
        self.phi_e = phi
        self.eps_var = sig_eps2
        self.nu_var = sig_nu2
        self.R_macro = np.eye(d, dtype=np.float64) * 1e-3
        return self

    def initial_state_at(self, u: int, y_std_prefix: np.ndarray, x_prefix: np.ndarray) -> dict[str, Any]:
        assert self.W_readout is not None
        d = x_prefix.shape[1]
        C = y_std_prefix.shape[1]
        H = self.step_frames
        return {
            "m_mean": np.concatenate([x_prefix[u], x_prefix[u - H]], axis=0).copy(),
            "m_cov": np.eye(2 * d, dtype=np.float64) * 1e-4,
            "e_mean": (y_std_prefix[u] - x_prefix[u] @ self.W_readout).copy(),
            "e_var": np.full(C, 1e-4, dtype=np.float64),
        }

    def predict_block(self, st: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        assert self.W_readout is not None and self.phi_e is not None and self.eps_var is not None and self.nu_var is not None
        H = self.step_frames
        d = self.A1.shape[0]
        C = self.W_readout.shape[1]

        m_next = self.F_macro @ st["m_mean"] + self.c_macro
        P_next = _sym_psd(self.F_macro @ st["m_cov"] @ self.F_macro.T + self.Q_macro, min_eig=1e-7)

        x0 = st["m_mean"][0:d]
        x1 = m_next[0:d]
        frac = np.arange(1, H + 1, dtype=np.float64)[:, None] / float(H)
        x_sub = x0[None, :] + frac * (x1 - x0)[None, :]

        # Approximate frame covariance by interpolating endpoint x cov and macro transition var
        P_x0 = st["m_cov"][0:d, 0:d]
        P_x1 = P_next[0:d, 0:d]
        e_curr = st["e_mean"].copy()
        v_e = st["e_var"].copy()
        e_sub = np.empty((H, C), dtype=np.float64)
        y_var = np.empty((H, C), dtype=np.float64)
        for t in range(H):
            a_t = float(t + 1) / float(H)
            P_xt = (1.0 - a_t) ** 2 * P_x0 + a_t ** 2 * P_x1 + 2.0 * a_t * (1.0 - a_t) * 0.5 * (P_x0 + P_x1)
            r_var_t = np.einsum("dc,df,fc->c", self.W_readout, P_xt, self.W_readout)
            e_curr = self.phi_e * e_curr
            v_e = (self.phi_e ** 2) * v_e + self.eps_var
            e_sub[t] = e_curr
            y_var[t] = np.maximum(r_var_t + v_e + self.nu_var, 1e-8)

        y_mean = x_sub @ self.W_readout + e_sub
        nxt_state = {"m_mean": m_next, "m_cov": P_next, "e_mean": e_curr, "e_var": v_e}
        return nxt_state, {"y_mean": y_mean, "y_var_diag": y_var, "x_sub": x_sub}

    def assimilate_block(self, st: Mapping[str, Any], y_obs_block: np.ndarray | None) -> tuple[dict[str, Any], dict[str, Any]]:
        prior, mom = self.predict_block(st)
        if y_obs_block is None:
            return prior, {"assimilated": False, "contraction_macro": 1.0, "contraction_channel": 1.0}

        assert self.chart is not None and self.W_readout is not None
        H, C = y_obs_block.shape
        d = self.A1.shape[0]
        H_mat = np.zeros((d, 2 * d), dtype=np.float64)
        H_mat[:, 0:d] = np.eye(d, dtype=np.float64)

        y_m_obs = self.chart.project_std(y_obs_block[-1])
        innov_m = y_m_obs - prior["m_mean"][0:d]
        S_m = _sym_psd(H_mat @ prior["m_cov"] @ H_mat.T + self.R_macro, min_eig=1e-7)
        K_m = np.linalg.solve(S_m, (prior["m_cov"] @ H_mat.T).T).T
        m_post = prior["m_mean"] + K_m @ innov_m
        IKH = np.eye(2 * d) - K_m @ H_mat
        P_m_post = _sym_psd(IKH @ prior["m_cov"] @ IKH.T + K_m @ self.R_macro @ K_m.T, min_eig=1e-7)

        # Frame-by-frame scalar KF on residual e_t
        e_curr = st["e_mean"].copy()
        v_e = st["e_var"].copy()
        x0 = st["m_mean"][0:d]
        x1_post = m_post[0:d]
        frac = np.arange(1, H + 1, dtype=np.float64)[:, None] / float(H)
        x_sub_post = x0[None, :] + frac * (x1_post - x0)[None, :]
        pred_ch_base = x_sub_post @ self.W_readout
        for t in range(H):
            e_pred = self.phi_e * e_curr
            v_pred = (self.phi_e ** 2) * v_e + self.eps_var
            S_e = np.maximum(v_pred + self.nu_var, 1e-7)
            K_e = v_pred / S_e
            res_obs = y_obs_block[t] - pred_ch_base[t]
            e_curr = e_pred + K_e * (res_obs - e_pred)
            v_e = np.maximum((1.0 - K_e) * v_pred, 1e-7)

        post = {"m_mean": m_post, "m_cov": P_m_post, "e_mean": e_curr, "e_var": v_e}
        return post, {
            "assimilated": True,
            "contraction_macro": float(np.trace(P_m_post) / max(float(np.trace(prior["m_cov"])), 1e-12)),
            "contraction_channel": float(np.sum(v_e) / max(float(np.sum(prior["e_var"])), 1e-12)),
        }


def _hard_reset_belief(twin: MAGIDDigitalTwin, y_obs_block: np.ndarray, prior_belief: BeliefState) -> BeliefState:
    """Hard-overwrite state from the latest raw observation frame without Kalman filtering."""
    assert twin.gen.chart is not None
    y_end = np.asarray(y_obs_block[-1], dtype=np.float64)
    y_first = np.asarray(y_obs_block[0], dtype=np.float64)
    x_end = twin.gen.chart.project_std(y_end)
    x_prev = twin.gen.chart.project_std(y_first)
    d = twin.d
    C = twin.C
    o_end = prior_belief.macro_mean[4 * d : 5 * d].copy()
    s_end = x_end - o_end
    s_prev = x_prev - o_end
    m_new = np.concatenate([x_end, x_prev, s_end, s_prev, o_end], axis=0)
    o_perp_end = twin.gen._project_perp(y_end)
    r_end = y_end - o_perp_end
    e_end = np.zeros(C, dtype=np.float64)
    return BeliefState(
        macro_mean=m_new,
        macro_cov=np.eye(5 * d, dtype=np.float64) * 1e-4,
        o_perp_mean=o_perp_end,
        e_mean=e_end,
        channel_cov=np.repeat((np.eye(2, dtype=np.float64) * 1e-4)[None, :, :], C, axis=0),
        r_mean=r_end,
        r_var_diag=np.full(C, 1e-4, dtype=np.float64),
        psi=prior_belief.psi.copy(),
        theta_weights=prior_belief.theta_weights.copy(),
        step_index=prior_belief.step_index,
    )


def _schedule_masks(total_blocks: int, mode: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Build observed-block boolean mask (1=observed/assimilate, 0=blackout)."""
    K = int(total_blocks)
    if mode == "blackout_60s":
        if K >= 30:
            pre, blk, rec = 6, 12, 12
        else:
            # Graceful proportional scaling when record test tail is < 30H
            pre = max(2, K // 5)
            blk = max(3, (2 * K) // 5)
            rec = max(3, K - pre - blk)
            blk = K - pre - rec
        mask = np.ones(pre + blk + rec, dtype=bool)
        mask[pre : pre + blk] = False
        return mask, {"pre": pre, "blackout": blk, "recovery": rec, "full_60s_eligible": bool(blk >= 12)}
    if mode == "blackout_20s":
        pre = min(6, max(2, K // 4))
        blk = min(4, max(2, K // 4))
        rec = min(6, max(2, K - pre - blk))
        mask = np.ones(pre + blk + rec, dtype=bool)
        mask[pre : pre + blk] = False
        return mask, {"pre": pre, "blackout": blk, "recovery": rec}
    if mode == "intermittent_30s":
        # 6H on / 6H off / 6H on / 6H off / 6H on (or proportional segments)
        seg = 6 if K >= 30 else max(2, K // 5)
        n_used = min(K, 5 * seg)
        mask = np.ones(n_used, dtype=bool)
        mask[seg : min(2 * seg, n_used)] = False
        mask[min(3 * seg, n_used) : min(4 * seg, n_used)] = False
        return mask, {"seg_blocks": seg, "n_blocks": n_used}
    raise ValueError(f"Unknown schedule mode {mode!r}")


def _evaluate_record_interruption(
    y_std: np.ndarray,
    x: np.ndarray,
    s: np.ndarray,
    o: np.ndarray,
    chart: CausalPCAChart,
    fit_end: int,
    cal_end: int,
    test_start: int,
    test_end: int,
    dt: float,
    H: int,
    seed: int,
    latent_truth: np.ndarray | None = None,
    schedule_mode: str = "blackout_60s",
    mc_draws: int = 24,
) -> dict[str, Any]:
    yf, yc = y_std[:fit_end], y_std[fit_end:cal_end]
    gen = IntegratedMAGIDGenerator().fit(
        chart, yf, x[:fit_end], s[:fit_end], o[:fit_end],
        yc, x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end],
        dt=dt, step_frames=H, seed=seed,
    )
    twin = MAGIDDigitalTwin(gen)
    std_kf = StandardMacroAR1KF(step_frames=H).fit(chart, yf, x[:fit_end], yc, x[fit_end:cal_end])

    u0 = max(test_start, H)
    avail_blocks = (test_end - (u0 + 1)) // H
    obs_mask, sched_info = _schedule_masks(avail_blocks, schedule_mode)
    n_blocks = int(obs_mask.size)
    C = int(y_std.shape[1])

    b_init = twin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
    st_std_init = std_kf.initial_state_at(u0, y_std[: u0 + 1], x[: u0 + 1])

    states = {
        "OpenLoop_D5B": b_init.copy(),
        "Continuous_Assimilate": b_init.copy(),
        "HardReset_AfterBlackout": b_init.copy(),
        "MAGI_D_BeliefState": b_init.copy(),
        "Standard_KF_Baseline": {k: v.copy() for k, v in st_std_init.items()},
    }

    arm_names = tuple(states.keys())
    per_block: dict[str, list[dict[str, float]]] = {a: [] for a in arm_names}

    for k in range(n_blocks):
        sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
        y_blk = y_std[sl]
        lat_blk = None if latent_truth is None else latent_truth[sl]
        is_obs = bool(obs_mask[k])

        for arm in arm_names:
            rng_k = np.random.default_rng(seed + 1000 + k * 37)
            if arm == "Standard_KF_Baseline":
                _, mom = std_kf.predict_block(states[arm])
                y_mean = mom["y_mean"]
                y_var = mom["y_var_diag"]
                samples = y_mean[None, :, :] + rng_k.standard_normal((mc_draws, H, C)) * np.sqrt(y_var)[None, :, :]
                next_st, a_info = std_kf.assimilate_block(states[arm], y_blk if is_obs else None)
                c_mac = float(a_info["contraction_macro"])
                c_ch = float(a_info["contraction_channel"])
                nis_m = float("nan")
            else:
                b_cur = states[arm]
                _, mom = twin.predict_block(b_cur)
                y_mean = mom["y_mean"]
                y_var = mom["y_var_diag"]
                sim = twin.simulate(b_cur, n_macro_steps=1, num_samples=mc_draws, rng=rng_k, stochastic=True)
                samples = sim["y"]
                if arm == "OpenLoop_D5B":
                    next_st, a_info = twin.assimilate_block(b_cur, None)
                elif arm == "Continuous_Assimilate":
                    next_st, a_info = twin.assimilate_block(b_cur, y_blk)
                elif arm == "HardReset_AfterBlackout":
                    if is_obs:
                        prior_b, _ = twin.predict_block(b_cur)
                        next_st = _hard_reset_belief(twin, y_blk, prior_b)
                        a_info = {"contraction_macro": 0.0, "contraction_channel": 0.0, "nis_macro": float("nan")}
                    else:
                        next_st, a_info = twin.assimilate_block(b_cur, None)
                else:  # MAGI_D_BeliefState
                    next_st, a_info = twin.assimilate_block(b_cur, y_blk if is_obs else None)
                c_mac = float(np.trace(next_st.macro_cov) / max(float(np.trace(b_cur.macro_cov + twin.Q_macro)), 1e-12))
                # Use exact prior vs post trace ratio when assimilated
                if is_obs and arm == "MAGI_D_BeliefState":
                    b_pri, _ = twin.predict_block(b_cur)
                    c_mac = float(np.trace(next_st.macro_cov) / max(float(np.trace(b_pri.macro_cov)), 1e-12))
                    c_ch = float(np.sum(next_st.channel_cov[:, 0, 0] + next_st.channel_cov[:, 1, 1]) / max(float(np.sum(b_pri.channel_cov[:, 0, 0] + b_pri.channel_cov[:, 1, 1])), 1e-12))
                else:
                    c_ch = 1.0
                nis_m = float(a_info.get("nis_macro")) if a_info.get("nis_macro") is not None else float("nan")

            # Score block prediction BEFORE seeing block's observation
            rmse = float(np.sqrt(np.mean((y_mean - y_blk) ** 2)))
            std_a = np.sqrt(np.maximum(y_var, 1e-10))
            cov90_ana = float(np.mean(np.abs(y_blk - y_mean) <= 1.6448536 * std_a))
            q05 = np.percentile(samples, 5.0, axis=0)
            q95 = np.percentile(samples, 95.0, axis=0)
            cov90_mc = float(np.mean((y_blk >= q05) & (y_blk <= q95)))
            es = _norm_es(samples, y_blk)
            ex_rate = float(np.mean(np.abs(samples) > 5.0) - np.mean(np.abs(y_blk) > 5.0))
            lat_rmse = float(np.sqrt(np.mean((y_mean - lat_blk) ** 2))) if lat_blk is not None else float("nan")

            per_block[arm].append({
                "rmse": rmse,
                "es_norm": es,
                "cov90_ana": cov90_ana,
                "cov90_mc": cov90_mc,
                "excess_extreme_rate": ex_rate,
                "latent_rmse": lat_rmse,
                "contraction_macro": c_mac,
                "contraction_channel": c_ch,
                "nis_macro": nis_m,
                "finite": float(np.isfinite(y_mean).all() and np.isfinite(samples).all()),
            })
            states[arm] = next_st

    # Summarize blackout & recovery metrics relative to schedule phases
    blk_idx = np.flatnonzero(~obs_mask)
    first_blk = int(blk_idx[0])
    last_blk = int(blk_idx[-1])
    rec_start = last_blk + 1  # first observed block after primary blackout
    # Predict-after-first-recovery block is rec_start + 1 (since rec_start is assimilated at end of step rec_start)
    after_rec1 = min(rec_start + 1, n_blocks - 1)
    after_rec3 = slice(after_rec1, min(after_rec1 + 3, n_blocks))
    rec_window = slice(after_rec1, n_blocks)
    pre_window = slice(max(1, first_blk - 3), first_blk)

    cont_steady_rmse = float(np.mean([row["rmse"] for row in per_block["Continuous_Assimilate"][rec_window]]))
    thresh_rmse = 1.15 * cont_steady_rmse

    out_arms: dict[str, Any] = {}
    for arm in arm_names:
        rows = per_block[arm]
        blk_rows = [rows[i] for i in blk_idx]
        rec_rows = rows[rec_window]
        r3_rows = rows[after_rec3]
        r1_row = rows[after_rec1]

        # Recovery time: first offset j >= 0 in rec_rows where rmse <= 1.15 * continuous_steady_rmse
        rec_time = float(len(rec_rows))
        for j, rr in enumerate(rec_rows):
            if rr["rmse"] <= thresh_rmse:
                rec_time = float(j + 1)
                break

        nis_rec = rows[rec_start]["nis_macro"]
        nis_pre = float(np.nanmean([r["nis_macro"] for r in rows[pre_window]])) if np.any(np.isfinite([r["nis_macro"] for r in rows[pre_window]])) else float("nan")
        out_arms[arm] = {
            "all_finite": bool(all(r["finite"] == 1.0 for r in rows)),
            "blackout_rmse": float(np.mean([r["rmse"] for r in blk_rows])),
            "blackout_es_norm": float(np.mean([r["es_norm"] for r in blk_rows])),
            "blackout_cov90": float(np.mean([r["cov90_ana"] for r in blk_rows])),
            "blackout_cov90_mc": float(np.mean([r["cov90_mc"] for r in blk_rows])),
            "blackout_latent_rmse": float(np.nanmean([r["latent_rmse"] for r in blk_rows])) if latent_truth is not None else None,
            "resync_rmse_1block": float(r1_row["rmse"]),
            "resync_cov90_1block": float(r1_row["cov90_ana"]),
            "resync_es_1block": float(r1_row["es_norm"]),
            "resync_rmse_3block": float(np.mean([r["rmse"] for r in r3_rows])),
            "resync_es_3block": float(np.mean([r["es_norm"] for r in r3_rows])),
            "recovery_steady_rmse": float(np.mean([r["rmse"] for r in rec_rows])),
            "recovery_cov90": float(np.mean([r["cov90_ana"] for r in rec_rows])),
            "recovery_excess_extreme_rate": float(np.mean([r["excess_extreme_rate"] for r in rec_rows])),
            "recovery_time_blocks": rec_time,
            "posterior_contraction_macro": float(rows[rec_start]["contraction_macro"]),
            "posterior_contraction_channel": float(rows[rec_start]["contraction_channel"]),
            "innovation_nis_first_recovery": None if np.isnan(nis_rec) else float(nis_rec),
            "innovation_nis_pre_blackout": None if np.isnan(nis_pre) else float(nis_pre),
        }

    return {"schedule": sched_info, "arms": out_arms}


def _aggregate_arms(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    arms = list(records[0]["arms"].keys())
    metric_keys = [
        k for k, v in records[0]["arms"][arms[0]].items()
        if isinstance(v, (int, float)) or v is None
    ]
    agg: dict[str, Any] = {}
    for arm in arms:
        d: dict[str, Any] = {
            "all_finite": bool(all(r["arms"][arm]["all_finite"] for r in records)),
        }
        for mk in metric_keys:
            vals = [r["arms"][arm][mk] for r in records if r["arms"][arm][mk] is not None and np.isfinite(r["arms"][arm][mk])]
            if vals:
                d[mk] = {"mean": float(np.mean(vals)), "median": float(np.median(vals))}
            else:
                d[mk] = None
        agg[arm] = d
    return agg


def run_benchmark(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261206) -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1. D0-spontaneous track (6 seeds, known latent truth X_t*)
    d0_rows: list[dict[str, Any]] = []
    d0_short_rows: list[dict[str, Any]] = []
    d0_interm_rows: list[dict[str, Any]] = []
    cfg = d0s.SpontaneousWorldConfig(C=48, d=3, T=1600, dt=0.5, macro_step_frames=10)
    fit_end, cal_end = 800, 1200
    for s_idx in range(6):
        cur_seed = seed + s_idx
        theta = d0s.sample_theta(np.random.default_rng(cur_seed), cfg, epistemic_scale=1.0)
        out = d0s.simulate_trajectory(theta, cfg, process_seed=cur_seed + 500)
        y = out["y"]
        chart = CausalPCAChart(dim=cfg.d).fit(y[:fit_end])
        y_std = chart.standardize(y)
        latent_std = (out["latent_mean"] - chart.mean_[None, :]) / chart.std_[None, :]
        x = chart.project_std(y_std)
        huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=cfg.macro_step_frames)
        s_f, o_s = huber.transform(x)

        for target_list, mode in (
            (d0_rows, "blackout_60s"),
            (d0_short_rows, "blackout_20s"),
            (d0_interm_rows, "intermittent_30s"),
        ):
            target_list.append(
                _evaluate_record_interruption(
                    y_std, x, s_f, o_s, chart,
                    fit_end=fit_end, cal_end=cal_end, test_start=cal_end, test_end=cfg.T,
                    dt=cfg.dt, H=cfg.macro_step_frames, seed=cur_seed,
                    latent_truth=latent_std, schedule_mode=mode, mc_draws=24,
                )
            )
    print(f"[D8.1] D0-spontaneous (6 seeds x 3 schedules) completed in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Strictly 41 development records (zero external records)
    cohorts = d2._load_cohort_records()
    total_recs = sum(len(v) for v in cohorts.values())
    if total_recs != 41:
        raise RuntimeError(f"Expected strictly 41 development records, got {total_recs}")

    real_by_cohort: dict[str, list[dict[str, Any]]] = {c: [] for c in cohorts}
    all_real_rows: list[dict[str, Any]] = []
    for cname, items in cohorts.items():
        for idx, item in enumerate(items):
            rec = item["record"]
            fold_spec = item["fold_spec"]
            p = d2._prepare_record(rec, fold_spec)
            H = int(rec.get("H_step", d2.h6_core.H))
            row = _evaluate_record_interruption(
                p["y_std"], p["x"], p["s"], p["o"], p["chart"],
                fit_end=p["fit_end"], cal_end=p["cal_end"], test_start=p["test_start"], test_end=p["test_end"],
                dt=float(p["dt"]), H=H, seed=seed + idx,
                latent_truth=None, schedule_mode="blackout_60s", mc_draws=24,
            )
            row["record_id"] = str(rec["record_id"])
            row["cohort"] = cname
            real_by_cohort[cname].append(row)
            all_real_rows.append(row)
            if idx == 0 or (idx + 1) % 5 == 0 or idx + 1 == len(items):
                m_b = row["arms"]["MAGI_D_BeliefState"]
                o_b = row["arms"]["OpenLoop_D5B"]
                print(
                    f"[D8.1] {cname:21s} {idx+1:2d}/{len(items):2d} "
                    f"blk={row['schedule']['blackout']}H "
                    f"1blkRMSE Open={o_b['resync_rmse_1block']:.3f}->MAGI={m_b['resync_rmse_1block']:.3f} "
                    f"cMac={m_b['posterior_contraction_macro']:.3f}",
                    flush=True,
                )

    d0_sum = _aggregate_arms(d0_rows)
    real_sum = {c: _aggregate_arms(rows) for c, rows in real_by_cohort.items()}
    real_sum["ALL_41"] = _aggregate_arms(all_real_rows)

    m_d0 = d0_sum["MAGI_D_BeliefState"]
    o_d0 = d0_sum["OpenLoop_D5B"]
    s_d0 = d0_sum["Standard_KF_Baseline"]
    h_d0 = d0_sum["HardReset_AfterBlackout"]

    m_r = real_sum["ALL_41"]["MAGI_D_BeliefState"]
    o_r = real_sum["ALL_41"]["OpenLoop_D5B"]
    s_r = real_sum["ALL_41"]["Standard_KF_Baseline"]
    h_r = real_sum["ALL_41"]["HardReset_AfterBlackout"]

    gates = {
        "d0_magi_beats_openloop_recovery": bool(m_d0["resync_rmse_3block"]["mean"] < o_d0["resync_rmse_3block"]["mean"]),
        "d0_magi_beats_standard_kf": bool(m_d0["recovery_steady_rmse"]["mean"] < s_d0["recovery_steady_rmse"]["mean"]),
        "d0_magi_beats_hardreset_1block": bool(m_d0["resync_rmse_1block"]["mean"] < h_d0["resync_rmse_1block"]["mean"]),
        "real_magi_beats_openloop_recovery": bool(m_r["resync_rmse_3block"]["mean"] < o_r["resync_rmse_3block"]["mean"]),
        "real_magi_beats_standard_kf": bool(m_r["recovery_steady_rmse"]["mean"] < s_r["recovery_steady_rmse"]["mean"]),
        "real_magi_beats_hardreset_1block_or_cov90": bool(
            m_r["resync_rmse_1block"]["mean"] < h_r["resync_rmse_1block"]["mean"]
            or abs(m_r["resync_cov90_1block"]["mean"] - 0.90) < abs(h_r["resync_cov90_1block"]["mean"] - 0.90)
        ),
        "posterior_contraction_strict_lt_1": bool(
            m_d0["posterior_contraction_macro"]["mean"] < 1.0
            and m_r["posterior_contraction_macro"]["mean"] < 1.0
            and m_r["posterior_contraction_channel"]["mean"] < 1.0
        ),
        "all_trajectories_finite": bool(all(d0_sum[a]["all_finite"] and real_sum["ALL_41"][a]["all_finite"] for a in d0_sum)),
    }

    payload = {
        "schema": "magi_d.d8_1_interruption_recovery.v1",
        "firewall": "strict_d0_and_dev41_only",
        "elapsed_s": float(time.perf_counter() - t0),
        "d0_schedules": {
            "blackout_60s": d0_sum,
            "blackout_20s": _aggregate_arms(d0_short_rows),
            "intermittent_30s": _aggregate_arms(d0_interm_rows),
        },
        "real_dev41_summary": real_sum,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_benchmark()
    passed = sum(1 for v in res["gates"].values() if v)
    print(f"\nCompleted D8.1 in {res['elapsed_s']:.1f}s | Gates ({passed}/{len(res['gates'])}):", json.dumps(res["gates"], indent=1))
