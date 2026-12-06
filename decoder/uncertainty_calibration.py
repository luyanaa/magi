"""MAGI-D D8.2: Principled Anisotropic Variance Budget, Heavy-Tail/Conformal, and NIS Calibration."""
from __future__ import annotations

import copy
from typing import Any, Optional, Sequence, Tuple
import numpy as np

from .autonomous_realization import _norm_es, _safe_cholesky_cov
from .belief_state import BeliefState, MAGIDDigitalTwin
from .integrated_magi_d import IntegratedMAGIDGenerator, _select_cal_origins

CHI2_9_90 = 14.68365657


def rollout_student_t_macro(
    macro: Any,
    x0: np.ndarray,
    x_prev: np.ndarray,
    s0: np.ndarray,
    s_prev: np.ndarray,
    o0: np.ndarray,
    n_steps: int,
    num_samples: int = 1,
    rng: Optional[np.random.Generator] = None,
    nu_df: float = 8.0,
    substep_bridge: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[np.ndarray, ...]]:
    """Variance-preserving elliptical Student-t rollout of StochasticSlowFastMacro.

    Each shock z ~ N(0, I_d) is divided by sqrt(u) where u ~ chi2(nu)/nu and multiplied
    by sqrt((nu - 2) / nu) so exact second-moment covariance equals Gaussian rollout
    (preserving channel StdRatio) while modeling regime-switching heavy tails.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    def _batch(a: np.ndarray) -> np.ndarray:
        arr = np.asarray(a, dtype=np.float64)
        return np.repeat(arr[None, :], num_samples, axis=0) if arr.ndim == 1 else arr.copy()

    xc, xp, sc, sp, oc = _batch(x0), _batch(x_prev), _batch(s0), _batch(s_prev), _batch(o0)
    M, d = xc.shape
    H = int(macro.step_frames)
    A1_r, A2_r, b_r = macro.raw_params_
    A1_f, A2_f, b_f = macro.fast_params_
    a = float(macro.alpha_blend_)
    scale = float(np.sqrt(max(macro.noise_temp_, 0.0)))
    nu = float(max(nu_df, 3.5))
    var_norm = float(np.sqrt((nu - 2.0) / nu))

    def _draw_t(n_rows: int) -> np.ndarray:
        z = rng.standard_normal((n_rows, d))
        u = rng.gamma(0.5 * nu, 2.0 / nu, size=(n_rows, 1))
        return (z / np.sqrt(np.maximum(u, 1e-8))) * var_norm

    x_macro = np.empty((M, n_steps, d), dtype=np.float64)
    s_macro = np.empty((M, n_steps, d), dtype=np.float64)
    o_macro = np.empty((M, n_steps, d), dtype=np.float64)
    x_sub = np.empty((M, n_steps * H, d), dtype=np.float64)
    s_sub = np.empty((M, n_steps * H, d), dtype=np.float64)
    o_sub = np.empty((M, n_steps * H, d), dtype=np.float64)

    prev_x, prev_s, prev_o = xc.copy(), sc.copy(), oc.copy()
    for k in range(n_steps):
        o_next = macro.mu_o_[None, :] + (oc - macro.mu_o_[None, :]) * macro.phi_o_[None, :]
        if scale > 0.0:
            o_next = o_next + scale * (_draw_t(M) @ macro.L_o_.T)
        x_r = xc @ A1_r.T + xp @ A2_r.T + b_r[None, :]
        s_f = sc @ A1_f.T + sp @ A2_f.T + b_f[None, :]
        x_next = (1.0 - a) * x_r + a * (s_f + o_next)
        if scale > 0.0:
            x_next = x_next + scale * (_draw_t(M) @ macro.L_blend_.T)
        s_next = x_next - o_next

        x_macro[:, k, :] = x_next
        s_macro[:, k, :] = s_next
        o_macro[:, k, :] = o_next

        frac = np.arange(1, H + 1, dtype=np.float64)[None, :, None] / float(H)
        x_chord = prev_x[:, None, :] + frac * (x_next - prev_x)[:, None, :]
        s_chord = prev_s[:, None, :] + frac * (s_next - prev_s)[:, None, :]
        o_chord = prev_o[:, None, :] + frac * (o_next - prev_o)[:, None, :]
        if substep_bridge and H > 1 and scale > 0.0:
            incr = rng.standard_normal((M, H, d)) * (macro.bridge_std_[None, None, :] * scale)
            W = np.cumsum(incr, axis=1)
            B = W - frac * W[:, -1:, :]
            s_chord = s_chord + B
            x_chord = s_chord + o_chord

        sl = slice(k * H, (k + 1) * H)
        x_sub[:, sl, :] = x_chord
        s_sub[:, sl, :] = s_chord
        o_sub[:, sl, :] = o_chord
        xp, xc, sp, sc, oc = xc, x_next, sc, s_next, o_next
        prev_x, prev_s, prev_o = x_next, s_next, o_next

    return x_macro, s_sub, o_sub, (x_macro, s_macro, o_macro, x0, s0)


class AnisotropicMacroCalibrator:
    """D8.2 Anisotropic per-PC macro Q_z + downward-capable StdRatio-constrained budget."""

    def __init__(
        self,
        pc_scale_bounds: Tuple[float, float] = (0.55, 1.85),
        shrink_prior_n: float = 6.0,
        anchor_budget_grid: Sequence[float] = (0.25, 0.40, 0.55, 0.75, 1.0),
        res_budget_grid: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 1.0),
        stdr_penalty: float = 0.35,
    ):
        self.pc_scale_bounds = tuple(float(v) for v in pc_scale_bounds)
        self.shrink_prior_n = float(shrink_prior_n)
        self.anchor_budget_grid = tuple(float(v) for v in anchor_budget_grid)
        self.res_budget_grid = tuple(float(v) for v in res_budget_grid)
        self.stdr_penalty = float(stdr_penalty)

        self.pc_std_scales_: Optional[np.ndarray] = None
        self.raw_pc_var_ratios_: Optional[np.ndarray] = None
        self.anchor_budget_scale_: float = 1.0
        self.res_budget_scale_: float = 1.0

    def calibrate_clone(
        self,
        gen: IntegratedMAGIDGenerator,
        y_full: np.ndarray,
        x_full: np.ndarray,
        s_full: np.ndarray,
        o_full: np.ndarray,
        fit_end: int,
        cal_end: int,
        eval_steps: Sequence[int] = (4, 5, 6),
        seed: int = 20261206,
    ) -> IntegratedMAGIDGenerator:
        """Fit anisotropic per-PC macro noise and downward-capable joint budget strictly on cal."""
        clone = copy.deepcopy(gen)
        assert clone.macro is not None and clone.macro.L_blend_ is not None and clone.macro.L_o_ is not None
        clone.macro_cov_scale_ = 1.0
        clone.macro.noise_temp_ = float(clone.base_macro_noise_temp_)
        d = int(x_full.shape[1])

        H = int(clone.step_frames_)
        cal_origins = _select_cal_origins(fit_end, cal_end, H, max_origins=8)
        if cal_origins.size < 2:
            self.pc_std_scales_ = np.ones(d, dtype=np.float64)
            self.raw_pc_var_ratios_ = np.ones(d, dtype=np.float64)
            self.anchor_budget_scale_ = 1.0
            self.res_budget_scale_ = 1.0
            return clone

        # 1. Estimate empirical per-PC variance ratio r_k on cal W_46 (unscaled Gaussian macro)
        n_roll = max(int(k) for k in eval_steps)
        step_idx = np.asarray([int(k) - 1 for k in eval_steps], dtype=np.int64)
        N_u = cal_origins.size
        M_c = 24

        y_tgt_pc = np.stack([x_full[u + np.asarray(eval_steps) * H] for u in cal_origins], axis=0)  # (N_u, 3, d)
        x0_r = np.repeat(x_full[cal_origins][None, :, :], M_c, axis=0).reshape(M_c * N_u, d)
        xp_r = np.repeat(x_full[cal_origins - H][None, :, :], M_c, axis=0).reshape(M_c * N_u, d)
        s0_r = np.repeat(s_full[cal_origins][None, :, :], M_c, axis=0).reshape(M_c * N_u, d)
        sp_r = np.repeat(s_full[cal_origins - H][None, :, :], M_c, axis=0).reshape(M_c * N_u, d)
        o0_r = np.repeat(o_full[cal_origins][None, :, :], M_c, axis=0).reshape(M_c * N_u, d)

        xm, _, _, _ = clone.macro.rollout_macro_substepped(
            x0_r, xp_r, s0_r, sp_r, o0_r,
            n_steps=n_roll, num_samples=M_c * N_u, rng=np.random.default_rng(seed + 117),
            stochastic=True, substep_bridge=False,
        )
        xm_c = xm[:, step_idx, :].reshape(M_c, N_u, len(step_idx), d)
        mu_c = np.mean(xm_c, axis=0)
        pred_v = np.maximum(np.var(xm_c, axis=0, ddof=1), 1e-6)  # (N_u, 3, d)
        sq_err = (y_tgt_pc - mu_c) ** 2
        raw_ratios = np.mean(sq_err, axis=(0, 1)) / np.maximum(np.mean(pred_v, axis=(0, 1)), 1e-6)
        w_eb = float(N_u) / float(N_u + self.shrink_prior_n)
        shrunk_ratios = w_eb * raw_ratios + (1.0 - w_eb) * 1.0
        pc_scales = np.clip(np.sqrt(np.maximum(shrunk_ratios, 1e-4)), self.pc_scale_bounds[0], self.pc_scale_bounds[1])

        D_pc = np.diag(pc_scales)
        Sig_b = clone.macro.L_blend_ @ clone.macro.L_blend_.T
        Sig_o = clone.macro.L_o_ @ clone.macro.L_o_.T
        clone.macro.L_blend_ = _safe_cholesky_cov(D_pc @ Sig_b @ D_pc, min_var=1e-7)
        clone.macro.L_o_ = _safe_cholesky_cov(D_pc @ Sig_o @ D_pc, min_var=1e-7)
        self.raw_pc_var_ratios_ = raw_ratios
        self.pc_std_scales_ = pc_scales

        # 2. Downward-capable joint budget calibration prioritizing channel StdRatio <= 1.35 + ES + Cov90
        offsets_l = np.asarray([int(k) * H - 1 for k in eval_steps], dtype=np.int64)
        C = clone.C_
        tgt = np.concatenate([y_full[u + np.asarray(eval_steps) * H] for u in cal_origins], axis=0)
        cal_std = np.maximum(np.std(tgt, axis=0), 1e-4)
        st_list = [
            clone.initial_state_at(int(u), y_full[: u + 1], x_full[: u + 1], s_full[: u + 1], o_full[: u + 1])
            for u in cal_origins
        ]
        st_batch = IntegratedMAGIDGenerator._stack_batch_states(st_list, 16)

        best_score = float("inf")
        best_ab, best_rb = 1.0, 1.0
        for ab in self.anchor_budget_grid:
            for rb in self.res_budget_grid:
                clone.anchor_budget_scale_ = float(ab)
                clone.res_budget_scale_ = float(rb)
                arr, _ = clone.rollout_simulate(
                    st_batch, n_macro_steps=n_roll, num_samples=16 * N_u,
                    rng=np.random.default_rng(seed + 131), stochastic=True,
                )
                samples = arr.reshape(16, N_u, n_roll * H, C)[:, :, offsets_l, :].reshape(16, -1, C)
                es = _norm_es(samples, tgt)
                sr = float(np.median(np.std(samples, axis=1) / cal_std[None, :]))
                q05 = np.percentile(samples, 5.0, axis=0)
                q95 = np.percentile(samples, 95.0, axis=0)
                cov90 = float(np.mean((tgt >= q05) & (tgt <= q95)))
                score = es + self.stdr_penalty * abs(float(np.log(np.clip(sr, 0.05, 20.0)))) + 0.10 * abs(cov90 - 0.90)
                if score < best_score:
                    best_score = score
                    best_ab, best_rb = float(ab), float(rb)

        clone.anchor_budget_scale_ = best_ab
        clone.res_budget_scale_ = best_rb
        self.anchor_budget_scale_ = best_ab
        self.res_budget_scale_ = best_rb
        return clone


class HeavyTailConformalCalibrator:
    """Calibrates Student-t macro degrees of freedom and causal 9D conformal quantile on cal."""

    def __init__(self, target_alpha: float = 0.10):
        self.target_alpha = float(target_alpha)
        self.nu_t_: float = 12.0
        self.kurt_cal_: float = 0.0
        self.conf_q90_threshold_: float = CHI2_9_90
        self.n_cal_origins_: int = 0

    def fit(
        self,
        gen: IntegratedMAGIDGenerator,
        x_full: np.ndarray,
        s_full: np.ndarray,
        o_full: np.ndarray,
        fit_end: int,
        cal_end: int,
        eval_steps: Sequence[int] = (4, 5, 6),
        seed: int = 20261206,
    ) -> "HeavyTailConformalCalibrator":
        assert gen.macro is not None
        H = int(gen.step_frames_)
        cal_origins = _select_cal_origins(fit_end, cal_end, H, max_origins=12)
        if cal_origins.size < 2:
            self.nu_t_ = 12.0
            self.kurt_cal_ = 0.0
            self.conf_q90_threshold_ = CHI2_9_90
            self.n_cal_origins_ = int(cal_origins.size)
            return self

        n_roll = max(int(k) for k in eval_steps)
        step_idx = np.asarray([int(k) - 1 for k in eval_steps], dtype=np.int64)
        N_u = cal_origins.size
        d = int(x_full.shape[1])
        M_c = 32
        K_dim = len(step_idx) * d

        y9_true = np.stack([x_full[u + np.asarray(eval_steps) * H] for u in cal_origins], axis=0).reshape(N_u, K_dim)
        x0_r = np.repeat(x_full[cal_origins][None, :, :], M_c, axis=0).reshape(M_c * N_u, d)
        xp_r = np.repeat(x_full[cal_origins - H][None, :, :], M_c, axis=0).reshape(M_c * N_u, d)
        s0_r = np.repeat(s_full[cal_origins][None, :, :], M_c, axis=0).reshape(M_c * N_u, d)
        sp_r = np.repeat(s_full[cal_origins - H][None, :, :], M_c, axis=0).reshape(M_c * N_u, d)
        o0_r = np.repeat(o_full[cal_origins][None, :, :], M_c, axis=0).reshape(M_c * N_u, d)

        xm, _, _, _ = gen.macro.rollout_macro_substepped(
            x0_r, xp_r, s0_r, sp_r, o0_r,
            n_steps=n_roll, num_samples=M_c * N_u, rng=np.random.default_rng(seed + 211),
            stochastic=True, substep_bridge=False,
        )
        xm_c = xm[:, step_idx, :].reshape(M_c, N_u, K_dim)
        eye_k = np.eye(K_dim, dtype=np.float64) * 1e-4

        q_vals = np.empty(N_u, dtype=np.float64)
        w_all = np.empty((N_u, K_dim), dtype=np.float64)
        for i in range(N_u):
            s_i = xm_c[:, i, :]
            mu_i = np.mean(s_i, axis=0)
            xc_i = s_i - mu_i[None, :]
            cov_i = 0.5 * ((xc_i.T @ xc_i) / float(max(M_c - 1, 1)) + eye_k)
            cov_i = cov_i + cov_i.T
            L = np.linalg.cholesky(cov_i)
            w_u = np.linalg.solve(L, y9_true[i] - mu_i)
            w_all[i] = w_u
            q_vals[i] = float(np.sum(w_u * w_u))

        wf = w_all.reshape(-1)
        wstd = max(float(np.std(wf)), 1e-8)
        wn = (wf - float(np.mean(wf))) / wstd
        kurt = max(float(np.mean(wn ** 4) - 3.0), 0.0)
        self.kurt_cal_ = kurt
        self.nu_t_ = float(np.clip(4.0 + 6.0 / max(kurt, 0.1), 4.5, 40.0))

        # Finite-sample conformal quantile shrunk toward Gaussian chi2_9(0.90)
        q_level = min(1.0, np.ceil((N_u + 1) * (1.0 - self.target_alpha)) / float(max(N_u, 1)))
        q_emp = float(np.quantile(q_vals, q_level))
        w_conf = float(N_u) / float(N_u + 4.0)
        self.conf_q90_threshold_ = float(np.clip(w_conf * q_emp + (1.0 - w_conf) * CHI2_9_90, CHI2_9_90 * 0.8, 60.0))
        self.n_cal_origins_ = int(N_u)
        return self

    def rollout_student_t_channels(
        self,
        gen: IntegratedMAGIDGenerator,
        st_batch: Any,
        n_macro_steps: int,
        num_samples: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Full 6-equation rollout using variance-preserving Student-t macro innovations."""
        assert gen.macro is not None and gen.adaptive_anchor is not None and gen.decoder is not None
        assert gen.R_phi_ is not None and gen.sig_eps_diag_ is not None and gen.B_eps_ is not None and gen.sig_nu_ is not None
        H = int(gen.step_frames_)
        T_out = int(n_macro_steps) * H
        M, C = st_batch.r.shape

        _, s_sub, o_sub, _ = rollout_student_t_macro(
            gen.macro, st_batch.x, st_batch.x_prev, st_batch.s, st_batch.s_prev, st_batch.o,
            n_steps=int(n_macro_steps), num_samples=M, rng=rng, nu_df=self.nu_t_, substep_bridge=True,
        )

        anch = gen.adaptive_anchor
        mu_p = gen._project_perp(np.asarray(anch.anchor.mu_, dtype=np.float64))[None, :]
        phi_fit = np.asarray(anch.anchor.phi_, dtype=np.float64)
        phi_p = 1.0 - float(anch.lambda_shrink_) * (1.0 - phi_fit)
        stoch_zeta = bool(anch.anchor_temp_ > 0.0)
        if stoch_zeta:
            phi_p = np.minimum(phi_p, anch.stochastic_phi_cap)
        phi_pb = phi_p[None, :]
        d_zeta = (
            anch.d_perp_
            if anch.d_perp_ is not None
            else np.asarray(anch.anchor.innov_std_, dtype=np.float64) * np.sqrt(max(anch.anchor_temp_, 0.0))
        ) * float(gen.anchor_budget_scale_)
        o_perp_sub = np.empty((M, T_out, C), dtype=np.float64)
        o_p_curr = gen._project_perp(st_batch.o_perp.copy())
        for t in range(T_out):
            nxt = mu_p + phi_pb * (o_p_curr - mu_p)
            if stoch_zeta:
                nxt = nxt + rng.standard_normal((M, C)) * d_zeta[None, :]
            o_p_curr = gen._project_perp(nxt)
            o_perp_sub[:, t, :] = o_p_curr

        sf = gen.decoder.stateful
        tau_ch = sf.tau_per_channel_
        decay = np.where(tau_ch > 0.0, np.exp(-gen.dt_ / np.maximum(tau_ch, 1e-6)), 0.0)
        one_minus = 1.0 - decay
        s_prev_seq = np.concatenate([st_batch.s[:, None, :], s_sub[:, :-1, :]], axis=1)
        ones = np.ones((M, T_out, 1), dtype=np.float64)
        F_seq = np.concatenate([s_sub, s_prev_seq, o_sub, ones], axis=2)
        drives = np.einsum("mtp,pc->mtc", F_seq, sf.W_)

        r_sub = np.empty((M, T_out, C), dtype=np.float64)
        r_curr = st_batch.r.copy()
        for t in range(T_out):
            r_curr = decay[None, :] * r_curr + one_minus[None, :] * drives[:, t, :]
            r_sub[:, t, :] = r_curr

        e_sub = np.empty((M, T_out, C), dtype=np.float64)
        e_curr = st_batch.e.copy()
        r_lr = gen.B_eps_.shape[1]
        rb_sc = float(gen.res_budget_scale_)
        d_eps = gen.sig_eps_diag_[None, :] * rb_sc
        B_sc = gen.B_eps_ * rb_sc
        phi_e = gen.R_phi_[None, :]
        for t in range(T_out):
            if rb_sc > 0.0:
                inn = rng.standard_normal((M, C)) * d_eps
                if r_lr > 0:
                    inn = inn + rng.standard_normal((M, r_lr)) @ B_sc.T
                e_curr = phi_e * e_curr + inn
            else:
                e_curr = phi_e * e_curr
            e_sub[:, t, :] = e_curr

        if rb_sc > 0.0:
            nu_sub = rng.standard_normal((M, T_out, C)) * (gen.sig_nu_[None, None, :] * rb_sc)
        else:
            nu_sub = np.zeros((M, T_out, C), dtype=np.float64)
        return r_sub + o_perp_sub + e_sub + nu_sub


class NISAdaptiveAssimilator:
    """Online NIS-gated process-noise heteroscedastic scaling wrapper around MAGIDDigitalTwin."""

    def __init__(
        self,
        twin: MAGIDDigitalTwin,
        ema_decay: float = 0.35,
        nis_threshold: float = 1.2,
        beta: float = 0.65,
        max_scale: float = 4.0,
    ):
        self.twin = twin
        self.ema_decay = float(ema_decay)
        self.nis_threshold = float(nis_threshold)
        self.beta = float(beta)
        self.max_scale = float(max_scale)
        self._base_Q_macro = twin.Q_macro.copy()
        self.eta_bar: float = 1.0
        self.q_scale: float = 1.0

    def reset(self) -> None:
        self.eta_bar = 1.0
        self.q_scale = 1.0

    def predict_block(
        self,
        belief: BeliefState,
        u_block: Optional[np.ndarray] = None,
    ) -> Tuple[BeliefState, dict[str, np.ndarray]]:
        q_used = float(self.q_scale)
        self.twin.Q_macro = self._base_Q_macro * q_used
        try:
            return self.twin.predict_block(belief, u_block=u_block)
        finally:
            self.twin.Q_macro = self._base_Q_macro

    def assimilate_block(
        self,
        belief: BeliefState,
        y_obs_block: Optional[np.ndarray] = None,
        u_block: Optional[np.ndarray] = None,
    ) -> Tuple[BeliefState, dict[str, Any]]:
        q_used = float(self.q_scale)
        self.twin.Q_macro = self._base_Q_macro * q_used
        try:
            post, info = self.twin.assimilate_block(belief, y_obs_block=y_obs_block, u_block=u_block)
        finally:
            self.twin.Q_macro = self._base_Q_macro

        if y_obs_block is not None and info.get("nis_macro") is not None:
            nis_m = float(np.clip(info["nis_macro"], 0.2, 12.0))
            self.eta_bar = (1.0 - self.ema_decay) * self.eta_bar + self.ema_decay * nis_m
        else:
            # Gently relax toward baseline 1.0 when unobserved
            self.eta_bar = (1.0 - 0.15) * self.eta_bar + 0.15 * 1.0

        self.q_scale = float(np.clip(1.0 + self.beta * max(self.eta_bar - self.nis_threshold, 0.0), 1.0, self.max_scale))
        return post, {
            **info,
            "q_scale_used": q_used,
            "q_scale_next": self.q_scale,
            "eta_bar": self.eta_bar,
        }


class DecoupledFilterAssimilator:
    """Decouples open-loop rollout diffusion budget from closed-loop Kalman filter Q/R.

    In D8.2-dev, compressing anchor_budget_scale_ / res_budget_scale_ to fix open-loop
    StdRatio shrank filter channel process variance and caused steady cov90 undercoverage.
    DecoupledFilterAssimilator leaves ``open_loop_twin`` untouched for Simulate/Predict,
    while restoring unshrunk channel noise baselines and applying dual NIS-gated adaptive
    inflation over macro Q_macro and channel (d_zeta, eps_var_tot) during Assimilate.
    """

    def __init__(
        self,
        open_loop_twin: MAGIDDigitalTwin,
        filter_base_twin: Optional[MAGIDDigitalTwin] = None,
        ema_decay: float = 0.35,
        macro_nis_threshold: float = 1.15,
        ch_nis_threshold: float = 1.15,
        beta_macro: float = 0.85,
        beta_ch: float = 0.65,
        max_macro_scale: float = 5.0,
        max_ch_scale: float = 3.5,
        channel_floor_gain: float = 1.0,
    ):
        self.open_loop_twin = open_loop_twin
        self.twin = open_loop_twin
        self.ema_decay = float(ema_decay)
        self.macro_nis_threshold = float(macro_nis_threshold)
        self.ch_nis_threshold = float(ch_nis_threshold)
        self.beta_macro = float(beta_macro)
        self.beta_ch = float(beta_ch)
        self.max_macro_scale = float(max_macro_scale)
        self.max_ch_scale = float(max_ch_scale)
        self.channel_floor_gain = float(channel_floor_gain)

        self._ol_Q_macro = open_loop_twin.Q_macro.copy()
        self._ol_d_zeta = open_loop_twin.d_zeta.copy()
        self._ol_eps_var_tot = open_loop_twin.eps_var_tot.copy()
        self._ol_nu_var = open_loop_twin.nu_var.copy()

        if filter_base_twin is not None:
            self._base_d_zeta = np.maximum(filter_base_twin.d_zeta.copy(), self._ol_d_zeta) * self.channel_floor_gain
            self._base_eps_var_tot = np.maximum(filter_base_twin.eps_var_tot.copy(), self._ol_eps_var_tot) * (self.channel_floor_gain ** 2)
            self._base_nu_var = np.maximum(filter_base_twin.nu_var.copy(), self._ol_nu_var)
        else:
            ab = max(float(open_loop_twin.gen.anchor_budget_scale_), 0.35)
            rb = max(float(open_loop_twin.gen.res_budget_scale_), 0.50)
            self._base_d_zeta = (self._ol_d_zeta / ab) * self.channel_floor_gain
            self._base_eps_var_tot = (self._ol_eps_var_tot / (rb * rb)) * (self.channel_floor_gain ** 2)
            self._base_nu_var = self._ol_nu_var / (rb * rb)

        self._base_Q_macro = self._ol_Q_macro.copy()
        self.eta_macro: float = 1.0
        self.eta_ch: float = 1.0
        self.q_macro_scale: float = 1.0
        self.q_ch_scale: float = 1.0

    def reset(self) -> None:
        self.eta_macro = 1.0
        self.eta_ch = 1.0
        self.q_macro_scale = 1.0
        self.q_ch_scale = 1.0

    def _apply_filter_params(self) -> None:
        self.twin.Q_macro = self._base_Q_macro * float(self.q_macro_scale)
        self.twin.d_zeta = self._base_d_zeta * float(np.sqrt(self.q_ch_scale))
        self.twin.eps_var_tot = self._base_eps_var_tot * float(self.q_ch_scale)
        self.twin.nu_var = self._base_nu_var

    def _restore_open_loop_params(self) -> None:
        self.twin.Q_macro = self._ol_Q_macro
        self.twin.d_zeta = self._ol_d_zeta
        self.twin.eps_var_tot = self._ol_eps_var_tot
        self.twin.nu_var = self._ol_nu_var

    def predict_block(
        self,
        belief: BeliefState,
        u_block: Optional[np.ndarray] = None,
    ) -> Tuple[BeliefState, dict[str, np.ndarray]]:
        self._apply_filter_params()
        try:
            return self.twin.predict_block(belief, u_block=u_block)
        finally:
            self._restore_open_loop_params()

    def assimilate_block(
        self,
        belief: BeliefState,
        y_obs_block: Optional[np.ndarray] = None,
        u_block: Optional[np.ndarray] = None,
        obs_channel_mask: Optional[np.ndarray] = None,
    ) -> Tuple[BeliefState, dict[str, Any]]:
        qm_used = float(self.q_macro_scale)
        qc_used = float(self.q_ch_scale)
        self._apply_filter_params()
        try:
            post, info = self.twin.assimilate_block(
                belief, y_obs_block=y_obs_block, u_block=u_block, obs_channel_mask=obs_channel_mask
            )
        finally:
            self._restore_open_loop_params()

        if y_obs_block is not None and info.get("assimilated", False):
            if info.get("nis_macro") is not None:
                nm = float(np.clip(info["nis_macro"], 0.2, 14.0))
                self.eta_macro = (1.0 - self.ema_decay) * self.eta_macro + self.ema_decay * nm
            if info.get("nis_channel") is not None:
                nc = float(np.clip(info["nis_channel"], 0.2, 14.0))
                self.eta_ch = (1.0 - self.ema_decay) * self.eta_ch + self.ema_decay * nc
        else:
            self.eta_macro = (1.0 - 0.15) * self.eta_macro + 0.15 * 1.0
            self.eta_ch = (1.0 - 0.15) * self.eta_ch + 0.15 * 1.0

        self.q_macro_scale = float(
            np.clip(1.0 + self.beta_macro * max(self.eta_macro - self.macro_nis_threshold, 0.0), 1.0, self.max_macro_scale)
        )
        self.q_ch_scale = float(
            np.clip(1.0 + self.beta_ch * max(self.eta_ch - self.ch_nis_threshold, 0.0), 1.0, self.max_ch_scale)
        )
        return post, {
            **info,
            "q_macro_scale_used": qm_used,
            "q_ch_scale_used": qc_used,
            "q_macro_scale_next": self.q_macro_scale,
            "q_ch_scale_next": self.q_ch_scale,
            "eta_macro": self.eta_macro,
            "eta_ch": self.eta_ch,
        }
