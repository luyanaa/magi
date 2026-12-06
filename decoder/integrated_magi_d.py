"""MAGI-D Consolidation Batch 2 (D5.3): Unified 6-equation stochastic generative realization.

Unifies the winning MAGI-D components:
  * L1 Macro dynamics (`StochasticSlowFastMacro`, D5-B) with 9D cal joint coverage calibration.
  * L2 Orthogonal slow anchor (`AdaptiveOrthogonalAnchor`, D2-A/D5-B) projected strictly onto
    PCA3 orthogonal complement Q_perp = I - V V^T.
  * L2 Evoked drive operator K_c[u]_t (`D3-B SharedGraph` + optional `D4` trajectory-frozen
    SVI Bayesian epistemic residual) injected into pre-reporter drive a_t = D z_t + K_c[u]_t.
  * L3 Explicit calcium reporter r_t, method-of-moments separated colored residual e_t (AR(1)
    with low-rank spatial covariance), and white observation noise nu_t scaled by joint
    calibration-residual variance budget (preventing variance double-counting).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np

from .autonomous_realization import (
    AdaptiveOrthogonalAnchor,
    StochasticSlowFastMacro,
    _norm_es,
    _safe_cholesky_cov,
)
from .bayesian_distillation import BayesianFunctionalGraphDecoder, RecordingDistilledPrior
from .chart import CausalPCAChart
from .d2_decoders import OrthogonalStatefulDecoder
from .functional_graph import FunctionalGraphDecoder, causal_lag_basis
from .orthogonal_anchor import orthogonal_residual_std


@dataclass
class IntegratedState:
    """Complete explicit Markov state Z_t for unified predict/simulate realization."""

    x: np.ndarray
    x_prev: np.ndarray
    s: np.ndarray
    s_prev: np.ndarray
    o: np.ndarray
    o_perp: np.ndarray
    r: np.ndarray
    e: np.ndarray
    psi: np.ndarray  # (C, B) or (M, C, B) causal stimulus lag state

    def copy(self) -> "IntegratedState":
        return IntegratedState(
            x=self.x.copy(),
            x_prev=self.x_prev.copy(),
            s=self.s.copy(),
            s_prev=self.s_prev.copy(),
            o=self.o.copy(),
            o_perp=self.o_perp.copy(),
            r=self.r.copy(),
            e=self.e.copy(),
            psi=self.psi.copy(),
        )

    def as_batch(self, num_samples: int) -> "IntegratedState":
        def _rep(arr: np.ndarray, exp_ndim_single: int) -> np.ndarray:
            a = np.asarray(arr, dtype=np.float64)
            if a.ndim == exp_ndim_single:
                return np.repeat(a[None, ...], num_samples, axis=0)
            if a.shape[0] != num_samples:
                raise ValueError(f"Batch dim {a.shape[0]} != num_samples {num_samples}")
            return a.copy()

        return IntegratedState(
            x=_rep(self.x, 1),
            x_prev=_rep(self.x_prev, 1),
            s=_rep(self.s, 1),
            s_prev=_rep(self.s_prev, 1),
            o=_rep(self.o, 1),
            o_perp=_rep(self.o_perp, 1),
            r=_rep(self.r, 1),
            e=_rep(self.e, 1),
            psi=_rep(self.psi, 2),
        )


def _select_cal_origins(fit_end: int, cal_end: int, step_frames: int, max_origins: int = 8) -> np.ndarray:
    max_off = 6 * int(step_frames)
    if cal_end - max_off <= max(fit_end, int(step_frames)):
        return np.empty(0, dtype=np.int64)
    cands = np.arange(max(fit_end, int(step_frames)), cal_end - max_off, int(step_frames), dtype=np.int64)
    if cands.size > max_origins:
        stride = max(1, int(np.ceil(cands.size / float(max_origins))))
        cands = cands[::stride][:max_origins]
    return cands


class IntegratedMAGIDGenerator:
    """Unified 6-equation MAGI-D stochastic generator (spontaneous + evoked)."""

    def __init__(
        self,
        tau_bins_s: Sequence[float] = (0.5, 1.5, 3.5, 7.5),
        macro_cov_scale_grid: Sequence[float] = (0.75, 1.0, 1.25, 1.5, 1.85, 2.25),
        anchor_budget_grid: Sequence[float] = (0.5, 0.75, 1.0),
        res_budget_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
        e_rank: int = 4,
    ):
        self.tau_bins_s = tuple(float(t) for t in tau_bins_s)
        self.B = len(self.tau_bins_s)
        self.macro_cov_scale_grid = tuple(float(v) for v in macro_cov_scale_grid)
        self.anchor_budget_grid = tuple(float(v) for v in anchor_budget_grid)
        self.res_budget_grid = tuple(float(v) for v in res_budget_grid)
        self.e_rank = int(e_rank)

        self.chart: Optional[CausalPCAChart] = None
        self.macro: Optional[StochasticSlowFastMacro] = None
        self.adaptive_anchor: Optional[AdaptiveOrthogonalAnchor] = None
        self.decoder: Optional[OrthogonalStatefulDecoder] = None
        self.evoked_shared: Optional[FunctionalGraphDecoder] = None
        self.evoked_bayes: Optional[BayesianFunctionalGraphDecoder] = None

        self.dt_: float = 0.5
        self.step_frames_: int = 10
        self.C_: int = 0

        # Calibrated variance-budget parameters
        self.base_macro_noise_temp_: float = 1.0
        self.macro_cov_scale_: float = 1.0
        self.anchor_budget_scale_: float = 1.0
        self.res_budget_scale_: float = 1.0

        # Separated colored e_t (R, eps_diag, B_e) and white nu_t (sig_nu)
        self.R_phi_: Optional[np.ndarray] = None
        self.sig_eps_diag_: Optional[np.ndarray] = None
        self.B_eps_: Optional[np.ndarray] = None
        self.sig_nu_: Optional[np.ndarray] = None

    def _project_perp(self, arr: np.ndarray) -> np.ndarray:
        """Project trailing axis C onto PCA3 orthogonal complement Q_perp = I - V V^T."""
        assert self.chart is not None and self.chart.components_ is not None
        V = self.chart.components_  # (C, d), orthonormal columns
        return arr - (arr @ V) @ V.T

    def fit(
        self,
        chart: CausalPCAChart,
        y_std_fit: np.ndarray,
        x_fit: np.ndarray,
        s_fit: np.ndarray,
        o_fit: np.ndarray,
        y_std_cal: np.ndarray,
        x_cal: np.ndarray,
        s_cal: np.ndarray,
        o_cal: np.ndarray,
        dt: float,
        step_frames: int,
        eval_steps: Sequence[int] = (4, 5, 6),
        seed: int = 20261206,
    ) -> "IntegratedMAGIDGenerator":
        self.chart = chart
        self.dt_ = float(dt)
        self.step_frames_ = int(step_frames)
        self.C_ = int(y_std_fit.shape[1])
        C = self.C_
        H = self.step_frames_

        x_full = np.concatenate([x_fit, x_cal], axis=0)
        s_full = np.concatenate([s_fit, s_cal], axis=0)
        o_full = np.concatenate([o_fit, o_cal], axis=0)
        y_full = np.concatenate([y_std_fit, y_std_cal], axis=0)
        fit_end = int(y_std_fit.shape[0])
        cal_end = int(y_full.shape[0])

        # 1. Fit L1 macro, L2 adaptive anchor, L3 stateful readout
        self.macro = StochasticSlowFastMacro(step_frames=H).fit(
            x_full, s_full, o_full, fit_end=fit_end, cal_end=cal_end, eval_steps=eval_steps, seed=seed
        )
        self.base_macro_noise_temp_ = float(self.macro.noise_temp_)

        self.adaptive_anchor = AdaptiveOrthogonalAnchor().fit(
            chart, y_std_fit, y_std_cal, dt=dt, step_frames=H, eval_steps=eval_steps, seed=seed
        )
        self.decoder = OrthogonalStatefulDecoder().fit(
            chart, y_std_fit, x_fit, s_fit, o_fit, y_std_cal, x_cal, s_cal, o_cal, dt=dt
        )

        # 2. Method-of-moments separation of lag-0 white nu_t vs AR(1) colored e_t on fit residual
        z_fit = orthogonal_residual_std(chart, y_std_fit)
        o_perp_fit, _ = self.adaptive_anchor.anchor.predict_sequence(z_fit)
        o_perp_fit = self._project_perp(o_perp_fit)
        r_fit, _ = self.decoder.stateful.predict_mean_sequence(x_fit, s_fit, o_fit, dt=dt, s_prev_init=s_fit[0])
        w_fit = y_std_fit - (r_fit + o_perp_fit)
        self._fit_mom_residual(w_fit)

        # 3. Calibrate macro_cov_scale_ strictly on cal 9D W_46 joint coverage (fixing RawRandi J9D90)
        cal_origins = _select_cal_origins(fit_end, cal_end, H, max_origins=8)
        if cal_origins.size >= 2:
            self._calibrate_macro_9d(x_full, s_full, o_full, cal_origins, H, eval_steps, seed=seed)
            self._calibrate_joint_budget(y_full, x_full, s_full, o_full, cal_origins, H, eval_steps, seed=seed)
        else:
            self.macro_cov_scale_ = 1.0
            self.anchor_budget_scale_ = 1.0
            self.res_budget_scale_ = 1.0
        return self

    def _fit_mom_residual(self, w_fit: np.ndarray) -> None:
        """Method-of-moments separation of colored AR(1) e_t and white nu_t."""
        T_f, C = w_fit.shape
        wc = w_fit - np.mean(w_fit, axis=0, keepdims=True)
        g0 = np.mean(wc * wc, axis=0)
        if T_f >= 5:
            g1 = np.mean(wc[1:] * wc[:-1], axis=0)
            g2 = np.mean(wc[2:] * wc[:-2], axis=0)
            pos = g1 > 1e-8
            R = np.where(pos, np.clip(g2 / np.maximum(g1, 1e-8), 0.0, 0.96), 0.0)
            sig_e2 = np.where(pos, np.clip(g1 / np.maximum(R, 0.15), 0.0, 0.95 * g0), 0.0)
            sig_nu2 = np.maximum(g0 - sig_e2, 1e-8)
            sig_eps2 = np.maximum(sig_e2 * (1.0 - R * R), 0.0)
        else:
            R = np.zeros(C, dtype=np.float64)
            sig_eps2 = np.zeros(C, dtype=np.float64)
            sig_nu2 = np.maximum(g0, 1e-8)

        self.R_phi_ = R
        self.sig_nu_ = np.sqrt(sig_nu2)

        # Low-rank spatial correlation for colored innovation eps_t preserving exact marginal sig_eps2
        r_eff = min(self.e_rank, C - 1 if C > 1 else 0, max(T_f - 2, 0))
        if r_eff > 0 and T_f >= 5 and np.any(sig_eps2 > 1e-10):
            inn = wc[1:] - R[None, :] * wc[:-1]
            inn_std = np.maximum(np.std(inn, axis=0), 1e-8)
            inn_n = inn / inn_std[None, :]
            _, svals, vt = np.linalg.svd(inn_n, full_matrices=False)
            evals = (svals * svals) / float(max(inn.shape[0] - 1, 1))
            floor = float(np.median(evals[r_eff:])) if evals.size > r_eff else 0.0
            lr_evals = np.maximum(evals[:r_eff] - floor, 0.0)
            # Map normalized factor loadings back into units weighted by sqrt(sig_eps2)
            B_raw = (vt[:r_eff].T * np.sqrt(lr_evals)[None, :]) * np.sqrt(sig_eps2)[:, None]
            b_var = np.sum(B_raw * B_raw, axis=1)
            shrink = np.where(b_var > sig_eps2, np.sqrt(sig_eps2 / np.maximum(b_var, 1e-12)), 1.0)
            B_e = B_raw * shrink[:, None]
            d_var = np.maximum(sig_eps2 - np.sum(B_e * B_e, axis=1), 0.0)
            self.B_eps_ = B_e
            self.sig_eps_diag_ = np.sqrt(d_var)
        else:
            self.B_eps_ = np.zeros((C, 0), dtype=np.float64)
            self.sig_eps_diag_ = np.sqrt(sig_eps2)

    def _calibrate_macro_9d(
        self,
        x_full: np.ndarray,
        s_full: np.ndarray,
        o_full: np.ndarray,
        cal_origins: np.ndarray,
        H: int,
        eval_steps: Sequence[int],
        seed: int,
    ) -> None:
        assert self.macro is not None
        n_roll = max(int(k) for k in eval_steps)
        step_idx = np.asarray([int(k) - 1 for k in eval_steps], dtype=np.int64)
        N_u = cal_origins.size
        d = x_full.shape[1]
        M_c = 16

        y9_true = np.stack([x_full[u + np.asarray(eval_steps) * H] for u in cal_origins], axis=0).reshape(N_u, -1)
        y9_flat = y9_true.reshape(-1, d)
        x0_r = np.repeat(x_full[cal_origins][None, :, :], M_c, axis=0).reshape(M_c * N_u, d)
        xp_r = np.repeat(x_full[cal_origins - H][None, :, :], M_c, axis=0).reshape(M_c * N_u, d)
        s0_r = np.repeat(s_full[cal_origins][None, :, :], M_c, axis=0).reshape(M_c * N_u, d)
        sp_r = np.repeat(s_full[cal_origins - H][None, :, :], M_c, axis=0).reshape(M_c * N_u, d)
        o0_r = np.repeat(o_full[cal_origins][None, :, :], M_c, axis=0).reshape(M_c * N_u, d)

        eye_9 = np.eye(y9_true.shape[1], dtype=np.float64) * 1e-4
        best_score = float("inf")
        best_sc = 1.0
        for sc in self.macro_cov_scale_grid:
            self.macro.noise_temp_ = self.base_macro_noise_temp_ * float(sc)
            xm, _, _, _ = self.macro.rollout_macro_substepped(
                x0_r, xp_r, s0_r, sp_r, o0_r,
                n_steps=n_roll, num_samples=M_c * N_u, rng=np.random.default_rng(seed + 17), stochastic=True, substep_bridge=False
            )
            xm_c = xm[:, step_idx, :].reshape(M_c, N_u, len(step_idx) * d)
            es_9 = _norm_es(xm_c, y9_true)
            cov_hits = []
            for i in range(N_u):
                s_i = xm_c[:, i, :]
                mu_i = np.mean(s_i, axis=0)
                xc_i = s_i - mu_i[None, :]
                cov_i = (xc_i.T @ xc_i) / float(max(M_c - 1, 1)) + eye_9
                inv_c = np.linalg.inv(cov_i)
                d2_s = np.einsum("md,df,mf->m", xc_i, inv_c, xc_i)
                dy = y9_true[i] - mu_i
                d2_y = float(dy @ inv_c @ dy)
                cov_hits.append(float(d2_y <= np.percentile(d2_s, 90.0)))
            j90 = float(np.mean(cov_hits))
            score = es_9 + 0.30 * abs(j90 - 0.90)
            if score < best_score:
                best_score = score
                best_sc = float(sc)
        self.macro_cov_scale_ = best_sc
        self.macro.noise_temp_ = self.base_macro_noise_temp_ * best_sc

    def _calibrate_joint_budget(
        self,
        y_full: np.ndarray,
        x_full: np.ndarray,
        s_full: np.ndarray,
        o_full: np.ndarray,
        cal_origins: np.ndarray,
        H: int,
        eval_steps: Sequence[int],
        seed: int,
    ) -> None:
        """Jointly calibrate anchor & residual budget scales on cal W_46 (zero double-counting)."""
        n_roll = max(int(k) for k in eval_steps)
        offsets_l = np.asarray([int(k) * H - 1 for k in eval_steps], dtype=np.int64)
        N_u = cal_origins.size
        M_c = 16
        C = self.C_

        tgt = np.concatenate([y_full[u + np.asarray(eval_steps) * H] for u in cal_origins], axis=0)
        cal_std = np.maximum(np.std(tgt, axis=0), 1e-4)

        st_list = [
            self.initial_state_at(int(u), y_full[: u + 1], x_full[: u + 1], s_full[: u + 1], o_full[: u + 1])
            for u in cal_origins
        ]
        st_batch = self._stack_batch_states(st_list, M_c)

        best_score = float("inf")
        best_ab, best_rb = 1.0, 1.0
        for ab in self.anchor_budget_grid:
            for rb in self.res_budget_grid:
                self.anchor_budget_scale_ = float(ab)
                self.res_budget_scale_ = float(rb)
                arr, _ = self.rollout_simulate(
                    st_batch, n_macro_steps=n_roll, num_samples=M_c * N_u, rng=np.random.default_rng(seed + 31), stochastic=True
                )
                samples = arr.reshape(M_c, N_u, n_roll * H, C)[:, :, offsets_l, :].reshape(M_c, -1, C)
                es = _norm_es(samples, tgt)
                sr = float(np.median(np.std(samples, axis=1) / cal_std[None, :]))
                q05 = np.percentile(samples, 5.0, axis=0)
                q95 = np.percentile(samples, 95.0, axis=0)
                cov90 = float(np.mean((tgt >= q05) & (tgt <= q95)))
                score = es + 0.20 * abs(float(np.log(np.clip(sr, 0.05, 20.0)))) + 0.10 * abs(cov90 - 0.90)
                if score < best_score:
                    best_score = score
                    best_ab = float(ab)
                    best_rb = float(rb)
        self.anchor_budget_scale_ = best_ab
        self.res_budget_scale_ = best_rb

    def fit_evoked_operator(
        self,
        u_fit: np.ndarray,
        res_fit: np.ndarray,
        u_cal: np.ndarray,
        res_cal: np.ndarray,
        A_gap: np.ndarray,
        A_chem: np.ndarray,
        A_intact: np.ndarray,
        distilled_prior: Optional[RecordingDistilledPrior] = None,
        use_svi_epistemic: bool = False,
        g_scale_override: Optional[float] = None,
    ) -> "IntegratedMAGIDGenerator":
        """Fit unified L2 evoked drive K_c[u] (D3-B SharedGraph + optional D4 epistemic)."""
        assert self.decoder is not None
        decay_ch = self.decoder.stateful.decay_per_channel_
        if use_svi_epistemic and distilled_prior is not None:
            self.evoked_bayes = BayesianFunctionalGraphDecoder(
                tau_bins_s=self.tau_bins_s,
                self_prior_mode="d3_ridge",
                include_shared_base=True,
            ).fit(
                u_fit, res_fit, u_cal, res_cal,
                dt=self.dt_,
                prior=distilled_prior,
                decay_per_channel=decay_ch,
                A_gap=A_gap,
                A_chem=A_chem,
                g_scale_override=g_scale_override,
            )
            self.evoked_shared = None
        else:
            self.evoked_shared = FunctionalGraphDecoder(mode="shared_graph", tau_bins_s=self.tau_bins_s).fit(
                u_fit, res_fit, u_cal, res_cal,
                dt=self.dt_,
                decay_per_channel=decay_ch,
                A_mask=A_intact,
                A_gap=A_gap,
                A_chem=A_chem,
            )
            self.evoked_bayes = None
        return self

    def initial_state_at(
        self,
        u: int,
        y_std_prefix: np.ndarray,
        x_prefix: np.ndarray,
        s_prefix: np.ndarray,
        o_prefix: np.ndarray,
        u_prefix: Optional[np.ndarray] = None,
    ) -> IntegratedState:
        """Build causal Markov state Z_u at origin u strictly from prefix <= u."""
        assert self.chart is not None and self.decoder is not None and self.adaptive_anchor is not None
        H = self.step_frames_
        if u < H:
            raise ValueError(f"origin u={u} must be >= step_frames={H}")

        z_prefix = orthogonal_residual_std(self.chart, y_std_prefix[: u + 1])
        o_perp_pred, _ = self.adaptive_anchor.anchor.predict_sequence(z_prefix)
        o_perp_u = self._project_perp(self.adaptive_anchor.anchor.step(o_perp_pred[u], z_prefix[u]))
        r_seq, _ = self.decoder.stateful.predict_mean_sequence(
            x_prefix[: u + 1], s_prefix[: u + 1], o_prefix[: u + 1], dt=self.dt_
        )
        r_u = r_seq[u]
        e_u = y_std_prefix[u] - (r_u + o_perp_u)
        if u_prefix is not None:
            psi_u = causal_lag_basis(u_prefix[: u + 1], dt=self.dt_, tau_bins_s=self.tau_bins_s)[-1]
        else:
            psi_u = np.zeros((self.C_, self.B), dtype=np.float64)

        return IntegratedState(
            x=x_prefix[u].copy(),
            x_prev=x_prefix[u - H].copy(),
            s=s_prefix[u].copy(),
            s_prev=s_prefix[u - H].copy(),
            o=o_prefix[u].copy(),
            o_perp=o_perp_u.copy(),
            r=r_u.copy(),
            e=e_u.copy(),
            psi=psi_u,
        )

    @staticmethod
    def _stack_batch_states(states: Sequence[IntegratedState], n_draws: int) -> IntegratedState:
        def _rs(getter):
            arr = np.stack([getter(s) for s in states], axis=0)
            return np.repeat(arr[None, ...], n_draws, axis=0).reshape(n_draws * arr.shape[0], *arr.shape[1:])

        return IntegratedState(
            x=_rs(lambda s: s.x),
            x_prev=_rs(lambda s: s.x_prev),
            s=_rs(lambda s: s.s),
            s_prev=_rs(lambda s: s.s_prev),
            o=_rs(lambda s: s.o),
            o_perp=_rs(lambda s: s.o_perp),
            r=_rs(lambda s: s.r),
            e=_rs(lambda s: s.e),
            psi=_rs(lambda s: s.psi),
        )

    def _compute_evoked_drive_seq(
        self,
        psi_seq: np.ndarray,  # (T_out, C, B)
        M: int,
        epistemic_ens_indices: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute pre-reporter optogenetic drive K_c[u]_t -> shape (M, T_out, C).

        Injected inside r_{t+1} = Lambda r_t + (I - Lambda)(D z_t + K_c[u]_t).
        By linearity, filtering K_c[u]_t through (1 - decay)/(1 - decay z^-1) is
        algebraically identical to FunctionalGraphDecoder / BayesianFunctionalGraphDecoder.
        """
        T_out, C, B = psi_seq.shape
        if self.evoked_shared is None and self.evoked_bayes is None:
            return np.zeros((1, T_out, C), dtype=np.float64)
        if not np.any(psi_seq != 0.0):
            return np.zeros((1, T_out, C), dtype=np.float64)

        if self.evoked_shared is not None:
            fg = self.evoked_shared
            assert fg.theta_self_shared_ is not None and fg.W_self_delta_ is not None
            assert fg.A_gap_norm_ is not None and fg.A_chem_norm_ is not None and fg.theta_shared_graph_ is not None
            w_self = fg.theta_self_shared_[None, :] + fg.W_self_delta_  # (C, B)
            a_self = np.einsum("tcb,cb->tc", psi_seq, w_self)
            gap_d = np.einsum("ij,tjb->tib", fg.A_gap_norm_, psi_seq)
            chem_d = np.einsum("ij,tjb->tib", fg.A_chem_norm_, psi_seq)
            comb = np.concatenate([gap_d, chem_d], axis=2)  # (T_out, C, 2B)
            a_sh = np.einsum("tck,k->tc", comb, fg.theta_shared_graph_)
            return (a_self + a_sh)[None, :, :]

        # Unified Bayesian + SharedGraph drive (trajectory-frozen members)
        bd = self.evoked_bayes
        assert bd is not None and bd.self_decoder_ is not None
        sd = bd.self_decoder_
        w_self = sd.theta_self_shared_[None, :] + sd.W_self_delta_
        a_base = np.einsum("tcb,cb->tc", psi_seq, w_self)
        if bd.shared_decoder_ is not None and bd.shared_decoder_.theta_shared_graph_ is not None:
            sh = bd.shared_decoder_
            gap_d = np.einsum("ij,tjb->tib", sh.A_gap_norm_, psi_seq)
            chem_d = np.einsum("ij,tjb->tib", sh.A_chem_norm_, psi_seq)
            comb = np.concatenate([gap_d, chem_d], axis=2)
            a_base = a_base + np.einsum("tck,k->tc", comb, sh.theta_shared_graph_)

        M_ens = bd.M_
        m_idx = np.arange(M) % M_ens if epistemic_ens_indices is None else np.asarray(epistemic_ens_indices, dtype=np.int64) % M_ens
        a_out = np.repeat(a_base[None, :, :], M, axis=0)
        for i in range(C):
            nbrs = bd.nbrs_by_ch_[i]
            if nbrs.size > 0 and np.any(bd.W_members_[i] != 0.0):
                X_psi = psi_seq[:, nbrs, :].reshape(T_out, -1)
                contrib = X_psi @ bd.W_members_[i]  # (T_out, M_ens)
                a_out[:, :, i] += contrib[:, m_idx].T
        return a_out

    def rollout_simulate(
        self,
        init_state: IntegratedState,
        n_macro_steps: int,
        num_samples: int = 16,
        rng: Optional[np.random.Generator] = None,
        stochastic: bool = True,
        u_seq: Optional[np.ndarray] = None,
        return_components: bool = False,
        ablate: Optional[str] = None,
        epistemic_ens_indices: Optional[np.ndarray] = None,
    ):
        """Run unified 6-equation simulation over n_macro_steps*H frames.

        Supports optional leave-one-out ``ablate`` in
        ``(None, "no_xi", "no_zeta", "no_e", "no_nu", "no_Kc")``.
        """
        assert self.macro is not None and self.adaptive_anchor is not None and self.decoder is not None
        assert self.R_phi_ is not None and self.sig_eps_diag_ is not None and self.B_eps_ is not None and self.sig_nu_ is not None
        if ablate not in (None, "no_xi", "no_zeta", "no_e", "no_nu", "no_Kc"):
            raise ValueError(f"Unknown ablation mode {ablate!r}")
        if rng is None:
            rng = np.random.default_rng(0)

        st = init_state.as_batch(num_samples)
        H = self.step_frames_
        T_out = int(n_macro_steps) * H
        M, C = st.r.shape

        # Equation 1: L1 Macro z_{t+1} = A z_t + B z_{t-1} + xi_t
        stoch_xi = bool(stochastic and ablate != "no_xi")
        _, s_sub, o_sub, end_macro = self.macro.rollout_macro_substepped(
            st.x, st.x_prev, st.s, st.s_prev, st.o,
            n_steps=int(n_macro_steps),
            num_samples=M,
            rng=rng,
            stochastic=stoch_xi,
            substep_bridge=stoch_xi,
        )
        x_m_hist, s_m_hist, o_m_hist, _, _ = end_macro

        # Equation 2: L2 Orthogonal state o^perp_{t+1} = Q_perp (Phi_perp o^perp_t + zeta_t)
        anch = self.adaptive_anchor
        mu_p = self._project_perp(np.asarray(anch.anchor.mu_, dtype=np.float64))[None, :]
        phi_fit = np.asarray(anch.anchor.phi_, dtype=np.float64)
        phi_p = 1.0 - float(anch.lambda_shrink_) * (1.0 - phi_fit)
        stoch_zeta = bool(stochastic and ablate != "no_zeta" and anch.anchor_temp_ > 0.0)
        if stoch_zeta:
            phi_p = np.minimum(phi_p, anch.stochastic_phi_cap)
        phi_pb = phi_p[None, :]
        d_zeta = (
            anch.d_perp_
            if anch.d_perp_ is not None
            else np.asarray(anch.anchor.innov_std_, dtype=np.float64) * np.sqrt(max(anch.anchor_temp_, 0.0))
        ) * float(self.anchor_budget_scale_)
        o_perp_sub = np.empty((M, T_out, C), dtype=np.float64)
        o_p_curr = self._project_perp(st.o_perp.copy())
        for t in range(T_out):
            nxt = mu_p + phi_pb * (o_p_curr - mu_p)
            if stoch_zeta:
                nxt = nxt + rng.standard_normal((M, C)) * d_zeta[None, :]
            o_p_curr = self._project_perp(nxt)
            o_perp_sub[:, t, :] = o_p_curr

        # Equation 3 & 4: Evoked operator K_c[u]_t -> a_t = D z_t + K_c[u]_t -> r_{t+1} = Lambda r_t + (I-Lambda) a_t
        sf = self.decoder.stateful
        W = sf.W_
        tau_ch = sf.tau_per_channel_
        decay = np.where(tau_ch > 0.0, np.exp(-self.dt_ / np.maximum(tau_ch, 1e-6)), 0.0)
        one_minus = 1.0 - decay
        s_prev_seq = np.concatenate([st.s[:, None, :], s_sub[:, :-1, :]], axis=1)
        ones = np.ones((M, T_out, 1), dtype=np.float64)
        F_seq = np.concatenate([s_sub, s_prev_seq, o_sub, ones], axis=2)
        drives = np.einsum("mtp,pc->mtc", F_seq, W)

        if ablate != "no_Kc" and u_seq is not None and T_out > 0:
            u_arr = np.asarray(u_seq[:T_out], dtype=np.float64)
            if np.any(u_arr != 0.0) or np.any(st.psi != 0.0):
                psi_seq = causal_lag_basis(u_arr, dt=self.dt_, tau_bins_s=self.tau_bins_s, psi0=st.psi[0])
                a_u = self._compute_evoked_drive_seq(psi_seq, M=M, epistemic_ens_indices=epistemic_ens_indices)
                drives = drives + a_u
                psi_end = np.repeat(psi_seq[-1][None, :, :], M, axis=0)
            else:
                psi_end = np.zeros((M, C, self.B), dtype=np.float64)
        else:
            psi_end = np.zeros((M, C, self.B), dtype=np.float64)

        r_sub = np.empty((M, T_out, C), dtype=np.float64)
        r_curr = st.r.copy()
        for t in range(T_out):
            r_curr = decay[None, :] * r_curr + one_minus[None, :] * drives[:, t, :]
            r_sub[:, t, :] = r_curr

        # Equation 5: Colored AR(1) residual e_{t+1} = R e_t + eps_t (zero when ablate="no_e")
        e_sub = np.zeros((M, T_out, C), dtype=np.float64)
        e_curr = np.zeros((M, C), dtype=np.float64) if ablate == "no_e" else st.e.copy()
        if ablate != "no_e":
            r_lr = self.B_eps_.shape[1]
            rb_sc = float(self.res_budget_scale_)
            d_eps = self.sig_eps_diag_[None, :] * rb_sc
            B_sc = self.B_eps_ * rb_sc
            phi_e = self.R_phi_[None, :]
            for t in range(T_out):
                if stochastic and rb_sc > 0.0:
                    inn = rng.standard_normal((M, C)) * d_eps
                    if r_lr > 0:
                        inn = inn + rng.standard_normal((M, r_lr)) @ B_sc.T
                    e_curr = phi_e * e_curr + inn
                else:
                    e_curr = phi_e * e_curr
                e_sub[:, t, :] = e_curr

        # Equation 6: White observation noise nu_t (zero when ablate="no_nu") & total readout y_t
        if stochastic and ablate != "no_nu" and self.res_budget_scale_ > 0.0:
            nu_sub = rng.standard_normal((M, T_out, C)) * (self.sig_nu_[None, None, :] * float(self.res_budget_scale_))
        else:
            nu_sub = np.zeros((M, T_out, C), dtype=np.float64)

        y_samples = r_sub + o_perp_sub + e_sub + nu_sub

        end_state = IntegratedState(
            x=x_m_hist[:, -1, :].copy(),
            x_prev=(x_m_hist[:, -2, :] if n_macro_steps >= 2 else st.x).copy(),
            s=s_m_hist[:, -1, :].copy(),
            s_prev=(s_m_hist[:, -2, :] if n_macro_steps >= 2 else st.s).copy(),
            o=o_m_hist[:, -1, :].copy(),
            o_perp=o_p_curr.copy(),
            r=r_curr.copy(),
            e=e_curr.copy(),
            psi=psi_end.copy(),
        )

        if not return_components:
            return y_samples, end_state

        V = self.chart.components_
        assert V is not None
        leak = float(np.mean((o_perp_sub @ V) ** 2))
        mc_r = float(np.mean(np.var(r_sub, axis=0)))
        mc_op = float(np.mean(np.var(o_perp_sub, axis=0)))
        mc_e = float(np.mean(np.var(e_sub, axis=0)))
        mc_nu = float(np.mean(np.var(nu_sub, axis=0)))
        mc_tot = float(np.mean(np.var(y_samples, axis=0)))
        mc_sum = mc_r + mc_op + mc_e + mc_nu
        mc_cross = mc_tot - mc_sum

        t_r = float(np.mean(np.var(r_sub, axis=1)))
        t_op = float(np.mean(np.var(o_perp_sub, axis=1)))
        t_e = float(np.mean(np.var(e_sub, axis=1)))
        t_nu = float(np.mean(np.var(nu_sub, axis=1)))
        t_tot = float(np.mean(np.var(y_samples, axis=1)))
        t_sum = t_r + t_op + t_e + t_nu
        t_cross = t_tot - t_sum

        budget = {
            "mc_var_r": mc_r,
            "mc_var_o_perp": mc_op,
            "mc_var_e": mc_e,
            "mc_var_nu": mc_nu,
            "mc_sum_component_vars": mc_sum,
            "mc_var_y_total": mc_tot,
            "mc_cross_term_var": mc_cross,
            "mc_cross_term_frac": float(abs(mc_cross) / max(mc_tot, 1e-12)),
            "temp_var_r": t_r,
            "temp_var_o_perp": t_op,
            "temp_var_e": t_e,
            "temp_var_nu": t_nu,
            "temp_sum_component_vars": t_sum,
            "temp_var_y_total": t_tot,
            "temp_cross_term_var": t_cross,
            "temp_cross_term_frac": float(abs(t_cross) / max(t_tot, 1e-12)),
            "macro_orthogonality_leak": leak,
        }
        return {
            "y": y_samples,
            "r": r_sub,
            "o_perp": o_perp_sub,
            "e": e_sub,
            "nu": nu_sub,
            "budget": budget,
            "end_state": end_state,
        }
