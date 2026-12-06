"""MAGI-D D8.0: Unified Probabilistic Belief State Dynamics & Transition Contract.

Unifies Predict, Simulate, and Assimilate as operations on a single explicit
probabilistic belief state:

    b_t(X, theta) = p(X_t = X, theta | F_t)

exploiting the exact block-structured conditional linear Gaussian geometry of the
6-equation MAGI-D realization:
  * Low-dimensional macro Gaussian block over (x, x_prev, s, s_prev, o) in R^{5d}.
  * Strictly orthogonal (Q_perp = I - V V^T) per-channel 2x2 Gaussian blocks over
    (o_perp_i, e_i) paired with diagonal calcium reporter mean/variance (r_i).
  * Causal optogenetic lag filter state psi = m^u in R^{C x B}.
  * Discrete posterior weights theta_weights over trajectory-frozen D4 members.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .autonomous_realization import _safe_cholesky_cov
from .functional_graph import causal_lag_basis
from .integrated_magi_d import IntegratedMAGIDGenerator, IntegratedState


def _sym_psd(mat: np.ndarray, min_eig: float = 1e-8) -> np.ndarray:
    """Symmetrize square matrix and floor eigenvalues to keep it strictly PSD."""
    s = 0.5 * (mat + mat.T)
    evals, evecs = np.linalg.eigh(s)
    evals = np.maximum(evals, float(min_eig))
    out = (evecs * evals[None, :]) @ evecs.T
    return 0.5 * (out + out.T)


@dataclass
class BeliefState:
    """Unified probabilistic belief state b_t(X, theta) for MAGI-D Digital Twin."""

    macro_mean: np.ndarray       # (5*d,) = [x, x_prev, s, s_prev, o]
    macro_cov: np.ndarray        # (5*d, 5*d) symmetric PSD
    o_perp_mean: np.ndarray      # (C,) strictly in Q_perp
    e_mean: np.ndarray           # (C,)
    channel_cov: np.ndarray      # (C, 2, 2) per-channel [o_perp_i, e_i] PSD cov
    r_mean: np.ndarray           # (C,)
    r_var_diag: np.ndarray       # (C,)
    psi: np.ndarray              # (C, B) causal stimulus lag filter state
    theta_weights: np.ndarray    # (M_theta,) normalized discrete posterior over D4 members
    step_index: int = 0

    def copy(self) -> "BeliefState":
        return BeliefState(
            macro_mean=self.macro_mean.copy(),
            macro_cov=self.macro_cov.copy(),
            o_perp_mean=self.o_perp_mean.copy(),
            e_mean=self.e_mean.copy(),
            channel_cov=self.channel_cov.copy(),
            r_mean=self.r_mean.copy(),
            r_var_diag=self.r_var_diag.copy(),
            psi=self.psi.copy(),
            theta_weights=self.theta_weights.copy(),
            step_index=int(self.step_index),
        )

    def validate(self, V: Optional[np.ndarray] = None) -> None:
        for name, arr in (
            ("macro_mean", self.macro_mean),
            ("macro_cov", self.macro_cov),
            ("o_perp_mean", self.o_perp_mean),
            ("e_mean", self.e_mean),
            ("channel_cov", self.channel_cov),
            ("r_mean", self.r_mean),
            ("r_var_diag", self.r_var_diag),
            ("psi", self.psi),
            ("theta_weights", self.theta_weights),
        ):
            if not np.isfinite(arr).all():
                raise ValueError(f"BeliefState.{name} contains non-finite values")
        m_dim = self.macro_mean.shape[0]
        if m_dim % 5 != 0 or self.macro_cov.shape != (m_dim, m_dim):
            raise ValueError(f"Invalid macro shapes: mean={self.macro_mean.shape}, cov={self.macro_cov.shape}")
        if not np.allclose(self.macro_cov, self.macro_cov.T, atol=1e-7):
            raise ValueError("BeliefState.macro_cov is not symmetric")
        if float(np.min(np.linalg.eigvalsh(0.5 * (self.macro_cov + self.macro_cov.T)))) < -1e-7:
            raise ValueError("BeliefState.macro_cov is not PSD")
        C = self.o_perp_mean.shape[0]
        if self.channel_cov.shape != (C, 2, 2) or self.e_mean.shape != (C,) or self.r_mean.shape != (C,):
            raise ValueError("Mismatched channel dimension in BeliefState")
        if np.any(self.r_var_diag < -1e-9):
            raise ValueError("BeliefState.r_var_diag contains negative variances")
        w_sum = float(np.sum(self.theta_weights))
        if np.any(self.theta_weights < 0.0) or not np.isclose(w_sum, 1.0, atol=1e-5):
            raise ValueError(f"BeliefState.theta_weights must be probability simplex, got sum={w_sum}")
        if V is not None:
            leak = float(np.max(np.abs(self.o_perp_mean @ V)))
            if leak > 1e-8:
                raise ValueError(f"o_perp_mean orthogonal leak {leak} exceeds 1e-8")

    def to_integrated_state(self) -> IntegratedState:
        d = self.macro_mean.shape[0] // 5
        return IntegratedState(
            x=self.macro_mean[0:d].copy(),
            x_prev=self.macro_mean[d : 2 * d].copy(),
            s=self.macro_mean[2 * d : 3 * d].copy(),
            s_prev=self.macro_mean[3 * d : 4 * d].copy(),
            o=self.macro_mean[4 * d : 5 * d].copy(),
            o_perp=self.o_perp_mean.copy(),
            r=self.r_mean.copy(),
            e=self.e_mean.copy(),
            psi=self.psi.copy(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "magi_d.belief_state.v1",
            "step_index": int(self.step_index),
            "macro_mean": self.macro_mean.tolist(),
            "macro_cov": self.macro_cov.tolist(),
            "o_perp_mean": self.o_perp_mean.tolist(),
            "e_mean": self.e_mean.tolist(),
            "channel_cov": self.channel_cov.tolist(),
            "r_mean": self.r_mean.tolist(),
            "r_var_diag": self.r_var_diag.tolist(),
            "psi": self.psi.tolist(),
            "theta_weights": self.theta_weights.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BeliefState":
        if payload.get("schema") != "magi_d.belief_state.v1":
            raise ValueError(f"Unexpected BeliefState schema: {payload.get('schema')!r}")
        st = cls(
            macro_mean=np.asarray(payload["macro_mean"], dtype=np.float64),
            macro_cov=np.asarray(payload["macro_cov"], dtype=np.float64),
            o_perp_mean=np.asarray(payload["o_perp_mean"], dtype=np.float64),
            e_mean=np.asarray(payload["e_mean"], dtype=np.float64),
            channel_cov=np.asarray(payload["channel_cov"], dtype=np.float64),
            r_mean=np.asarray(payload["r_mean"], dtype=np.float64),
            r_var_diag=np.asarray(payload["r_var_diag"], dtype=np.float64),
            psi=np.asarray(payload["psi"], dtype=np.float64),
            theta_weights=np.asarray(payload["theta_weights"], dtype=np.float64),
            step_index=int(payload.get("step_index", 0)),
        )
        st.validate()
        return st


class MAGIDDigitalTwin:
    """Unified Predict / Simulate / Assimilate engine over an IntegratedMAGIDGenerator."""

    def __init__(self, generator: IntegratedMAGIDGenerator):
        if (
            generator.chart is None
            or generator.chart.components_ is None
            or generator.macro is None
            or generator.adaptive_anchor is None
            or generator.decoder is None
            or generator.R_phi_ is None
            or generator.sig_nu_ is None
            or generator.sig_eps_diag_ is None
            or generator.B_eps_ is None
        ):
            raise RuntimeError("IntegratedMAGIDGenerator must be fitted before wrapping as MAGIDDigitalTwin")
        self.gen = generator
        self.H = int(generator.step_frames_)
        self.dt = float(generator.dt_)
        self.C = int(generator.C_)
        self.V = np.asarray(generator.chart.components_, dtype=np.float64)
        self.d = int(self.V.shape[1])
        self.B = int(generator.B)
        self.tau_bins_s = tuple(generator.tau_bins_s)

        # Precompute exact affine Gaussian macro transition: m_{k+1} = F m_k + c + noise(Q)
        macro = generator.macro
        A1_r, A2_r, b_r = macro.raw_params_
        A1_f, A2_f, b_f = macro.fast_params_
        a = float(macro.alpha_blend_)
        d = self.d
        Phi_o = np.diag(np.asarray(macro.phi_o_, dtype=np.float64))
        mu_o = np.asarray(macro.mu_o_, dtype=np.float64)
        I_d = np.eye(d, dtype=np.float64)
        one_minus_phi_mu = (I_d - Phi_o) @ mu_o

        F = np.zeros((5 * d, 5 * d), dtype=np.float64)
        # x_next row
        F[0:d, 0:d] = (1.0 - a) * A1_r
        F[0:d, d : 2 * d] = (1.0 - a) * A2_r
        F[0:d, 2 * d : 3 * d] = a * A1_f
        F[0:d, 3 * d : 4 * d] = a * A2_f
        F[0:d, 4 * d : 5 * d] = a * Phi_o
        # x_prev_next = x_curr
        F[d : 2 * d, 0:d] = I_d
        # s_next = x_next - o_next (same except o weight is (a-1)*Phi_o)
        F[2 * d : 3 * d, 0:d] = (1.0 - a) * A1_r
        F[2 * d : 3 * d, d : 2 * d] = (1.0 - a) * A2_r
        F[2 * d : 3 * d, 2 * d : 3 * d] = a * A1_f
        F[2 * d : 3 * d, 3 * d : 4 * d] = a * A2_f
        F[2 * d : 3 * d, 4 * d : 5 * d] = (a - 1.0) * Phi_o
        # s_prev_next = s_curr
        F[3 * d : 4 * d, 2 * d : 3 * d] = I_d
        # o_next
        F[4 * d : 5 * d, 4 * d : 5 * d] = Phi_o

        c = np.zeros(5 * d, dtype=np.float64)
        c[0:d] = (1.0 - a) * b_r + a * b_f + a * one_minus_phi_mu
        c[2 * d : 3 * d] = (1.0 - a) * b_r + a * b_f + (a - 1.0) * one_minus_phi_mu
        c[4 * d : 5 * d] = one_minus_phi_mu

        Sig_o = np.asarray(macro.L_o_, dtype=np.float64) @ np.asarray(macro.L_o_, dtype=np.float64).T
        Sig_b = np.asarray(macro.L_blend_, dtype=np.float64) @ np.asarray(macro.L_blend_, dtype=np.float64).T
        Go = np.zeros((5 * d, d), dtype=np.float64)
        Go[0:d, :] = a * I_d
        Go[2 * d : 3 * d, :] = (a - 1.0) * I_d
        Go[4 * d : 5 * d, :] = I_d
        Gb = np.zeros((5 * d, d), dtype=np.float64)
        Gb[0:d, :] = I_d
        Gb[2 * d : 3 * d, :] = I_d
        noise_scale = float(max(macro.noise_temp_, 0.0))
        Q = noise_scale * (Go @ Sig_o @ Go.T + Gb @ Sig_b @ Gb.T)

        self.F_macro = F
        self.c_macro = c
        self.Q_macro = _sym_psd(Q, min_eig=1e-12)

        # Precompute channel-level parameters matching rollout_simulate
        anch = generator.adaptive_anchor
        self.mu_p = generator._project_perp(np.asarray(anch.anchor.mu_, dtype=np.float64))
        phi_fit = np.asarray(anch.anchor.phi_, dtype=np.float64)
        phi_p = 1.0 - float(anch.lambda_shrink_) * (1.0 - phi_fit)
        self.stoch_zeta_active = bool(anch.anchor_temp_ > 0.0)
        if self.stoch_zeta_active:
            phi_p = np.minimum(phi_p, anch.stochastic_phi_cap)
        self.phi_p = phi_p
        d_zeta_base = (
            anch.d_perp_
            if anch.d_perp_ is not None
            else np.asarray(anch.anchor.innov_std_, dtype=np.float64) * np.sqrt(max(anch.anchor_temp_, 0.0))
        )
        self.d_zeta = d_zeta_base * float(generator.anchor_budget_scale_)

        sf = generator.decoder.stateful
        self.W = np.asarray(sf.W_, dtype=np.float64)  # (3*d + 1, C)
        tau_ch = np.asarray(sf.tau_per_channel_, dtype=np.float64)
        self.decay = np.where(tau_ch > 0.0, np.exp(-self.dt / np.maximum(tau_ch, 1e-6)), 0.0)
        self.one_minus_decay = 1.0 - self.decay

        rb_sc = float(generator.res_budget_scale_)
        self.R_phi = np.asarray(generator.R_phi_, dtype=np.float64)
        self.d_eps = np.asarray(generator.sig_eps_diag_, dtype=np.float64) * rb_sc
        self.B_eps = np.asarray(generator.B_eps_, dtype=np.float64) * rb_sc
        self.eps_var_tot = self.d_eps ** 2 + np.sum(self.B_eps ** 2, axis=1)
        self.sig_nu = np.asarray(generator.sig_nu_, dtype=np.float64) * rb_sc
        self.nu_var = np.maximum(self.sig_nu ** 2, 1e-6)

        # Precompute exact linear map from [macro_k, macro_{k+1}] -> r_spon at frames 0..H-1
        # Wait: at block k, F_t = [s_chord[t], s_prev_seq[t], o_chord[t], 1]
        # where s_prev_seq[0] = s_k, and for t>=1, s_prev_seq[t] = s_chord[t-1].
        self._build_substep_reporter_maps()

    def _build_substep_reporter_maps(self) -> None:
        """Build exact affine maps from (macro_k, macro_{k+1}, r_k) to frame r_{t} inside a block."""
        H, d, C = self.H, self.d, self.C
        W_sp = self.W[0:d, :]              # (d, C) weights on s_sub[t]
        W_pp = self.W[d : 2 * d, :]        # (d, C) weights on s_prev_seq[t]
        W_op = self.W[2 * d : 3 * d, :]    # (d, C) weights on o_sub[t]
        w_const = self.W[3 * d, :]         # (C,) constant drive intercept

        # For frame t in 0..H-1: s_sub[t] = (1 - a_t) s_k + a_t s_{k+1}, a_t = (t+1)/H
        A0 = np.zeros((H, C, 5 * d), dtype=np.float64)  # sensitivity to macro_k
        A1 = np.zeros((H, C, 5 * d), dtype=np.float64)  # sensitivity to macro_{k+1}
        A_r0 = np.zeros((H, C), dtype=np.float64)
        c_r = np.zeros((H, C), dtype=np.float64)

        cur0 = np.zeros((C, 5 * d), dtype=np.float64)
        cur1 = np.zeros((C, 5 * d), dtype=np.float64)
        cur_r0 = np.ones(C, dtype=np.float64)
        cur_c = np.zeros(C, dtype=np.float64)

        dec = self.decay[:, None]
        om = self.one_minus_decay[:, None]
        s_sl = slice(2 * d, 3 * d)
        o_sl = slice(4 * d, 5 * d)

        for t in range(H):
            a_t = float(t + 1) / float(H)
            a_prev = float(t) / float(H)
            # drive_t = s_sub[t] @ W_sp + s_prev_seq[t] @ W_pp + o_sub[t] @ W_op + w_const
            d0 = np.zeros((C, 5 * d), dtype=np.float64)
            d1 = np.zeros((C, 5 * d), dtype=np.float64)
            d0[:, s_sl] = (1.0 - a_t) * W_sp.T + (1.0 - a_prev) * W_pp.T
            d1[:, s_sl] = a_t * W_sp.T + a_prev * W_pp.T
            d0[:, o_sl] = (1.0 - a_t) * W_op.T
            d1[:, o_sl] = a_t * W_op.T

            cur0 = dec * cur0 + om * d0
            cur1 = dec * cur1 + om * d1
            cur_r0 = self.decay * cur_r0
            cur_c = self.decay * cur_c + self.one_minus_decay * w_const

            A0[t] = cur0
            A1[t] = cur1
            A_r0[t] = cur_r0
            c_r[t] = cur_c

        self._r_map_m0 = A0          # (H, C, 5d)
        self._r_map_m1 = A1          # (H, C, 5d)
        self._r_map_r0 = A_r0        # (H, C)
        self._r_map_const = c_r      # (H, C)

    def _theta_member_count(self) -> int:
        if self.gen.evoked_bayes is not None:
            return int(self.gen.evoked_bayes.M_)
        return 1

    def initial_belief_at(
        self,
        u: int,
        y_std_prefix: np.ndarray,
        x_prefix: np.ndarray,
        s_prefix: np.ndarray,
        o_prefix: np.ndarray,
        u_prefix: Optional[np.ndarray] = None,
        init_macro_var: float = 1e-6,
        init_channel_var: float = 1e-6,
    ) -> BeliefState:
        st = self.gen.initial_state_at(int(u), y_std_prefix, x_prefix, s_prefix, o_prefix, u_prefix=u_prefix)
        macro_mean = np.concatenate([st.x, st.x_prev, st.s, st.s_prev, st.o], axis=0)
        macro_cov = np.eye(5 * self.d, dtype=np.float64) * float(init_macro_var)
        ch_cov = np.repeat(
            (np.eye(2, dtype=np.float64) * float(init_channel_var))[None, :, :],
            self.C,
            axis=0,
        )
        M_th = self._theta_member_count()
        b = BeliefState(
            macro_mean=macro_mean,
            macro_cov=macro_cov,
            o_perp_mean=self.gen._project_perp(st.o_perp),
            e_mean=st.e.copy(),
            channel_cov=ch_cov,
            r_mean=st.r.copy(),
            r_var_diag=np.full(self.C, float(init_channel_var), dtype=np.float64),
            psi=st.psi.copy(),
            theta_weights=np.full(M_th, 1.0 / float(M_th), dtype=np.float64),
            step_index=0,
        )
        b.validate(self.V)
        return b

    def sample_initial_states(
        self,
        belief: BeliefState,
        num_samples: int,
        rng: np.random.Generator,
    ) -> Tuple[IntegratedState, np.ndarray]:
        """Draw joint particles (X_t^{(m)}, theta^{(m)}) ~ b_t with trajectory-frozen theta."""
        M = int(num_samples)
        d = self.d
        C = self.C

        Lm = _safe_cholesky_cov(belief.macro_cov, min_var=1e-12)
        m_draw = belief.macro_mean[None, :] + rng.standard_normal((M, 5 * d)) @ Lm.T

        o_p_draw = np.empty((M, C), dtype=np.float64)
        e_draw = np.empty((M, C), dtype=np.float64)
        z_2 = rng.standard_normal((M, C, 2))
        for i in range(C):
            Lc = _safe_cholesky_cov(belief.channel_cov[i], min_var=1e-12)
            samp_i = z_2[:, i, :] @ Lc.T
            o_p_draw[:, i] = belief.o_perp_mean[i] + samp_i[:, 0]
            e_draw[:, i] = belief.e_mean[i] + samp_i[:, 1]
        o_p_draw = self.gen._project_perp(o_p_draw)

        r_sig = np.sqrt(np.maximum(belief.r_var_diag, 0.0))
        r_draw = belief.r_mean[None, :] + rng.standard_normal((M, C)) * r_sig[None, :]

        psi_rep = np.repeat(belief.psi[None, :, :], M, axis=0)
        st = IntegratedState(
            x=m_draw[:, 0:d].copy(),
            x_prev=m_draw[:, d : 2 * d].copy(),
            s=m_draw[:, 2 * d : 3 * d].copy(),
            s_prev=m_draw[:, 3 * d : 4 * d].copy(),
            o=m_draw[:, 4 * d : 5 * d].copy(),
            o_perp=o_p_draw,
            r=r_draw,
            e=e_draw,
            psi=psi_rep,
        )
        M_th = belief.theta_weights.shape[0]
        ens_idx = rng.choice(M_th, size=M, replace=True, p=belief.theta_weights)
        return st, ens_idx

    def _evoked_block_drive(
        self,
        psi0: np.ndarray,
        u_block: Optional[np.ndarray],
        theta_weights: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Return (a_u_mean (H, C), psi_end (C, B), a_u_members (M_th, H, C) or None)."""
        H, C, B = self.H, self.C, self.B
        if u_block is None:
            u_arr = np.zeros((H, C), dtype=np.float64)
        else:
            u_arr = np.asarray(u_block, dtype=np.float64)
            if u_arr.shape != (H, C):
                raise ValueError(f"Expected u_block shape {(H, C)}, got {u_arr.shape}")

        if np.any(u_arr != 0.0) or np.any(psi0 != 0.0):
            psi_seq = causal_lag_basis(u_arr, dt=self.dt, tau_bins_s=self.tau_bins_s, psi0=psi0)
            psi_end = psi_seq[-1].copy()
        else:
            return (
                np.zeros((H, C), dtype=np.float64),
                np.zeros((C, B), dtype=np.float64),
                None,
            )

        if self.gen.evoked_bayes is not None:
            M_th = int(self.gen.evoked_bayes.M_)
            a_members = self.gen._compute_evoked_drive_seq(psi_seq, M=M_th, epistemic_ens_indices=np.arange(M_th))
            a_mean = np.tensordot(theta_weights, a_members, axes=(0, 0))
            return a_mean, psi_end, a_members

        a_det = self.gen._compute_evoked_drive_seq(psi_seq, M=1)[0]
        return a_det, psi_end, None

    def _evoked_r_sequence(self, a_u: np.ndarray) -> np.ndarray:
        """Filter pre-reporter drive a_u (..., H, C) through zero-init calcium reporter."""
        om = self.one_minus_decay
        dec = self.decay
        lead_shape = a_u.shape[:-2]
        out = np.empty_like(a_u, dtype=np.float64)
        curr = np.zeros(lead_shape + (self.C,), dtype=np.float64)
        for t in range(self.H):
            curr = dec * curr + om * a_u[..., t, :]
            out[..., t, :] = curr
        return out

    def predict_block(
        self,
        belief: BeliefState,
        u_block: Optional[np.ndarray] = None,
    ) -> Tuple[BeliefState, dict[str, np.ndarray]]:
        """Exact analytical propagation b_k -> b_{k+1}^- over one macro block of H frames."""
        H, d, C = self.H, self.d, self.C
        # 1. Macro prior Gaussian propagation
        m_next = self.F_macro @ belief.macro_mean + self.c_macro
        P_next = _sym_psd(self.F_macro @ belief.macro_cov @ self.F_macro.T + self.Q_macro, min_eig=1e-10)

        # 2. Sub-stepped calcium reporter mean and diagonal variance
        a_u_mean, psi_end, a_u_members = self._evoked_block_drive(belief.psi, u_block, belief.theta_weights)
        r_evoked_mean = self._evoked_r_sequence(a_u_mean)
        if a_u_members is not None:
            r_ev_mem = self._evoked_r_sequence(a_u_members)
            r_epi_var = np.sum(
                belief.theta_weights[:, None, None] * (r_ev_mem - r_evoked_mean[None, :, :]) ** 2,
                axis=0,
            )
        else:
            r_epi_var = np.zeros((H, C), dtype=np.float64)

        # Total linear map on (m_k, xi_k): G_m = M_0 + M_1 F, G_xi = M_1
        r_spon_mean = np.empty((H, C), dtype=np.float64)
        r_sub_var = np.empty((H, C), dtype=np.float64)
        for t in range(H):
            A0_t = self._r_map_m0[t]
            A1_t = self._r_map_m1[t]
            r_spon_mean[t] = (
                A0_t @ belief.macro_mean
                + A1_t @ m_next
                + self._r_map_r0[t] * belief.r_mean
                + self._r_map_const[t]
            )
            Gm_t = A0_t + A1_t @ self.F_macro
            v_macro = np.einsum("ij,jk,ik->i", Gm_t, belief.macro_cov, Gm_t) + np.einsum(
                "ij,jk,ik->i", A1_t, self.Q_macro, A1_t
            )
            v_r0 = (self._r_map_r0[t] ** 2) * belief.r_var_diag
            r_sub_var[t] = np.maximum(v_macro + v_r0 + r_epi_var[t], 0.0)

        r_sub_mean = r_spon_mean + r_evoked_mean

        # 3. Per-channel [o_perp, e] 2x2 covariance & mean propagation over H frames
        o_p_curr = belief.o_perp_mean.copy()
        e_curr = belief.e_mean.copy()
        P_ch = belief.channel_cov.copy()
        o_p_sub_mean = np.empty((H, C), dtype=np.float64)
        e_sub_mean = np.empty((H, C), dtype=np.float64)
        ch_var_sum = np.empty((H, C), dtype=np.float64)

        A_ch = np.zeros((C, 2, 2), dtype=np.float64)
        A_ch[:, 0, 0] = self.phi_p
        A_ch[:, 1, 1] = self.R_phi
        Q_ch = np.zeros((C, 2, 2), dtype=np.float64)
        Q_ch[:, 0, 0] = (self.d_zeta ** 2) if self.stoch_zeta_active else 0.0
        Q_ch[:, 1, 1] = self.eps_var_tot

        for t in range(H):
            o_p_curr = self.gen._project_perp(self.mu_p + self.phi_p * (o_p_curr - self.mu_p))
            e_curr = self.R_phi * e_curr
            P_ch = np.einsum("cij,cjk,clk->cil", A_ch, P_ch, A_ch) + Q_ch
            P_ch = 0.5 * (P_ch + np.swapaxes(P_ch, 1, 2))
            o_p_sub_mean[t] = o_p_curr
            e_sub_mean[t] = e_curr
            ch_var_sum[t] = np.maximum(P_ch[:, 0, 0] + P_ch[:, 1, 1] + 2.0 * P_ch[:, 0, 1], 0.0)

        y_mean = r_sub_mean + o_p_sub_mean + e_sub_mean
        y_var_diag = r_sub_var + ch_var_sum + self.nu_var[None, :]

        next_belief = BeliefState(
            macro_mean=m_next,
            macro_cov=P_next,
            o_perp_mean=o_p_curr,
            e_mean=e_curr,
            channel_cov=P_ch,
            r_mean=r_sub_mean[-1].copy(),
            r_var_diag=r_sub_var[-1].copy(),
            psi=psi_end,
            theta_weights=belief.theta_weights.copy(),
            step_index=int(belief.step_index) + 1,
        )
        moments = {
            "y_mean": y_mean,
            "y_var_diag": y_var_diag,
            "r_sub_mean": r_sub_mean,
            "r_sub_var": r_sub_var,
            "o_perp_sub_mean": o_p_sub_mean,
            "e_sub_mean": e_sub_mean,
            "x_end_mean": m_next[0:d].copy(),
            "x_end_cov": P_next[0:d, 0:d].copy(),
            "r_evoked_mean": r_evoked_mean,
        }
        return next_belief, moments

    def predict(
        self,
        belief: BeliefState,
        n_macro_steps: int,
        u_seq: Optional[np.ndarray] = None,
    ) -> Tuple[BeliefState, dict[str, np.ndarray]]:
        """Propagate belief analytically over n_macro_steps blocks."""
        curr = belief.copy()
        n_steps = int(n_macro_steps)
        T_out = n_steps * self.H
        if u_seq is not None:
            u_arr = np.asarray(u_seq, dtype=np.float64)
            if u_arr.shape[0] < T_out:
                raise ValueError(f"u_seq length {u_arr.shape[0]} < {T_out}")
        else:
            u_arr = None

        keys = ("y_mean", "y_var_diag", "r_sub_mean", "o_perp_sub_mean", "e_sub_mean")
        bufs: dict[str, list[np.ndarray]] = {k: [] for k in keys}
        x_means, x_covs = [], []
        for k in range(n_steps):
            u_b = None if u_arr is None else u_arr[k * self.H : (k + 1) * self.H]
            curr, mom = self.predict_block(curr, u_block=u_b)
            for key in keys:
                bufs[key].append(mom[key])
            x_means.append(mom["x_end_mean"])
            x_covs.append(mom["x_end_cov"])

        return curr, {
            **{k: np.concatenate(v, axis=0) for k, v in bufs.items()},
            "x_macro_mean": np.stack(x_means, axis=0),
            "x_macro_cov": np.stack(x_covs, axis=0),
        }

    def assimilate_block(
        self,
        belief: BeliefState,
        y_obs_block: Optional[np.ndarray] = None,
        u_block: Optional[np.ndarray] = None,
        obs_channel_mask: Optional[np.ndarray] = None,
    ) -> Tuple[BeliefState, dict[str, Any]]:
        """Propagate b_k -> b_{k+1}^- and, if y_obs_block arrives, update to b_{k+1}^+."""
        prior_belief, pred_mom = self.predict_block(belief, u_block=u_block)
        if y_obs_block is None:
            return prior_belief, {
                "assimilated": False,
                "nis_macro": None,
                "nis_channel": None,
                "log_lik": 0.0,
            }

        y_obs = np.asarray(y_obs_block, dtype=np.float64)
        H, C, d = self.H, self.C, self.d
        if y_obs.shape != (H, C):
            raise ValueError(f"Expected y_obs_block shape {(H, C)}, got {y_obs.shape}")

        if obs_channel_mask is None:
            mask_2d: Optional[np.ndarray] = None
        else:
            m_arr = np.asarray(obs_channel_mask, dtype=bool)
            if m_arr.ndim == 1 and m_arr.shape == (C,):
                mask_2d = np.broadcast_to(m_arr[None, :], (H, C)).copy()
            elif m_arr.shape == (H, C):
                mask_2d = m_arr.copy()
            else:
                raise ValueError(f"Expected obs_channel_mask shape {(C,)} or {(H, C)}, got {m_arr.shape}")
            if not np.any(mask_2d):
                return prior_belief, {
                    "assimilated": False,
                    "nis_macro": None,
                    "nis_channel": None,
                    "log_lik": 0.0,
                }
            if bool(np.all(mask_2d)):
                mask_2d = None

        # 1. Exact macro endpoint Kalman update in PCA3 coordinates (full or masked subset)
        Sigma_e_res = np.diag(self.eps_var_tot + self.sig_nu ** 2) + self.B_eps @ self.B_eps.T
        if mask_2d is None:
            y_no_u_end = y_obs[-1] - pred_mom["r_evoked_mean"][-1]
            Hm_k = self.V.T @ self._r_map_m0[-1]  # (d, 5d)
            H_xi = self.V.T @ self._r_map_m1[-1]  # (d, 5d)
            G_y_m = Hm_k + H_xi @ self.F_macro
            R_macro = self.V.T @ Sigma_e_res @ self.V + np.eye(d, dtype=np.float64) * 1e-5
            y_macro_obs = self.V.T @ y_no_u_end
            y_macro_hat = self.V.T @ (
                pred_mom["r_sub_mean"][-1] - pred_mom["r_evoked_mean"][-1] + pred_mom["e_sub_mean"][-1]
            )
            do_macro = True
        else:
            end_obs = np.flatnonzero(mask_2d[-1])
            if end_obs.size >= 1:
                V_obs = self.V[end_obs, :]
                L_obs = np.linalg.solve(V_obs.T @ V_obs + np.eye(d, dtype=np.float64) * 1e-4, V_obs.T)
                y_no_u_obs = y_obs[-1, end_obs] - pred_mom["r_evoked_mean"][-1, end_obs]
                Hm_k = L_obs @ self._r_map_m0[-1, end_obs, :]
                H_xi = L_obs @ self._r_map_m1[-1, end_obs, :]
                G_y_m = Hm_k + H_xi @ self.F_macro
                R_macro = (
                    L_obs @ (Sigma_e_res[np.ix_(end_obs, end_obs)] + np.diag(prior_belief.channel_cov[end_obs, 0, 0])) @ L_obs.T
                    + np.eye(d, dtype=np.float64) * 1e-5
                )
                y_macro_obs = L_obs @ y_no_u_obs
                y_macro_hat = L_obs @ (
                    pred_mom["r_sub_mean"][-1, end_obs]
                    - pred_mom["r_evoked_mean"][-1, end_obs]
                    + pred_mom["o_perp_sub_mean"][-1, end_obs]
                    + pred_mom["e_sub_mean"][-1, end_obs]
                )
                do_macro = True
            else:
                do_macro = False

        if do_macro:
            innov_m = y_macro_obs - y_macro_hat
            S_macro = (
                G_y_m @ belief.macro_cov @ G_y_m.T
                + H_xi @ self.Q_macro @ H_xi.T
                + R_macro
            )
            S_macro = _sym_psd(S_macro, min_eig=1e-7)
            cross_my = self.F_macro @ belief.macro_cov @ G_y_m.T + self.Q_macro @ H_xi.T  # (5d, d)
            K_macro = np.linalg.solve(S_macro, cross_my.T).T  # (5d, d)

            m_post = prior_belief.macro_mean + K_macro @ innov_m
            P_post = _sym_psd(prior_belief.macro_cov - K_macro @ S_macro @ K_macro.T, min_eig=1e-8)

            S_inv_innov = np.linalg.solve(S_macro, innov_m)
            nis_macro: Optional[float] = float((innov_m @ S_inv_innov) / float(max(d, 1)))
            _, log_det_S = np.linalg.slogdet(S_macro)
            log_lik = -0.5 * float(d * np.log(2.0 * np.pi) + log_det_S + (innov_m @ S_inv_innov))

            r_spon_post_end = (
                self._r_map_m0[-1] @ belief.macro_mean
                + self._r_map_m1[-1] @ m_post
                + self._r_map_r0[-1] * belief.r_mean
                + self._r_map_const[-1]
            )
            r_mean_post = r_spon_post_end + pred_mom["r_evoked_mean"][-1]
            r_var_post = np.maximum(
                np.einsum("ij,jk,ik->i", self._r_map_m1[-1], P_post, self._r_map_m1[-1])
                + (self._r_map_r0[-1] ** 2) * belief.r_var_diag,
                1e-9,
            )
        else:
            m_post = prior_belief.macro_mean.copy()
            P_post = prior_belief.macro_cov.copy()
            nis_macro = None
            log_lik = 0.0
            r_mean_post = pred_mom["r_sub_mean"][-1].copy()
            r_var_post = pred_mom["r_sub_var"][-1].copy()

        # 2. Exact per-channel 2x2 Kalman filter updates over the H frames of y_obs_block
        o_p_curr = belief.o_perp_mean.copy()
        e_curr = belief.e_mean.copy()
        P_ch = belief.channel_cov.copy()
        A_ch = np.zeros((C, 2, 2), dtype=np.float64)
        A_ch[:, 0, 0] = self.phi_p
        A_ch[:, 1, 1] = self.R_phi
        Q_ch = np.zeros((C, 2, 2), dtype=np.float64)
        Q_ch[:, 0, 0] = (self.d_zeta ** 2) if self.stoch_zeta_active else 0.0
        Q_ch[:, 1, 1] = self.eps_var_tot
        R_obs_ch = self.nu_var  # (C,)

        nis_ch_vals = []
        r_diff_ratio = np.linspace(0.0, 1.0, H)
        r_shift_end = r_mean_post - pred_mom["r_sub_mean"][-1]
        for t in range(H):
            o_p_pred = self.gen._project_perp(self.mu_p + self.phi_p * (o_p_curr - self.mu_p))
            e_pred = self.R_phi * e_curr
            P_pred = np.einsum("cij,cjk,clk->cil", A_ch, P_ch, A_ch) + Q_ch
            P_pred = 0.5 * (P_pred + np.swapaxes(P_pred, 1, 2))

            r_est_t = pred_mom["r_sub_mean"][t] + r_diff_ratio[t] * r_shift_end
            S_c = np.maximum(P_pred[:, 0, 0] + P_pred[:, 1, 1] + 2.0 * P_pred[:, 0, 1] + R_obs_ch, 1e-8)
            K0_raw = (P_pred[:, 0, 0] + P_pred[:, 0, 1]) / S_c
            K1_raw = (P_pred[:, 1, 0] + P_pred[:, 1, 1]) / S_c

            if mask_2d is None:
                innov_c = (y_obs[t] - r_est_t) - (o_p_pred + e_pred)
                nis_ch_vals.append(float(np.mean((innov_c * innov_c) / S_c)))
                K0 = K0_raw
                K1 = K1_raw
            else:
                mt = mask_2d[t]
                innov_c = np.zeros(C, dtype=np.float64)
                if np.any(mt):
                    innov_obs = (y_obs[t, mt] - r_est_t[mt]) - (o_p_pred[mt] + e_pred[mt])
                    innov_c[mt] = innov_obs
                    nis_ch_vals.append(float(np.mean((innov_obs * innov_obs) / S_c[mt])))
                K0 = np.where(mt, K0_raw, 0.0)
                K1 = np.where(mt, K1_raw, 0.0)

            o_p_curr = self.gen._project_perp(o_p_pred + K0 * innov_c)
            e_curr = e_pred + K1 * innov_c

            # Joseph form update: P^+ = (I - K H) P^- (I - K H)^T + K R K^T
            IKH = np.zeros((C, 2, 2), dtype=np.float64)
            IKH[:, 0, 0] = 1.0 - K0
            IKH[:, 0, 1] = -K0
            IKH[:, 1, 0] = -K1
            IKH[:, 1, 1] = 1.0 - K1
            P_upd = np.einsum("cij,cjk,clk->cil", IKH, P_pred, IKH)
            P_upd[:, 0, 0] += K0 * K0 * R_obs_ch
            P_upd[:, 0, 1] += K0 * K1 * R_obs_ch
            P_upd[:, 1, 0] += K0 * K1 * R_obs_ch
            P_upd[:, 1, 1] += K1 * K1 * R_obs_ch
            P_ch = 0.5 * (P_upd + np.swapaxes(P_upd, 1, 2))
            P_ch[:, 0, 0] = np.maximum(P_ch[:, 0, 0], 1e-9)
            P_ch[:, 1, 1] = np.maximum(P_ch[:, 1, 1], 1e-9)

        # 3. Optional Bayesian parameter posterior update p(theta | F_{k+1}) \propto p(theta | F_k) p(Y_{k+1} | F_k, theta)
        theta_post = prior_belief.theta_weights.copy()
        if self.gen.evoked_bayes is not None and theta_post.size > 1:
            u_arr = np.zeros((H, C), dtype=np.float64) if u_block is None else np.asarray(u_block, dtype=np.float64)
            if np.any(u_arr != 0.0) or np.any(belief.psi != 0.0):
                psi_seq = causal_lag_basis(u_arr, dt=self.dt, tau_bins_s=self.tau_bins_s, psi0=belief.psi)
                a_mem = self.gen._compute_evoked_drive_seq(psi_seq, M=theta_post.size, epistemic_ens_indices=np.arange(theta_post.size))
                r_ev_mem = self._evoked_r_sequence(a_mem)  # (M_th, H, C)
                base_ev_prior = pred_mom["y_mean"] - pred_mom["r_evoked_mean"]
                pred_var = np.maximum(pred_mom["y_var_diag"], 1e-4)
                ll_mem = np.zeros(theta_post.size, dtype=np.float64)
                for m_i in range(theta_post.size):
                    pred_m = base_ev_prior + r_ev_mem[m_i]
                    if mask_2d is None:
                        diff_m = y_obs - pred_m
                        ll_mem[m_i] = -0.5 * float(np.sum((diff_m * diff_m) / pred_var))
                    else:
                        diff_obs = y_obs[mask_2d] - pred_m[mask_2d]
                        ll_mem[m_i] = -0.5 * float(np.sum((diff_obs * diff_obs) / pred_var[mask_2d]))
                log_w = np.log(np.maximum(theta_post, 1e-12)) + ll_mem
                log_w -= float(np.max(log_w))
                w_new = np.exp(log_w)
                theta_post = w_new / float(np.sum(w_new))

        post_belief = BeliefState(
            macro_mean=m_post,
            macro_cov=P_post,
            o_perp_mean=o_p_curr,
            e_mean=e_curr,
            channel_cov=P_ch,
            r_mean=r_mean_post,
            r_var_diag=r_var_post,
            psi=prior_belief.psi.copy(),
            theta_weights=theta_post,
            step_index=prior_belief.step_index,
        )
        return post_belief, {
            "assimilated": True,
            "nis_macro": nis_macro,
            "nis_channel": float(np.mean(nis_ch_vals)) if nis_ch_vals else None,
            "log_lik": log_lik,
        }

    def simulate(
        self,
        belief: BeliefState,
        n_macro_steps: int,
        num_samples: int = 16,
        rng: Optional[np.random.Generator] = None,
        u_seq: Optional[np.ndarray] = None,
        stochastic: bool = True,
        substep_bridge: bool = True,
        return_components: bool = False,
        init_states: Optional[IntegratedState] = None,
        epistemic_ens_indices: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        """Step-by-step exact block simulation matching IntegratedMAGIDGenerator.

        Stepping block-by-block ensures segmented simulate(n1) -> simulate(n2)
        with continuous RNG and preserved ``end_state`` + ``epistemic_ens_indices``
        matches one-shot simulate(n1 + n2) bit-for-bit.
        """
        if rng is None:
            rng = np.random.default_rng(0)
        M = int(num_samples)
        n_steps = int(n_macro_steps)
        H = self.H
        C = self.C

        if init_states is None:
            st, ens_idx = self.sample_initial_states(belief, num_samples=M, rng=rng)
        else:
            st = init_states.as_batch(M)
            if epistemic_ens_indices is None:
                M_th = belief.theta_weights.shape[0]
                ens_idx = rng.choice(M_th, size=M, replace=True, p=belief.theta_weights)
            else:
                ens_idx = np.asarray(epistemic_ens_indices, dtype=np.int64).copy()

        if epistemic_ens_indices is not None and init_states is None:
            ens_idx = np.asarray(epistemic_ens_indices, dtype=np.int64).copy()

        T_out = n_steps * H
        if u_seq is not None:
            u_arr = np.asarray(u_seq, dtype=np.float64)
            if u_arr.shape[0] < T_out:
                raise ValueError(f"u_seq length {u_arr.shape[0]} < {T_out}")
        else:
            u_arr = None

        y_out = np.empty((M, T_out, C), dtype=np.float64)
        comp_keys = ("r", "o_perp", "e", "nu")
        comp_out = {k: np.empty((M, T_out, C), dtype=np.float64) for k in comp_keys} if return_components else None

        curr = st
        for k in range(n_steps):
            u_b = None if u_arr is None else u_arr[k * H : (k + 1) * H]
            # Use IntegratedMAGIDGenerator single-macro-step rollout directly so dynamics are 100% shared;
            # pass substep_bridge via macro.rollout_macro_substepped control if requested.
            res = self._step_single_block(
                curr,
                rng=rng,
                u_block=u_b,
                stochastic=stochastic,
                substep_bridge=substep_bridge,
                epistemic_ens_indices=ens_idx,
            )
            sl = slice(k * H, (k + 1) * H)
            y_out[:, sl, :] = res["y"]
            if comp_out is not None:
                for ck in comp_keys:
                    comp_out[ck][:, sl, :] = res[ck]
            curr = res["end_state"]

        out: dict[str, Any] = {
            "y": y_out,
            "end_state": curr,
            "epistemic_ens_indices": ens_idx,
        }
        if comp_out is not None:
            out.update(comp_out)
        return out

    def _step_single_block(
        self,
        state: IntegratedState,
        rng: np.random.Generator,
        u_block: Optional[np.ndarray],
        stochastic: bool,
        substep_bridge: bool,
        epistemic_ens_indices: np.ndarray,
    ) -> dict[str, Any]:
        """Advance batched IntegratedState strictly by 1 macro block (H frames)."""
        H, M, C = self.H, state.r.shape[0], self.C
        macro = self.gen.macro
        assert macro is not None

        _, s_sub, o_sub, end_macro = macro.rollout_macro_substepped(
            state.x, state.x_prev, state.s, state.s_prev, state.o,
            n_steps=1,
            num_samples=M,
            rng=rng,
            stochastic=stochastic,
            substep_bridge=bool(stochastic and substep_bridge),
        )
        x_m, s_m, o_m, _, _ = end_macro

        # Equation 2: Orthogonal anchor
        mu_p = self.mu_p[None, :]
        phi_pb = self.phi_p[None, :]
        d_zeta = self.d_zeta[None, :]
        o_p_sub = np.empty((M, H, C), dtype=np.float64)
        o_p_curr = self.gen._project_perp(state.o_perp.copy())
        for t in range(H):
            nxt = mu_p + phi_pb * (o_p_curr - mu_p)
            if stochastic and self.stoch_zeta_active:
                nxt = nxt + rng.standard_normal((M, C)) * d_zeta
            o_p_curr = self.gen._project_perp(nxt)
            o_p_sub[:, t, :] = o_p_curr

        # Equations 3 & 4: Evoked drive + Calcium reporter
        s_prev_seq = np.concatenate([state.s[:, None, :], s_sub[:, :-1, :]], axis=1)
        ones = np.ones((M, H, 1), dtype=np.float64)
        F_seq = np.concatenate([s_sub, s_prev_seq, o_sub, ones], axis=2)
        drives = np.einsum("mtp,pc->mtc", F_seq, self.W)

        if u_block is not None and (np.any(u_block != 0.0) or np.any(state.psi != 0.0)):
            psi_seq = causal_lag_basis(np.asarray(u_block, dtype=np.float64), dt=self.dt, tau_bins_s=self.tau_bins_s, psi0=state.psi[0])
            a_u = self.gen._compute_evoked_drive_seq(psi_seq, M=M, epistemic_ens_indices=epistemic_ens_indices)
            drives = drives + a_u
            psi_end = np.repeat(psi_seq[-1][None, :, :], M, axis=0)
        elif np.any(state.psi != 0.0):
            psi_seq = causal_lag_basis(np.zeros((H, C), dtype=np.float64), dt=self.dt, tau_bins_s=self.tau_bins_s, psi0=state.psi[0])
            a_u = self.gen._compute_evoked_drive_seq(psi_seq, M=M, epistemic_ens_indices=epistemic_ens_indices)
            drives = drives + a_u
            psi_end = np.repeat(psi_seq[-1][None, :, :], M, axis=0)
        else:
            psi_end = np.zeros((M, C, self.B), dtype=np.float64)

        r_sub = np.empty((M, H, C), dtype=np.float64)
        r_curr = state.r.copy()
        for t in range(H):
            r_curr = self.decay[None, :] * r_curr + self.one_minus_decay[None, :] * drives[:, t, :]
            r_sub[:, t, :] = r_curr

        # Equation 5: Colored residual e_t
        e_sub = np.empty((M, H, C), dtype=np.float64)
        e_curr = state.e.copy()
        r_lr = self.B_eps.shape[1]
        rb_pos = self.gen.res_budget_scale_ > 0.0
        for t in range(H):
            if stochastic and rb_pos:
                inn = rng.standard_normal((M, C)) * self.d_eps[None, :]
                if r_lr > 0:
                    inn = inn + rng.standard_normal((M, r_lr)) @ self.B_eps.T
                e_curr = self.R_phi[None, :] * e_curr + inn
            else:
                e_curr = self.R_phi[None, :] * e_curr
            e_sub[:, t, :] = e_curr

        # Equation 6: White observation noise nu_t
        if stochastic and rb_pos:
            nu_sub = rng.standard_normal((M, H, C)) * self.sig_nu[None, None, :]
        else:
            nu_sub = np.zeros((M, H, C), dtype=np.float64)

        y_sub = r_sub + o_p_sub + e_sub + nu_sub
        end_state = IntegratedState(
            x=x_m[:, 0, :].copy(),
            x_prev=state.x.copy(),
            s=s_m[:, 0, :].copy(),
            s_prev=state.s.copy(),
            o=o_m[:, 0, :].copy(),
            o_perp=o_p_curr.copy(),
            r=r_curr.copy(),
            e=e_curr.copy(),
            psi=psi_end.copy(),
        )
        return {"y": y_sub, "r": r_sub, "o_perp": o_p_sub, "e": e_sub, "nu": nu_sub, "end_state": end_state}
