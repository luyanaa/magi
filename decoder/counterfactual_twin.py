"""MAGI-D D8.4: Paired CRN counterfactual rollouts, double-pulse superposition, and state-conditioned evoked dynamics."""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple
import numpy as np

from .bayesian_distillation import DistilledFunctionalEnsemble, map_recording_distilled_prior
from .belief_state import BeliefState, MAGIDDigitalTwin
from .functional_graph import causal_lag_basis


def _filter_evoked_drive_seq(a_seq: np.ndarray, decay_per_channel: np.ndarray) -> np.ndarray:
    """Zero-init causal first-order calcium reporter filter: r_{t} = lam * r_{t-1} + (1 - lam) * a_t."""
    T, C = a_seq.shape
    dec = np.asarray(decay_per_channel, dtype=np.float64)
    om = 1.0 - dec
    out = np.empty((T, C), dtype=np.float64)
    curr = np.zeros(C, dtype=np.float64)
    for t in range(T):
        curr = dec * curr + om * a_seq[t]
        out[t] = curr
    return out


def run_paired_counterfactual(
    twin: MAGIDDigitalTwin,
    belief: BeliefState,
    u_seq: np.ndarray,
    n_macro_steps: int,
    num_samples: int = 16,
    seed: int = 0,
    stochastic: bool = True,
) -> dict[str, Any]:
    """Run paired CRN counterfactual trajectories (u=0 vs u=u_seq) with shared state/RNG/theta."""
    T_out = int(n_macro_steps) * twin.H
    u_arr = np.asarray(u_seq, dtype=np.float64)[:T_out]
    if u_arr.shape != (T_out, twin.C):
        raise ValueError(f"Expected u_seq shape ({T_out}, {twin.C}), got {u_arr.shape}")

    st0, ens_idx = twin.sample_initial_states(belief, num_samples=num_samples, rng=np.random.default_rng(int(seed)))
    res_zero = twin.simulate(
        belief,
        n_macro_steps=int(n_macro_steps),
        num_samples=int(num_samples),
        rng=np.random.default_rng(int(seed) + 1),
        u_seq=None,
        stochastic=stochastic,
        init_states=st0.copy(),
        epistemic_ens_indices=ens_idx,
    )
    res_stim = twin.simulate(
        belief,
        n_macro_steps=int(n_macro_steps),
        num_samples=int(num_samples),
        rng=np.random.default_rng(int(seed) + 1),
        u_seq=u_arr,
        stochastic=stochastic,
        init_states=st0.copy(),
        epistemic_ens_indices=ens_idx,
    )
    y_zero = res_zero["y"]
    y_stim = res_stim["y"]
    return {
        "y_zero": y_zero,
        "y_stim": y_stim,
        "delta_y": y_stim - y_zero,
        "epistemic_ens_indices": ens_idx,
    }


def compute_double_pulse_superposition(
    twin: MAGIDDigitalTwin,
    belief: BeliefState,
    u1_seq: np.ndarray,
    u2_seq: np.ndarray,
    n_macro_steps: int,
    num_samples: int = 16,
    seed: int = 0,
    stochastic: bool = True,
) -> dict[str, Any]:
    """Evaluate 4-arm CRN double-pulse superposition residual Gamma = dY_{12} - dY_1 - dY_2."""
    T_out = int(n_macro_steps) * twin.H
    u1 = np.asarray(u1_seq, dtype=np.float64)[:T_out]
    u2 = np.asarray(u2_seq, dtype=np.float64)[:T_out]
    if u1.shape != (T_out, twin.C) or u2.shape != (T_out, twin.C):
        raise ValueError(f"Expected pulse shapes ({T_out}, {twin.C}), got {u1.shape} and {u2.shape}")

    st0, ens_idx = twin.sample_initial_states(belief, num_samples=num_samples, rng=np.random.default_rng(int(seed)))

    def _sim(u: Optional[np.ndarray]) -> np.ndarray:
        return twin.simulate(
            belief,
            n_macro_steps=int(n_macro_steps),
            num_samples=int(num_samples),
            rng=np.random.default_rng(int(seed) + 1),
            u_seq=u,
            stochastic=stochastic,
            init_states=st0.copy(),
            epistemic_ens_indices=ens_idx,
        )["y"]

    y_0 = _sim(None)
    y_1 = _sim(u1)
    y_2 = _sim(u2)
    y_12 = _sim(u1 + u2)

    d1 = y_1 - y_0
    d2 = y_2 - y_0
    d12 = y_12 - y_0
    gamma = d12 - d1 - d2
    return {
        "delta_1": d1,
        "delta_2": d2,
        "delta_12": d12,
        "gamma": gamma,
        "gamma_max_abs": float(np.max(np.abs(gamma))),
        "gamma_rel_l2": float(np.linalg.norm(gamma) / max(float(np.linalg.norm(d12)), 1e-12)),
    }


class StateConditionedEvokedOperator:
    """State- and refractory-conditioned modulation over frozen linear SharedGraph drive.

    Models ``a_cond(t) = a_lin(t) * (1 + phi(x_t, r_base_t, a_lin_t, h_prev_t) @ w)``,
    guaranteeing exact zero-stimulus invariance (``a_lin == 0 => delta == 0``) and closed-form
    causal ridge fitting directly in calcium-reporter residual space.
    """

    def __init__(self, ridge_grid: Sequence[float] = (1.0, 5.0, 25.0, 100.0)):
        self.ridge_grid = tuple(float(r) for r in ridge_grid)
        self.weights_: Optional[np.ndarray] = None
        self.best_ridge_: float = float("inf")
        self.s_x_: Optional[np.ndarray] = None
        self.s_r_: float = 1.0
        self.s_a_: float = 1.0
        self.refrac_tau_s_: float = 2.5

    def _build_features(
        self,
        a_lin: np.ndarray,
        r_base: np.ndarray,
        x_seq: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        T, C = a_lin.shape
        assert self.s_x_ is not None
        d = x_seq.shape[1]
        x_feat = np.tanh(x_seq / self.s_x_[None, :])  # (T, d)
        r_feat = np.tanh(r_base / self.s_r_)           # (T, C)
        amp_feat = np.tanh(np.abs(a_lin) / self.s_a_)  # (T, C)

        # Strictly causal prior-frame refractory trace h_prev (Pulse 1 starts at 0; Pulse 2 sees decaying Pulse 1 load)
        h_feat = np.empty((T, C), dtype=np.float64)
        h_curr = np.zeros(C, dtype=np.float64)
        dec_h = float(np.exp(-float(dt) / max(self.refrac_tau_s_, 1e-3)))
        abs_norm = np.abs(a_lin) / self.s_a_
        for t in range(T):
            h_feat[t] = np.tanh(h_curr)
            h_curr = dec_h * h_curr + 0.55 * abs_norm[t]

        P = 1 + d + 3
        phi = np.empty((T, C, P), dtype=np.float64)
        phi[:, :, 0] = 1.0
        phi[:, :, 1 : 1 + d] = x_feat[:, None, :]
        phi[:, :, 1 + d] = r_feat
        phi[:, :, 2 + d] = amp_feat
        phi[:, :, 3 + d] = h_feat
        return phi

    def _filtered_basis(
        self,
        a_lin: np.ndarray,
        r_base: np.ndarray,
        x_seq: np.ndarray,
        dt: float,
        decay_per_channel: np.ndarray,
    ) -> np.ndarray:
        phi = self._build_features(a_lin, r_base, x_seq, dt=dt)
        T, C, P = phi.shape
        out = np.empty((T, C, P), dtype=np.float64)
        for p in range(P):
            out[:, :, p] = _filter_evoked_drive_seq(a_lin * phi[:, :, p], decay_per_channel)
        return out

    def fit(
        self,
        a_lin_fit: np.ndarray,
        r_base_fit: np.ndarray,
        x_fit: np.ndarray,
        res_fit: np.ndarray,
        a_lin_cal: np.ndarray,
        r_base_cal: np.ndarray,
        x_cal: np.ndarray,
        res_cal: np.ndarray,
        dt: float,
        decay_per_channel: np.ndarray,
    ) -> "StateConditionedEvokedOperator":
        af = np.asarray(a_lin_fit, dtype=np.float64)
        ac = np.asarray(a_lin_cal, dtype=np.float64)
        xf = np.asarray(x_fit, dtype=np.float64)
        xc = np.asarray(x_cal, dtype=np.float64)
        rf = np.asarray(r_base_fit, dtype=np.float64)
        rc = np.asarray(r_base_cal, dtype=np.float64)
        yf = np.asarray(res_fit, dtype=np.float64)
        yc = np.asarray(res_cal, dtype=np.float64)
        dec = np.asarray(decay_per_channel, dtype=np.float64)

        self.s_x_ = np.maximum(np.std(xf, axis=0) * 1.5, 0.25)
        self.s_r_ = max(float(np.std(rf)) * 1.5, 0.25)
        nz_af = np.abs(af)[np.abs(af) > 1e-6]
        self.s_a_ = max(float(np.percentile(nz_af, 75)) if nz_af.size > 0 else 1.0, 0.25)

        r_lin_f = _filter_evoked_drive_seq(af, dec)
        r_lin_c = _filter_evoked_drive_seq(ac, dec)
        F_f = self._filtered_basis(af, rf, xf, dt=dt, decay_per_channel=dec)
        F_c = self._filtered_basis(ac, rc, xc, dt=dt, decay_per_channel=dec)

        # Active evoked support mask
        act_f = (np.abs(r_lin_f) > 1e-4) | (_filter_evoked_drive_seq(np.abs(af), dec) > 1e-4)
        act_c = (np.abs(r_lin_c) > 1e-4) | (_filter_evoked_drive_seq(np.abs(ac), dec) > 1e-4)
        P = F_f.shape[2]
        if int(np.sum(act_f)) < P + 2:
            self.weights_ = np.zeros(P, dtype=np.float64)
            self.best_ridge_ = float("inf")
            return self

        Xf = F_f[act_f]
        target_f = (yf - r_lin_f)[act_f]
        XtX = Xf.T @ Xf
        Xty = Xf.T @ target_f

        if int(np.sum(act_c)) >= 2:
            Xc = F_c[act_c]
            target_c = (yc - r_lin_c)[act_c]
        else:
            Xc = Xf
            target_c = target_f

        best_mse = float(np.mean(target_c ** 2))
        best_w = np.zeros(P, dtype=np.float64)
        best_r = float("inf")
        eye_p = np.eye(P, dtype=np.float64)
        for lam in self.ridge_grid:
            w = np.linalg.solve(XtX + float(lam) * eye_p, Xty)
            # Clamp extreme weights softly to keep counterfactual stability
            w = np.clip(w, -1.5, 1.5)
            pred_c = Xc @ w
            mse = float(np.mean((target_c - pred_c) ** 2))
            if mse < best_mse - 1e-10:
                best_mse = mse
                best_w = w
                best_r = float(lam)

        self.weights_ = best_w
        self.best_ridge_ = best_r
        return self

    def predict_delta(
        self,
        a_lin: np.ndarray,
        r_base: np.ndarray,
        x_seq: np.ndarray,
        dt: float,
        decay_per_channel: np.ndarray,
    ) -> np.ndarray:
        a_arr = np.asarray(a_lin, dtype=np.float64)
        r_lin = _filter_evoked_drive_seq(a_arr, decay_per_channel)
        if self.weights_ is None or not np.any(self.weights_ != 0.0) or not np.any(a_arr != 0.0):
            return r_lin
        F = self._filtered_basis(a_arr, np.asarray(r_base, dtype=np.float64), np.asarray(x_seq, dtype=np.float64), dt=dt, decay_per_channel=decay_per_channel)
        return r_lin + np.einsum("tcp,p->tc", F, self.weights_)


class NonlinearBiophysicalCounterfactualWorld:
    """Controlled H/on nonlinear biophysical world over the frozen 48-neuron subnetwork.

    Shares exact anatomical topology & M=8 distilled SharedGraph kernels from H/on, while
    introducing biophysical non-superposition mechanisms:
      1. Macro-state multiplicative excitability gating ``(1 + gain_x * tanh(x_t @ g_state))``.
      2. Cumulative refractory adaptation ``h_t`` decaying with ``refrac_tau_s=2.5s``.
      3. Smooth dendritic saturation ``sat_cap * tanh(a_eff / sat_cap)``.
    """

    def __init__(
        self,
        ens: DistilledFunctionalEnsemble,
        sub_idx: np.ndarray,
        dt: float = 0.5,
        tau_ca_s: float = 1.0,
        d_macro: int = 3,
        refrac_tau_s: float = 2.5,
        refrac_gain: float = 0.60,
        sat_cap: float = 1.5,
        state_gate_strength: float = 0.45,
        g_scale: float = 0.25,
        seed: int = 20261206,
    ):
        self.ens = ens
        self.sub_idx = np.asarray(sub_idx, dtype=np.int64)
        self.C = int(self.sub_idx.size)
        self.dt = float(dt)
        self.tau_ca_s = float(tau_ca_s)
        self.decay = np.full(self.C, float(np.exp(-self.dt / max(self.tau_ca_s, 1e-6))), dtype=np.float64)
        self.d_macro = int(d_macro)
        self.refrac_tau_s = float(refrac_tau_s)
        self.refrac_gain = float(refrac_gain)
        self.sat_cap = float(sat_cap)
        self.state_gate_strength = float(state_gate_strength)
        self.g_scale = float(g_scale)

        sub_names = [ens.neuron_names[int(i)] for i in self.sub_idx]
        ones = np.ones(self.C, dtype=bool)
        self.prior_intact = map_recording_distilled_prior(sub_names, ones, ens, control_mode="Intact", seed=seed)
        self.prior_disjoint = map_recording_distilled_prior(sub_names, ones, ens, control_mode="Disjoint", seed=seed)
        self.nbr_lists = [np.flatnonzero(self.prior_intact.A_mask[i]) for i in range(self.C)]
        self.disj_nbr_lists = [np.flatnonzero(self.prior_disjoint.A_mask[i]) for i in range(self.C)]

        rng = np.random.default_rng(int(seed) + 77)
        g = rng.standard_normal((self.d_macro, self.C))
        g[0, :] = np.where(np.arange(self.C) % 2 == 0, 1.0, 0.7)  # consistent PC1 excitability axis
        self.g_state = g / np.maximum(np.linalg.norm(g, axis=0, keepdims=True), 1e-6)

    def linear_pre_drive(
        self,
        u_seq: np.ndarray,
        member_idx: int = 0,
        use_disjoint: bool = False,
    ) -> np.ndarray:
        """Exact linear SharedGraph pre-reporter drive a_lin(t) for ensemble member ``member_idx``."""
        u_arr = np.asarray(u_seq, dtype=np.float64)
        if not np.any(u_arr != 0.0):
            return np.zeros_like(u_arr, dtype=np.float64)
        T, C = u_arr.shape
        psi = causal_lag_basis(u_arr, dt=self.dt, tau_bins_s=self.ens.tau_bins_s)
        pr = self.prior_disjoint if use_disjoint else self.prior_intact
        nbrs_l = self.disj_nbr_lists if use_disjoint else self.nbr_lists
        m = int(member_idx) % self.ens.n_members
        w_self = pr.W_self_members[:, :, m] * self.g_scale  # (C, B)
        a_out = np.einsum("tcb,cb->tc", psi, w_self)
        for i in range(C):
            nbrs = nbrs_l[i]
            if nbrs.size > 0 and pr.W_edge_members_by_ch[i].size > 0:
                X_psi = psi[:, nbrs, :].reshape(T, -1)
                a_out[:, i] += X_psi @ (pr.W_edge_members_by_ch[i][:, m] * self.g_scale)
        return a_out

    def generate_spontaneous_macro(
        self,
        T: int,
        x0: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate smooth spontaneous macro trace x(t) and spontaneous reporter baseline r_base(t)."""
        if rng is None:
            rng = np.random.default_rng(0)
        x = np.empty((int(T), self.d_macro), dtype=np.float64)
        xc = np.zeros(self.d_macro, dtype=np.float64) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
        A = np.diag([0.94, 0.90, 0.86][: self.d_macro])
        for t in range(int(T)):
            xc = xc @ A.T + rng.standard_normal(self.d_macro) * 0.20
            x[t] = xc
        # Smooth channel baseline projection from macro state
        W_b = self.g_state * 0.65
        r_base = _filter_evoked_drive_seq(x @ W_b, self.decay)
        return x, r_base

    def simulate(
        self,
        u_seq: np.ndarray,
        x_seq: np.ndarray,
        r_base_seq: np.ndarray,
        member_idx: int = 0,
        obs_noise_std: float = 0.04,
        rng: Optional[np.random.Generator] = None,
    ) -> dict[str, np.ndarray]:
        """Simulate ground-truth nonlinear counterfactual stream for member ``member_idx``."""
        a_lin = self.linear_pre_drive(u_seq, member_idx=member_idx)
        T, C = a_lin.shape
        x_arr = np.asarray(x_seq, dtype=np.float64)
        rb_arr = np.asarray(r_base_seq, dtype=np.float64)

        dec_h = float(np.exp(-self.dt / max(self.refrac_tau_s, 1e-3)))
        h_curr = np.zeros(C, dtype=np.float64)
        r_ev = np.zeros(C, dtype=np.float64)
        r_ev_seq = np.empty((T, C), dtype=np.float64)
        a_eff_seq = np.empty((T, C), dtype=np.float64)
        om = 1.0 - self.decay

        for t in range(T):
            gate_t = 1.0 + self.state_gate_strength * np.tanh(x_arr[t] @ self.g_state)
            a_pre = (a_lin[t] * gate_t) / (1.0 + h_curr)
            a_eff = self.sat_cap * np.tanh(a_pre / self.sat_cap)
            r_ev = self.decay * r_ev + om * a_eff
            h_curr = dec_h * h_curr + self.refrac_gain * np.abs(a_lin[t])
            a_eff_seq[t] = a_eff
            r_ev_seq[t] = r_ev

        noise = np.zeros((T, C), dtype=np.float64) if (rng is None or obs_noise_std <= 0.0) else rng.standard_normal((T, C)) * float(obs_noise_std)
        return {
            "y": rb_arr + r_ev_seq + noise,
            "r_evoked": r_ev_seq,
            "a_lin": a_lin,
            "a_eff": a_eff_seq,
            "noise": noise,
        }

    def simulate_macro_coupled(
        self,
        u_seq: np.ndarray,
        T: int,
        x0: Optional[np.ndarray] = None,
        beta_macro_feedback: float = 0.35,
        member_idx: int = 0,
        obs_noise_std: float = 0.03,
        rng: Optional[np.random.Generator] = None,
        use_disjoint: bool = False,
    ) -> dict[str, np.ndarray]:
        """Simulate coupled spontaneous-evoked macro world; beta=0 reduces identically to DecoderOnly."""
        T_len = int(T)
        C = self.C
        d = self.d_macro
        r_loc = np.random.default_rng(0) if rng is None else rng
        A = np.diag([0.94, 0.90, 0.86][:d])
        x_init = np.zeros(d, dtype=np.float64) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
        eps_x = r_loc.standard_normal((T_len, d)) * 0.16
        noise = np.zeros((T_len, C), dtype=np.float64) if obs_noise_std <= 0.0 else r_loc.standard_normal((T_len, C)) * float(obs_noise_std)

        u_arr = np.asarray(u_seq, dtype=np.float64)[:T_len]
        a_lin = self.linear_pre_drive(u_arr, member_idx=member_idx, use_disjoint=use_disjoint)
        # Project evoked pre-drive onto macro state directions
        proj = self.g_state.T / 2.5
        a_macro = a_lin @ proj

        x_zero = np.empty((T_len, d), dtype=np.float64)
        x_stim = np.empty((T_len, d), dtype=np.float64)
        xz = x_init.copy()
        xs = x_init.copy()
        beta = float(beta_macro_feedback)
        for t in range(T_len):
            xz = xz @ A.T + eps_x[t]
            xs = xs @ A.T + eps_x[t] + beta * a_macro[t]
            x_zero[t] = xz
            x_stim[t] = xs

        W_b = self.g_state * 0.65
        rb_zero = _filter_evoked_drive_seq(x_zero @ W_b, self.decay)
        rb_stim = _filter_evoked_drive_seq(x_stim @ W_b, self.decay)

        dec_h = float(np.exp(-self.dt / max(self.refrac_tau_s, 1e-3)))
        h_curr = np.zeros(C, dtype=np.float64)
        r_ev = np.zeros(C, dtype=np.float64)
        r_ev_seq = np.empty((T_len, C), dtype=np.float64)
        om = 1.0 - self.decay
        for t in range(T_len):
            gate_t = 1.0 + self.state_gate_strength * np.tanh(x_stim[t] @ self.g_state)
            a_pre = (a_lin[t] * gate_t) / (1.0 + h_curr)
            a_eff = self.sat_cap * np.tanh(a_pre / self.sat_cap)
            r_ev = self.decay * r_ev + om * a_eff
            h_curr = dec_h * h_curr + self.refrac_gain * np.abs(a_lin[t])
            r_ev_seq[t] = r_ev

        return {
            "y_zero": rb_zero + noise,
            "y_stim": rb_stim + r_ev_seq + noise,
            "x_zero": x_zero,
            "x_stim": x_stim,
            "delta_x": x_stim - x_zero,
            "r_evoked": r_ev_seq,
        }


class MacroFeedbackTwinWrapper:
    """D8.8: Causal intervention -> macroscopic state transition feedback wrapper over MAGIDDigitalTwin."""

    def __init__(self, twin: MAGIDDigitalTwin):
        self.twin = twin
        self.B_macro_: np.ndarray = np.zeros((twin.d, twin.d), dtype=np.float64)
        self.best_ridge_: float = float("inf")

    def _block_macro_drive(self, u_seq: Optional[np.ndarray], n_blocks: int) -> np.ndarray:
        H, d = self.twin.H, self.twin.d
        out = np.zeros((int(n_blocks), d), dtype=np.float64)
        if u_seq is None or not np.any(u_seq != 0.0):
            return out
        T_tot = int(n_blocks) * H
        u_arr = np.asarray(u_seq, dtype=np.float64)[:T_tot]
        psi = causal_lag_basis(u_arr, dt=self.twin.dt, tau_bins_s=self.twin.gen.tau_bins_s)
        a_lin = self.twin.gen._compute_evoked_drive_seq(psi, M=1)[0]
        a_mac = a_lin @ self.twin.V  # (T_tot, d)
        return a_mac.reshape(int(n_blocks), H, d).sum(axis=1)

    def fit_macro_feedback(
        self,
        y_std_fit: np.ndarray,
        x_fit: np.ndarray,
        u_fit: np.ndarray,
        y_std_cal: np.ndarray,
        x_cal: np.ndarray,
        u_cal: np.ndarray,
        ridge_grid: Sequence[float] = (1.0, 4.0, 15.0, 60.0, float("inf")),
    ) -> "MacroFeedbackTwinWrapper":
        """Fit causal block-level macro feedback matrix B_macro with cal-selected ridge shrinkage."""
        H, d = self.twin.H, self.twin.d

        def _design_and_res(x_seq: np.ndarray, u_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            n_b = int(x_seq.shape[0] // H)
            if n_b < 4:
                return np.zeros((0, d), dtype=np.float64), np.zeros((0, d), dtype=np.float64)
            T_tot = n_b * H
            u_arr = np.asarray(u_seq, dtype=np.float64)[:T_tot]
            if np.any(u_arr != 0.0):
                psi = causal_lag_basis(u_arr, dt=self.twin.dt, tau_bins_s=self.twin.gen.tau_bins_s)
                a_lin = self.twin.gen._compute_evoked_drive_seq(psi, M=1)[0]
                r_ev_dec = _filter_evoked_drive_seq(a_lin, self.twin.decay)
                x_clean = np.asarray(x_seq[:T_tot], dtype=np.float64) - r_ev_dec @ self.twin.V
            else:
                x_clean = np.asarray(x_seq[:T_tot], dtype=np.float64)

            drv = self._block_macro_drive(u_arr, n_b)  # (n_b, d)
            idx = np.arange(1, n_b - 1, dtype=np.int64)
            x_prev_b = x_clean[(idx - 1) * H]
            x_curr_b = x_clean[idx * H]
            x_next_b = x_clean[(idx + 1) * H]
            A1_r, A2_r, b_r = self.twin.gen.macro.raw_params_
            pred_auto = x_curr_b @ A1_r.T + x_prev_b @ A2_r.T + b_r[None, :]
            res = x_next_b - pred_auto
            return drv[idx], res

        Xf, Yf = _design_and_res(np.asarray(x_fit, dtype=np.float64), np.asarray(u_fit, dtype=np.float64))
        Xc, Yc = _design_and_res(np.asarray(x_cal, dtype=np.float64), np.asarray(u_cal, dtype=np.float64))
        if Xf.shape[0] < d + 1 or not np.any(np.linalg.norm(Xf, axis=1) > 1e-4):
            self.B_macro_ = np.zeros((d, d), dtype=np.float64)
            self.best_ridge_ = float("inf")
            return self

        xc_norms = np.linalg.norm(Xc, axis=1) if Xc.shape[0] > 0 else np.zeros(0, dtype=np.float64)
        xc_thresh = max(0.35 * float(np.max(xc_norms)) if xc_norms.size > 0 else 0.0, 1e-4)
        act_c = xc_norms >= xc_thresh
        Xc_eval = Xc[act_c] if int(np.sum(act_c)) >= 2 else Xf
        Yc_eval = Yc[act_c] if int(np.sum(act_c)) >= 2 else Yf

        xtx_s = float(np.sum(Xf * Xf))
        xty_s = float(np.sum(Xf * Yf))
        xty_eval = float(np.sum(Xc_eval * Yc_eval))
        mse_zero = float(np.mean(Yc_eval ** 2))
        best_mse = 0.985 * mse_zero
        best_B = np.zeros((d, d), dtype=np.float64)
        best_r = float("inf")

        eye_d = np.eye(d, dtype=np.float64)
        if xty_eval > 0.0 and xty_s > 0.0:
            for lam in ridge_grid:
                if not np.isfinite(float(lam)):
                    continue
                g_cand = float(np.clip(xty_s / max(xtx_s + float(lam), 1e-12), 0.0, 2.5))
                B_cand = g_cand * eye_d
                mse_c = float(np.mean((Yc_eval - Xc_eval * g_cand) ** 2))
                if mse_c < best_mse:
                    best_mse = mse_c
                    best_B = B_cand
                    best_r = float(lam)

        self.B_macro_ = best_B
        self.best_ridge_ = best_r
        return self

    def simulate_counterfactual(
        self,
        belief: BeliefState,
        u_seq: Optional[np.ndarray],
        n_macro_steps: int,
        num_samples: int = 8,
        seed: int = 0,
        stochastic: bool = False,
    ) -> dict[str, Any]:
        """Paired CRN rollout comparing u=0 vs u=u_seq with persistent macro transition feedback."""
        n_steps = int(n_macro_steps)
        H, C, d = self.twin.H, self.twin.C, self.twin.d
        T_out = n_steps * H
        has_u = u_seq is not None and bool(np.any(u_seq != 0.0))

        st0, ens_idx = self.twin.sample_initial_states(belief, num_samples=int(num_samples), rng=np.random.default_rng(int(seed)))
        curr0 = st0.copy()
        rng0 = np.random.default_rng(int(seed) + 1)
        y_zero = np.empty((int(num_samples), T_out, C), dtype=np.float64)
        x_end_z = np.empty((int(num_samples), n_steps, d), dtype=np.float64)
        for k in range(n_steps):
            blk0 = self.twin._step_single_block(
                curr0, rng=rng0, u_block=None, stochastic=stochastic,
                substep_bridge=True, epistemic_ens_indices=ens_idx,
            )
            curr0 = blk0["end_state"]
            y_zero[:, k * H : (k + 1) * H, :] = blk0["y"]
            x_end_z[:, k, :] = curr0.x

        if not has_u or not np.any(self.B_macro_ != 0.0):
            u_arr = None if not has_u else np.asarray(u_seq, dtype=np.float64)[:T_out]
            curr_s = st0.copy()
            rng_s = np.random.default_rng(int(seed) + 1)
            y_stim = np.empty((int(num_samples), T_out, C), dtype=np.float64)
            x_end_s = np.empty((int(num_samples), n_steps, d), dtype=np.float64)
            for k in range(n_steps):
                u_b = None if u_arr is None else u_arr[k * H : (k + 1) * H]
                blks = self.twin._step_single_block(
                    curr_s, rng=rng_s, u_block=u_b, stochastic=stochastic,
                    substep_bridge=True, epistemic_ens_indices=ens_idx,
                )
                curr_s = blks["end_state"]
                y_stim[:, k * H : (k + 1) * H, :] = blks["y"]
                x_end_s[:, k, :] = curr_s.x
            x_z = self.twin.gen.chart.project_std(y_zero.reshape(-1, C)).reshape(int(num_samples), T_out, d)
            x_s = self.twin.gen.chart.project_std(y_stim.reshape(-1, C)).reshape(int(num_samples), T_out, d)
            return {
                "y_zero": y_zero,
                "y_stim": y_stim,
                "delta_y": y_stim - y_zero,
                "delta_x": x_s - x_z,
                "delta_latent_x": x_end_s - x_end_z,
                "x_end_stim": x_end_s,
            }

        u_arr = np.asarray(u_seq, dtype=np.float64)[:T_out]
        drv_blk = self._block_macro_drive(u_arr, n_steps)
        curr = st0.copy()
        rng_s = np.random.default_rng(int(seed) + 1)
        y_stim = np.empty((int(num_samples), T_out, C), dtype=np.float64)
        x_end_s = np.empty((int(num_samples), n_steps, d), dtype=np.float64)

        for k in range(n_steps):
            u_b = u_arr[k * H : (k + 1) * H]
            blk = self.twin._step_single_block(
                curr, rng=rng_s, u_block=u_b, stochastic=stochastic,
                substep_bridge=True, epistemic_ens_indices=ens_idx,
            )
            curr = blk["end_state"]
            dx_k = drv_blk[k] @ self.B_macro_.T
            if np.any(dx_k != 0.0):
                curr.x = curr.x + dx_k[None, :]
                curr.s = curr.s + dx_k[None, :]
            y_stim[:, k * H : (k + 1) * H, :] = blk["y"]
            x_end_s[:, k, :] = curr.x

        x_z = self.twin.gen.chart.project_std(y_zero.reshape(-1, C)).reshape(int(num_samples), T_out, d)
        x_s = self.twin.gen.chart.project_std(y_stim.reshape(-1, C)).reshape(int(num_samples), T_out, d)
        return {
            "y_zero": y_zero,
            "y_stim": y_stim,
            "delta_y": y_stim - y_zero,
            "delta_x": x_s - x_z,
            "delta_latent_x": x_end_s - x_end_z,
            "x_end_stim": x_end_s,
        }
