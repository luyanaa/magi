"""MAGI-D D8.6: Single Generative Kernel + Additive PSD Mismatch Compensation Contract."""
from __future__ import annotations

from typing import Any, Optional, Tuple
import numpy as np

from .belief_state import BeliefState, MAGIDDigitalTwin


class ConsistentMismatchAssimilator:
    """Formal generative/filter consistency wrapper:

        Q_filter_t = Q_gen + Delta_Q_mismatch(NIS_t),   Delta_Q_mismatch >= 0 (PSD)

    Preserves ``twin`` open-loop generative parameters strictly immutable while decomposing
    any filter covariance adjustment into an explicit additive PSD mismatch term that
    degenerates to exactly zero (``Delta_Q_mismatch == 0``) when observations match ``Q_gen``.
    """

    def __init__(
        self,
        twin: MAGIDDigitalTwin,
        ref_base_twin: Optional[MAGIDDigitalTwin] = None,
        ema_decay: float = 0.35,
        deadzone_lo: float = 0.95,
        deadzone_macro: float = 1.35,
        deadzone_ch: float = 1.35,
        gain_macro: float = 0.50,
        gain_ch: float = 0.50,
        gain_down_macro: float = 0.45,
        gain_down_ch: float = 0.45,
        max_alpha_macro: float = 4.0,
        max_alpha_ch: float = 3.0,
    ):
        self.twin = twin
        self.ema_decay = float(ema_decay)
        self.deadzone_lo = float(deadzone_lo)
        self.deadzone_macro = float(deadzone_macro)
        self.deadzone_ch = float(deadzone_ch)
        self.gain_macro = float(gain_macro)
        self.gain_ch = float(gain_ch)
        self.gain_down_macro = float(gain_down_macro)
        self.gain_down_ch = float(gain_down_ch)
        self.max_alpha_macro = float(max_alpha_macro)
        self.max_alpha_ch = float(max_alpha_ch)

        # Immutable snapshots of open-loop generative covariance parameters Q_gen / R_gen
        self._gen_Q_macro = twin.Q_macro.copy()
        self._gen_d_zeta = twin.d_zeta.copy()
        self._gen_eps_var_tot = twin.eps_var_tot.copy()
        self._gen_nu_var = twin.nu_var.copy()

        # PSD reference mismatch basis
        self._ref_Q_macro = self._gen_Q_macro.copy()
        if ref_base_twin is not None:
            self._ref_d_zeta = np.maximum(ref_base_twin.d_zeta.copy(), self._gen_d_zeta)
            self._ref_eps_var_tot = np.maximum(ref_base_twin.eps_var_tot.copy(), self._gen_eps_var_tot)
            self._ref_nu_var = np.maximum(ref_base_twin.nu_var.copy(), self._gen_nu_var)
        else:
            ab = max(float(twin.gen.anchor_budget_scale_), 0.35)
            rb = max(float(twin.gen.res_budget_scale_), 0.50)
            self._ref_d_zeta = self._gen_d_zeta / ab
            self._ref_eps_var_tot = self._gen_eps_var_tot / (rb * rb)
            self._ref_nu_var = self._gen_nu_var / (rb * rb)

        self.eta_macro: float = 1.0
        self.eta_ch: float = 1.0
        self.alpha_macro: float = 0.0
        self.alpha_ch: float = 0.0

    def reset(self) -> None:
        self.eta_macro = 1.0
        self.eta_ch = 1.0
        self.alpha_macro = 0.0
        self.alpha_ch = 0.0

    def _current_filter_params(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        am = float(max(self.alpha_macro, 0.0))
        ac = float(max(self.alpha_ch, 0.0))
        Q_m = self._gen_Q_macro + am * self._ref_Q_macro
        d_zeta = np.sqrt(self._gen_d_zeta ** 2 + ac * (self._ref_d_zeta ** 2))
        eps_var = self._gen_eps_var_tot + ac * self._ref_eps_var_tot
        nu_var = self._gen_nu_var + min(ac, 1.0) * np.maximum(self._ref_nu_var - self._gen_nu_var, 0.0)
        return Q_m, d_zeta, eps_var, nu_var

    @staticmethod
    def _step_log_integral(
        alpha: float,
        nis: float,
        dz_lo: float,
        dz_hi: float,
        gain_up: float,
        gain_down: float,
        max_alpha: float,
    ) -> float:
        nis_c = float(np.clip(nis, 0.1, 14.0))
        if nis_c > dz_hi:
            alpha = alpha + gain_up * float(np.log(nis_c / max(dz_hi, 1e-6)))
        elif nis_c < dz_lo and alpha > 0.0:
            alpha = alpha - gain_down * float(np.log(max(dz_lo, 1e-6) / nis_c))
        return float(np.clip(alpha, 0.0, max_alpha))

    def _apply_filter_params(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        Q_m, dz, ev, nv = self._current_filter_params()
        self.twin.Q_macro = Q_m
        self.twin.d_zeta = dz
        self.twin.eps_var_tot = ev
        self.twin.nu_var = nv
        return Q_m, dz, ev, nv

    def _restore_gen_params(self) -> None:
        self.twin.Q_macro = self._gen_Q_macro
        self.twin.d_zeta = self._gen_d_zeta
        self.twin.eps_var_tot = self._gen_eps_var_tot
        self.twin.nu_var = self._gen_nu_var

    def predict_block(
        self,
        belief: BeliefState,
        u_block: Optional[np.ndarray] = None,
    ) -> Tuple[BeliefState, dict[str, np.ndarray]]:
        self._apply_filter_params()
        try:
            return self.twin.predict_block(belief, u_block=u_block)
        finally:
            self._restore_gen_params()

    def assimilate_block(
        self,
        belief: BeliefState,
        y_obs_block: Optional[np.ndarray] = None,
        u_block: Optional[np.ndarray] = None,
        obs_channel_mask: Optional[np.ndarray] = None,
    ) -> Tuple[BeliefState, dict[str, Any]]:
        am_used = float(self.alpha_macro)
        ac_used = float(self.alpha_ch)
        Q_m, dz, ev, nv = self._apply_filter_params()
        try:
            post, info = self.twin.assimilate_block(
                belief, y_obs_block=y_obs_block, u_block=u_block, obs_channel_mask=obs_channel_mask
            )
        finally:
            self._restore_gen_params()

        dQ_macro = Q_m - self._gen_Q_macro
        dQ_ch_diag = (dz ** 2 - self._gen_d_zeta ** 2) + (ev - self._gen_eps_var_tot)
        tr_gen_m = max(float(np.trace(self._gen_Q_macro)), 1e-12)
        tr_gen_c = max(float(np.sum(self._gen_d_zeta ** 2 + self._gen_eps_var_tot)), 1e-12)
        min_eig_dq = float(np.min(np.linalg.eigvalsh(0.5 * (dQ_macro + dQ_macro.T))))

        if y_obs_block is not None and info.get("assimilated", False):
            if info.get("nis_macro") is not None:
                nm = float(np.clip(info["nis_macro"], 0.2, 14.0))
                self.eta_macro = (1.0 - self.ema_decay) * self.eta_macro + self.ema_decay * nm
                self.alpha_macro = self._step_log_integral(
                    self.alpha_macro, self.eta_macro, self.deadzone_lo,
                    self.deadzone_macro, self.gain_macro, self.gain_down_macro, self.max_alpha_macro,
                )
            if info.get("nis_channel") is not None:
                nc = float(np.clip(info["nis_channel"], 0.2, 14.0))
                self.eta_ch = (1.0 - self.ema_decay) * self.eta_ch + self.ema_decay * nc
                self.alpha_ch = self._step_log_integral(
                    self.alpha_ch, self.eta_ch, self.deadzone_lo,
                    self.deadzone_ch, self.gain_ch, self.gain_down_ch, self.max_alpha_ch,
                )

        return post, {
            **info,
            "alpha_macro_used": am_used,
            "alpha_ch_used": ac_used,
            "alpha_macro": self.alpha_macro,
            "alpha_ch": self.alpha_ch,
            "delta_Q_macro_psd": bool(min_eig_dq >= -1e-12),
            "delta_Q_ch_psd": bool(np.all(dQ_ch_diag >= -1e-12) and np.all(nv >= self._gen_nu_var - 1e-12)),
            "mismatch_trace_ratio_macro": float(np.trace(dQ_macro) / tr_gen_m),
            "mismatch_trace_ratio_ch": float(np.sum(dQ_ch_diag) / tr_gen_c),
            "eta_macro": self.eta_macro,
            "eta_ch": self.eta_ch,
        }
