"""Optional strictly causal observation assimilation adapter (disabled in autonomous simulation)."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class AssimilationConfig:
    """Configuration for optional causal online assimilation (PlainEWMA / Bias6H / OnlineScale)."""

    enabled: bool = True
    tau_gate_cycles: float = 2.0
    kappa_prior: float = 8.0
    tau_bias_cycles: float = 2.0
    bias_gain: float = 0.5
    tau_var_cycles: float = 2.0
    kappa_var: float = 1.0
    event_risk_weight: float = 0.0


class CausalAssimilationAdapter:
    """Strictly causal matured-residual assimilation (explicitly bypassed in free-run simulation).

    Separates observer updates (when delayed real observations y_{<=u} arrive) from
    the autonomous generator step so predict/simulate/assimilate share one core model.
    """

    def __init__(self, dim: int, step_frames: int, cycle_frames: int, config: AssimilationConfig):
        self.dim = int(dim)
        self.step_frames = int(step_frames)
        self.cycle_frames = int(cycle_frames)
        self.config = config
        self.reset()

    def reset(self, alpha_prior: float = 0.5) -> None:
        self.alpha_ = float(alpha_prior)
        self.bias_ = np.zeros(self.dim, dtype=np.float64)
        self.var_scale_ = 1.0
        self.latest_matured_sq_norm_ = 1.0
        self.n_matured_ = 0

    def assimilate_matured_error(
        self,
        err_raw_sq: float,
        err_fast_sq: float,
        err_vec: np.ndarray,
        sigma0_inv: np.ndarray,
    ) -> None:
        """Update PlainEWMA blend weight, 3D bias, and Mahalanobis scale from matured errors."""
        if not self.config.enabled:
            return
        self.n_matured_ += 1
        # 1) PlainEWMA branch blend update
        gamma = 1.0 - np.exp(-1.0 / max(self.config.tau_gate_cycles, 1e-3))
        denom = max(err_raw_sq + err_fast_sq, 1e-8)
        inst_alpha = float(np.clip(err_raw_sq / denom, 0.0, 1.0))
        self.alpha_ = (1.0 - gamma) * self.alpha_ + gamma * inst_alpha

        # 2) Matured residual bias tracker (Bias6H-style 3D EWMA)
        gamma_b = 1.0 - np.exp(-1.0 / max(self.config.tau_bias_cycles, 1e-3))
        self.bias_ = (1.0 - gamma_b) * self.bias_ + gamma_b * np.asarray(err_vec, dtype=np.float64)

        # 3) Causal Mahalanobis variance scale + latest residual risk signal (C20 + C22)
        d_maha = float(err_vec @ sigma0_inv @ err_vec) / max(float(err_vec.size), 1.0)
        q_v = float(np.clip(d_maha, 0.05, 25.0))
        self.latest_matured_sq_norm_ = q_v
        gamma_v = 1.0 - np.exp(-1.0 / max(self.config.tau_var_cycles, 1e-3))
        n_eff = float(self.n_matured_)
        raw_q = (1.0 - gamma_v) * self.var_scale_ + gamma_v * q_v
        k = self.config.kappa_var
        self.var_scale_ = (n_eff * raw_q + k * 1.0) / (n_eff + k)

    def effective_variance_scale(self, stim_active: bool = False) -> float:
        """Return calibrated variance scale combining slow regime scale + optional onset risk."""
        if not self.config.enabled:
            return 1.0
        base = self.var_scale_
        if self.config.event_risk_weight <= 0.0:
            return base
        event_term = (self.latest_matured_sq_norm_ - 1.0) + (0.5 if stim_active else 0.0)
        return float(np.clip(base * (1.0 + self.config.event_risk_weight * max(event_term, 0.0)), 0.25, 25.0))
