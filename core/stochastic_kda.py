"""Reference *spectral-coordinate* stochastic delta write, not decoder Kimi KDA.

The state is (B, K), where K <= max_dense_dim (default 64).  For
A=-diag(decay) and a constant diffusion covariance rate D, this module
computes the exact Gaussian OU transition. For a nonlinear supplied drift
and/or state-dependent diffusion evaluated at the step's left endpoint, it
is an exponential-Euler / locally-frozen-diffusion approximation, not an
exact SDE finite-time transition.

The opt-in `BrainMoEPINN` path supplies a trainable orthonormal projection
into these coordinates. That synthetic bridge is not a TDE-RICA or
biological alignment; use it for integration tests and controlled experiments,
not as evidence that raw MAGI latents are spectral occurrences.
"""
from __future__ import annotations

from typing import Optional
import torch
from torch import Tensor, nn


def _as_step(dt, state: Tensor) -> Tensor:
    if isinstance(dt, Tensor):
        step = dt.detach().to(device=state.device, dtype=state.dtype)
        if step.ndim == 0:
            step = step.reshape(1, 1).expand(state.shape[0], 1)
        elif step.ndim == 1 and step.shape[0] == state.shape[0]:
            step = step[:, None]
        elif step.ndim != 2 or step.shape != (state.shape[0], 1):
            raise ValueError("dt must be scalar or (B,) / (B,1)")
    else:
        step = state.new_full((state.shape[0], 1), float(dt))
    if not bool(torch.isfinite(step).all() and (step > 0).all()):
        raise ValueError("dt must be finite and >0")
    return step


def _integral_exp(rate: Tensor, dt: Tensor) -> Tensor:
    """Integrate exp(-rate*s) stably, including zero and small rate*dt."""
    x = rate * dt
    small = x.abs() < 1e-4
    safe_x = torch.where(x != 0, x, torch.ones_like(x))
    small_ratio = -torch.expm1(-x) / safe_x
    small_ratio = torch.where(x == 0, torch.ones_like(x), small_ratio)
    small_value = dt.expand_as(x) * small_ratio
    safe_rate = torch.where(rate > 0, rate, torch.ones_like(rate))
    direct = -torch.expm1(-x) / safe_rate
    value = torch.where(small, small_value, direct)
    return torch.where(rate > 0, value, dt.expand_as(x))


class SpectralStochasticKDA(nn.Module):
    """Channelwise k=1, beta=1 delta-writing representation of an SDE step.

    `decay` is a fixed nonnegative physical inverse time constant (K,).
    The per-step residual is computed as (mean - decayed) + Gaussian noise,
    with value=decayed+residual.  Thus the write is algebraically exactly
    S_next=decayed + (value-decayed); it does NOT automatically make an
    arbitrary pretrained Kimi Delta Attention layer an Itô SDE.

    Sigma Sigma^T is supplied as `factor @ factor.T + diag(diag_std**2)`.
    Covariance at time h integrates the frozen rate through exp(-Lambda*s)
    and is exact for a linear diagonal OU with state-independent Sigma.
    """
    def __init__(self, decay: Tensor | list[float], max_dense_dim: int = 64):
        super().__init__()
        d = torch.as_tensor(decay, dtype=torch.float64)
        if d.ndim != 1 or d.numel() < 1 or d.numel() > max_dense_dim:
            raise ValueError("decay must be (K,), 1 <= K <= max_dense_dim")
        if not bool(torch.isfinite(d).all() and (d >= 0).all()):
            raise ValueError("decay must be finite and nonnegative")
        self.register_buffer("decay", d.clone(), persistent=True)
        self.dim = d.numel()

    def forward(self, state: Tensor, dt, *, drift: Optional[Tensor] = None,
                factor: Optional[Tensor] = None, diag_std: Optional[Tensor] = None,
                sample: bool = False, noise: Optional[Tensor] = None) -> dict[str, Tensor]:
        if state.ndim != 2 or state.shape[1] != self.dim:
            raise ValueError("state must be (B,K) with matching K")
        b, k = state.shape
        h = _as_step(dt, state)
        rate = self.decay.to(device=state.device, dtype=state.dtype)[None, :]
        alpha = torch.exp(-h * rate)
        decay_state = alpha * state
        if drift is None:
            drift = -rate * state
        if drift.shape != state.shape:
            raise ValueError("drift must be (B,K)")
        # Exact drift for f(z)=-Lambda*z + c when c is frozen over the step.
        phi = _integral_exp(rate.expand(b, -1), h)
        mean = decay_state + phi * (drift + rate * state)

        if factor is None:
            factor = state.new_zeros((b, k, 1))
        if diag_std is None:
            diag_std = state.new_zeros((b, k))
        if factor.ndim != 3 or factor.shape[:2] != (b, k) or factor.shape[2] < 1:
            raise ValueError("factor must have shape (B,K,R)")
        if diag_std.shape != (b, k):
            raise ValueError("diag_std must be (B,K)")
        if not bool(torch.isfinite(factor).all() and torch.isfinite(diag_std).all()
                    and (diag_std >= 0).all()):
            raise ValueError("diffusion must be finite, with nonnegative diag_std")
        if factor.device != state.device or factor.dtype != state.dtype or \
                diag_std.device != state.device or diag_std.dtype != state.dtype:
            raise ValueError("diffusion tensors must match state dtype and device")

        covariance_rate = factor @ factor.transpose(1, 2) + torch.diag_embed(diag_std.square())
        pair_rate = rate[:, :, None] + rate[:, None, :]
        integrated_kernel = _integral_exp(pair_rate.expand(b, -1, -1), h[:, :, None])
        covariance = covariance_rate * integrated_kernel
        covariance = 0.5 * (covariance + covariance.transpose(1, 2))

        if sample:
            if noise is None:
                noise = torch.randn_like(state)
            if noise.shape != state.shape or noise.device != state.device or noise.dtype != state.dtype:
                raise ValueError("noise must match state shape/device/dtype")
            if bool((covariance_rate == 0).all()):
                increment = torch.zeros_like(state)
            else:
                # Positive-definite rows use Cholesky; singular PSD rows use
                # an eigen square root below without diagonal jitter.
                chol, info = torch.linalg.cholesky_ex(covariance)
                if bool((info != 0).any()):
                    failed_rows = torch.nonzero(
                        info != 0, as_tuple=False).squeeze(-1)
                    failed_covariance = covariance.index_select(0, failed_rows)
                    eigenvalues, eigenvectors = torch.linalg.eigh(
                        failed_covariance)
                    tolerance = (
                        10 * torch.finfo(eigenvalues.dtype).eps * k
                        * eigenvalues.abs().amax(dim=-1, keepdim=True))
                    if bool((eigenvalues < -tolerance).any()):
                        raise RuntimeError(
                            "integrated covariance is not positive semidefinite")
                    root = (
                        eigenvectors
                        * eigenvalues.clamp_min(0).sqrt().unsqueeze(-2))
                    chol = chol.index_copy(0, failed_rows, root)
                increment = (chol @ noise.unsqueeze(-1)).squeeze(-1)
        else:
            increment = torch.zeros_like(state)
        residual = (mean - decay_state) + increment
        value = decay_state + residual  # k=1, beta=1 delta-writing value
        next_state = decay_state + (value - decay_state)
        return {
            "z_next": next_state, "transition_mean": mean,
            "transition_covariance": covariance,
            "transition_rate_covariance": covariance / h.unsqueeze(-1),
            "decayed_state": decay_state, "kda_value": value,
            "kda_residual": residual,
        }
