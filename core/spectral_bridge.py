"""Trainable orthonormal bridge for explicitly low-dimensional latent states.

This is a synthetic integration bridge, not a TDE-RICA or biological basis.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class OrthonormalLatentBridge(nn.Module):
    """Map a latent vector to K orthonormal learned coordinates and back."""

    def __init__(self, latent_dim: int, spectral_dim: int) -> None:
        super().__init__()
        if (not isinstance(latent_dim, int) or isinstance(latent_dim, bool)
                or latent_dim < 1):
            raise ValueError("latent_dim must be a positive integer")
        if (not isinstance(spectral_dim, int) or isinstance(spectral_dim, bool)
                or not 1 <= spectral_dim <= min(latent_dim, 64)):
            raise ValueError("spectral_dim must be in 1..min(latent_dim, 64)")
        self.latent_dim = latent_dim
        self.spectral_dim = spectral_dim
        self.raw_basis = nn.Parameter(torch.empty(latent_dim, spectral_dim))
        nn.init.orthogonal_(self.raw_basis)

    def orthonormal_basis(self) -> Tensor:
        """Return ``P`` shaped ``(K,D)`` with ``P @ P.T = I``."""
        matrix = self.raw_basis
        if matrix.dtype in (torch.float16, torch.bfloat16):
            matrix = matrix.float()
        q, _ = torch.linalg.qr(matrix, mode="reduced")
        return q.transpose(0, 1)

    def project(self, state: Tensor, basis: Tensor | None = None) -> Tensor:
        if state.ndim != 2 or state.shape[-1] != self.latent_dim:
            raise ValueError("state must have shape (B, latent_dim)")
        projection = self.orthonormal_basis() if basis is None else basis
        return torch.nn.functional.linear(
            state.to(dtype=projection.dtype), projection)

    def lift(self, coordinates: Tensor, basis: Tensor | None = None) -> Tensor:
        if coordinates.ndim != 2 or coordinates.shape[-1] != self.spectral_dim:
            raise ValueError("coordinates must have shape (B, spectral_dim)")
        projection = self.orthonormal_basis() if basis is None else basis
        return coordinates.to(dtype=projection.dtype) @ projection
