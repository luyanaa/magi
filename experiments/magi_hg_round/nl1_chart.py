"""Fixed fit-only chart, readout and observation noise for the sealed NL1 comparison."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import nl0_residual_diagnostics as common
from .nl0_zebrafish_diagnostics import Scale, _basis, _fit_scale, _rows


@dataclass(frozen=True)
class NL1Chart:
    scaler: Scale
    basis: np.ndarray
    latent_sd: np.ndarray
    probe_scale: Scale
    readout: common._Affine
    observation_sd: np.ndarray

    def latent(self, context: np.ndarray) -> np.ndarray:
        z = self.scaler(context)
        return _rows(z, self.basis) / self.latent_sd

    def decode_mean(self, latent_mean: np.ndarray) -> np.ndarray:
        return self.readout(latent_mean)


def _observation_sd(residual: np.ndarray, floor: float) -> np.ndarray:
    var = np.einsum('ij,ij->j', residual, residual) / len(residual)
    if not np.isfinite(var).all():
        raise common.DiagnosticError('Nonfinite observation residual variance')
    return np.sqrt(np.maximum(var, floor))


def fit_chart(context: np.ndarray, probes: np.ndarray, protocol: dict) -> NL1Chart:
    cfg = protocol['chart']
    floor, tol = cfg['scale_floor'], cfg['pca_resolution_relative']
    scaler = _fit_scale(context, floor)
    z = scaler(context)
    basis = _basis(z, cfg['latent_dimension'], tol)
    projected = _rows(z, basis)
    latent_sd = np.maximum(projected.std(axis=0), floor)
    latent = projected / latent_sd
    probe_scale = _fit_scale(probes, floor)
    y = probe_scale(probes)
    readout = common._fit_affine(latent, y, cfg)
    residual = y - readout(latent)
    sd = _observation_sd(residual, 1e-4)
    return NL1Chart(scaler, basis, latent_sd, probe_scale, readout, sd)


def decode_rollout(chart: NL1Chart, latent_paths: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Decode (draws, frames, latent) into standardized probe paths with shared noise."""
    draws, frames, dim = latent_paths.shape
    flat = latent_paths.reshape(draws * frames, dim)
    decoded = chart.readout(flat).reshape(draws, frames, -1)
    noise = rng.standard_normal(decoded.shape)
    noise *= chart.observation_sd
    return decoded + noise
