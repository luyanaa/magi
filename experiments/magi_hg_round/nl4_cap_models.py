"""NL4 capacity-scaling ladder fits at fixed eight-dimensional chart and emission.

New arms extrapolate three orthogonal ladders: lagged-linear `ar8`/`ar16` (exact
inherited closed-form VAR constructor), free-latent `free16`/`free24` (exact
inherited free EM initialized from width-matched GLE realizations) and
fixed-coupling diagonal-decay memory `mem8x8`/`mem8x16` (exact NL4-observation
corrected-covariance constrained EM). Width-4 memory keeps the inherited fixed
decay spectrum; widths 8 and 16 use the pinned geometric time-constant spectrum
tau_i = 0.5 * 32^(i/(k-1)), decay exp(-1/tau_i). Memory unit i reads core channel
i mod 8 with unit coupling. No fit here sees score data.
"""
from __future__ import annotations

import numpy as np

from . import nl4_a_models as previous
from .nl2_statespace import transition_radius
from .nl3_statespace import fit_sp
from .nl4_obs_models import _corrected_memory

ARMS = ('ar8', 'ar16', 'free12', 'free16', 'free24', 'mem8x4_corrected', 'mem8x8', 'mem8x16', 'ar4', 'sp')
NEW_ARMS = ('ar8', 'ar16', 'mem8x8', 'mem8x16', 'free16', 'free24')
MEMORY_WIDTHS = (4, 8, 16)


def memory_spectrum(width):
    """Pinned decay spectra: width 4 inherits the GLE basis; wider use geometric time constants."""
    if width == 4:
        return np.array([0.25, 0.5, 0.7, 0.8])
    tau = 0.5 * np.power(32.0, np.arange(width) / (width - 1))
    return np.exp(-1.0 / tau)


def _gle_widened(x, warmup, spec, width):
    """GLE realization generalized to memory width k, tiling unit core coupling mod 8."""
    d = x.shape[1]
    decay = memory_spectrum(width)
    coupling = np.zeros((width, d))
    coupling[np.arange(width), np.arange(width) % d] = 1.0
    memory = np.zeros((len(x), width))
    for i in range(1, len(x)):
        memory[i] = decay * memory[i - 1] + x[i - 1, :d] @ coupling.T
    features = np.column_stack((x[warmup - 1:-1], memory[warmup - 1:-1]))
    coef = previous._ridge(features, x[warmup:], spec['ridge_relative'])
    b, q = previous._residuals(features, x[warmup:], coef, spec['eigenvalue_floor'])
    F = np.vstack((coef, np.column_stack((coupling, np.diag(decay)))))
    return previous.Fit(previous._core_model(F, b, q),
                        {'fixed_decay': decay.tolist(), 'auxiliary_dimension': width})


def _gle_width(x, warmup, spec, width):
    if width == 4:
        return previous._gle(x, warmup, spec)
    return _gle_widened(x, warmup, spec, width)


def fit_capacity(x, cfg):
    spec, warmup = cfg['training'], cfg['warmup_frames']
    gle = {width: _gle_width(x, warmup, spec, width) for width in MEMORY_WIDTHS}
    stationary = fit_sp(x, spec['eigenvalue_floor'])
    fits = {
        'ar8': previous._var(x, 8, warmup, spec),
        'ar16': previous._var(x, 16, warmup, spec),
        'free12': previous._augmented(x, gle[4], spec),
        'free16': previous._augmented(x, gle[8], spec),
        'free24': previous._augmented(x, gle[16], spec),
        'mem8x4_corrected': _corrected_memory(x, gle[4], spec),
        'mem8x8': _corrected_memory(x, gle[8], spec),
        'mem8x16': _corrected_memory(x, gle[16], spec),
        'ar4': previous._var(x, 4, warmup, spec),
        'sp': previous.Fit(previous._core_model(np.diag(stationary['phi']),
                                                (1 - stationary['phi']) * stationary['mu'],
                                                np.diag(stationary['sigma2'])), {}),
    }
    for name, fit in fits.items():
        model = fit.model
        if not all(np.isfinite(value).all() for value in (model.F, model.c, model.H, model.L, model.D)):
            raise ValueError(f'{name}: nonfinite fitted law')
        radius = transition_radius(model.F)
        if radius > spec['radius_limit'] + 1e-12:
            raise ValueError(f'{name}: transition radius {radius:.9g} exceeds the guard')
        fit.detail.update(radius=radius, state_dimension=len(model.F))
    return {key: fits[key] for key in ARMS}
