"""NL4-B equal-state-capacity realizations: constrained memory versus free states.

`mem8x4` keeps twelve latent states and the eight observed chart coordinates of
`free12`, but retains the GLE core-to-memory input block (fixed), estimates only
a diagonal memory decay, and fixes a zero memory intercept, zero memory-to-core
process cross-covariance and a diagonal memory process block. `free12` fits the
same state dimension without those constraints. `core8` is the eight-state free
model. No fit here sees score data.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import block_diag

from . import nl2_analysis as nl2
from .nl1_models import floor_spd
from .nl2_statespace import build_m1, em_moments, kalman_filter, rts_smoother, transition_radius
from .nl3_statespace import fit_sp
from .nl4_a_models import Fit, _augmented, _conditional_lgssm, _core_model, _from_independent, _gle, _var

ARMS = ('core8', 'mem8x4', 'free12', 'ar4', 'sp')
CORE_DIM = 8
MEMORY_DIM = 4


def free_parameter_slots(arm: str, core: int = CORE_DIM, memory: int = MEMORY_DIM) -> int:
    """Free parameter slots, excluding fixed H and fixed zero blocks."""
    symmetric = lambda n: n * (n + 1) // 2  # noqa: E731
    if arm == 'core8':
        return core * core + core + symmetric(core) + symmetric(core)
    if arm == 'mem8x4':
        return core * (core + memory) + core + memory + symmetric(core) + memory + symmetric(core)
    if arm == 'free12':
        total = core + memory
        return total * total + total + symmetric(total) + symmetric(core)
    if arm == 'ar4':
        return 4 * core * core + core + symmetric(core)
    if arm == 'sp':
        return 3 * core
    raise KeyError(arm)


def _assemble(initial_model, core_dim, memory_dim, coupling, Fz, B, decays, c, Qz, Qr, R, floor):
    total = core_dim + memory_dim
    F = np.zeros((total, total))
    F[:core_dim, :core_dim] = Fz
    F[:core_dim, core_dim:] = B
    F[core_dim:, :core_dim] = coupling
    F[core_dim:, core_dim:] = np.diag(np.asarray(decays, dtype=float))
    intercept = np.concatenate((np.asarray(c, dtype=float), np.zeros(memory_dim)))
    process = block_diag(floor_spd(Qz, floor), floor_spd(np.diag(np.asarray(Qr, dtype=float)), floor))
    return _conditional_lgssm(F, intercept, initial_model.H, process, floor_spd(R, floor))


def _constrained_augmented(x, base, spec):
    """EM for eight core states plus four constrained memory states."""
    core_dim = x.shape[1]
    memory_dim = MEMORY_DIM
    total = core_dim + memory_dim
    floor, em = spec['eigenvalue_floor'], spec['em']
    initial = base.model
    core_cov = initial.L[:core_dim] @ initial.L[:core_dim].T
    core_cov = 0.5 * (core_cov + core_cov.T)
    memory_cov = 0.05 * np.eye(memory_dim)
    measured = floor_spd(np.diag(0.1 * core_cov.diagonal()), floor)
    coupling = np.eye(core_dim)[:memory_dim]

    def assemble(Fz, B, decays, c, Qz, Qr, R):
        return _assemble(initial, core_dim, memory_dim, coupling, Fz, B, decays, c, Qz, Qr, R, floor)

    model = assemble(initial.F[:core_dim, :core_dim], initial.F[:core_dim, core_dim:],
                     np.diag(initial.F)[core_dim:].copy(), initial.c[:core_dim],
                     core_cov, np.diag(memory_cov), measured)
    filtered = kalman_filter(x, model)
    trace = [filtered.loglik]
    stop = 'iteration_cap'
    for _ in range(em['max_iterations']):
        smoothed, covariances, cross = rts_smoother(model, filtered)
        moments = em_moments(x, smoothed, covariances, cross)
        count = moments['T']
        means = moments['v0']
        gram = np.block([[moments['G00'], means[:, None]],
                         [means[None, :], np.array([[float(count)]])]])
        cross_gram = np.column_stack((moments['G10'], moments['v1']))
        coefficients = np.linalg.solve(gram, cross_gram.T).T
        Fz, B, c = coefficients[:core_dim, :core_dim], coefficients[:core_dim, core_dim:total], coefficients[:core_dim, total]
        decays = np.empty(memory_dim)
        for i in range(memory_dim):
            variance = moments['G00'][core_dim + i, core_dim + i]
            numerator = (moments['G10'][core_dim + i, core_dim + i]
                         - coupling[i] @ moments['G00'][:core_dim, core_dim + i])
            decays[i] = (numerator / variance
                         if variance > 1e-12 else float(np.diag(model.F)[core_dim + i]))
        transition = np.zeros((total, total))
        transition[:core_dim] = np.hstack((Fz, B))
        transition[core_dim:, :core_dim] = coupling
        transition[core_dim:, core_dim:] = np.diag(decays)
        if transition_radius(transition) > spec['radius_limit']:
            stop = 'unstable_proposal'
            break
        intercept = np.concatenate((c, np.zeros(memory_dim)))
        constrained = np.hstack((transition, intercept[:, None]))
        residual = (moments['G11'] - constrained @ cross_gram.T) / count
        process = block_diag(floor_spd(residual[:core_dim, :core_dim], floor),
                             floor_spd(np.diag(np.diag(residual)[core_dim:]), floor))
        difference = x - smoothed[:, :core_dim]
        measured = floor_spd((difference.T @ difference
                              + covariances[:, :core_dim, :core_dim].sum(axis=0)) / len(x), floor)
        candidate = _conditional_lgssm(transition, intercept, initial.H, process, measured)
        fitted = kalman_filter(x, candidate)
        step = (fitted.loglik - filtered.loglik) / max(1.0, abs(filtered.loglik))
        if step < 0:
            stop = 'likelihood_revert'
            break
        model, filtered = candidate, fitted
        trace.append(fitted.loglik)
        if step <= em['relative_loglik_tolerance']:
            stop = 'converged'
            break
    return Fit(_from_independent(model), {
        'stop': stop, 'fit_loglik_trace': trace, 'accepted_updates': len(trace) - 1,
        'auxiliary_dimension': memory_dim, 'memory_decay': np.diag(model.F)[core_dim:].tolist(),
        'constraint': 'fixed_gle_coupling_diagonal_decay_zero_intercept_block_diagonal_process'})


def fit_arms(x, cfg):
    spec, warmup = cfg['training'], cfg['warmup_frames']
    floor = spec['eigenvalue_floor']
    base = _gle(x, warmup, spec)
    em = {**spec['em'], 'ridge_relative': spec['ridge_relative']}
    params, m1_detail = nl2.fit_m1_protocol(x, em, floor)
    system = build_m1(params, floor)
    stationary = fit_sp(x, floor)
    result = {
        'core8': Fit(_from_independent(system), {**m1_detail,
                                                 'actual_fit_loglik': kalman_filter(x, system).loglik}),
        'mem8x4': _constrained_augmented(x, base, spec),
        'free12': _augmented(x, base, spec),
        'ar4': _var(x, 4, warmup, spec),
        'sp': Fit(_core_model(np.diag(stationary['phi']), (1 - stationary['phi']) * stationary['mu'],
                              np.diag(stationary['sigma2'])), {}),
    }
    for key, fit in result.items():
        model = fit.model
        if not all(np.isfinite(value).all() for value in (model.F, model.c, model.H, model.L, model.D)):
            raise ValueError(f'{key}: nonfinite model')
        radius = transition_radius(model.F)
        if radius > spec['radius_limit'] + 1e-12:
            raise ValueError(f'{key}: transition radius {radius:.9g} exceeds common guard')
        fit.detail.update(radius=radius, state_dimension=len(model.F),
                          transition_operator_norm=float(np.linalg.norm(model.F, 2)),
                          free_parameter_slots=free_parameter_slots(key, x.shape[1]))
    return {key: result[key] for key in ARMS}
