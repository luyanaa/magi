"""Fit-only wide observation layer and the isolated NL4-B covariance correction."""
from __future__ import annotations

import numpy as np
from scipy.linalg import block_diag

from . import nl4_a_models as previous
from .nl1_models import floor_spd
from .nl2_statespace import em_moments, kalman_filter, rts_smoother, transition_radius
from .nl3_statespace import fit_sp
from .nl4_b_models import _assemble


def _memory_variances(next_moment, gram, cross_gram, rows, count):
    # Fixed nonzero coefficients invalidate W G = M on the constrained rows.
    cross = np.einsum('ij,ij->i', rows, cross_gram)
    square = np.einsum('ij,ij->i', rows @ gram, rows)
    return (next_moment - 2 * cross + square) / count, (next_moment - cross) / count


def _corrected_memory(x, gle, spec):
    initial = gle.model
    d = x.shape[1]
    k = len(initial.F) - d
    floor, em = spec['eigenvalue_floor'], spec['em']
    core_cov = initial.L[:d] @ initial.L[:d].T
    core_cov = (core_cov + core_cov.T) * 0.5
    measured = floor_spd(np.diag(0.1 * core_cov.diagonal()), floor)
    coupling = initial.F[d:, :d]
    model = _assemble(initial, d, k, coupling, initial.F[:d, :d], initial.F[:d, d:],
                      initial.F.diagonal()[d:], initial.c[:d], core_cov, np.full(k, 0.05), measured, floor)
    filtered = kalman_filter(x, model)
    trace = [filtered.loglik]
    first = None
    stop = 'iteration_cap'
    for _ in range(em['max_iterations']):
        means, covs, cross = rts_smoother(model, filtered)
        moments = em_moments(x, means, covs, cross)
        v, count = moments['v0'], moments['T']
        gram = np.block([[moments['G00'], v[:, None]], [v[None], np.array([[float(count)]])]])
        cross_gram = np.column_stack((moments['G10'], moments['v1']))
        coef = np.linalg.solve(gram, cross_gram.T).T
        i = np.arange(d, d + k)
        decay = (moments['G10'][i, i] - np.einsum('ij,ji->i', coupling, moments['G00'][:d, d:])) / gram[i, i]
        coef[d:, :d] = coupling
        coef[d:, d:d+k] = np.diag(decay)
        coef[d:, -1] = 0.0
        F, c = coef[:, :-1], coef[:, -1]
        auxiliary, old = _memory_variances(moments['G11'].diagonal()[d:], gram, cross_gram[d:], coef[d:], count)
        if first is None:
            first = {'legacy': old.tolist(), 'corrected': auxiliary.tolist()}
        if transition_radius(F) > spec['radius_limit']:
            stop = 'unstable_proposal'
            break
        q = floor_spd((moments['G11'][:d, :d] - coef[:d] @ cross_gram[:d].T) / count, floor)
        residual = x - means[:, :d]
        r = floor_spd((residual.T @ residual + covs[:, :d, :d].sum(axis=0)) / len(x), floor)
        candidate = previous._conditional_lgssm(F, c, initial.H, block_diag(q, np.diag(np.maximum(auxiliary, floor))), r)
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
    return previous.Fit(previous._from_independent(model), {
        'first_auxiliary_variance_proposal_before_floor': first,
        'fit_loglik_trace': trace, 'stop': stop, 'accepted_updates': len(trace) - 1,
        'memory_decay': model.F.diagonal()[d:].tolist()})


def fit_backbones(x, cfg):
    spec, warmup = cfg['training'], cfg['warmup_frames']
    gle = previous._gle(x, warmup, spec)
    sp = fit_sp(x, spec['eigenvalue_floor'])
    fits = {
        'free12': previous._augmented(x, gle, spec),
        'ar4': previous._var(x, 4, warmup, spec),
        'sp': previous.Fit(previous._core_model(np.diag(sp['phi']), (1 - sp['phi']) * sp['mu'], np.diag(sp['sigma2'])), {}),
        'mem8x4_corrected': _corrected_memory(x, gle, spec),
    }
    for name, fit in fits.items():
        m = fit.model
        if not all(np.isfinite(a).all() for a in (m.F, m.c, m.H, m.L, m.D)):
            raise ValueError(f'{name}: nonfinite fitted law')
        radius = transition_radius(m.F)
        if radius > spec['radius_limit'] + 1e-12:
            raise ValueError(f'{name}: transition radius {radius:.9g} exceeds the guard')
        fit.detail.update(radius=radius, state_dimension=len(m.F))
    return fits


def fit_wide_emission(x, core, ridge, floor):
    """Fit additional PC measurements without changing the core's marginal law."""
    d, m = core.H.shape
    present, extra = x[:, :d], x[:, d:]
    system = previous._conditional_lgssm(core.F, core.c, core.H, core.L @ core.L.T, core.D @ core.D.T)
    mean, cov, _ = rts_smoother(system, kalman_filter(present, system))
    posterior = cov.mean(axis=0)
    features = np.column_stack((mean, present))
    center = features.mean(axis=0)
    features -= center
    target_center = extra.mean(axis=0)
    target = extra - target_center
    gram = features.T @ features / len(features)
    gram[:m, :m] += posterior
    gram.flat[::len(gram) + 1] += ridge
    beta = np.linalg.solve(gram, features.T @ target / len(features))
    bias = target_center - center @ beta
    b, j = beta[:m].T, beta[m:].T
    residual = target - features @ beta
    noise = floor_spd(residual.T @ residual / len(features) + b @ posterior @ b.T, floor)
    extra_size = extra.shape[1]
    wide = previous.Model(
        core.F, core.c, np.vstack((core.H, b + j @ core.H)),
        np.pad(core.L, ((0, 0), (0, extra_size))),
        np.block([[core.D, np.zeros((d, extra_size))], [j @ core.D, np.linalg.cholesky(noise)]]))
    return wide, bias
