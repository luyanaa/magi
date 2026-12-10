"""NL4-A chart-space realizations with optional shared process/output innovations."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve

from . import nl2_analysis as nl2
from .nl1_models import floor_spd
from .nl2_statespace import (LGSSM, augmented_system, build_m1, em_moments, kalman_filter,
                             rts_smoother, stationary_mean_cov, transition_radius)
from .nl3_statespace import fit_sp

ARMS = ('ar1', 'ar2', 'ar4', 'gle', 'arma', 'm1', 'm3', 'augmented', 'sp', 'iid')


@dataclass(frozen=True)
class Model:
    """s_next = F s + c + L e; observed chart x = H s + D e, e ~ N(0,I)."""
    F: np.ndarray
    c: np.ndarray
    H: np.ndarray
    L: np.ndarray
    D: np.ndarray


@dataclass(frozen=True)
class Fit:
    model: Model
    detail: dict


def independent(F, c, H, process_factor, observation_factor=None):
    if observation_factor is None:
        return Model(F, c, H, process_factor, np.zeros((len(H), process_factor.shape[1])))
    l, r = process_factor.shape[1], observation_factor.shape[1]
    return Model(F, c, H, np.column_stack((process_factor, np.zeros((len(F), r)))),
                 np.column_stack((np.zeros((len(H), l)), observation_factor)))


def _from_independent(model):
    return independent(model.F, model.c, model.H, np.linalg.cholesky(model.QQ), np.linalg.cholesky(model.RR))


def filtered_next(model, x):
    """Predictive state at t+1 conditional on observed chart through t."""
    F, H, c = model.F, model.H, model.c
    Q, R, S = model.L @ model.L.T, model.D @ model.D.T, model.L @ model.D.T
    mean, cov = stationary_mean_cov(F, c, Q)
    means = np.empty((len(x), len(F)))
    covariances = np.empty((len(x), len(F), len(F)))
    for t, observation in enumerate(x):
        ph = cov @ H.T
        spread = H @ ph + R
        cross = F @ ph + S
        gain = cho_solve(cho_factor(spread, lower=True), cross.T).T
        mean = F @ mean + c + gain @ (observation - H @ mean)
        cov = F @ cov @ F.T + Q - gain @ cross.T
        cov = 0.5 * (cov + cov.T)
        means[t], covariances[t] = mean, cov
    return means, covariances


def simulate(model, frames, rng):
    mean, cov = stationary_mean_cov(model.F, model.c, model.L @ model.L.T)
    state = rng.multivariate_normal(mean, cov, check_valid='raise')
    shocks = rng.standard_normal((frames, model.L.shape[1]))
    result = np.empty((frames, len(model.H)))
    for i, shock in enumerate(shocks):
        result[i] = model.H @ state + model.D @ shock
        state = model.F @ state + model.c + model.L @ shock
    return result


def _ridge(features, targets, ridge):
    u = features - features.mean(axis=0)
    v = targets - targets.mean(axis=0)
    gram = u.T @ u / len(u)
    gram.flat[::len(gram)+1] += ridge
    return np.linalg.solve(gram, u.T @ v / len(u)).T


def _residuals(features, targets, coef, floor):
    delta = targets - features @ coef.T
    intercept = delta.mean(axis=0)
    delta -= intercept
    return intercept, floor_spd(delta.T @ delta / len(delta), floor)


def _companion(coefs):
    order, d, _ = coefs.shape
    F = np.zeros((order*d, order*d))
    F[:d] = np.concatenate(coefs, axis=1)
    if order > 1:
        F[d:, :-d] = np.eye((order-1)*d)
    return F


def _core_model(F, b, q, auxiliary_loading=None):
    d = len(b)
    r = len(F) - d
    loading = np.vstack((np.linalg.cholesky(q), np.zeros((r, d))))
    if auxiliary_loading is not None:
        loading = np.column_stack((loading, np.vstack((np.zeros((d, r)), auxiliary_loading))))
    H = np.column_stack((np.eye(d), np.zeros((d, r))))
    return independent(F, np.r_[b, np.zeros(r)], H, loading)


def _lags(x, order, start):
    return np.concatenate([x[start-j:len(x)-j] for j in range(1, order+1)], axis=1)


def _var(x, order, warmup, spec):
    d = x.shape[1]
    features, targets = _lags(x, order, warmup), x[warmup:]
    coef = _ridge(features, targets, spec['ridge_relative'])
    blocks = np.stack(np.split(coef, order, axis=1))
    radius = transition_radius(_companion(blocks))
    gain = min(1.0, spec['radius_limit'] / radius) if radius else 1.0
    if gain < 1.0:
        blocks *= (gain ** np.arange(1, order+1))[:, None, None]
    coef = np.concatenate(blocks, axis=1)
    b, q = _residuals(features, targets, coef, spec['eigenvalue_floor'])
    return Fit(_core_model(_companion(blocks), b, q), {'order': order, 'root_scale': gain})


def _gle(x, warmup, spec):
    d = x.shape[1]
    decay = np.asarray(spec['memory_decay'])
    C = np.eye(d)[:len(decay)]
    memory = np.zeros((len(x), len(decay)))
    for i in range(1, len(x)):
        memory[i] = decay * memory[i-1] + x[i-1, :len(decay)]
    features = np.column_stack((x[warmup-1:-1], memory[warmup-1:-1]))
    coef = _ridge(features, x[warmup:], spec['ridge_relative'])
    b, q = _residuals(features, x[warmup:], coef, spec['eigenvalue_floor'])
    F = np.vstack((coef, np.column_stack((C, np.diag(decay)))))
    return Fit(_core_model(F, b, q), {'fixed_decay': decay.tolist(), 'auxiliary_dimension': len(decay)})


def _cap(matrix, radius_limit):
    radius = transition_radius(matrix)
    gain = min(1.0, radius_limit / radius) if radius else 1.0
    return matrix * gain, gain


def _arma(x, initial_var, warmup, spec):
    order, d = initial_var.detail['order'], x.shape[1]
    preliminary = np.zeros_like(x)
    v = initial_var.model
    preliminary[order:] = x[order:] - _lags(x, order, order) @ v.F[:d].T - v.c[:d]
    features = np.column_stack((x[warmup-1:-1], preliminary[warmup-1:-1]))
    est = _ridge(features, x[warmup:], spec['ridge_relative'])
    A, scale_a = _cap(est[:, :d], spec['radius_limit'])
    B, scale_b = _cap(est[:, d:], spec['radius_limit'])
    b = (x[warmup:] - features[:, :d] @ A.T - features[:, d:] @ B.T).mean(axis=0)
    innovations = np.zeros_like(x)
    for i in range(1, len(x)):
        innovations[i] = x[i] - A @ x[i-1] - B @ innovations[i-1] - b
    r = floor_spd(innovations[warmup:].T @ innovations[warmup:] / (len(x)-warmup), spec['eigenvalue_floor'])
    chol = np.linalg.cholesky(r)
    # a_next = A a + b + (A+B)e ; x = a+e, with the same innovation e.
    return Fit(Model(A, b, np.eye(d), (A+B) @ chol, chol),
               {'ar_root_scale': scale_a, 'ma_root_scale': scale_b, 'ma_radius': transition_radius(B)})


def _conditional_lgssm(F, c, H, Q, R):
    mu, P = stationary_mean_cov(F, c, Q)
    return LGSSM(F, c, Q, H, R, mu, P)


def _augmented(x, base, spec):
    d = x.shape[1]
    ini = base.model
    floor = spec['eigenvalue_floor']
    q = ini.L[:d] @ ini.L[:d].T
    model = _conditional_lgssm(ini.F, ini.c, ini.H, block_diag(q, 0.05*np.eye(len(ini.F)-d)),
                               floor_spd(np.diag(0.1*q.diagonal()), floor))
    f = kalman_filter(x, model)
    trace = [f.loglik]
    em = spec['em']
    stop = 'iteration_cap'
    for _ in range(em['max_iterations']):
        sm, sc, cross = rts_smoother(model, f)
        moments = em_moments(x, sm, sc, cross)
        v, T = moments['v0'], moments['T']
        xgram = np.block([[moments['G00'], v[:, None]], [v[None], np.array([[float(T)]])]])
        xygram = np.column_stack((moments['G10'], moments['v1']))
        coef = np.linalg.solve(xgram, xygram.T).T
        F, c = coef[:, :-1], coef[:, -1]
        if transition_radius(F) > spec['radius_limit']:
            stop = 'unstable_proposal'
            break
        q = floor_spd((moments['G11'] - coef @ xygram.T) / T, floor)
        residual = x - sm[:, :d]
        r = floor_spd((residual.T @ residual + sc[:, :d, :d].sum(axis=0)) / len(x), floor)
        candidate = _conditional_lgssm(F, c, ini.H, q, r)
        filt = kalman_filter(x, candidate)
        step = (filt.loglik - f.loglik) / max(1.0, abs(f.loglik))
        if step < 0:
            stop = 'likelihood_revert'
            break
        model, f = candidate, filt
        trace.append(f.loglik)
        if step <= em['relative_loglik_tolerance']:
            stop = 'converged'
            break
    return Fit(_from_independent(model), {'stop': stop, 'fit_loglik_trace': trace,
                                         'accepted_updates': len(trace)-1, 'auxiliary_dimension': len(ini.F)-d})


def fit_arms(x, cfg):
    spec, w = cfg['training'], cfg['warmup_frames']
    floor = spec['eigenvalue_floor']
    result = {f'ar{i}': _var(x, i, w, spec) for i in (1, 2, 4)}
    result['gle'] = _gle(x, w, spec)
    result['arma'] = _arma(x, result['ar4'], w, spec)
    em = {**spec['em'], 'ridge_relative': spec['ridge_relative']}
    p1, m1_detail = nl2.fit_m1_protocol(x, em, floor)
    p2, _ = nl2.fit_m2_protocol(x, em, floor)
    sys1, sys2 = build_m1(p1, floor), augmented_system(p2, floor)
    ll1, ll2 = kalman_filter(x, sys1).loglik, kalman_filter(x, sys2).loglik
    p3, m3_detail = nl2.fit_m3_protocol(x, p1, p2, ll1, ll2, em, floor)
    sys3 = augmented_system(p3, floor)
    result['m1'] = Fit(_from_independent(sys1), {**m1_detail, 'actual_fit_loglik': ll1})
    result['m3'] = Fit(_from_independent(sys3), {**m3_detail, 'rho': float(p3['rho']),
                                               'actual_fit_loglik': kalman_filter(x, sys3).loglik})
    result['augmented'] = _augmented(x, result['gle'], spec)
    sp = fit_sp(x, floor)
    result['sp'] = Fit(_core_model(np.diag(sp['phi']), (1-sp['phi'])*sp['mu'], np.diag(sp['sigma2'])), {})
    xc = x - x.mean(axis=0)
    result['iid'] = Fit(_core_model(np.zeros((x.shape[1], x.shape[1])), x.mean(axis=0),
                                    floor_spd(xc.T @ xc / len(x), floor)), {})
    for key, fit in result.items():
        m = fit.model
        if not all(np.isfinite(v).all() for v in (m.F, m.c, m.H, m.L, m.D)):
            raise ValueError(f'{key}: nonfinite model')
        radius = transition_radius(m.F)
        if radius > spec['radius_limit'] + 1e-12:
            raise ValueError(f'{key}: transition radius {radius:.9g} exceeds common guard')
        fit.detail.update(radius=radius, state_dimension=len(m.F), transition_operator_norm=float(np.linalg.norm(m.F, 2)))
    return {key: result[key] for key in ARMS}


def synthetic_law(cfg, world):
    g, d = cfg['generator'], cfg['dimension']
    b = np.linspace(-0.02, 0.02, d)
    q = np.diag(np.linspace(0.06, 0.12, d))
    radii = g[{'explicit_ar2': 'ar2_radii', 'colored_measurement': 'colored_radii',
               'coupled_memory': 'coupled_radii'}[world]]
    core = block_diag(*(r*np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
                        for r, t in zip(radii, g['angles'], strict=True)))
    if world == 'explicit_ar2':
        return _core_model(_companion(np.stack((core, np.diag(g['ar2_lag2'])))), b, q)
    decay, aux = g['memory_decay'], len(g['memory_decay'])
    B = np.vstack((np.diag(g['memory_loading']), np.zeros((d-aux, aux))))
    C = np.eye(d)[:aux] if world == 'coupled_memory' else np.zeros((aux, d))
    F = np.block([[core, B], [C, np.diag(decay)]])
    law = _core_model(F, b, q, np.sqrt(0.025)*np.eye(aux))
    return independent(F, law.c, law.H, law.L, np.sqrt(0.02)*np.eye(d))
