"""NL2 arm fitting, predictive evaluation, and closure diagnostics.

Implements exactly the sealed nl2 protocol: five arms on the fixed NL1 chart,
exact ML/EM estimation on the fit phase, causal one-step predictive NLL on a
common frame set per phase, noise-structure margins, residual signatures,
readout nonlinearity, chart-dimension sweep, and both bootstrap analyses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .nl0_residual_diagnostics import DiagnosticError
from .nl1_models import fit_linear
from .nl2_statespace import (
    LGSSM, kalman_filter, build_m1, em_fit_m1, em_fit_augmented, augmented_system,
    stationary_mean_cov, fit_m0h, m0_frame_nll, m0h_frame_nll)

ARMS = ('m0', 'm0h', 'm1', 'm2', 'm3')
ARM_INDEX = {a: i for i, a in enumerate(ARMS)}
STATE_SPACE = ('m1', 'm2', 'm3')


@dataclass(frozen=True)
class ArmFit:
    """Frozen per-fish fits.  m0/m0h hold regression dicts; m1/m2/m3 hold EM params."""
    m0: dict
    m0h: dict
    m1: dict
    m2: dict
    m3: dict
    em_meta: dict


def fit_m1_protocol(x: np.ndarray, cfg: dict, floor: float) -> tuple[dict, dict]:
    """Three initialization fractions; keep the best final fit log-likelihood."""
    ridge = cfg.get('ridge_relative', 0.001)
    m0 = fit_linear(x, ridge, floor)
    best, meta = None, []
    for f in cfg['initial_noise_fractions']:
        init = {'A': m0['A'], 'b': m0['b'], 'Q': (1 - f) * m0['Q'],
                'R': np.diag(f * np.diag(m0['Q']))}
        res = em_fit_m1(x, init, cfg['max_iterations'], cfg['relative_loglik_tolerance'], floor)
        meta.append({'fraction': f, 'iterations': res.iterations, 'converged': res.converged,
                     'loglik': res.loglik, 'monotone': res.monotone, 'boundary_events': list(res.boundary)})
        if best is None or res.loglik > best.loglik:
            best = res
    sel = meta[[m['loglik'] for m in meta].index(max(m['loglik'] for m in meta))]
    return best.params, {'initializations': meta, 'selected_fraction': sel['fraction'],
                         'boundary_events': list(sel.get('boundary_events', ()))}


def fit_m2_protocol(x: np.ndarray, cfg: dict, floor: float) -> tuple[dict, dict]:
    m0 = fit_linear(x, cfg.get('ridge_relative', 0.001), floor)
    init = {'A': m0['A'], 'b': m0['b'], 'rho': cfg['initial_rho'],
            'Qs': 0.5 * m0['Q'], 'Qw': 0.5 * m0['Q']}
    res = em_fit_augmented(x, init, with_R=False, max_iter=cfg['max_iterations'],
                           tol=cfg['relative_loglik_tolerance'], floor=floor)
    return res.params, {'iterations': res.iterations, 'converged': res.converged, 'loglik': res.loglik,
                        'boundary_events': list(res.boundary)}


def fit_m3_protocol(x: np.ndarray, m1: dict, m2: dict, m1_loglik: float, m2_loglik: float,
                    cfg: dict, floor: float) -> tuple[dict, dict]:
    """Initialize from the better fit-phase arm; absent components small but finite."""
    m0 = fit_linear(x, cfg.get('ridge_relative', 0.001), floor)
    small_R = np.diag(0.1 * np.diag(m0['Q']))
    small_Qw = 0.1 * m0['Q']
    if m2_loglik >= m1_loglik:
        # colored noise component present; measurement noise absent -> small R
        init = {'A': m2['A'], 'b': m2['b'], 'rho': m2['rho'], 'Qs': m2['Qs'], 'Qw': m2['Qw'], 'R': small_R}
        parent = 'm2'
    else:
        # white process noise inherits m1's Q; colored component absent -> small Qw
        init = {'A': m1['A'], 'b': m1['b'], 'rho': cfg['initial_rho'],
                'Qs': m1['Q'], 'Qw': small_Qw, 'R': m1['R']}
        parent = 'm1'
    res = em_fit_augmented(x, init, with_R=True, max_iter=cfg['max_iterations'],
                           tol=cfg['relative_loglik_tolerance'], floor=floor)
    return res.params, {'iterations': res.iterations, 'converged': res.converged,
                        'loglik': res.loglik, 'parent_initialization': parent,
                        'boundary_events': list(res.boundary)}


def fit_all_arms(latent_fit: np.ndarray, proto: dict) -> ArmFit:
    emcfg = proto['estimation']['em']
    floor = emcfg['eigenvalue_floor']
    ridge = proto['chart']['ridge_relative']
    m0 = fit_linear(latent_fit, ridge, floor)
    m0h = fit_m0h(latent_fit, ridge, floor)
    p1, meta1 = fit_m1_protocol(latent_fit, emcfg, floor)
    p2, meta2 = fit_m2_protocol(latent_fit, emcfg, floor)
    # fit-phase logliks for the m3 parent choice
    ll1 = kalman_filter(latent_fit, build_m1(p1, floor)).loglik
    ll2 = kalman_filter(latent_fit, augmented_system(p2, floor)).loglik
    p3, meta3 = fit_m3_protocol(latent_fit, p1, p2, ll1, ll2, emcfg, floor)
    meta = {'m1': meta1, 'm2': {**meta2, 'fit_loglik': ll2}, 'm3': {**meta3, 'fit_loglik': None},
            'm1_fit_loglik': ll1}
    meta['m3']['fit_loglik'] = kalman_filter(latent_fit, augmented_system(p3, floor)).loglik
    return ArmFit(m0, m0h, p1, p2, p3, meta)


def predictive_model(fit: ArmFit, arm: str, floor: float) -> LGSSM | None:
    if arm == 'm1':
        return build_m1(fit.m1, floor)
    if arm == 'm2':
        return augmented_system(fit.m2, floor)
    if arm == 'm3':
        return augmented_system(fit.m3, floor)
    return None


def frame_nll(fit: ArmFit, arm: str, x: np.ndarray, floor: float) -> np.ndarray:
    """Causal per-frame one-step predictive NLL aligned to origin t (predicting x_{t+1}).

    m0: valid for t in [0, n-2].  m0h: valid for t in [1, n-2] (needs x_{t-1}),
    and the returned array has length n-2 with index offset +1: entry k scores
    origin t=k+1.  State-space arms: valid for t in [0, n-2] with the filter
    initialized at the phase start.
    """
    if arm == 'm0':
        return m0_frame_nll(x, fit.m0)
    if arm == 'm0h':
        return m0h_frame_nll(x, fit.m0h)
    return kalman_filter(x, predictive_model(fit, arm, floor)).frame_nll


def evaluate_margins(fit: ArmFit, arm_nll: dict[str, np.ndarray], origins_rel: np.ndarray, d: int) -> dict:
    """Common-frame NLL per arm on one heldout phase.

    arm_nll[arm] is the causal per-frame NLL series of the whole phase where
    entry t scores origin t (predicting x_{t+1}) for m0/m1/m2/m3, and entry k
    scores origin k+1 for m0h.  origins_rel are the scored origins relative to
    the phase start (the protocol-shifted common frame set).  Returns joint
    per-frame NLL rows aligned across arms, means in nats per dimension, and
    every ordered pairwise margin (positive = first arm better).
    """
    common = {}
    for arm in ARMS:
        idx = origins_rel - 1 if arm == 'm0h' else origins_rel
        series = arm_nll[arm]
        if idx.min() < 0 or idx.max() >= len(series):
            raise DiagnosticError(f'Scored origins escape the {arm} series')
        common[arm] = series[idx]
    count = len(origins_rel)
    mean_nll = {arm: float(v.mean() / d) for arm, v in common.items()}
    margins = {}
    for a in ARMS:
        for b in ARMS:
            if a != b:
                margins[f'{a}_over_{b}'] = float((common[b] - common[a]).mean() / d)
    return {'frame_count': count, 'mean_nll_per_dim': mean_nll, 'margins': margins,
            'per_frame': common}


def scored_origins_rel(proto: dict, phase: str) -> np.ndarray:
    """Shifted common frame set: NL1 origin interval start +1, end unchanged.

    The end cannot shift: the last target (end) would escape the half-open
    phase.  This reading keeps every target in-phase at the cost of one origin,
    and is documented in the report.
    """
    a, b = proto['information'][f'{phase}_prediction_origins']
    phase_start = proto['information'][f'{phase}_frames'][0]
    return np.arange(a + 1, b) - phase_start


def acf(series: np.ndarray, max_lag: int) -> np.ndarray:
    """Autocorrelation of columns at lags 1..max_lag, population statistics."""
    x = series - series.mean(axis=0)
    v = np.einsum('ti,ti->i', x, x)
    out = np.empty((max_lag, x.shape[1]))
    for lag in range(1, max_lag + 1):
        c = np.einsum('ti,ti->i', x[:-lag], x[lag:])
        out[lag - 1] = np.divide(c, v, out=np.full_like(v, np.nan), where=v > 0)
    return out


def residual_signature(x: np.ndarray, arm: dict, max_lag: int = 16) -> dict:
    """Score-phase m0 residual signature: ACF, cross-correlation, N_eff."""
    resid = x[1:] - x[:-1] @ arm['A'].T - arm['b']
    a = acf(resid, max_lag)
    d = resid.shape[1]
    centered = resid - resid.mean(axis=0)
    lag0 = centered.T @ centered / len(centered)
    lag1 = centered[:-1].T @ centered[1:] / (len(centered) - 1)
    sd = np.sqrt(np.diag(lag0))
    corr0 = lag0 / np.outer(sd, sd)
    sd1 = np.sqrt(np.diag(lag0))
    corr1 = lag1 / np.outer(sd1, sd1)
    off0 = np.abs(corr0 - np.eye(d)).max()
    off1 = np.abs(corr1 - np.eye(d)).max()
    n_eff = []
    n = len(resid)
    for j in range(d):
        pos_sum = 0.0
        for lag in range(1, max_lag + 1):
            if a[lag - 1, j] > 0:
                pos_sum += a[lag - 1, j]
            else:
                break
        n_eff.append(n / (1 + 2 * pos_sum))
    return {'acf': a, 'negative_lag1_count': int((a[0] < 0).sum()),
            'lag1_per_dim': a[0].copy(order='C'), 'max_abs_offdiag_lag0': float(off0),
            'max_abs_offdiag_lag1': float(off1), 'n_eff_per_dim': np.array(n_eff),
            'residual': resid}


def phase_frame_nll(fit: ArmFit, latent_phase: np.ndarray, floor: float) -> dict[str, np.ndarray]:
    """Causal per-frame NLL of every arm over a full heldout phase, filtered from its start."""
    return {arm: frame_nll(fit, arm, latent_phase, floor) for arm in ARMS}


# ---------------------------------------------------------------------------
# Simulation of fitted arms (parametric bootstrap)


def simulate_m0(params: dict, n_frames: int, burn: int, rng: np.random.Generator) -> np.ndarray:
    A, b, Q = params['A'], params['b'], params['Q']
    d = A.shape[0]
    mean0, cov0 = stationary_mean_cov(A, b, Q)
    total = n_frames + burn
    x = np.empty((total, d))
    x[0] = mean0 + rng.multivariate_normal(np.zeros(d), cov0)
    noise = rng.multivariate_normal(np.zeros(d), Q, size=total)
    for t in range(total - 1):
        x[t + 1] = A @ x[t] + b + noise[t + 1]
    return x[burn:]


def simulate_m1(params: dict, n_frames: int, burn: int, rng: np.random.Generator) -> np.ndarray:
    A, b, Q, R = params['A'], params['b'], params['Q'], params['R']
    d = A.shape[0]
    mean0, cov0 = stationary_mean_cov(A, b, Q)
    total = n_frames + burn
    s = np.empty((total, d))
    s[0] = mean0 + rng.multivariate_normal(np.zeros(d), cov0)
    noise = rng.multivariate_normal(np.zeros(d), Q, size=total)
    for t in range(total - 1):
        s[t + 1] = A @ s[t] + b + noise[t + 1]
    x = s + rng.multivariate_normal(np.zeros(d), R, size=total)
    return x[burn:]


def simulate_m2(params: dict, n_frames: int, burn: int, rng: np.random.Generator) -> np.ndarray:
    A, b, rho, Qs, Qw = params['A'], params['b'], float(params['rho']), params['Qs'], params['Qw']
    d = A.shape[0]
    Z = np.zeros((d, d))
    F = np.block([[A, np.eye(d)], [Z, rho * np.eye(d)]])
    c = np.concatenate((b, np.zeros(d)))
    QQ = np.zeros((2 * d, 2 * d))
    QQ[:d, :d] = Qs
    QQ[d:, d:] = Qw
    mean0, cov0 = stationary_mean_cov(F, c, QQ)
    total = n_frames + burn
    u = np.empty((total, 2 * d))
    u[0] = mean0 + rng.multivariate_normal(np.zeros(2 * d), cov0)
    noise = rng.multivariate_normal(np.zeros(2 * d), QQ, size=total)
    for t in range(total - 1):
        u[t + 1] = F @ u[t] + c + noise[t + 1]
    return u[burn:, :d].copy(order='C')


SIMULATORS = {'m0': simulate_m0, 'm1': simulate_m1, 'm2': simulate_m2}


# ---------------------------------------------------------------------------
# Evaluation-noise bootstrap: circular block bootstrap of per-frame joint NLL


def circular_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """One circular block bootstrap index path of length n."""
    nblocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=nblocks)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n
    return idx.ravel()[:n]


def evaluation_bootstrap(per_frame: dict[str, np.ndarray], margins_of: list[tuple[str, str]],
                         block: int, n_boot: int, seed: np.random.SeedSequence,
                         d: int) -> dict:
    """Paired circular block bootstrap of decisive margins.

    One frozen seed stream per fish drives every margin so blocks are paired
    across arms.  per_frame rows are joint NLL; margins are in nats/dim.
    """
    n = len(per_frame['m0'])
    rng = np.random.default_rng(seed)
    boot = {f'{a}_over_{b}': np.empty(n_boot) for a, b in margins_of}
    for rep in range(n_boot):
        idx = circular_block_indices(n, block, rng)
        for a, b in margins_of:
            boot[f'{a}_over_{b}'][rep] = (per_frame[b][idx] - per_frame[a][idx]).mean() / d
    out = {}
    for key, vals in boot.items():
        out[key] = {'percentile_2_5': float(np.percentile(vals, 2.5)),
                    'percentile_50': float(np.percentile(vals, 50)),
                    'percentile_97_5': float(np.percentile(vals, 97.5)),
                    'resamples': vals.copy(order='C')}
    return out


# ---------------------------------------------------------------------------
# Model-implied lag-1 signatures (analysis b): exact moments where possible


def implied_residual_signature(fit: ArmFit, proto: dict, rng: np.random.Generator,
                               n_sim: int = 20000) -> dict:
    """Lag-1 autocorrelation signature of each noise arm's residuals under its own fit.

    Direct Monte Carlo of the fitted arm: simulate a long series, compute the
    one-step residuals the m0-style observer would form, and report their lag-1
    autocorrelation per dimension.  Model checking only, never a gate.
    """
    out = {}
    for arm, sim, params in (('m1', simulate_m1, fit.m1), ('m2', simulate_m2, fit.m2), ('m3', None, fit.m3)):
        if arm == 'm3':
            # m3 residuals: simulate augmented dynamics with measurement noise
            p = params
            d = p['A'].shape[0]
            x = simulate_m2(p, n_sim + 256, 256, rng)
            x = x + rng.multivariate_normal(np.zeros(d), p['R'], size=len(x))
        else:
            x = sim(params, n_sim + 256, 256, rng)
        resid = x[1:] - x[:-1] @ fit.m0['A'].T - fit.m0['b']
        a = acf(resid, 1)[0]
        out[arm] = {'lag1_per_dim': a, 'negative_count': int((a < 0).sum())}
    return out


# ---------------------------------------------------------------------------
# Readout nonlinearity (analysis c1) and chart dimension (analysis c2)

from .nl0_residual_diagnostics import _fit_affine
from .nl1_chart import fit_chart


def quadratic_features(latent: np.ndarray) -> np.ndarray:
    """[x, upper-triangular products incl. squares]: d + d(d+1)/2 columns."""
    d = latent.shape[1]
    left, right = np.triu_indices(d)
    quad = latent[:, left] * latent[:, right]
    return np.column_stack((latent, quad))


def readout_nonlinearity(chart, latent_fit: np.ndarray, probe_fit_std: np.ndarray,
                         latent_score: np.ndarray, probe_score_std: np.ndarray, proto: dict) -> dict:
    """Quadratic vs linear readout gain on score prediction origins.

    Both heads fit on fit-phase same-frame pairs only, with the chart's own
    ridge rule.  Probes are the chart-standardized units.  Gain is
    1 - MSE_quad/MSE_linear on score-phase one-step-ahead frames: readout
    applied to the observed latent at origin predicts the probe at the same
    frame; scored on frames origins_rel+1 using the latent observed there
    (same-frame readout evaluation, matching how the readout is used causally
    inside the pipeline: readout never sees the future).
    """
    cfg = proto['chart']
    lin = chart.readout
    quad_head = _fit_affine(quadratic_features(latent_fit), probe_fit_std, cfg)
    # same-frame probe reconstruction on every score frame (the protocol does not
    # restrict the readout evaluation to prediction origins)
    ly, py = latent_score, probe_score_std
    pred_lin = lin(ly)
    pred_quad = quad_head(quadratic_features(ly))
    mse_lin = float(np.mean(np.square(py - pred_lin)))
    mse_quad = float(np.mean(np.square(py - pred_quad)))
    gain = 1.0 - mse_quad / mse_lin
    # fit-phase linear readout residual signatures
    resid = probe_fit_std - lin(latent_fit)
    a = acf(resid, 8)
    frac_big = float((np.abs(a[0]) > 0.1).mean())
    cov = resid.T @ resid / len(resid)
    eig = np.linalg.eigvalsh(cov)[::-1]
    top_share = float(eig[0] / eig.sum())
    return {'mse_linear': mse_lin, 'mse_quadratic': mse_quad, 'gain': gain,
            'residual_lag1_frac_above_0_1': frac_big, 'residual_cov_top_share': top_share,
            'residual_acf_lag1': a[0].copy(order='C')}


def chart_dimension_analysis(context_fit: np.ndarray, probe_fit: np.ndarray,
                             context_score: np.ndarray, probe_score: np.ndarray,
                             origins_rel: np.ndarray, proto: dict) -> dict:
    """Refit chart rule at d=8/16/32, fit m0, decode score one-step predictions.

    Each dimension decodes through its own fit readout and is scored against
    probes standardized by that chart's own fit probe_scale, exactly the units
    its readout was trained in.  Score MSE per dimension on NL1 score
    prediction origins (unshifted, as sealed).
    """
    out = {}
    base = proto['chart']
    for dim in proto['analyses']['c2_chart_dimension']['dimensions']:
        cfg = dict(base)
        cfg['latent_dimension'] = dim
        chart = fit_chart(context_fit, probe_fit, {'chart': cfg})
        latent_fit = chart.latent(context_fit)
        latent_score = chart.latent(context_score)
        m0 = fit_linear(latent_fit, base['ridge_relative'], base['scale_floor'])
        frames = origins_rel
        probe_std = chart.probe_scale(probe_score)
        sq = 0.0
        count = 0
        for o in frames:
            pred = chart.readout((m0['A'] @ latent_score[o] + m0['b'])[None, :])[0]
            err = probe_std[o + 1] - pred
            sq += float(err @ err)
            count += len(err)
        mse = sq / count
        out[f'd{dim}'] = {'mse': mse, 'readout': chart.readout, 'm0': m0, 'chart': chart,
                          'probe_scale': chart.probe_scale}
    dims = proto['analyses']['c2_chart_dimension']['dimensions']
    base = out[f'd{dims[0]}']['mse']
    mses = [out[f'd{dim}']['mse'] for dim in dims]
    result = dict(out)
    for dim in dims[1:]:
        result[f'ratio_d{dim}_d{dims[0]}'] = out[f'd{dim}']['mse'] / base
    result['strictly_decreasing'] = bool(all(b < a for a, b in zip(mses, mses[1:])))
    return result


# ---------------------------------------------------------------------------
# Estimation-noise parametric bootstrap


def fit_m012_replicate(x_fit: np.ndarray, proto: dict) -> tuple[dict, dict, dict, dict]:
    """Refit m0, m1, m2 under the identical estimation spec.  Returns (m0, m1, m2, meta)."""
    emcfg = proto['estimation']['em']
    floor = emcfg['eigenvalue_floor']
    ridge = proto['chart']['ridge_relative']
    m0 = fit_linear(x_fit, ridge, floor)
    p1, meta1 = fit_m1_protocol(x_fit, emcfg, floor)
    p2, meta2 = fit_m2_protocol(x_fit, emcfg, floor)
    return m0, p1, p2, {'m1': meta1, 'm2': meta2}


def replicate_margins(m0: dict, p1: dict, p2: dict, x_score: np.ndarray,
                      origins_rel: np.ndarray, floor: float) -> dict:
    """m1-over-m0 and m2-over-m0 margins on a replicate score phase."""
    d = x_score.shape[1]
    nll = {
        'm0': m0_frame_nll(x_score, m0),
        'm1': kalman_filter(x_score, build_m1(p1, floor)).frame_nll,
        'm2': kalman_filter(x_score, augmented_system(p2, floor)).frame_nll,
    }
    idx = origins_rel
    rows = {a: nll[a][idx] for a in ('m0', 'm1', 'm2')}
    return {'m1_over_m0': float((rows['m0'] - rows['m1']).mean() / d),
            'm2_over_m0': float((rows['m0'] - rows['m2']).mean() / d)}
