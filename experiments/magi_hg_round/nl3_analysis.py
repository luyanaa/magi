"""NL3 arm fitting orchestration and predictive evaluation.

Implements the sealed nl3 protocol: six arms (m0/m0h radius-rescaled, m1/m2/m3
bitwise-identical to NL2 EM, sp diagonal OU), causal one-step NLL with the NL2
cross-check, exact multi-step predictive evaluation, innovation calibration and
whitening statistics, and paired evaluation bootstrap.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .nl0_residual_diagnostics import DiagnosticError
from .nl2_statespace import (
    LGSSM, kalman_filter, build_m1, augmented_system,
    m0_frame_nll, m0h_frame_nll)
from .nl2_analysis import (
    fit_m1_protocol, fit_m2_protocol, fit_m3_protocol, acf, circular_block_indices)
from . import nl3_statespace as n3

ARMS = ('m0', 'm0h', 'm1', 'm2', 'm3', 'sp')
ARM_INDEX = {a: i for i, a in enumerate(ARMS)}
STATE_SPACE = ('m1', 'm2', 'm3')
EXACT_STATE = ('m0', 'm0h', 'sp')


@dataclass(frozen=True)
class ArmFit3:
    m0: dict
    m0h: dict
    m1: dict
    m2: dict
    m3: dict
    sp: dict
    em_meta: dict


def fit_all_arms(latent_fit: np.ndarray, proto: dict) -> ArmFit3:
    """Fit every arm on the fit phase.  m1/m2/m3 are bitwise identical to NL2:
    the same protocol functions on the same inputs with the same configuration."""
    emcfg = proto['estimation']['em']
    floor = emcfg['eigenvalue_floor']
    ridge = proto['chart']['ridge_relative']
    m0 = n3.fit_m0_nl3(latent_fit, ridge, floor)
    m0h = n3.fit_m0h_nl3(latent_fit, ridge, floor)
    sp = n3.fit_sp(latent_fit, floor)
    p1, meta1 = fit_m1_protocol(latent_fit, emcfg, floor)
    p2, meta2 = fit_m2_protocol(latent_fit, emcfg, floor)
    ll1 = kalman_filter(latent_fit, build_m1(p1, floor)).loglik
    ll2 = kalman_filter(latent_fit, augmented_system(p2, floor)).loglik
    p3, meta3 = fit_m3_protocol(latent_fit, p1, p2, ll1, ll2, emcfg, floor)
    meta = {'m1': meta1, 'm2': {**meta2, 'fit_loglik': ll2}, 'm3': {**meta3, 'fit_loglik': None},
            'm1_fit_loglik': ll1}
    meta['m3']['fit_loglik'] = kalman_filter(latent_fit, augmented_system(p3, floor)).loglik
    return ArmFit3(m0, m0h, p1, p2, p3, sp, meta)


def predictive_model(fit: ArmFit3, arm: str, floor: float) -> LGSSM | None:
    if arm == 'm1':
        return build_m1(fit.m1, floor)
    if arm == 'm2':
        return augmented_system(fit.m2, floor)
    if arm == 'm3':
        return augmented_system(fit.m3, floor)
    return None


def frame_nll(fit: ArmFit3, arm: str, x: np.ndarray, floor: float) -> np.ndarray:
    """Causal per-frame one-step predictive NLL aligned to origin t (predicting x_{t+1}).

    m0/sp: valid for t in [0, n-2].  m0h: valid for t in [1, n-2], index offset
    +1 as in NL2.  State-space arms filtered causally from the phase start.
    """
    if arm == 'm0':
        return m0_frame_nll(x, fit.m0)
    if arm == 'm0h':
        return m0h_frame_nll(x, fit.m0h)
    if arm == 'sp':
        return n3.sp_frame_nll(x, fit.sp)
    return kalman_filter(x, predictive_model(fit, arm, floor)).frame_nll


def phase_frame_nll(fit: ArmFit3, latent_phase: np.ndarray, floor: float) -> dict[str, np.ndarray]:
    return {arm: frame_nll(fit, arm, latent_phase, floor) for arm in ARMS}


def evaluate_margins(arm_nll: dict[str, np.ndarray], origins_rel: np.ndarray, d: int) -> dict:
    """Common-frame NLL per arm on one heldout phase (NL2 rule, extended to sp).

    margins positive = first arm better, in nats per dimension.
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
    """Shifted common frame set bitwise identical to NL2: origin start +1, end unchanged."""
    a, b = proto['information'][f'{phase}_prediction_origins']
    phase_start = proto['information'][f'{phase}_frames'][0]
    return np.arange(a + 1, b) - phase_start


def multistep_origins_rel(proto: dict) -> np.ndarray:
    """Common multi-step origin set [5160, 7543] relative to the score phase start."""
    score_start = proto['information']['score_frames'][0]
    return np.arange(5160, 7544) - score_start


# ---------------------------------------------------------------------------
# Exact multi-step predictive evaluation


def multistep_evaluate(fit: ArmFit3, latent_score: np.ndarray, origins_rel: np.ndarray,
                       horizons: list[int], floor: float) -> dict:
    """Exact h-step predictive NLL and RMSE per arm, per origin loops.

    State-space arms propagate the filter posterior open-loop; exact-state arms
    propagate their deterministic recursions.  NLL in nats per dimension; RMSE
    is the per-dimension root mean squared error of the predictive mean.
    """
    d = latent_score.shape[1]
    models = {arm: predictive_model(fit, arm, floor) for arm in STATE_SPACE}
    filts = {arm: kalman_filter(latent_score, models[arm]) for arm in STATE_SPACE}
    out = {}
    for arm in ARMS:
        nll_rows = {h: np.empty(len(origins_rel)) for h in horizons}
        mse_rows = {h: np.empty(len(origins_rel)) for h in horizons}
        for i, t in enumerate(origins_rel):
            for h in horizons:
                target = latent_score[t + h]
                if arm == 'm0':
                    mu, P = n3.multistep_m0(latent_score[t], fit.m0, h)
                elif arm == 'm0h':
                    mu, P = n3.multistep_m0h(latent_score[t], latent_score[t - 1], fit.m0h, h)
                elif arm == 'sp':
                    mu, P = n3.multistep_sp(latent_score[t], fit.sp, h)
                else:
                    mu, P = n3.multistep_state_space(filts[arm].filt_mean[t], filts[arm].filt_cov[t],
                                                     models[arm], h)
                nll_rows[h][i] = n3.multistep_nll(target, mu, P)
                diff = target - mu
                mse_rows[h][i] = float(diff @ diff) / d
        out[arm] = {
            'nll_per_dim_mean': {str(h): float(nll_rows[h].mean() / d) for h in horizons},
            'rmse_mean': {str(h): float(np.sqrt(mse_rows[h]).mean()) for h in horizons},
            'per_origin_nll': {str(h): nll_rows[h].copy(order='C') for h in horizons},
            'per_origin_sqerr': {str(h): mse_rows[h].copy(order='C') for h in horizons},
        }
    # paired margins in nats/dim, positive = first arm better
    margins = {}
    for h in horizons:
        row = {}
        for a in ARMS:
            for b in ARMS:
                if a != b:
                    row[f'{a}_over_{b}'] = float((out[b]['per_origin_nll'][str(h)] - out[a]['per_origin_nll'][str(h)]).mean() / d)
        margins[str(h)] = row
    return {'arms': out, 'margins': margins, 'origins_count': len(origins_rel)}


# ---------------------------------------------------------------------------
# Innovation calibration and whitening


def innovation_stats(fit: ArmFit3, latent_score: np.ndarray, floor: float) -> dict:
    """Per-arm innovation NIS and whitening statistics on the score phase.

    State-space arms: exact Kalman innovations.  Exact-state arms: one-step
    residuals whitened by their static covariance.  NIS is the raw squared
    Mahalanobis innovation in the 8-dimensional x-space.
    """
    d = latent_score.shape[1]
    out = {}
    # normalized chi2_8 central 90% band [2.732642634, 15.50731306] / 8, frozen in the protocol
    band_lo, band_hi = 0.3415795991874577, 1.9384141319831816
    for arm in ARMS:
        if arm in STATE_SPACE:
            moments = n3.innovation_moments(latent_score, predictive_model(fit, arm, floor))
            nis = moments['nis']
            whitened = moments['whitened']
        else:
            # residuals aligned to frame_nll[t]: predict x_{t+1} from the exact state
            if arm == 'm0':
                A, b, Q = fit.m0['A'], fit.m0['b'], fit.m0['Q']
                resid = np.empty((len(latent_score) - 1, d))
                for t in range(len(latent_score) - 1):
                    resid[t] = latent_score[t + 1] - A @ latent_score[t] - b
            elif arm == 'm0h':
                A1, A2, b, Q = fit.m0h['A1'], fit.m0h['A2'], fit.m0h['b'], fit.m0h['Q']
                resid = np.empty((len(latent_score) - 2, d))
                for t in range(len(latent_score) - 2):
                    resid[t] = latent_score[t + 2] - A1 @ latent_score[t + 1] - A2 @ latent_score[t] - b
            else:
                mu, phi, sigma2 = fit.sp['mu'], fit.sp['phi'], fit.sp['sigma2']
                resid = np.empty((len(latent_score) - 1, d))
                for t in range(len(latent_score) - 1):
                    resid[t] = latent_score[t + 1] - mu - phi * (latent_score[t] - mu)
                Q = np.diag(sigma2)
            eig, vec = np.linalg.eigh(Q)
            W = (vec / np.sqrt(eig)) @ vec.T
            Sinv = (vec / eig) @ vec.T
            nis = np.empty(len(resid))
            whitened = np.empty_like(resid)
            for t in range(len(resid)):
                nis[t] = float(resid[t] @ Sinv @ resid[t])
                whitened[t] = W @ resid[t]
        a1 = acf(whitened, 1)[0]
        nis_norm = nis / d
        out[arm] = {
            'nis_mean': float(nis_norm.mean()),
            'nis_coverage90': float(np.mean((nis_norm >= band_lo) & (nis_norm <= band_hi))),
            'innovation_lag1_mean_abs': float(np.abs(a1).mean()),
            'innovation_lag1_per_dim': a1.copy(order='C'),
            'nis_per_frame': nis_norm.copy(order='C'),
        }
    return out


# ---------------------------------------------------------------------------
# Paired evaluation bootstrap


def evaluation_bootstrap_series(series: dict[str, np.ndarray], margins_of: list[tuple[str, str]],
                                block: int, n_boot: int, seed: np.random.SeedSequence,
                                normalize: float) -> dict:
    """Paired circular block bootstrap of margins over any per-unit series.

    series[arm] aligned per unit (frame, origin or window); positive margin =
    first arm better, normalized by the given scalar (dimension or 1).
    """
    n = len(series[margins_of[0][0]])
    rng = np.random.default_rng(seed)
    boot = {f'{a}_over_{b}': np.empty(n_boot) for a, b in margins_of}
    for rep in range(n_boot):
        idx = circular_block_indices(n, block, rng)
        for a, b in margins_of:
            boot[f'{a}_over_{b}'][rep] = (series[b][idx] - series[a][idx]).mean() / normalize
    out = {}
    for key, vals in boot.items():
        out[key] = {'percentile_2_5': float(np.percentile(vals, 2.5)),
                    'percentile_50': float(np.percentile(vals, 50)),
                    'percentile_97_5': float(np.percentile(vals, 97.5))}
    return out


def ratio_bootstrap_series(numer: np.ndarray, denom: np.ndarray, block: int, n_boot: int,
                           rng: np.random.Generator) -> dict:
    """Paired bootstrap of the ratio mean(numer)/mean(denom) over aligned units."""
    n = len(numer)
    vals = np.empty(n_boot)
    for rep in range(n_boot):
        idx = circular_block_indices(n, block, rng)
        vals[rep] = numer[idx].mean() / denom[idx].mean()
    return {'percentile_2_5': float(np.percentile(vals, 2.5)),
            'percentile_50': float(np.percentile(vals, 50)),
            'percentile_97_5': float(np.percentile(vals, 97.5))}
