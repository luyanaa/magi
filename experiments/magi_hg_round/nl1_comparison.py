"""Orchestrate the sealed NL1 mechanism comparison for one fish.

Phase discipline: fit artifacts are built from fit frames only; calibration context
is used solely for predeclared K selection; all score-phase filtering, prediction
means, rollout ensembles and prefix audits are frozen before any probe release.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import nl1_generation as gen
from . import nl1_models as M
from .nl0_residual_diagnostics import DiagnosticError
from .nl1_chart import NL1Chart, decode_rollout, fit_chart


def estimation_cfg(proto: dict) -> dict:
    em = proto['estimation']['switching_em']
    return {
        'covariance_eigenvalue_floor': em['covariance_eigenvalue_floor'],
        'regime_covariance_shrinkage_to_linear': em['regime_covariance_shrinkage_to_linear'],
        'regression_ridge': em['regression_ridge'],
        'initial_transition_pseudocount': em['initial_transition_pseudocount'],
        'max_iterations': em['max_iterations'],
        'relative_loglik_tolerance': em['relative_loglik_tolerance'],
        'mean_offset_ridge': em['mean_offset_ridge'],
        'recurrent_transition_l2': em['recurrent_transition_l2'],
    }


LINEAR_RIDGE = 0.001
NONLINEAR_RIDGE = 0.001
QFLOOR = 1e-6
SUPPORT_MIN = 64.0


@dataclass
class FishFit:
    chart: NL1Chart
    linear: dict
    linear_model: M.ArmParameters
    candidates: dict  # arm -> {K: ArmParameters} for switching arms
    smooth: M.ArmParameters
    fit_failures: dict  # arm/K label -> error string


def fit_all(context_fit: np.ndarray, probe_fit: np.ndarray, proto: dict) -> FishFit:
    chart = fit_chart(context_fit, probe_fit, proto)
    x = chart.latent(context_fit)
    linear = M.fit_linear(x, LINEAR_RIDGE, QFLOOR)
    linear_model = M.make_linear_model(linear, QFLOOR)
    cfg = estimation_cfg(proto)
    grid = proto['models']['switch_mean']['regime_grid']
    candidates: dict[str, dict[int, M.ArmParameters]] = {a: {} for a in ('switch_mean', 'switch_cov', 'slds', 'rslds')}
    failures: dict[str, str] = {}
    for arm in ('switch_mean', 'switch_cov', 'slds'):
        for K in grid:
            label = f'{arm}/K{K}'
            try:
                candidates[arm][K] = M.fit_switching(arm, x, K, linear, cfg)
            except (DiagnosticError, np.linalg.LinAlgError) as exc:
                failures[label] = str(exc)
    for K in grid:
        label = f'rslds/K{K}'
        if K not in candidates['slds']:
            failures[label] = 'matched slds fit unavailable'
            continue
        try:
            candidates['rslds'][K] = M.fit_rslds(x, candidates['slds'][K], cfg)
        except (DiagnosticError, np.linalg.LinAlgError) as exc:
            failures[label] = str(exc)
    try:
        smooth = M.fit_smooth_nonlinear(x, linear, proto['models']['smooth_nonlinear']['rank'], NONLINEAR_RIDGE, QFLOOR)
    except (DiagnosticError, np.linalg.LinAlgError) as exc:
        smooth = None
        failures['smooth_nonlinear'] = str(exc)
    return FishFit(chart, linear, linear_model, candidates, smooth, failures)


def select_k(fit: FishFit, latent_calib: np.ndarray, calib_origins_rel: np.ndarray, proto: dict) -> dict:
    """Predeclared calibration-only regime count selection for switching arms."""
    tol = 0.005
    out = {}
    for arm in ('switch_mean', 'switch_cov', 'slds', 'rslds'):
        table = {}
        for K, model in sorted(fit.candidates[arm].items()):
            try:
                table[K] = M.mean_prediction_log_nll(model, latent_calib, calib_origins_rel)
            except DiagnosticError as exc:
                table[K] = float('nan')
        finite = {K: v for K, v in table.items() if np.isfinite(v)}
        if not finite:
            out[arm] = {'selected': None, 'nll': {str(k): (None if not np.isfinite(v) else v) for k, v in table.items()},
                        'failure': 'no finite calibration predictive NLL'}
            continue
        best = min(finite.values())
        chosen = min(K for K in sorted(finite) if finite[K] <= best + tol)
        out[arm] = {'selected': chosen, 'nll': {str(k): (None if not np.isfinite(v) else v) for k, v in table.items()}}
    return out


def support_report(model: M.ArmParameters) -> dict:
    if model.support is None:
        return {'n_eff': None, 'supported': True}
    n_eff = [float(v) for v in model.support]
    return {'n_eff': n_eff, 'supported': bool(min(n_eff) >= SUPPORT_MIN)}


def generation_origins(proto: dict) -> np.ndarray:
    info = proto['information']
    first = info['first_eligible_generation_origin']
    stop = info['score_frames'][1]
    frames = proto['generation_scoring']['conditional_frames']
    count = proto['generation_scoring']['conditional_origins_per_fish']
    grid = np.arange(first, stop - frames, frames)
    if len(grid) < count:
        raise DiagnosticError('Insufficient nonoverlapping generation origins')
    return grid[np.linspace(0, len(grid) - 1, count, dtype=int)]


def rollout_seed(proto: dict, fish_index: int, arm_index: int, kind: int, origin: int) -> np.random.Generator:
    seed = proto['generation_scoring']['seed']
    return np.random.default_rng(np.random.SeedSequence([seed, fish_index, arm_index, kind, origin]))


def freeze_arm(model: M.ArmParameters, fit: FishFit, latent_score: np.ndarray, proto: dict,
               fish_index: int, arm_index: int, gen_origins_abs: np.ndarray) -> dict:
    """Freeze all score-phase causal quantities for one arm before probe release."""
    info = proto['information']
    score_start = info['score_frames'][0]
    cfg = proto['generation_scoring']
    draws = cfg['draws']
    frames = cfg['conditional_frames']
    alpha, beta, filter_ll = M.forward_filter(model, latent_score)

    pred_abs = np.arange(*info['score_prediction_origins'])
    pred_rel = pred_abs - score_start
    mean_latent, cov_latent = M.predictive_moment(model, latent_score[pred_rel], beta[pred_rel])
    mean_probe = fit.chart.readout(mean_latent)

    # Conditional generation, one ensemble per origin.
    conditional = []
    for o in gen_origins_abs:
        ro = int(o - score_start)
        rng = rollout_seed(proto, fish_index, arm_index, 0, int(o))
        init_x = np.broadcast_to(latent_score[ro], (draws, latent_score.shape[1])).copy(order='C')
        init_regime = np.broadcast_to(beta[ro], (draws, model.K)).copy(order='C')
        paths, _ = M.rollout(model, init_x, init_regime, frames, rng)
        decoded = decode_rollout(fit.chart, paths, rng)
        conditional.append({'origin': int(o), 'paths': decoded})

    # Stationary free generation: fit empirical mean init, uniform regime, burn-in.
    rng = rollout_seed(proto, fish_index, arm_index, 1, 0)
    burn = cfg['stationary_burnin_frames']
    total = burn + cfg['stationary_frames']
    init_x = np.zeros((draws, latent_score.shape[1]))
    init_regime = np.broadcast_to(np.full(model.K, 1.0 / model.K), (draws, model.K)).copy(order='C')
    stationary_valid = True
    stationary_error = None
    stationary_paths = None
    try:
        long_paths, _ = M.rollout(model, init_x, init_regime, total, rng)
        stationary_paths = decode_rollout(fit.chart, long_paths[:, burn:, :], rng)
    except DiagnosticError as exc:
        stationary_valid = False
        stationary_error = str(exc)

    # Descriptive multi-horizon MC prediction (not part of any gate).
    horizons = info['descriptive_horizons_frames']
    mc = {}
    draws_mc = 32
    for h in horizons:
        rng = rollout_seed(proto, fish_index, arm_index, 2, int(h))
        n_orig = len(pred_rel)
        init_x = np.repeat(latent_score[pred_rel], draws_mc, axis=0)
        init_regime = np.repeat(beta[pred_rel], draws_mc, axis=0)
        paths, _ = M.rollout(model, init_x, init_regime, h, rng)
        # (origins*draws, h, d) -> mean latent path per origin; the readout is affine
        # in the latent state and probe-independent, so it is decoded once after
        # probe release. Latent storage cuts frozen memory 64-fold.
        mc[str(h)] = paths.reshape(n_orig, draws_mc, h, -1).mean(axis=1)

    return {
        'alpha': alpha, 'beta': beta, 'filter_loglik': filter_ll,
        'pred_rel': pred_rel, 'pred_abs': pred_abs,
        'mean_latent': mean_latent, 'cov_latent': cov_latent, 'mean_probe': mean_probe,
        'conditional': conditional, 'stationary_paths': stationary_paths,
        'stationary_valid': stationary_valid, 'stationary_error': stationary_error,
        'mc': mc, 'latent_score': latent_score,
    }


def audit_prefix(model: M.ArmParameters, fit: FishFit, latent_score: np.ndarray, proto: dict,
                 fish_index: int, arm_index: int, gen_origins_abs: np.ndarray, frozen: dict) -> dict:
    """Bitwise prefix-causality audit: truncate score context and compare."""
    info = proto['information']
    score_start = info['score_frames'][0]
    cuts = proto['execution_preflight']['prefix_cuts_relative_to_calibration_or_score']
    frames = proto['generation_scoring']['conditional_frames']
    draws = proto['generation_scoring']['draws']
    rows = []
    pred_rel = frozen['pred_rel']
    for cut in cuts:
        if cut >= len(latent_score):
            continue
        sub = latent_score[:cut]
        _, beta_sub, _ = M.forward_filter(model, sub)
        ok_pred = []
        for i, t in enumerate(pred_rel):
            if t + 1 <= cut:
                m_sub, _ = M.predictive_moment(model, sub[t:t + 1], beta_sub[t:t + 1])
                ok_pred.append(bool(np.array_equal(m_sub[0], frozen['mean_latent'][i])
                                    and np.array_equal(beta_sub[t], frozen['beta'][t])))
        ok_gen = []
        for entry in frozen['conditional']:
            o = entry['origin']
            ro = o - score_start
            if ro + 1 <= cut:
                rng = rollout_seed(proto, fish_index, arm_index, 0, int(o))
                init_x = np.broadcast_to(sub[ro], (draws, sub.shape[1])).copy(order='C')
                init_regime = np.broadcast_to(beta_sub[ro], (draws, model.K)).copy(order='C')
                paths, _ = M.rollout(model, init_x, init_regime, frames, rng)
                decoded = decode_rollout(fit.chart, paths, rng)
                ok_gen.append(bool(np.array_equal(decoded, entry['paths'])))
        rows.append({'cut': int(cut), 'predictions_compared': len(ok_pred), 'predictions_bitwise': all(ok_pred),
                     'generations_compared': len(ok_gen), 'generations_bitwise': all(ok_gen)})
    passed = all(r['predictions_bitwise'] and r['generations_bitwise'] and r['predictions_compared'] > 0
                 and r['generations_compared'] > 0 for r in rows) and len(rows) == len(cuts)
    return {'cuts': rows, 'bitwise_causal': bool(passed)}


def score_arm(frozen: dict, fit: FishFit, probe_score_std: np.ndarray,
              gen_origins_abs: np.ndarray, proto: dict) -> dict:
    """Score one arm after probe release. probe_score_std is the full score phase."""
    info = proto['information']
    score_start = info['score_frames'][0]
    pred_rel = frozen['pred_rel']
    truth = probe_score_std[pred_rel + 1]
    mse_per_origin = np.mean(np.square(frozen['mean_probe'] - truth), axis=1)
    halves = info['score_origin_halves']
    half_rows = []
    for a, b in halves:
        mask = (frozen['pred_abs'] >= a) & (frozen['pred_abs'] < b)
        half_rows.append({'interval': [a, b], 'mse': float(mse_per_origin[mask].mean()), 'origins': int(mask.sum())})

    cond_rows = []
    for entry in frozen['conditional']:
        o = entry['origin']
        ro = o - score_start
        window = probe_score_std[ro + 1: ro + 1 + len(entry['paths'][0])]
        if len(window) != len(entry['paths'][0]):
            raise DiagnosticError(f'generation window at origin {o} escapes the score phase')
        ens = gen.ensemble(entry['paths'])
        cond_rows.append({'origin': int(o), **gen.score(ens, window, gen.reference_of(window))})

    stationary_rows = []
    if frozen['stationary_valid'] and frozen['stationary_paths'] is not None:
        ens = gen.ensemble(frozen['stationary_paths'])
        frames = len(frozen['stationary_paths'][0])
        nblocks = len(probe_score_std) // frames
        for blk in range(nblocks):
            window = probe_score_std[blk * frames:(blk + 1) * frames]
            stationary_rows.append({'block': blk, **gen.score(ens, window, gen.reference_of(window))})

    mc_rows = {}
    for hstr, latent_means in frozen['mc'].items():
        h = int(hstr)
        decoded = np.stack([fit.chart.readout(latent_means[:, s, :]) for s in range(h)], axis=1)
        rows = []
        for i, t in enumerate(pred_rel):
            if t + h < len(probe_score_std):
                tpath = probe_score_std[t + 1: t + 1 + h]
                rows.append(float(np.mean(np.square(decoded[i] - tpath))))
        mc_rows[hstr] = {'mse': float(np.mean(rows)), 'origins': len(rows)}

    return {
        'prediction': {'mse': float(mse_per_origin.mean()), 'origins': int(len(mse_per_origin)),
                       'per_origin_mse_mean': float(mse_per_origin.mean()), 'halves': half_rows},
        'generation': {'conditional': gen.window_summary(cond_rows), 'stationary': gen.window_summary(stationary_rows)
                       if stationary_rows else {'mean': None, 'windows': []}},
        'multi_horizon_mc': mc_rows,
    }


def apply_decision(per_fish: dict, proto: dict) -> dict:
    """Apply the frozen operational decision rows exactly.

    per_fish[fish][arm] = {'valid': bool, 'prediction_gain': float|None,
                           'generation_gain': float|None, ...}
    """
    arms = list(M.ARM_ORDER)
    nonlinear_candidates = ['switch_mean', 'switch_cov', 'slds', 'rslds', 'smooth_nonlinear']
    th = proto['decision']['thresholds']
    gmin, pmin = th['min_generation_gain_fraction'], th['min_prediction_gain_fraction']
    eq = th['equivalence_abs_generation_gain_difference']
    gworse = th['generation_worsening_fraction']

    def both_fish_gain(arm: str, key: str) -> bool:
        return all(per_fish[f][arm]['valid'] and per_fish[f][arm][key] is not None
                   and per_fish[f][arm][key] >= (gmin if key == 'generation_gain' else pmin)
                   for f in per_fish)

    def arm_valid(arm: str) -> bool:
        return all(per_fish[f][arm]['valid'] for f in per_fish)

    def equal_mean(arm: str, key: str) -> float | None:
        vals = [per_fish[f][arm][key] for f in per_fish if per_fish[f][arm][key] is not None]
        if len(vals) != len(per_fish):
            return None
        return float(sum(vals) / len(vals))

    rows = []

    # Row 1: switching mean equivalent to rSLDS -> prefer nonstationary mean model.
    active = (arm_valid('switch_mean') and arm_valid('rslds')
              and both_fish_gain('switch_mean', 'generation_gain') and both_fish_gain('rslds', 'generation_gain'))
    if active:
        diff = abs(equal_mean('switch_mean', 'generation_gain') - equal_mean('rslds', 'generation_gain'))
        active = diff <= eq
    rows.append({'result_zh': 'Switching mean 与 rSLDS 相当', 'action_zh': '优先非平稳均值模型', 'active': bool(active)})

    # Row 2: switching covariance captures the main generation benefit.
    active = (arm_valid('switch_cov') and equal_mean('switch_cov', 'generation_gain') is not None
              and equal_mean('switch_cov', 'generation_gain') >= gmin)
    if active:
        sc = equal_mean('switch_cov', 'generation_gain')
        for other in nonlinear_candidates:
            if other == 'switch_cov' or not arm_valid(other):
                continue
            ov = equal_mean(other, 'generation_gain')
            if ov is not None and sc - ov <= eq:
                active = False
                break
    rows.append({'result_zh': 'Switching Q 获得主要生成收益', 'action_zh': '优先状态依赖扩散', 'active': bool(active)})

    # Row 3: SLDS clearly beats linear.
    active = arm_valid('slds') and both_fish_gain('slds', 'generation_gain')
    rows.append({'result_zh': 'SLDS 明显超过线性模型', 'action_zh': '支持进一步研究切换动力学', 'active': bool(active)})

    # Row 4: rSLDS beats matched SLDS.
    active = (arm_valid('rslds') and arm_valid('slds'))
    if active:
        active = (equal_mean('rslds', 'generation_gain') - equal_mean('slds', 'generation_gain')) > eq
    rows.append({'result_zh': 'rSLDS 超过匹配 SLDS', 'action_zh': '支持状态依赖切换', 'active': bool(active)})

    # Row 5: smooth nonlinear beats rSLDS.
    active = (arm_valid('smooth_nonlinear') and arm_valid('rslds'))
    if active:
        active = (equal_mean('smooth_nonlinear', 'generation_gain') - equal_mean('rslds', 'generation_gain')) > eq
    rows.append({'result_zh': '平滑非线性超过 rSLDS', 'action_zh': '转向低秩非线性 SDE', 'active': bool(active)})

    # Row 6: prediction improves but free generation worsens (per arm).
    r6_arms = []
    for arm in arms:
        if arm == 'linear' or not arm_valid(arm):
            continue
        pg = both_fish_gain(arm, 'prediction_gain')
        gw = all(per_fish[f][arm]['generation_gain'] is not None
                 and per_fish[f][arm]['generation_gain'] <= gworse for f in per_fish)
        if pg and gw:
            r6_arms.append(arm)
    rows.append({'result_zh': '预测改善但自由生成恶化', 'action_zh': '仅保留预测器，不晋升生成器',
                 'active': bool(r6_arms), 'arms': r6_arms})

    # Row 7: all nonlinear candidates fail.
    def candidate_failed(arm: str) -> bool:
        if not arm_valid(arm):
            return True
        return not (both_fish_gain(arm, 'generation_gain') or both_fish_gain(arm, 'prediction_gain'))
    active = all(candidate_failed(arm) for arm in nonlinear_candidates)
    rows.append({'result_zh': '所有非线性候选均失败', 'action_zh': '转向观测模型、统计支持度与闭合性诊断',
                 'active': bool(active)})

    gains = {arm: {key: equal_mean(arm, key) for key in ('generation_gain', 'prediction_gain')} for arm in arms}
    return {'rows': rows, 'equal_fish_mean_gains': gains,
            'active_count': int(sum(1 for r in rows if r['active']))}
