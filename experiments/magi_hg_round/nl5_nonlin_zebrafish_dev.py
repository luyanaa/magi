"""Sealed development-only nonlinear chart/emission audit on the two development fish."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import launch_contract as contract
from . import nl4_b_zebrafish_dev as nl4b
from . import nl4_obs_zebrafish_dev as obs
from . import nl4_cap_zebrafish_dev as cap
from . import nl5_kernel as kernel
from .nl0_residual_diagnostics import DiagnosticError, _fit_affine
from .nl0_zebrafish_diagnostics import _basis, _rows
from .nl1_chart import _observation_sd, fit_chart
from .nl2_analysis import circular_block_indices
from .nl4_a_models import _augmented, _gle
from .nl4_a_scoring import ProbeMap, chart_path, cross_variogram, projected_nll
from .nl4_a_zebrafish_dev import _column_order, _digest, _origins, _power_norm

PROTOCOL = {
    'path': 'results/magi_hg/nl5_nonlin_zebrafish_dev_v1_protocol.json',
    'sha256': 'f58da1f59ce132aa177d50f006448b56fed91933e6d3b08ab906e2780845be23',
    'commit': 'cbb5b38844e91b594caf3898d6765537674dcea8',
}
LOCK_SCHEMA = 'magi_hg.nl5_nonlin.zebrafish_dev.execution_lock.v1'
RESULT_SCHEMA = 'magi_hg.nl5_nonlin.zebrafish_dev.result.v1'
SOURCES = (*cap.SOURCES, nl4b.LOCAL + 'nl5_kernel.py', nl4b.LOCAL + 'nl5_nonlin_zebrafish_dev.py')
TESTS = (*cap.TESTS, 'tests/test_magi_hg_nl5_nonlin_zebrafish_dev.py')
ARMS = ('lin8_aff', 'lin16_aff', 'lin32_aff', 'kpca8_aff', 'lin8_ker', 'kpca8_ker')
AFFINE_ARMS = ('lin8_aff', 'lin16_aff', 'lin32_aff', 'kpca8_aff')
KERNEL_ARMS = ('lin8_ker', 'kpca8_ker')
CHARTS = ('lin8', 'lin16', 'lin32', 'kpca8')
WIDTH_OF = {'lin8': 8, 'lin16': 16, 'lin32': 32, 'kpca8': 8}
AFFINE_ARM_OF = {'lin8': 'lin8_aff', 'lin16': 'lin16_aff', 'lin32': 'lin32_aff', 'kpca8': 'kpca8_aff'}
KERNEL_ARM_OF = {'lin8': 'lin8_ker', 'kpca8': 'kpca8_ker'}
GCV_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
GAMMA_STRIDE = 7
RIDGE_RELATIVE = 1e-3
SD_FLOOR = 1e-4
REPLAY_TOLERANCE = 1e-9


def code_digests():
    return {path: sha256((contract.ROOT / path).read_bytes()).hexdigest() for path in (*SOURCES, *TESTS)}


def validate_lock(cfg, lock, digests, runtime):
    receipt = lock['synthetic_verification']
    if (lock['schema'] != LOCK_SCHEMA or lock['protocol'] != PROTOCOL
            or lock['fish'] != list(nl4b.FISH) or lock['blind_6'] is not False
            or lock['result_path'] != cfg['artifacts']['result'] or lock['code_sha256'] != digests
            or lock['runtime'] != runtime or any(v != '1' for v in runtime['threads'].values())
            or runtime['hdf5_plugin_path'] != '' or 'openblas' not in runtime['blas']['name']
            or receipt['files'] != list(TESTS) or receipt['exit_code'] != 0 or receipt['passed'] < 1
            or receipt['real_signal_access'] is not False):
        raise DiagnosticError('NL5 nonlinear execution lock or synthetic receipt mismatch')


def input_contract(cfg, digests):
    pins = cfg['parents']
    cap_protocol, cap_lock, cap_result = (contract.pinned_json(pins[key])
                                          for key in ('protocol', 'execution_lock', 'result'))
    b_result = contract.pinned_json(pins['nl4_b_result'])
    obs_result = contract.pinned_json(pins['nl4_obs_result'])
    a_result = contract.pinned_json(pins['nl4_a_result'])
    if (cfg['fish'] != list(nl4b.FISH) or cfg['blind_6'] is not False or cfg['promotion'] != 'none'
            or cap_lock['protocol'] != cap.PROTOCOL or cap_result['protocol'] != cap.PROTOCOL
            or cap_result['execution_lock_sha256'] != pins['execution_lock']['sha256']
            or cap_result['status'] != 'complete' or cap_result['blind_6'] is not False
            or cap_result['nl3_executed'] is not False
            or any(digests.get(path) != digest for path, digest in cap_lock['code_sha256'].items())):
        raise DiagnosticError('NL5 nonlinear scope or audited NL4-capacity chain changed')
    if (b_result['status'] != 'complete' or b_result['blind_6'] is not False
            or b_result['nl3_executed'] is not False or b_result['protocol'] != nl4b.PROTOCOL
            or obs_result['status'] != 'complete' or obs_result['blind_6'] is not False
            or obs_result['nl3_executed'] is not False or obs_result['protocol'] != obs.PROTOCOL
            or a_result['status'] != 'complete' or a_result['nl3_executed'] is not False):
        raise DiagnosticError('NL5 nonlinear archive chain mismatch')
    b_protocol = contract.pinned_json(contract.pinned_json(cap_protocol['parents']['protocol'])['parents']['protocol'])
    old_cols = _column_order(b_protocol['evaluation']['nll_prefixes'])
    origins = _origins(b_protocol)
    if (cap_result['origins'] != origins.tolist() or b_result['origins'] != origins.tolist()):
        raise DiagnosticError('Archive window geometry changed')
    references = []
    for b_row, cap_row in zip(b_result['fish'], cap_result['fish'], strict=True):
        if b_row['fish'] != cap_row['fish']:
            raise DiagnosticError('Archive fish ordering changed')
        replay = np.asarray(b_row['per_origin']['free12'])
        if replay.shape != (len(origins), len(old_cols)):
            raise DiagnosticError(f'{b_row["fish"]}.free12: NL4-B archive layout changed')
        references.append({'fish': b_row['fish'], 'nl4b_free12': replay})
    if tuple(cfg['model']['arm_order']) != ARMS or tuple(cfg['model']['chart_widths']) != (8, 16, 32):
        raise DiagnosticError('NL5 nonlinear arm inventory changed')
    _, data, panels, fit_cfg, _ = cap.input_contract(cap_protocol, digests)
    return b_protocol, data, panels, fit_cfg, references


@dataclass(frozen=True)
class _Prepared:
    models: dict
    laws: dict
    affine_maps: dict
    kernel_readouts: dict
    oracles: dict
    seed_keys: tuple
    bootstrap: np.ndarray
    fit: dict
    receipt: dict


def _kernel_readout(rows, y, gamma):
    lam = kernel.gcv_select(kernel.gram(rows, rows, gamma), y - y.mean(axis=0), GCV_GRID)
    return kernel.KernelRidgeReadout(rows, y, gamma, lam, SD_FLOOR)


def _prepare(trace, fish_index, cfg, previous, fit_cfg, origins):
    ev = previous['evaluation']
    chart_cfg = previous['chart']
    floor = chart_cfg['scale_floor']
    context, fit_probes = trace.read_fit()
    core = fit_chart(context, fit_probes, previous)
    z_fit = core.scaler(context)
    basis32 = _basis(z_fit, 32, chart_cfg['pca_resolution_relative'])
    if np.max(np.abs(basis32[:, :8] - core.basis)) > 1e-12:
        raise DiagnosticError('Expanded PCA chart does not preserve the eight-dimensional prefix')
    proj32_fit = _rows(z_fit, basis32)
    pc32_scale = np.maximum(proj32_fit.std(axis=0), floor)
    pc32_fit = proj32_fit / pc32_scale
    linear_scale, latent_fit = {}, {}
    for w in cfg['model']['chart_widths']:
        if w == 8:
            linear_scale[8] = core.latent_sd
            latent_fit['lin8'] = core.latent(context)
            continue
        projected = _rows(z_fit, basis32[:, :w])
        linear_scale[w] = np.maximum(projected.std(axis=0), floor)
        latent_fit[f'lin{w}'] = projected / linear_scale[w]
    if np.max(np.abs(_rows(z_fit, basis32[:, :8]) / linear_scale[8] - latent_fit['lin8'])) > 1e-12:
        raise DiagnosticError('Expanded PCA chart does not preserve the eight-dimensional prefix')
    sigma, gamma = kernel.median_gamma(pc32_fit, GAMMA_STRIDE)
    kchart = kernel.KernelPCAChart(pc32_fit, gamma, cfg['model']['kernel_chart_width'], floor)
    latent_fit['kpca8'] = kchart.transform(pc32_fit)
    scaled_probe_fit = core.probe_scale(fit_probes)
    affine_maps, kernel_readouts = {}, {}
    for chart_name, rows in latent_fit.items():
        affine = _fit_affine(rows.copy(order='C'), scaled_probe_fit, chart_cfg)
        sd = _observation_sd(scaled_probe_fit - affine(rows), SD_FLOOR)
        slope = affine.weight / affine.scale[:, None]
        intercept = affine.intercept - affine.center @ slope
        affine_maps[chart_name] = ProbeMap.from_parameters(slope, intercept, core.probe_scale.center,
                                                           core.probe_scale.sd, sd)
        kernel_readouts[chart_name] = _kernel_readout(rows, scaled_probe_fit, gamma)
    spec, warmup = fit_cfg['training'], fit_cfg['warmup_frames']
    models, fit_detail = {}, {}
    from .nl4_a_models import transition_radius
    for chart_name, rows in latent_fit.items():
        x = rows.copy(order='C')
        fit = _augmented(x, _gle(x, warmup, spec), spec)
        m = fit.model
        if not all(np.isfinite(v).all() for v in (m.F, m.c, m.H, m.L, m.D)):
            raise ValueError(f'{chart_name}: nonfinite model')
        radius = transition_radius(m.F)
        if radius > spec['radius_limit'] + 1e-12:
            raise ValueError(f'{chart_name}: transition radius {radius:.9g} exceeds common guard')
        fit.detail.update(radius=radius, state_dimension=len(m.F),
                          transition_operator_norm=float(np.linalg.norm(m.F, 2)))
        models[chart_name] = m
        fit_detail[chart_name] = fit.detail
    print(f'[NL5 nonlinear] {trace.fish}: fitted charts and dynamics', flush=True)
    z_score = core.scaler(trace.read_context('score'))
    proj32_score = _rows(z_score, basis32)
    pc32_score = proj32_score / pc32_scale
    latent_score = {f'lin{w}': (_rows(z_score, core.basis) / core.latent_sd if w == 8
                                else _rows(z_score, basis32[:, :w]) / linear_scale[w])
                    for w in cfg['model']['chart_widths']}
    latent_score['kpca8'] = kchart.transform(pc32_score)
    oracle_fit_inputs = {'lin8': latent_fit['lin8'], 'lin32': latent_fit['lin32'],
                         'raw512': z_fit, 'pc32': pc32_fit}
    oracle_score_inputs = {'lin8': latent_score['lin8'], 'lin32': latent_score['lin32'],
                           'raw512': z_score, 'pc32': pc32_score}
    oracles = {}
    for key in ('lin8', 'lin32', 'raw512'):
        slope, shift = kernel.affine_oracle_fit(oracle_fit_inputs[key], scaled_probe_fit, RIDGE_RELATIVE)
        oracles[key] = ('affine', slope, shift)
    for key in ('pc32', 'raw512'):
        oracles[f'ker_{key}'] = _kernel_readout(oracle_fit_inputs[key], scaled_probe_fit, gamma)
    lo = previous['information']['score_frames'][0]
    laws = {name: obs._freeze(models[name], latent_score[name], origins - lo, ev['causality_tolerance'])
            for name in models}
    seed_keys = tuple((previous['seed'], fish_index, 5, t) for t in origins.tolist())
    rng = np.random.default_rng(np.random.SeedSequence([previous['seed'], fish_index, 100]))
    bootstrap = np.array([circular_block_indices(len(origins), ev['bootstrap_block_windows'], rng)
                          for _ in range(ev['bootstrap_resamples'])])
    parts = [core.scaler.center, core.scaler.sd, core.basis, core.latent_sd, basis32, pc32_scale,
             np.asarray([sigma, gamma]), np.asarray(seed_keys), bootstrap,
             kchart.alpha, kchart.row_mean, np.asarray([kchart.total_mean]), kchart.eigenvalues]
    for chart_name in CHARTS:
        parts.append(latent_fit[chart_name])
    for name in CHARTS:
        m, law = models[name], laws[name]
        parts.extend((m.F, m.c, m.H, m.L, m.D, law.means, law.covs))
    for chart_name in CHARTS:
        p = affine_maps[chart_name]
        parts.extend((p.center, p.scale, p.slope, p.intercept, p.sd))
    for chart_name in CHARTS:
        kr = kernel_readouts[chart_name]
        parts.extend((kr.alpha, kr.center, kr.sd, np.asarray([kr.lam, kr.gamma])))
    receipt = {'event': 'freeze_predictive_laws', 'fish': trace.fish, 'origins': origins.tolist(),
               'sha256': _digest(parts), 'seed_keys': seed_keys,
               'bootstrap_index_sha256': _digest((bootstrap,)),
               'kernel': {'sigma': sigma, 'gamma': gamma,
                          'readout_lambda': {k: float(v.lam) for k, v in kernel_readouts.items()},
                          'oracle_lambda': {k: float(v.lam) for k, v in oracles.items()
                                            if isinstance(v, kernel.KernelRidgeReadout)}},
               'prefix_max_error': {key: law.prefix_max_error for key, law in laws.items()}}
    fit = {name: {**fit_detail[name], 'max_transition_power_norm': _power_norm(models[name].F, ev['horizon'])}
           for name in CHARTS}
    return (_Prepared(models, laws, affine_maps, kernel_readouts, oracles, seed_keys, bootstrap, fit, receipt),
            oracle_score_inputs)


def _score(trace, pre, oracle_inputs, cfg, previous, origins, reference):
    ev = previous['evaluation']
    h, prefixes = ev['horizon'], ev['nll_prefixes']
    labels = list(map(str, prefixes))
    lo = previous['information']['score_frames'][0]
    pm8 = pre.affine_maps['lin8']
    standardized = (trace.read_targets('score') - pm8.center) / pm8.scale
    columns = _column_order(prefixes) + ('probe_mse',)
    values = {arm: np.empty((len(origins), len(columns))) for arm in AFFINE_ARMS}
    kernel_values = {arm: np.empty((len(origins), 2)) for arm in KERNEL_ARMS}
    oracle_mse = {key: np.empty(len(origins)) for key in pre.oracles}
    replay_error = 0.0
    archived = reference['nl4b_free12']
    triangle = np.triu_indices(ev['draws'], 1)
    for i, t in enumerate(origins - lo):
        at = slice(t + 1, t + 1 + h)
        truth = standardized[at]
        rng = np.random.default_rng(np.random.SeedSequence(pre.seed_keys[i]))
        normals_by_width, noise = obs._draws(rng, ev['draws'], h, 8, 32, truth.shape[1])
        for chart_name in CHARTS:
            width = WIDTH_OF[chart_name]
            normals = normals_by_width[8] if width == 8 else normals_by_width[32].reshape(
                ev['draws'], h, 32)[:, :, :width].reshape(ev['draws'], -1)
            model = pre.models[chart_name]
            fc = chart_path(model, pre.laws[chart_name].means[i], pre.laws[chart_name].covs[i], h)
            pm = pre.affine_maps[chart_name]
            targets = truth - pm.intercept
            energy = obs._energy(targets, pm, normals, noise)
            full, projected = projected_nll(fc, pm, targets, prefixes)
            full_scores = [full[k] for k in labels]
            projected_scores = [projected[k] for k in labels]
            path_es = energy.score(fc, pm)
            variogram = cross_variogram(fc, pm, targets, ev['variogram_lags'])
            mse = float(np.square(targets - fc.mean @ pm.slope).mean())
            values[AFFINE_ARM_OF[chart_name]][i] = [*full_scores, *projected_scores, path_es, variogram, mse]
            if chart_name == 'lin8':
                same = np.asarray([*full_scores, *projected_scores, path_es, variogram])
                replay_error = max(replay_error, float(np.max(np.abs(same - archived[i]))))
            karm = KERNEL_ARM_OF.get(chart_name)
            if karm is None:
                continue
            kr = pre.kernel_readouts[chart_name]
            chol = np.linalg.cholesky(fc.cov)
            draws = (normals @ chol.T + fc.mean.ravel()).reshape(ev['draws'], h, width)
            mapped = kr(draws.reshape(-1, width)).reshape(ev['draws'], h, -1)
            k_es = kernel.probe_energy_score(mapped + noise * kr.sd, truth, np.sqrt(truth.size), triangle)
            cov4 = fc.cov.reshape(h, width, h, width)
            mean_path = np.empty((h, len(kr.center)))
            for tt in range(h):
                mean_path[tt] = kr.expected(fc.mean[tt], cov4[tt, :, tt, :])
            kernel_values[karm][i] = [k_es, float(np.square(truth - mean_path).mean())]
        for key, oracle in pre.oracles.items():
            rows = oracle_inputs[key[4:] if key.startswith('ker_') else key][at]
            if isinstance(oracle, kernel.KernelRidgeReadout):
                oracle_mse[key][i] = float(np.square(truth - oracle(rows)).mean())
            else:
                _, slope, shift = oracle
                oracle_mse[key][i] = float(np.square(truth - (rows @ slope + shift)).mean())
    if not all(np.isfinite(v).all() for v in (*values.values(), *kernel_values.values(), *oracle_mse.values())):
        raise DiagnosticError(f'{trace.fish}: nonfinite score')
    if replay_error > REPLAY_TOLERANCE:
        raise DiagnosticError(f'{trace.fish}: NL4-B reference replay changed: {replay_error:.3e}')
    return {'fish': trace.fish, 'fit': pre.fit, 'score_columns': columns,
            'kernel_score_columns': ('path_es', 'probe_mse'),
            'freeze_sha256': pre.receipt['sha256'],
            'reference_replay_nl4b_max_abs_error': replay_error,
            'per_origin': {k: v.tolist() for k, v in values.items()},
            'per_origin_kernel': {k: v.tolist() for k, v in kernel_values.items()},
            'mean_by_arm': {k: dict(zip(columns, v.mean(axis=0).tolist(), strict=True))
                            for k, v in values.items()},
            'mean_by_arm_kernel': {k: dict(zip(('path_es', 'probe_mse'), v.mean(axis=0).tolist(), strict=True))
                                   for k, v in kernel_values.items()},
            'oracle_mse_per_origin': {k: v.tolist() for k, v in oracle_mse.items()},
            'oracle_mse': {k: float(v.mean()) for k, v in oracle_mse.items()}}


def _arm_es(row, arm):
    if arm in row['per_origin']:
        return np.asarray(row['per_origin'][arm])[:, row['score_columns'].index('path_es')]
    return np.asarray(row['per_origin_kernel'][arm])[:, 0]


def _arm_mse(row, arm):
    if arm in row['per_origin']:
        return np.asarray(row['per_origin'][arm])[:, row['score_columns'].index('probe_mse')]
    return np.asarray(row['per_origin_kernel'][arm])[:, 1]


COMPARISON_PAIRS = (('lin8_aff', 'kpca8_aff'), ('lin32_aff', 'kpca8_aff'),
                    ('lin8_aff', 'lin8_ker'), ('kpca8_aff', 'kpca8_ker'),
                    ('lin8_aff', 'lin16_aff'), ('lin8_aff', 'lin32_aff'), ('lin16_aff', 'lin32_aff'))


def _comparisons(rows, bootstraps):
    effects = {}
    for base, cand in COMPARISON_PAIRS:
        per_fish = []
        for row, bootstrap in zip(rows, bootstraps, strict=True):
            per_fish.append({'fish': row['fish'],
                             'path_es_gain_percent': obs._paired(_arm_es(row, base), _arm_es(row, cand),
                                                                 bootstrap, relative=True),
                             'probe_mse_gain_percent': obs._paired(_arm_mse(row, base), _arm_mse(row, cand),
                                                                   bootstrap, relative=True)})
        effects[f'{cand}_over_{base}'] = per_fish
    oracle = []
    for row, bootstrap in zip(rows, bootstraps, strict=True):
        series = {k: np.asarray(v) for k, v in row['oracle_mse_per_origin'].items()}
        oracle.append({'fish': row['fish'],
                       'ker_raw512_over_raw512': obs._paired(series['raw512'], series['ker_raw512'],
                                                             bootstrap, relative=True),
                       'ker_pc32_over_lin32': obs._paired(series['lin32'], series['ker_pc32'],
                                                          bootstrap, relative=True),
                       'raw512_over_lin8': obs._paired(series['lin8'], series['raw512'],
                                                       bootstrap, relative=True),
                       'raw512_over_lin32': obs._paired(series['lin32'], series['raw512'],
                                                        bootstrap, relative=True)})
    return effects, oracle


def _decision(effects, oracle, spec):
    def eligible(item):
        es, mse = item['path_es_gain_percent'], item['probe_mse_gain_percent']
        return (es is not None and mse is not None
                and es['gain'] >= spec['es_min_relative_gain_percent']
                and es['window_block_percentiles_95'][0] > 0
                and mse['window_block_percentiles_95'][0] >= -spec['probe_mse_max_relative_loss_percent'])

    def both_fish(key):
        return all(eligible(item) for item in effects[key])

    chart_pass = both_fish('kpca8_aff_over_lin8_aff') and both_fish('kpca8_aff_over_lin32_aff')
    emission_pass = both_fish('lin8_ker_over_lin8_aff') and both_fish('kpca8_ker_over_kpca8_aff')
    oracle_pass = all(item['ker_raw512_over_raw512'] is not None
                      and item['ker_raw512_over_raw512']['gain'] >= spec['oracle_min_relative_mse_gain_percent']
                      and item['ker_raw512_over_raw512']['window_block_percentiles_95'][0] > 0
                      for item in oracle)
    if oracle_pass and not chart_pass and not emission_pass:
        reading = 'nonlinear_information_not_causally_exploitable'
    elif not oracle_pass and not chart_pass and not emission_pass:
        reading = 'nonlinear_information_scarce'
    elif chart_pass and not emission_pass:
        reading = 'nonlinearly_linearizable_dynamics_linear_emission'
    elif emission_pass and not chart_pass:
        reading = 'nonlinear_probe_encoding_on_linear_dynamics'
    elif chart_pass and emission_pass:
        reading = 'chart_and_emission_nonlinearity'
    else:
        reading = 'mixed'
    return {'chart_nonlinearity_pass': chart_pass, 'emission_nonlinearity_pass': emission_pass,
            'oracle_information_pass': oracle_pass, 'descriptive_reading': reading,
            'claim_limit': 'Two development fish, overlapping windows; descriptive within-fish evidence only.'}


def _run(root, cfg, previous, data, panels, fit_cfg, references, ledger):
    origins = _origins(previous)
    info = previous['information']
    with ExitStack() as stack:
        traces = []
        for entry in data['fish']:
            ids = panels[entry['id']]
            base = stack.enter_context(nl4b.io.admit(root, data, entry, ids, info, ledger))
            traces.append(nl4b._ScoreTrace(base._dataset, base.fish, ids, info, ledger))
        states, oracle_inputs = [], []
        for i, trace in enumerate(traces):
            state, oracle_score_inputs = _prepare(trace, i, cfg, previous, fit_cfg, origins)
            states.append(state)
            oracle_inputs.append(oracle_score_inputs)
            ledger.append(state.receipt)
            print(f'[NL5 nonlinear] {trace.fish}: frozen', flush=True)
        for trace in traces:
            trace.release_targets()
        rows = []
        for trace, state, oracle_in, reference in zip(traces, states, oracle_inputs, references, strict=True):
            rows.append(_score(trace, state, oracle_in, cfg, previous, origins, reference))
            print(f'[NL5 nonlinear] {trace.fish}: scored {len(origins)} windows', flush=True)
    bootstraps = [state.bootstrap for state in states]
    effects, oracle = _comparisons(rows, bootstraps)
    equal = {name: {key: float(np.mean([row['mean_by_arm'][name][key] for row in rows]))
                    for key in rows[0]['score_columns']} for name in rows[0]['mean_by_arm']}
    equal_kernel = {name: {key: float(np.mean([row['mean_by_arm_kernel'][name][key] for row in rows]))
                           for key in rows[0]['kernel_score_columns']}
                    for name in rows[0]['mean_by_arm_kernel']}
    return {'origins': origins.tolist(), 'fish': rows,
            'equal_fish_mean_by_arm': equal, 'equal_fish_mean_by_arm_kernel': equal_kernel,
            'comparisons': effects, 'oracle_comparisons': oracle,
            'decision': _decision(effects, oracle, cfg['decision'])}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    cfg = contract.pinned_json(PROTOCOL)
    raw = (contract.ROOT / cfg['artifacts']['execution_lock']).read_bytes()
    digests = code_digests()
    validate_lock(cfg, json.loads(raw), digests, nl4b.runtime_identity())
    previous, data, panels, fit_cfg, references = input_contract(cfg, digests)
    path = contract.ROOT / cfg['artifacts']['result']
    ledger = []
    result = {'schema': RESULT_SCHEMA, 'protocol': PROTOCOL, 'execution_lock_sha256': sha256(raw).hexdigest(),
              'blind_6': False, 'nl3_executed': False, 'promotion': 'none', 'ledger': ledger}
    with path.open('x', encoding='utf-8') as output:
        try:
            result.update(_run(Path.home() / nl4b.CACHE, cfg, previous, data, panels, fit_cfg, references, ledger),
                          status='complete')
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            result.update(status='failed_closed', failure=str(exc))
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    if result['status'] != 'complete':
        raise SystemExit(result['failure'])
    print(f'[NL5 nonlinear] complete: {path.name}', flush=True)


if __name__ == '__main__':
    main()
