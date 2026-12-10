"""Sealed development-only observation-width comparison, with fixed dynamics."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import launch_contract as contract
from . import nl4_b_zebrafish_dev as parent
from .nl0_residual_diagnostics import DiagnosticError, _fit_affine
from .nl0_zebrafish_diagnostics import _basis, _rows
from .nl1_chart import _observation_sd, fit_chart
from .nl2_analysis import circular_block_indices
from .nl4_a_models import Model, filtered_next
from .nl4_a_scoring import FrozenArm, ProbeMap, SharedEnergy, chart_path, cross_variogram, projected_nll
from .nl4_a_zebrafish_dev import _column_order, _digest, _origins, _probe_map
from .nl4_obs_models import fit_backbones, fit_wide_emission

PROTOCOL = {
    'path': 'results/magi_hg/nl4_obs_zebrafish_dev_v1_protocol.json',
    'sha256': '5da265bd733afe3f6776ca5365d15b25933fc110e113c215864cad566726f476',
    'commit': '5ab1b2407d4d3f7bc778585cbfe9f998570da404',
}
LOCK_SCHEMA = 'magi_hg.nl4_obs.zebrafish_dev.execution_lock.v1'
RESULT_SCHEMA = 'magi_hg.nl4_obs.zebrafish_dev.result.v1'
SOURCES = (*parent.SOURCES, parent.LOCAL + 'nl4_obs_models.py', parent.LOCAL + 'nl4_obs_zebrafish_dev.py')
TESTS = (*parent.TESTS, 'tests/test_magi_hg_nl4_obs_zebrafish_dev.py')
REPLAY = ('free12', 'ar4', 'sp')


def code_digests():
    return {path: sha256((contract.ROOT / path).read_bytes()).hexdigest() for path in (*SOURCES, *TESTS)}


def validate_lock(cfg, lock, digests, runtime):
    receipt = lock['synthetic_verification']
    if (lock['schema'] != LOCK_SCHEMA or lock['protocol'] != PROTOCOL
            or lock['fish'] != list(parent.FISH) or lock['blind_6'] is not False
            or lock['result_path'] != cfg['artifacts']['result'] or lock['code_sha256'] != digests
            or lock['runtime'] != runtime or any(runtime['threads'][key] != '1' for key in parent.THREADS)
            or runtime['hdf5_plugin_path'] != '' or 'openblas' not in runtime['blas']['name']
            or receipt['files'] != list(TESTS) or receipt['exit_code'] != 0 or receipt['passed'] < 1
            or receipt['real_signal_access'] is not False):
        raise DiagnosticError('NL4 observation execution lock or synthetic receipt mismatch')


def input_contract(cfg, digests):
    pins = cfg['parents']
    previous, lock, result = (contract.pinned_json(pins[key]) for key in ('protocol', 'execution_lock', 'result'))
    if (cfg['fish'] != list(parent.FISH) or cfg['blind_6'] is not False or cfg['promotion'] != 'none'
            or pins['protocol'] != {k: parent.PROTOCOL[k] for k in ('path', 'sha256')}
            or lock['protocol'] != parent.PROTOCOL or result['protocol'] != parent.PROTOCOL
            or result['execution_lock_sha256'] != pins['execution_lock']['sha256']
            or result['status'] != 'complete' or result['blind_6'] is not False or result['nl3_executed'] is not False
            or any(digests.get(path) != digest for path, digest in lock['code_sha256'].items())):
        raise DiagnosticError('NL4 observation scope or audited NL4-B chain changed')
    if (result['origins'] != _origins(previous).tolist()
            or result['score_columns'] != list(_column_order(previous['evaluation']['nll_prefixes']))
            or [row['fish'] for row in result['fish']] != cfg['fish']):
        raise DiagnosticError('NL4-B archive cannot be used as a paired replay reference')
    data, panels, fit_cfg, _ = parent._input_contract(previous, digests)
    return previous, data, panels, fit_cfg, result['fish']


def _freeze(model, x, origins, tol):
    mean, cov = filtered_next(model, x[:origins[-1] + 1])
    worst = 0.0
    for i in (origins[0], origins[-2]):
        cm, cp = filtered_next(model, x[:i + 1])
        worst = max(worst, float(np.max(np.abs(mean[i] - cm[-1]))), float(np.max(np.abs(cov[i] - cp[-1]))))
    if not np.isfinite(mean).all() or not np.isfinite(cov).all() or worst > tol:
        raise DiagnosticError(f'Nonfinite or noncausal predictive states (prefix difference {worst})')
    return FrozenArm(mean[origins], cov[origins], worst)


@dataclass(frozen=True)
class _Prepared:
    models: dict[str, Model]
    laws: dict[str, FrozenArm]
    maps: dict[int, ProbeMap]
    static: dict
    oracle_chart: np.ndarray
    seed_keys: tuple
    bootstrap: np.ndarray
    fit: dict
    receipt: dict


def _prepare(trace, fish_index, cfg, previous, fit_cfg, origins):
    context, probes = trace.read_fit()
    core = fit_chart(context, probes, previous)
    widths = cfg['model']['observation_dimensions']
    sizes = cfg['model']['arms_obs_emit']
    d, largest = widths[0], widths[-1]
    z = core.scaler(context)
    basis = _basis(z, largest, previous['chart']['pca_resolution_relative'])
    if np.max(np.abs(basis[:, :d] - core.basis)) > 1e-12:
        raise DiagnosticError('Expanded PCA chart does not preserve the eight-dimensional prefix')
    extra_basis = basis[:, d:]
    extra_fit = _rows(z, extra_basis)
    extra_sd = np.maximum(extra_fit.std(axis=0), previous['chart']['scale_floor'])
    x_train = np.column_stack((_rows(z, core.basis) / core.latent_sd, extra_fit / extra_sd))
    fits = fit_backbones(x_train[:, :d].copy(order='C'), fit_cfg)
    backbone = fits['free12'].model
    if len(backbone.F) != cfg['model']['dynamic_dimension']:
        raise DiagnosticError('Unexpected shared dynamical state dimension')
    wide, bias = fit_wide_emission(x_train, backbone, cfg['model']['auxiliary_ridge'],
                                   cfg['model']['measurement_eigenvalue_floor'])
    scaled_probe_fit = core.probe_scale(probes)
    static = {d: core.readout}
    for width in widths[1:]:
        static[width] = _fit_affine(x_train[:, :width], scaled_probe_fit, previous['chart'])
    readout = static[largest]
    slope = readout.weight / readout.scale[:, None]
    offset = readout.intercept - readout.center @ slope + bias @ slope[d:]
    sd = _observation_sd(scaled_probe_fit - readout(x_train), 1e-4)
    maps = {d: _probe_map(core), largest: ProbeMap.from_parameters(slope, offset, core.probe_scale.center,
                                                                   core.probe_scale.sd, sd)}
    ev = previous['evaluation']
    lo = previous['information']['score_frames'][0]
    z = core.scaler(trace.read_context('score'))
    oracle_chart = np.column_stack((_rows(z, core.basis) / core.latent_sd, _rows(z, extra_basis) / extra_sd))
    conditioning = oracle_chart.copy()
    conditioning[:, d:] -= bias
    origins_local = origins - lo
    core_law = _freeze(backbone, conditioning[:, :d], origins_local, ev['causality_tolerance'])
    models, laws = {}, {}
    for name, (observed, emitted) in sizes.items():
        if name in fits:
            models[name] = filter_model = fits[name].model
        else:
            models[name] = wide
            filter_model = (backbone if observed == d else
                            replace(wide, H=wide.H[:observed], D=wide.D[:observed]))
        if models[name].H.shape[0] != emitted:
            raise DiagnosticError(f'{name}: emission width disagrees with the seal')
        laws[name] = (core_law if filter_model is backbone else
                      _freeze(filter_model, conditioning[:, :observed], origins_local, ev['causality_tolerance']))
    seed_keys = tuple((previous['seed'], fish_index, 5, i) for i in origins.tolist())
    rng = np.random.default_rng(np.random.SeedSequence([previous['seed'], fish_index, 100]))
    bootstrap = np.array([circular_block_indices(len(origins), ev['bootstrap_block_windows'], rng)
                          for _ in range(ev['bootstrap_resamples'])])
    parts = [core.scaler.center, core.scaler.sd, core.basis, core.latent_sd, extra_basis, extra_sd,
             bias, np.asarray(seed_keys), bootstrap]
    for p in maps.values():
        parts.extend((p.center, p.scale, p.slope, p.intercept, p.sd))
    for decoder in static.values():
        parts.extend((decoder.center, decoder.scale, decoder.intercept, decoder.weight))
    for name, m in models.items():
        law = laws[name]
        parts.extend((m.F, m.c, m.H, m.L, m.D, law.means, law.covs))
    receipt = {'event': 'freeze_predictive_laws', 'fish': trace.fish, 'sha256': _digest(parts),
               'dynamics_sha256': _digest((backbone.F, backbone.c, backbone.L @ backbone.L.T)),
               'bootstrap_index_sha256': _digest((bootstrap,)), 'seed_keys': seed_keys,
               'prefix_max_error': {key: law.prefix_max_error for key, law in laws.items()}}
    fit = {name: item.detail for name, item in fits.items()}
    fit['free12']['dynamics_sha256'] = receipt['dynamics_sha256']
    for name, model in models.items():
        if model is wide:
            fit[name] = {'state_dimension': len(model.F), 'radius': fit['free12']['radius'],
                         'dynamics_sha256': receipt['dynamics_sha256']}
    return _Prepared(models, laws, maps, static, oracle_chart, seed_keys, bootstrap, fit, receipt)


def _energy(target, probes, normals, standard_noise):
    noise = standard_noise * probes.sd
    draws = len(noise)
    flat_noise, flat_target = noise.reshape(draws, -1), target.ravel()
    return SharedEnergy(normals, flat_noise @ flat_noise.T, (noise @ probes.slope.T).reshape(draws, -1),
                        flat_noise @ flat_target, (target @ probes.slope.T).ravel(), float(flat_target @ flat_target),
                        np.triu_indices(draws, 1), np.sqrt(target.size))


def _draws(rng, count, frames, core, wide, probes):
    narrow = rng.standard_normal((count, frames * core))
    noise = rng.standard_normal((count, frames, probes))
    tail = rng.standard_normal((count, frames, wide - core))
    nested = np.concatenate((narrow.reshape(count, frames, core), tail), axis=2).reshape(count, -1)
    return {core: narrow, wide: nested}, noise


def _paired(base, candidate, indices, *, relative=False):
    diff = base - candidate
    gain, draws = diff.mean(), diff[indices].mean(axis=1)
    if relative:
        levels = base[indices].mean(axis=1)
        if base.mean() <= 0 or np.any(levels <= 0):
            return None
        gain *= 100 / base.mean()
        draws *= 100 / levels
    return {'gain': float(gain), 'window_block_percentiles_95': np.quantile(draws, [0.025, 0.975]).tolist()}


def _comparisons(values, oracle, bootstrap, archived, columns, previous, cfg):
    joint = columns.index(f'joint_nll_per_probe_frame_h{previous["evaluation"]["horizon"]}')
    es, vario, mse = (columns.index(k) for k in ('path_es', 'cross_lag_variogram', 'probe_mse'))
    candidate = cfg['decision']['primary_candidate']
    anchors = cfg['decision']['historical_baselines']
    pairs = [('free12', 'wide32_obs8'), ('wide32_obs8', 'wide32_obs16'),
             ('wide32_obs8', candidate), ('wide32_obs16', candidate)]
    pairs.extend((anchor, candidate) for anchor in anchors)
    pairs.extend((('mem8x4', 'mem8x4_corrected'), ('core8', 'mem8x4_corrected'),
                  ('mem8x4_corrected', 'free12'), ('mem8x4_corrected', 'ar4')))
    scores = {name: x[:, [joint, es, vario]] for name, x in values.items()}
    old_cols = _column_order(previous['evaluation']['nll_prefixes'])
    for name in ('core8', 'mem8x4'):
        idx = [old_cols.index(columns[k]) for k in (joint, es, vario)]
        scores[name] = np.asarray(archived[name])[:, idx]
    effects = {}
    for base, new in pairs:
        b, a = scores[base].T, scores[new].T
        item = {'nll55': _paired(b[0], a[0], bootstrap),
                'path_es_gain_percent': _paired(b[1], a[1], bootstrap, relative=True),
                'variogram': _paired(b[2], a[2], bootstrap)}
        if base in values and new in values:
            item['probe_mse_gain_percent'] = _paired(values[base][:, mse], values[new][:, mse], bootstrap, relative=True)
        effects[f'{new}_over_{base}'] = item
    first, *wider = oracle
    ora = {f'{width}_over_{first}': _paired(oracle[first], oracle[width], bootstrap, relative=True) for width in wider}
    return effects, ora


def _score(trace, pre, cfg, previous, origins, reference):
    ev = previous['evaluation']
    h, prefixes = ev['horizon'], ev['nll_prefixes']
    labels = list(map(str, prefixes))
    core, _, wide = cfg['model']['observation_dimensions']
    pm = pre.maps[core]
    lo = previous['information']['score_frames'][0]
    standardized = (trace.read_targets('score') - pm.center) / pm.scale
    columns = tuple(f'joint_nll_per_probe_frame_h{p}' for p in prefixes) + ('path_es', 'cross_lag_variogram', 'probe_mse')
    values = {arm: np.empty((len(origins), len(columns))) for arm in pre.models}
    oracle = {width: np.empty(len(origins)) for width in pre.static}
    archived = reference['per_origin']
    replay_error = dict.fromkeys(REPLAY, 0.0)
    for i, t in enumerate(origins - lo):
        at = slice(t + 1, t + 1 + h)
        truth = standardized[at]
        rng = np.random.default_rng(np.random.SeedSequence(pre.seed_keys[i]))
        normals, noise = _draws(rng, ev['draws'], h, core, wide, truth.shape[1])
        targets = {width: truth - p.intercept for width, p in pre.maps.items()}
        energy = {w: _energy(y, pre.maps[w], normals[w], noise) for w, y in targets.items()}
        for name, model in pre.models.items():
            law, width = pre.laws[name], len(model.H)
            p, y = pre.maps[width], targets[width]
            fc = chart_path(model, law.means[i], law.covs[i], h)
            full, projected = projected_nll(fc, p, y, prefixes)
            full_scores = [full[k] for k in labels]
            path_es = energy[width].score(fc, p)
            variogram = cross_variogram(fc, p, y, ev['variogram_lags'])
            error = y - fc.mean @ p.slope
            values[name][i] = [*full_scores, path_es, variogram, np.square(error).mean()]
            if name in replay_error:
                same = np.asarray([*full_scores, *(projected[k] for k in labels), path_es, variogram])
                replay_error[name] = max(replay_error[name], float(np.max(np.abs(same - archived[name][i]))))
        for width, decode in pre.static.items():
            oracle[width][i] = np.square(truth - decode(pre.oracle_chart[at, :width])).mean()
    if not all(np.isfinite(v).all() for v in (*values.values(), *oracle.values())):
        raise DiagnosticError(f'{trace.fish}: nonfinite score')
    if max(replay_error.values()) > 1e-9:
        raise DiagnosticError(f'{trace.fish}: NL4-B reference replay changed: {replay_error}')
    effects, ora = _comparisons(values, oracle, pre.bootstrap, archived, columns, previous, cfg)
    return {'fish': trace.fish, 'fit': pre.fit, 'score_columns': columns, 'freeze_sha256': pre.receipt['sha256'],
            'reference_max_abs_error': replay_error, 'per_origin': {k: v.tolist() for k, v in values.items()},
            'mean_by_arm': {k: dict(zip(columns, v.mean(axis=0).tolist(), strict=True)) for k, v in values.items()},
            'oracle_mse_per_origin': {str(k): v.tolist() for k, v in oracle.items()},
            'oracle_mse': {str(k): float(v.mean()) for k, v in oracle.items()}, 'comparisons': effects,
            'oracle_comparisons': ora}


def _decision(rows, spec):
    def gain(a, minimum=0.0):
        return a is not None and a['gain'] > 0 and a['gain'] >= minimum and a['window_block_percentiles_95'][0] > 0

    def eligible(key):
        def passes(item):
            energy = item['path_es_gain_percent']
            return (gain(item['nll55'], spec['min_nll_gain']) and energy is not None
                    and energy['window_block_percentiles_95'][0] >= -spec['path_es_max_relative_loss_percent'])
        return all(passes(row['comparisons'][key]) for row in rows)

    main = {base: eligible(f'{spec["primary_candidate"]}_over_{base}') for base in spec['historical_baselines']}
    return {'passes_by_baseline': main, 'joint_forecast_pass': all(main.values()),
            'output_redesign_pass': eligible('wide32_obs8_over_free12'),
            'added_conditioning_pass': eligible('wide32_obs32_over_wide32_obs8'),
            'oracle_headroom_pass': all(gain(row['oracle_comparisons']['32_over_8'],
                                             spec['oracle_min_relative_mse_gain_percent']) for row in rows),
            'corrected_memory_direction_supported': {
                key: all(gain(row['comparisons'][key]['nll55']) for row in rows) for key in (
                    'mem8x4_corrected_over_mem8x4', 'mem8x4_corrected_over_core8',
                    'free12_over_mem8x4_corrected', 'ar4_over_mem8x4_corrected')}}


def _run(root, cfg, previous, data, panels, fit_cfg, reference, ledger):
    origins = _origins(previous)
    info = previous['information']
    with ExitStack() as stack:
        traces = []
        for entry in data['fish']:
            ids = panels[entry['id']]
            base = stack.enter_context(parent.io.admit(root, data, entry, ids, info, ledger))
            traces.append(parent._ScoreTrace(base._dataset, base.fish, ids, info, ledger))
        states = []
        for i, trace in enumerate(traces):
            state = _prepare(trace, i, cfg, previous, fit_cfg, origins)
            states.append(state)
            ledger.append(state.receipt)
            print(f'[NL4 observation] {trace.fish}: frozen', flush=True)
        for trace in traces:
            trace.release_targets()
        rows = []
        for trace, state, prior in zip(traces, states, reference, strict=True):
            rows.append(_score(trace, state, cfg, previous, origins, prior))
            print(f'[NL4 observation] {trace.fish}: scored {len(origins)} windows', flush=True)
    equal = {name: {key: float(np.mean([row['mean_by_arm'][name][key] for row in rows]))
                    for key in rows[0]['score_columns']} for name in rows[0]['mean_by_arm']}
    return {'origins': origins.tolist(), 'fish': rows, 'equal_fish_mean_by_arm': equal,
            'decision': _decision(rows, cfg['decision'])}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    cfg = contract.pinned_json(PROTOCOL)
    raw = (contract.ROOT / cfg['artifacts']['execution_lock']).read_bytes()
    digests = code_digests()
    validate_lock(cfg, json.loads(raw), digests, parent.runtime_identity())
    previous, data, panels, fit_cfg, archive = input_contract(cfg, digests)
    path = contract.ROOT / cfg['artifacts']['result']
    ledger = []
    result = {'schema': RESULT_SCHEMA, 'protocol': PROTOCOL, 'execution_lock_sha256': sha256(raw).hexdigest(),
              'blind_6': False, 'nl3_executed': False, 'promotion': 'none', 'ledger': ledger}
    with path.open('x', encoding='utf-8') as output:
        try:
            result.update(_run(Path.home() / parent.CACHE, cfg, previous, data, panels, fit_cfg, archive, ledger),
                          status='complete')
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            result.update(status='failed_closed', failure=str(exc))
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    if result['status'] != 'complete':
        raise SystemExit(result['failure'])
    print(f'[NL4 observation] complete: {path.name}', flush=True)


if __name__ == '__main__':
    main()
