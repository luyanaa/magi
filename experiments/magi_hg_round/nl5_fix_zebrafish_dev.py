"""Sealed development-only kernel-instrument repair audit on the two development fish.

Re-tests ONLY the NL5 claims invalidated by the shared-bandwidth defect: the static
kernel-oracle attribution (per-input bandwidths, blocked-CV selection, nested
linear+kernel-residual construction) and the lin8 kernel emission (same repairs plus
honest out-of-fold residual noise). The lin8 affine arm is a deterministic replay guard
against the NL5 archive, not a candidate. Chart nonlinearity is not re-tested.
"""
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
from . import nl5_nonlin_zebrafish_dev as nl5dev
from . import nl5_kernel as kernel
from . import nl5_fix_kernel as fix
from .nl0_residual_diagnostics import DiagnosticError, _fit_affine
from .nl0_zebrafish_diagnostics import _basis, _rows
from .nl1_chart import _observation_sd, fit_chart
from .nl2_analysis import circular_block_indices
from .nl4_a_models import _augmented, _gle, transition_radius
from .nl4_a_scoring import ProbeMap, chart_path, cross_variogram, projected_nll
from .nl4_a_zebrafish_dev import _column_order, _digest, _origins, _power_norm

PROTOCOL = {
    'path': 'results/magi_hg/nl5_fix_zebrafish_dev_v1_protocol.json',
    'sha256': '8b614301487802bd875fdb07d1da9db1a38eb2b8a9efe6ab12730581001a23f3',
    'commit': '2d0da2cf1000661bd63043a67bc440e3e1e0f5af',
}
LOCK_SCHEMA = 'magi_hg.nl5_fix.zebrafish_dev.execution_lock.v1'
RESULT_SCHEMA = 'magi_hg.nl5_fix.zebrafish_dev.result.v1'
SOURCES = (*nl5dev.SOURCES, nl4b.LOCAL + 'nl5_fix_kernel.py', nl4b.LOCAL + 'nl5_fix_zebrafish_dev.py')
TESTS = (*nl5dev.TESTS, 'tests/test_magi_hg_nl5_fix_zebrafish_dev.py')
RIDGE_RELATIVE = 1e-3
SD_FLOOR = 1e-4
REPLAY_TOLERANCE = 1e-9
AFFINE_ORACLES = ('aff_lin8', 'aff_pc32', 'aff_raw512')
PURE_ORACLES = ('ker_pc32', 'ker_raw512')
NESTED_ORACLES = ('nest_pc32', 'nest_raw512')
ORACLE_INPUT_OF = {'aff_lin8': 'lin8', 'aff_pc32': 'pc32', 'aff_raw512': 'raw512',
                   'ker_pc32': 'pc32', 'ker_raw512': 'raw512',
                   'nest_pc32': 'pc32', 'nest_raw512': 'raw512', 'nest_delay32': 'delay32'}
ORACLE_PAIRS = (('aff_pc32', 'nest_pc32'), ('aff_raw512', 'nest_raw512'),
                ('aff_pc32', 'ker_pc32'), ('aff_raw512', 'ker_raw512'),
                ('nest_pc32', 'nest_delay32'), ('aff_lin8', 'aff_pc32'), ('aff_lin8', 'aff_raw512'))


def code_digests():
    return {path: sha256((contract.ROOT / path).read_bytes()).hexdigest() for path in (*SOURCES, *TESTS)}


def validate_lock(cfg, lock, digests, runtime):
    receipt = lock['synthetic_verification']
    if (lock['schema'] != LOCK_SCHEMA or lock['protocol'] != PROTOCOL
            or lock['code_sha256'] != {path: digests[path] for path in SOURCES}
            or lock['test_sha256'] != {path: digests[path] for path in TESTS}
            or receipt.get('status') != 'passed' or runtime != lock['runtime']):
        raise DiagnosticError('NL5-fix execution lock or synthetic receipt mismatch')


def input_contract(cfg, digests):
    pins = cfg['parents']
    nl5_protocol, nl5_lock, nl5_result = (contract.pinned_json(pins[key])
                                          for key in ('protocol', 'execution_lock', 'result'))
    if (cfg['fish'] != list(nl4b.FISH) or cfg['blind_6'] is not False or cfg['promotion'] != 'none'
            or nl5_lock['protocol'] != nl5dev.PROTOCOL or nl5_result['protocol'] != nl5dev.PROTOCOL
            or nl5_result['execution_lock_sha256'] != pins['execution_lock']['sha256']
            or nl5_result['status'] != 'complete' or nl5_result['blind_6'] is not False
            or nl5_result['nl3_executed'] is not False
            or any(digests.get(path) != digest for path, digest in nl5_lock['code_sha256'].items())):
        raise DiagnosticError('NL5-fix scope or audited NL5 nonlinear chain changed')
    references = []
    for row in nl5_result['fish']:
        replay = np.asarray(row['per_origin']['lin8_aff'])
        if replay.shape[1] != len(row['score_columns']):
            raise DiagnosticError(f'{row["fish"]}.lin8_aff: NL5 archive layout changed')
        references.append({'fish': row['fish'], 'nl5_lin8_aff': replay,
                           'score_columns': tuple(row['score_columns'])})
    previous, data, panels, fit_cfg, _ = nl5dev.input_contract(nl5_protocol, digests)
    return previous, data, panels, fit_cfg, references


@dataclass(frozen=True)
class _Prepared:
    model: object
    law: object
    affine_map: object
    readout: object
    oracles: dict
    seed_keys: tuple
    bootstrap: np.ndarray
    fit_detail: dict
    receipt: dict
    hyperparameters: dict


def _hyper_entry(machine):
    return {'sigma': float(machine.sigma), 'gamma0': float(machine.gamma0), 'mult': float(machine.mult),
            'gamma': float(machine.gamma), 'lam': float(machine.lam), 'cv_error': float(machine.cv_error)}


def _prepare(trace, fish_index, cfg, previous, fit_cfg, origins):
    ev = previous['evaluation']
    chart_cfg = previous['chart']
    floor = chart_cfg['scale_floor']
    context, fit_probes = trace.read_fit()
    core = fit_chart(context, fit_probes, previous)
    z_fit = core.scaler(context)
    basis32 = _basis(z_fit, 32, chart_cfg['pca_resolution_relative'])
    proj32_fit = _rows(z_fit, basis32)
    pc32_scale = np.maximum(proj32_fit.std(axis=0), floor)
    pc32_fit = proj32_fit / pc32_scale
    lin8_fit = core.latent(context)
    scaled_probe_fit = core.probe_scale(fit_probes)
    n_fit = len(z_fit)

    idx = fix.center_indices(n_fit)
    folds = fix.fold_blocks(len(idx))
    target_centers = scaled_probe_fit[idx]

    # affine probe map on lin8 (replay guard arm), identical to NL5's construction
    affine = _fit_affine(lin8_fit.copy(order='C'), scaled_probe_fit, chart_cfg)
    sd8 = _observation_sd(scaled_probe_fit - affine(lin8_fit), SD_FLOOR)
    slope8 = affine.weight / affine.scale[:, None]
    intercept8 = affine.intercept - affine.center @ slope8
    pm8 = ProbeMap.from_parameters(slope8, intercept8, core.probe_scale.center, core.probe_scale.sd, sd8)

    # kernel emission readout on lin8 with per-input bandwidth and blocked CV
    readout = fix.ReducedKernelRidge(lin8_fit[idx], target_centers, folds)
    readout_sd = readout.residual_sd(SD_FLOOR)

    # static oracles
    fit_inputs = {'lin8': lin8_fit, 'pc32': pc32_fit, 'raw512': z_fit}
    delay_fit = np.concatenate([pc32_fit[:-1], pc32_fit[1:]], axis=1)
    # delay row i holds fit rows (i, i+1); it predicts the probe at fit row i+1
    oracles, hyper = {}, {}
    for key in AFFINE_ORACLES:
        inp = ORACLE_INPUT_OF[key]
        slope, shift = kernel.affine_oracle_fit(fit_inputs[inp], scaled_probe_fit, RIDGE_RELATIVE)
        oracles[key] = ('affine', inp, slope, shift)
    for key in PURE_ORACLES:
        inp = ORACLE_INPUT_OF[key]
        machine = fix.ReducedKernelRidge(fit_inputs[inp][idx], target_centers, folds)
        oracles[key] = ('kernel', inp, machine)
        hyper[key] = _hyper_entry(machine)
    for key in NESTED_ORACLES:
        inp = ORACLE_INPUT_OF[key]
        slope, shift, machine = fix.nested_oracle_fit(fit_inputs[inp], scaled_probe_fit, idx,
                                                      fit_inputs[inp][idx], target_centers, folds, RIDGE_RELATIVE)
        oracles[key] = ('nested', inp, slope, shift, machine)
        hyper[key] = _hyper_entry(machine)
    # delay32 nested oracle: valid fit rows are 1..n_fit-1; center index 0 drops out
    valid = idx[idx > 0]
    dpos = valid - 1
    dfolds = fix.fold_blocks(len(valid))
    slope, shift, machine = fix.nested_oracle_fit(delay_fit, scaled_probe_fit[1:], dpos,
                                                  delay_fit[dpos], scaled_probe_fit[valid], dfolds, RIDGE_RELATIVE)
    oracles['nest_delay32'] = ('nested', 'delay32', slope, shift, machine)
    hyper['nest_delay32'] = _hyper_entry(machine)
    hyper['lin8_ker_readout'] = _hyper_entry(readout)

    # dynamics on lin8: deterministic replay of the NL5 fit
    spec, warmup = fit_cfg['training'], fit_cfg['warmup_frames']
    x = lin8_fit.copy(order='C')
    fit_result = _augmented(x, _gle(x, warmup, spec), spec)
    m = fit_result.model
    if not all(np.isfinite(v).all() for v in (m.F, m.c, m.H, m.L, m.D)):
        raise ValueError('lin8: nonfinite model')
    radius = transition_radius(m.F)
    if radius > spec['radius_limit'] + 1e-12:
        raise ValueError(f'lin8: transition radius {radius:.9g} exceeds common guard')
    fit_detail = dict(fit_result.detail)
    fit_detail.update(radius=radius, state_dimension=len(m.F),
                      transition_operator_norm=float(np.linalg.norm(m.F, 2)))

    # score-segment input rows
    z_score = core.scaler(trace.read_context('score'))
    proj32_score = _rows(z_score, basis32)
    pc32_score = proj32_score / pc32_scale
    lin8_score = _rows(z_score, core.basis) / core.latent_sd
    score_inputs = {'lin8': lin8_score, 'pc32': pc32_score, 'raw512': z_score,
                    'delay32': np.concatenate([pc32_score[:-1], pc32_score[1:]], axis=1)}

    lo = previous['information']['score_frames'][0]
    law = obs._freeze(m, lin8_score, origins - lo, ev['causality_tolerance'])
    seed_keys = tuple((previous['seed'], fish_index, 5, t) for t in origins.tolist())
    rng = np.random.default_rng(np.random.SeedSequence([previous['seed'], fish_index, 100]))
    bootstrap = np.array([circular_block_indices(len(origins), ev['bootstrap_block_windows'], rng)
                          for _ in range(ev['bootstrap_resamples'])])

    parts = [core.scaler.center, core.scaler.sd, core.basis, core.latent_sd, basis32,
             np.asarray(idx), bootstrap, np.asarray(seed_keys),
             pm8.center, pm8.scale, pm8.slope, pm8.intercept, pm8.sd,
             readout.alpha, readout.center, readout_sd, np.asarray([readout.gamma, readout.lam, readout.mult]),
             m.F, m.c, m.H, m.L, m.D, law.means, law.covs]
    for key, oracle in sorted(oracles.items()):
        if oracle[0] == 'affine':
            parts.extend((oracle[2], oracle[3]))
        elif oracle[0] == 'kernel':
            machine = oracle[2]
            parts.extend((machine.alpha, machine.center, np.asarray([machine.gamma, machine.lam, machine.mult])))
        else:
            machine = oracle[4]
            parts.extend((oracle[2], oracle[3], machine.alpha, machine.center,
                          np.asarray([machine.gamma, machine.lam, machine.mult])))
    receipt = {'event': 'freeze_predictive_laws', 'fish': trace.fish, 'origins': origins.tolist(),
               'sha256': _digest(parts), 'seed_keys': seed_keys,
               'bootstrap_index_sha256': _digest((bootstrap,)),
               'kernel': {'readout': {'sigma': readout.sigma, 'gamma0': readout.gamma0, 'mult': readout.mult,
                                      'gamma': readout.gamma, 'lam': readout.lam},
                          'oracles': {key: {kk: h[kk] for kk in ('sigma', 'gamma0', 'mult', 'gamma', 'lam')}
                                      for key, h in hyper.items() if key != 'lin8_ker_readout'}},
               'prefix_max_error': {'lin8': law.prefix_max_error}}
    fit_detail['max_transition_power_norm'] = _power_norm(m.F, ev['horizon'])
    prepared = _Prepared(m, law, pm8, (readout, readout_sd), oracles, seed_keys, bootstrap,
                         {'lin8': fit_detail}, receipt, hyper)
    return prepared, score_inputs


def _oracle_predict(oracle, rows):
    if oracle[0] == 'affine':
        return rows @ oracle[2] + oracle[3]
    if oracle[0] == 'kernel':
        return oracle[2](rows)
    return rows @ oracle[2] + oracle[3] + oracle[4](rows)


def _score(trace, pre, score_inputs, cfg, previous, origins, reference):
    ev = previous['evaluation']
    h, prefixes = ev['horizon'], ev['nll_prefixes']
    labels = list(map(str, prefixes))
    lo = previous['information']['score_frames'][0]
    pm8 = pre.affine_map
    standardized = (trace.read_targets('score') - pm8.center) / pm8.scale
    columns = _column_order(prefixes) + ('probe_mse',)
    if tuple(columns) != reference['score_columns']:
        raise DiagnosticError(f'{trace.fish}: score column order changed')
    values = np.empty((len(origins), len(columns)))
    kernel_values = np.empty((len(origins), 2))
    oracle_mse = {key: np.empty(len(origins)) for key in pre.oracles}
    replay_error = 0.0
    archived = reference['nl5_lin8_aff']
    triangle = np.triu_indices(ev['draws'], 1)
    readout, readout_sd = pre.readout
    for i, t in enumerate(origins - lo):
        at = slice(t + 1, t + 1 + h)
        truth = standardized[at]
        rng = np.random.default_rng(np.random.SeedSequence(pre.seed_keys[i]))
        normals_by_width, noise = obs._draws(rng, ev['draws'], h, 8, 32, truth.shape[1])
        normals = normals_by_width[8]
        fc = chart_path(pre.model, pre.law.means[i], pre.law.covs[i], h)
        targets = truth - pm8.intercept
        energy = obs._energy(targets, pm8, normals, noise)
        full, projected = projected_nll(fc, pm8, targets, prefixes)
        full_scores = [full[k] for k in labels]
        projected_scores = [projected[k] for k in labels]
        path_es = energy.score(fc, pm8)
        variogram = cross_variogram(fc, pm8, targets, ev['variogram_lags'])
        mse = float(np.square(targets - fc.mean @ pm8.slope).mean())
        row = np.asarray([*full_scores, *projected_scores, path_es, variogram, mse])
        values[i] = row
        replay_error = max(replay_error, float(np.max(np.abs(row - archived[i]))))
        # kernel emission arm on identical draws
        width = 8
        chol = np.linalg.cholesky(fc.cov)
        draws = (normals @ chol.T + fc.mean.ravel()).reshape(ev['draws'], h, width)
        mapped = readout(draws.reshape(-1, width)).reshape(ev['draws'], h, -1)
        k_es = kernel.probe_energy_score(mapped + noise * readout_sd, truth, np.sqrt(truth.size), triangle)
        cov4 = fc.cov.reshape(h, width, h, width)
        mean_path = np.empty((h, len(readout.center)))
        for tt in range(h):
            mean_path[tt] = readout.expected(fc.mean[tt], cov4[tt, :, tt, :])
        kernel_values[i] = [k_es, float(np.square(truth - mean_path).mean())]
        # static oracles (delay32 input rows shift by one: delay row j corresponds to segment frame j+1)
        for key, oracle in pre.oracles.items():
            rows_all = score_inputs[ORACLE_INPUT_OF[key]]
            if ORACLE_INPUT_OF[key] == 'delay32':
                rows = rows_all[at.start - 1:at.stop - 1]
            else:
                rows = rows_all[at]
            oracle_mse[key][i] = float(np.square(truth - _oracle_predict(oracle, rows)).mean())
    if not all(np.isfinite(v).all() for v in (values, kernel_values, *oracle_mse.values())):
        raise DiagnosticError(f'{trace.fish}: nonfinite score')
    if replay_error > REPLAY_TOLERANCE:
        raise DiagnosticError(f'{trace.fish}: NL5 lin8_aff replay changed: {replay_error:.3e}')
    return {'fish': trace.fish, 'fit': pre.fit_detail, 'score_columns': columns,
            'kernel_score_columns': ('path_es', 'probe_mse'),
            'freeze_sha256': pre.receipt['sha256'],
            'hyperparameters': pre.hyperparameters,
            'reference_replay_nl5_max_abs_error': replay_error,
            'per_origin': {'lin8_aff': values.tolist()},
            'per_origin_kernel': {'lin8_ker': kernel_values.tolist()},
            'mean_by_arm': {'lin8_aff': dict(zip(columns, values.mean(axis=0).tolist(), strict=True))},
            'mean_by_arm_kernel': {'lin8_ker': dict(zip(('path_es', 'probe_mse'),
                                                        kernel_values.mean(axis=0).tolist(), strict=True))},
            'oracle_mse_per_origin': {k: v.tolist() for k, v in oracle_mse.items()},
            'oracle_mse': {k: float(v.mean()) for k, v in oracle_mse.items()}}


def _comparisons(rows, bootstraps):
    effects = {}
    for base, cand in (('lin8_aff', 'lin8_ker'),):
        per_fish = []
        for row, bootstrap in zip(rows, bootstraps, strict=True):
            base_es = np.asarray(row['per_origin']['lin8_aff'])[:, row['score_columns'].index('path_es')]
            cand_es = np.asarray(row['per_origin_kernel']['lin8_ker'])[:, 0]
            base_mse = np.asarray(row['per_origin']['lin8_aff'])[:, row['score_columns'].index('probe_mse')]
            cand_mse = np.asarray(row['per_origin_kernel']['lin8_ker'])[:, 1]
            per_fish.append({'fish': row['fish'],
                             'path_es_gain_percent': obs._paired(base_es, cand_es, bootstrap, relative=True),
                             'probe_mse_gain_percent': obs._paired(base_mse, cand_mse, bootstrap, relative=True)})
        effects[f'{cand}_over_{base}'] = per_fish
    oracle = []
    for row, bootstrap in zip(rows, bootstraps, strict=True):
        series = {k: np.asarray(v) for k, v in row['oracle_mse_per_origin'].items()}
        entry = {'fish': row['fish']}
        for base, cand in ORACLE_PAIRS:
            entry[f'{cand}_over_{base}'] = obs._paired(series[base], series[cand], bootstrap, relative=True)
        oracle.append(entry)
    return effects, oracle


def _decision(effects, oracle, spec):
    es = effects['lin8_ker_over_lin8_aff']
    emission_pass = all(item['path_es_gain_percent'] is not None
                        and item['path_es_gain_percent']['gain'] >= spec['es_min_relative_gain_percent']
                        and item['path_es_gain_percent']['window_block_percentiles_95'][0] > 0
                        and item['probe_mse_gain_percent']['window_block_percentiles_95'][0]
                        >= -spec['probe_mse_max_relative_loss_percent']
                        for item in es)

    def margin_gate(item, key):
        m = item[key]
        return (m is not None and m['gain'] >= spec['oracle_min_relative_mse_gain_percent']
                and m['window_block_percentiles_95'][0] > 0)

    oracle_pass = all(margin_gate(item, 'nest_pc32_over_aff_pc32') or margin_gate(item, 'nest_raw512_over_aff_raw512')
                      for item in oracle)
    if oracle_pass and not emission_pass:
        reading = 'nonlinear_information_static_not_exploitable'
    elif not oracle_pass and not emission_pass:
        reading = 'nonlinear_information_scarce_confirmed'
    elif emission_pass:
        reading = 'nonlinear_probe_encoding_on_linear_dynamics'
    else:
        reading = 'mixed'
    return {'oracle_margin_pass': oracle_pass, 'emission_nonlinearity_pass': emission_pass,
            'descriptive_reading': reading,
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
        states, inputs = [], []
        for i, trace in enumerate(traces):
            state, score_inputs = _prepare(trace, i, cfg, previous, fit_cfg, origins)
            states.append(state)
            inputs.append(score_inputs)
            ledger.append(state.receipt)
            print(f'[NL5-fix] {trace.fish}: frozen', flush=True)
        for trace in traces:
            trace.release_targets()
        rows = []
        for trace, state, score_inputs, reference in zip(traces, states, inputs, references, strict=True):
            rows.append(_score(trace, state, score_inputs, cfg, previous, origins, reference))
            print(f'[NL5-fix] {trace.fish}: scored {len(origins)} windows', flush=True)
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
    print(f'[NL5-fix] complete: {path.name}', flush=True)


if __name__ == '__main__':
    main()
