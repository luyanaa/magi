"""NL4-B runner checks using tracked receipts and synthetic HDF5 only."""
from copy import deepcopy
from hashlib import sha256

import h5py
import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import nl4_b_zebrafish_dev as dev
from experiments.magi_hg_round.nl0_residual_diagnostics import DiagnosticError
from experiments.magi_hg_round.nl4_a_models import simulate, synthetic_law
from experiments.magi_hg_round.nl4_b_models import ARMS


@pytest.fixture
def tiny():
    cfg = contract.pinned_json(dev.PROTOCOL)
    synthetic = contract.pinned_json(cfg['parents']['synthetic_protocol'])
    cfg['information'].update(fit_frames=[0, 448], score_frames=[496, 624],
                              unused_calibration_frames=[464, 476], embargo_frames=[[448, 464], [476, 496]])
    cfg['evaluation'].update(horizon=12, nll_prefixes=[1, 4, 12], windows=3, draws=8, first_origin=527,
                             bootstrap_block_windows=2, bootstrap_resamples=16)
    training = deepcopy(synthetic['training'])
    training['em']['max_iterations'] = 2
    return cfg, {'training': training, 'warmup_frames': 32}, synthetic_law(synthetic, 'coupled_memory')


def _fixture_pair(root, tiny, *, poison=False):
    cfg, _, law = tiny
    info = cfg['information']
    out = {'dataset': 'traces', 'dtype': 'float32', 'fish': []}
    panels = {}
    score_start, end = info['score_frames']
    for i, fish in enumerate(dev.FISH):
        rng = np.random.default_rng(53 + i)
        x = simulate(law, end, rng)
        cx = x @ rng.normal(size=(8, 16)) + 0.2 * rng.normal(size=(end, 16))
        probes = x @ rng.normal(size=(8, 24)) + 0.3 * rng.normal(size=(end, 24))
        for lo, hi in (info['unused_calibration_frames'], *info['embargo_frames']):
            cx[lo:hi] = probes[lo:hi] = np.nan
        if poison:
            cx[dev._origins(cfg)[-1] + 1:] += 31
            probes[score_start:] += 3
        blob = np.column_stack((cx, probes)).T.astype('float32')
        file = root / fish / 'traces.h5'
        file.parent.mkdir(parents=True)
        with h5py.File(file, 'w') as f:
            f['traces'] = blob
        panel = {'context': list(range(16)), 'probe': list(range(16, 40))}
        panels[fish] = panel
        out['fish'].append({'id': fish, 'file': f'{fish}/traces.h5', 'shape': list(blob.shape),
                            'traces_sha256': sha256(file.read_bytes()).hexdigest(),
                            **{f'{k}_panel_sha256': dev.io._panel_digest(ids) for k, ids in panel.items()}})
    return out, panels


def test_global_freeze_excludes_heldout_probes_and_future_context(tmp_path, tiny):
    cfg, spec, _ = tiny
    runs, ledgers = [], []
    for poison in (False, True):
        root = tmp_path.resolve() / str(poison)
        inputs = _fixture_pair(root, tiny, poison=poison)
        ledger = []
        runs.append(dev._run(root, cfg, *inputs, spec, ledger))
        ledgers.append(ledger)
    for ledger in ledgers:
        first_score = next(i for i, e in enumerate(ledger) if e['event'] == 'decode_slice'
                           and (e['phase'], e['role']) == ('score', 'probe'))
        assert tuple(e['fish'] for e in ledger[:first_score]
                     if e['event'] == 'freeze_predictive_laws') == dev.FISH
        for fish in dev.FISH:
            assert [(e['phase'], e['role'], e['frames_half_open']) for e in ledger
                    if e['event'] == 'decode_slice' and e['fish'] == fish] == [
                ('fit', 'context', [0, 448]), ('fit', 'probe', [0, 448]),
                ('score', 'context', [496, 624]), ('score', 'probe', [496, 624])]
    for base, changed in zip(runs[0]['fish'], runs[1]['fish'], strict=True):
        assert base['freeze_sha256'] == changed['freeze_sha256']
        for arm in ARMS:
            assert not np.array_equal(np.asarray(base['per_origin'][arm]), np.asarray(changed['per_origin'][arm]))
    assert runs[0]['decision']['label'] in {
        'lagged_linear_dominates', 'memory_structure_dominates', 'capacity_without_structure',
        'no_equal_state_gain', 'mixed'}


def test_score_trace_denies_calibration_and_one_fish_release(tmp_path, tiny):
    cfg, _, _ = tiny
    root = tmp_path.resolve()
    data, panels = _fixture_pair(root, tiny)
    entry = data['fish'][0]
    fish = entry['id']
    ledger = []
    with dev.io.admit(root, data, entry, panels[fish], cfg['information'], ledger) as base:
        trace = dev._ScoreTrace(base._dataset, fish, panels[fish], cfg['information'], ledger)
        trace.read_fit()
        trace.read_context('score')
        ledger.append({'event': 'freeze_predictive_laws', 'fish': fish})
        with pytest.raises(DiagnosticError, match='both predictive laws'):
            trace.release_targets()
        with pytest.raises(DiagnosticError, match='not authorized'):
            trace.read_targets('score')
        with pytest.raises(DiagnosticError, match='does not decode calibration'):
            trace.read_context('calibration')


def test_bad_second_trace_stops_before_any_panel_decode(tmp_path, tiny):
    cfg, spec, _ = tiny
    root = tmp_path.resolve()
    data, panels = _fixture_pair(root, tiny)
    data['fish'][1]['traces_sha256'] = '0' * 64
    ledger = []
    with pytest.raises(DiagnosticError, match='trace SHA-256 mismatch'):
        dev._run(root, cfg, data, panels, spec, ledger)
    assert [e['event'] for e in ledger] == ['trace_admitted']


def test_protocol_binds_exact_receipts_and_rejects_scope_expansion():
    cfg = contract.pinned_json(dev.PROTOCOL)
    hashes = dev.code_digests()
    data, panels, fit, reference = dev._input_contract(cfg, hashes)
    assert reference['status'] == 'complete'
    assert tuple(cfg['training']['arm_order']) == ARMS
    assert fit['training']['em']['max_iterations'] == 60
    assert reference['execution_lock_sha256'] == cfg['parents']['nl4a_lock']['sha256']
    assert set(panels[dev.FISH[0]]['context']).isdisjoint(panels[dev.FISH[0]]['probe'])
    assert dev._origins(cfg)[[0, -1]].tolist() == [5159, 7469]
    for mutate in (lambda c: c['training'].__setitem__('arm_order', ['core8']),
                   lambda c: c['evaluation'].__setitem__('anchors', ['ar4']),
                   lambda c: c.__setitem__('fish', ['other'])):
        broken = deepcopy(cfg)
        mutate(broken)
        with pytest.raises(DiagnosticError, match='binding'):
            dev._input_contract(broken, hashes)


def test_execution_lock_rejects_signal_receipt_and_mutated_source():
    cfg = contract.pinned_json(dev.PROTOCOL)
    identity = {'threads': dict.fromkeys(dev.THREADS, '1'), 'hdf5_plugin_path': '',
                'blas': {'name': 'test-openblas'}}
    hashes = {'runner.py': 'original'}
    receipt = {'files': list(dev.TESTS), 'exit_code': 0, 'passed': 1, 'real_signal_access': False}
    lock = {'schema': dev.LOCK_SCHEMA, 'protocol': dev.PROTOCOL, 'fish': list(dev.FISH), 'blind_6': False,
            'result_path': cfg['artifacts']['result'], 'code_sha256': hashes, 'runtime': identity,
            'synthetic_verification': receipt}
    dev._validate_lock(cfg, lock, hashes, identity)
    with pytest.raises(DiagnosticError, match='lock'):
        dev._validate_lock(cfg, lock, {'runner.py': 'mutated'}, identity)
    receipt['real_signal_access'] = True
    with pytest.raises(DiagnosticError, match='lock'):
        dev._validate_lock(cfg, lock, hashes, identity)


def test_reproduction_gate_accepts_exact_replay_and_rejects_drift(tmp_path, tiny):
    cfg, spec, _ = tiny
    root = tmp_path.resolve()
    data, panels = _fixture_pair(root, tiny)
    run = dev._run(root, cfg, data, panels, spec, [])
    rows = run['fish']
    reference = {'score_columns': list(run['score_columns']), 'fish': [
        {'fish': row['fish'],
         'per_origin': {old: deepcopy(row['per_origin'][arm]) for arm, old in dev.REPRODUCED.items()},
         'fit': {old: deepcopy(row['fit'][arm]) for arm, old in dev.REPRODUCED.items()}}
        for row in rows]}
    report = dev._check_reproduction(rows, reference)
    assert report['max_score_deviation'] == 0.0
    assert report['max_metadata_deviation'] == 0.0
    reference['fish'][0]['per_origin']['m1'][0][0] += 1e-6
    with pytest.raises(DiagnosticError, match='deviates'):
        dev._check_reproduction(rows, reference)


def _synthetic_rows(table):
    per = {arm: [[value, value] for _ in range(3)] for arm, value in table.items()}
    fit = {'mem8x4': {'fit_loglik_trace': [-1.0]}, 'free12': {'fit_loglik_trace': [-0.5]}}
    return {'fish': 'synthetic', 'per_origin': per, 'fit': fit}


def test_decision_labels_follow_the_sealed_order():
    columns = ('joint_nll_per_probe_frame_h12', 'path_es')
    boot = np.array([np.arange(3)])
    cfg = {'evaluation': {'horizon': 12}}

    def label(table):
        rows = [_synthetic_rows(table), _synthetic_rows(table)]
        return dev._decide(rows, [boot, boot], columns, cfg)

    base = {'core8': 2.0, 'mem8x4': 1.9, 'free12': 1.8, 'ar4': 2.1, 'sp': 2.2}
    assert label(base)['label'] == 'capacity_without_structure'
    assert label({**base, 'ar4': 1.7})['label'] == 'lagged_linear_dominates'
    assert label({**base, 'mem8x4': 1.7})['label'] == 'memory_structure_dominates'
    assert label({'core8': 1.7, 'mem8x4': 1.8, 'free12': 1.8, 'ar4': 1.9, 'sp': 2.0})['label'] == 'no_equal_state_gain'
