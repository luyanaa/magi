"""NL4-A development-lane checks using tracked receipts and synthetic HDF5 only."""
from copy import deepcopy
from hashlib import sha256

import h5py
import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract, nl4_a_zebrafish_dev as dev
from experiments.magi_hg_round.nl0_residual_diagnostics import DiagnosticError
from experiments.magi_hg_round.nl1_chart import fit_chart
from experiments.magi_hg_round.nl4_a_models import ARMS, simulate, synthetic_law


@pytest.fixture
def tiny():
    cfg = contract.pinned_json(dev.PROTOCOL)
    synth = contract.pinned_json(cfg['parents']['synthetic_protocol'])
    cfg['information'].update(fit_frames=[0, 448], score_frames=[496, 624],
                              unused_calibration_frames=[464, 476], embargo_frames=[[448, 464], [476, 496]])
    cfg['evaluation'].update(horizon=12, nll_prefixes=[1, 4, 12], windows=3, draws=8, first_origin=527,
                             bootstrap_block_windows=2, bootstrap_resamples=16)
    spec = deepcopy(synth['training'])
    spec['em']['max_iterations'] = 2
    return cfg, {'training': spec, 'warmup_frames': 32}, synthetic_law(synth, 'coupled_memory')


def _fixture_pair(root, tiny, *, poison=False):
    cfg, _, law = tiny
    info = cfg['information']
    out = {'dataset': 'traces', 'dtype': 'float32', 'fish': []}
    panels = {}
    score_start, end = info['score_frames']
    for i, fish in enumerate(dev.FISH):
        rng = np.random.default_rng(53+i)
        x = simulate(law, end, rng)
        cx = x @ rng.normal(size=(8, 16)) + 0.2*rng.normal(size=(end, 16))
        probes = x @ rng.normal(size=(8, 24)) + 0.3*rng.normal(size=(end, 24))
        for lo, hi in (info['unused_calibration_frames'], *info['embargo_frames']):
            cx[lo:hi] = probes[lo:hi] = np.nan
        if poison:
            cx[dev._origins(cfg)[-1]+1:] += 31   # Future of every frozen origin.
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
        assert tuple(e['fish'] for e in ledger[:first_score] if e['event'] == 'freeze_predictive_laws') == dev.FISH
        for fish in dev.FISH:
            assert [(e['phase'], e['role'], e['frames_half_open']) for e in ledger
                    if e['event'] == 'decode_slice' and e['fish'] == fish] == [
                ('fit', 'context', [0,448]), ('fit', 'probe', [0,448]),
                ('score', 'context', [496,624]), ('score', 'probe', [496,624])]
    for base, changed in zip(runs[0]['fish'], runs[1]['fish'], strict=True):
        assert base['freeze_sha256'] == changed['freeze_sha256']
        assert changed['mean_by_arm']['ar2']['path_es'] > base['mean_by_arm']['ar2']['path_es']
        a, b = map(np.asarray, (base['per_origin']['m3'], base['per_origin']['ar2']))
        gap = a-b
        np.testing.assert_allclose(24*gap[:, :3], 8*gap[:, 3:6], atol=1e-12, rtol=0)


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
    data['fish'][1]['traces_sha256'] = '0'*64
    ledger = []
    with pytest.raises(DiagnosticError, match='trace SHA-256 mismatch'):
        dev._run(root, cfg, data, panels, spec, ledger)
    assert [e['event'] for e in ledger] == ['trace_admitted']


def test_protocol_binds_exact_receipts_and_rejects_scope_expansion():
    cfg = contract.pinned_json(dev.PROTOCOL)
    hashes = dev.code_digests()
    data, panels, fit = dev._input_contract(cfg, hashes)
    assert tuple(x['file'] for x in data['fish']) == tuple(cfg['files'])
    assert fit['training']['em']['max_iterations'] == 60
    assert set(panels[dev.FISH[0]]['context']).isdisjoint(panels[dev.FISH[0]]['probe'])
    assert dev._origins(cfg)[[0, -1]].tolist() == [5159, 7469]
    cfg['files'].append('extra/traces.h5')
    with pytest.raises(DiagnosticError, match='scope'):
        dev._input_contract(cfg, hashes)


def test_execution_lock_rejects_signal_receipt_and_mutated_source():
    cfg = contract.pinned_json(dev.PROTOCOL)
    identity = {'threads': dict.fromkeys(dev.THREADS, '1'), 'hdf5_plugin_path': '',
                'blas': {'name': 'test-openblas'}}
    hashes = {'runner.py': 'original'}
    test = {'files': list(dev.TESTS), 'exit_code': 0, 'passed': 1, 'real_signal_access': False}
    lock = {'schema': dev.LOCK_SCHEMA, 'protocol': dev.PROTOCOL, 'fish': list(dev.FISH), 'blind_6': False,
            'result_path': cfg['artifacts']['result'], 'code_sha256': hashes, 'runtime': identity,
            'synthetic_verification': test}
    dev._validate_lock(cfg, lock, hashes, identity)
    with pytest.raises(DiagnosticError, match='lock'):
        dev._validate_lock(cfg, lock, {'runner.py': 'mutated'}, identity)
    test['real_signal_access'] = True
    with pytest.raises(DiagnosticError, match='lock'):
        dev._validate_lock(cfg, lock, hashes, identity)


def test_probe_map_preserves_frozen_affine_readout(tiny):
    cfg, _, _ = tiny
    rng = np.random.default_rng(331)
    x = rng.normal(size=(300, 16))
    y = x @ rng.normal(size=(16, 24)) + 4 + rng.normal(size=(300, 24))
    chart = fit_chart(x, y, cfg)
    score = dev._probe_map(chart)
    chart_x = rng.normal(size=(19, 8))
    np.testing.assert_allclose(chart_x @ score.slope + score.intercept, chart.decode_mean(chart_x), atol=1e-14)
    np.testing.assert_allclose(score.center_targets(y), chart.probe_scale(y)-score.intercept, atol=1e-14)


def test_paired_percentiles_use_one_anchor_resample_for_all_arms():
    ev = {'nll_prefixes': [1], 'anchors': ['ar2']}
    columns = dev._column_order(ev['nll_prefixes'])
    scores = np.ones((len(ARMS), 2, len(columns)))
    scores[ARMS.index('ar2'), :, -2] = [2, 6]
    scores[ARMS.index('m3'), :, -2] = [1, 2]
    _, margins = dev._report(scores, np.array([[0, 0], [1, 1], [0, 1]]), columns, ev)
    stats = margins['ar2']['m3']['path_es_percent']
    assert stats['gain'] == 62.5
    assert stats['window_block_percentiles_95'] == pytest.approx([50.625, 66.4583333333333])
