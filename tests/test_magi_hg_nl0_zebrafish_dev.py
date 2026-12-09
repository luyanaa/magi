"""Synthetic NL0 execution checks; empirical trace paths are not opened."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import nl0_zebrafish_dev as runner
from experiments.magi_hg_round import nl0_zebrafish_diagnostics as algo
from experiments.magi_hg_round import nl0_zebrafish_io as io
from experiments.magi_hg_round.nl0_residual_diagnostics import DiagnosticError


@pytest.fixture
def trial():
    p = contract.pinned_json(runner.PROTOCOL)
    p['data']['cache_root_relative_to_home'] = 'synthetic-nl0-cache'
    p['information'].update(fit_frames=[0,160], embargo_frames=[[160,172],[244,256]],
                            calibration_frames=[172,244], score_frames=[256,368],
                            drift_window_frames_including_current=12, fit_origins=[11,159],
                            calibration_origins=[183,243], score_origins=[267,367],
                            score_origin_halves=[[267,317],[317,367]])
    p['backbone']['latent_dimension'] = 3
    p['diagnostics']['variance'].update(residual_dimension=3, min_fit_origins_per_bin=8,
                                        min_scored_origins_per_bin=4, min_score_half_origins_per_bin=2)
    p['execution_preflight']['prefix_cuts_relative_to_calibration_or_score'] = [19,36,55]
    p['panels'].update(context_size=10, hidden_probe_size=12)
    return p


def _fixture_file(root, p, index, *, probe_poison=None):
    rng = np.random.default_rng(419+index)
    x = rng.normal(size=(368,10))
    for t in range(1,len(x)):
        x[t] += 0.6*x[t-1]
    y = x @ rng.normal(size=(10,12)) + 0.3*rng.normal(size=(368,12))
    for a,b in p['information']['embargo_frames']:
        x[a:b] = y[a:b] = np.nan
    if probe_poison is not None:
        for k in ('calibration_frames', 'score_frames'):
            y[slice(*p['information'][k])] = probe_poison
    source = p['data']['fish'][index]
    source['shape'] = [22,368]
    path = root / source['file']
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as h:
        h['traces'] = np.column_stack((x,y)).T.astype(np.float32)
    source['traces_sha256'] = sha256(path.read_bytes()).hexdigest()
    panels = {'context': list(range(10)), 'probe': list(range(10,22))}
    for role, ids in panels.items():
        source[f'{role}_panel_sha256'] = io._panel_digest(ids)
    return source, panels


def test_full_replay_reads_only_exact_slices_after_fitting_and_forecasts(tmp_path, monkeypatch, trial):
    home = tmp_path.resolve()
    root = home / trial['data']['cache_root_relative_to_home']
    fixtures = [_fixture_file(root, trial, i) for i in range(2)]
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    results, ledger = {}, []
    decision = runner._execute(trial, {s['id']: ids for s,ids in fixtures}, results, ledger)
    freeze = next(i for i,e in enumerate(ledger) if e['event'] == 'all_heldout_forecasts_frozen')
    assert freeze == 10 and ledger[freeze]['replays'] == 4
    assert all(e['event'] == 'trace_admitted' for e in ledger[:2])
    expected = {('fit','context'):[0,160], ('fit','probe'):[0,160],
                ('calibration','context'):[172,244], ('score','context'):[256,368],
                ('calibration','probe'):[184,244], ('score','probe'):[268,368]}
    for fish, result in results.items():
        assert result['fit']['origin_count'] == 148
        assert result['calibration']['whole']['origin_count'] == 60
        assert [h['origin_count'] for h in result['score']['halves']] == [50,50]
        assert all(a['pass'] and a['check_count'] == 9 for a in result['prefix_audits'].values())
        read = [(i,e) for i,e in enumerate(ledger) if e.get('fish') == fish and e['event'] == 'decode_slice']
        assert len(read) == 6 and {(e['phase'], e['role']):e['frames_half_open'] for _,e in read} == expected
        assert all(e['complete'] and ((i > freeze) == (e['role'] == 'probe' and e['phase'] != 'fit')) for i,e in read)
    assert set(decision['flags']['history_mse_gain']['per_fish']) == set(results)


@pytest.mark.parametrize('poison', [np.nan, 100000.0])
def test_heldout_probe_poison_cannot_change_forecast_prefix(tmp_path, trial, poison):
    roots = [tmp_path.resolve() / name for name in ('clean','poison')]
    config = deepcopy(trial)
    data, altered = trial['data'], config['data']
    first, panels = _fixture_file(roots[0], trial, 0)
    second, _ = _fixture_file(roots[1], config, 0, probe_poison=poison)
    info = trial['information']
    with (io.admit(roots[0], data, first, panels, info, []) as a,
          io.admit(roots[1], altered, second, panels, info, []) as b):
        fit_x, fit_y = a.read_fit()
        model, _ = algo.fit(fit_x, fit_y, trial)
        np.testing.assert_array_equal(model.chart.scaler.center, fit_x.mean(axis=0, dtype=np.float64))
        np.testing.assert_array_equal(model.probe_scale.center, fit_y.mean(axis=0, dtype=np.float64))
        b.read_fit()
        for stream in (a,b):
            with pytest.raises(DiagnosticError, match='not yet released'):
                stream.read_targets('score')
            with pytest.raises(DiagnosticError, match='outside the authorized phase'):
                stream.read_context('embargo')
            stream.read_context('calibration')
        original, _ = model.predict(a.read_context('score'), 256)
        poisoned_context = b.read_context('score')
        changed, _ = model.predict(poisoned_context, 256)
        algo._verify_prefix(original, changed, 368)
        assert changed.origins[-1] == 367
        causal = poisoned_context.copy()
        causal[-1] += 10
        different, _ = model.predict(causal, 256)
        assert not np.array_equal(different.means['full'][-1], changed.means['full'][-1])
        algo._verify_prefix(original, different, 367)
        b.release_targets()
        if np.isnan(poison):
            with pytest.raises(DiagnosticError, match='nonfinite'):
                b.read_targets('score')
        else:
            assert np.all(b.read_targets('score') == poison)


@pytest.mark.parametrize('bad', ['digest', 'symlink', 'soft_link', 'external_link', 'virtual', 'external_storage', 'dtype', 'shape'])
def test_admission_denies_unregistered_trace_layouts(tmp_path, trial, bad):
    root = tmp_path.resolve()
    fish = trial['data']['fish'][0]
    path = root / fish['file']
    path.parent.mkdir()
    shape = (22,368)
    fish['shape'] = list(shape)
    with h5py.File(path, 'w') as h:
        if bad == 'soft_link':
            h.create_dataset('internal', shape, dtype='f4')
            h['traces'] = h5py.SoftLink('/internal')
        elif bad == 'external_link':
            h['traces'] = h5py.ExternalLink('not-authorized.h5', '/traces')
        elif bad == 'virtual':
            layout = h5py.VirtualLayout(shape=shape, dtype='f4')
            layout[:] = h5py.VirtualSource('not-authorized.h5', 'traces', shape=shape)
            h.create_virtual_dataset('traces', layout)
        elif bad == 'external_storage':
            h.create_dataset('traces', shape, dtype='f4', external=[('not-authorized.raw',0,np.prod(shape)*4)])
        else:
            h.create_dataset('traces', (22,367) if bad == 'shape' else shape, dtype='f8' if bad == 'dtype' else 'f4')
    fish['traces_sha256'] = '0'*64 if bad == 'digest' else sha256(path.read_bytes()).hexdigest()
    if bad == 'symlink':
        moved = path.rename(path.with_name('other.h5'))
        path.symlink_to(moved)
    ledger = []
    with pytest.raises(DiagnosticError):
        with io.admit(root, trial['data'], fish, {}, trial['information'], ledger):
            pytest.fail('Unregistered trace was admitted')
    assert not ledger


def test_panels_reject_reordered_indices_and_even_hash_matching_overlap(tmp_path, trial):
    sources = [_fixture_file(tmp_path, trial, i) for i in range(2)]
    receipt = {'fish': {s['id']: {'traces_sha256': s['traces_sha256'], **{k+'_roi_indices': arr.copy() for k,arr in ids.items()}}
                        for s,ids in sources}}
    io.validate_panels(trial, receipt)
    source, _ = sources[0]
    edited = receipt['fish'][source['id']]['probe_roi_indices']
    edited.reverse()
    with pytest.raises(DiagnosticError, match='invalid probe'):
        io.validate_panels(trial, receipt)
    edited.reverse()
    edited[0] = 9
    source['probe_panel_sha256'] = io._panel_digest(edited)
    with pytest.raises(DiagnosticError, match='overlap'):
        io.validate_panels(trial, receipt)


def test_drift_quality_and_history_are_indexed_at_the_first_causal_origin(trial):
    z = np.arange(60, dtype=float).reshape(20,3)
    chart = algo.Chart(algo.Scale(np.zeros(3), np.ones(3)), np.eye(3)[:,:2], np.ones(2))
    forecast = algo._prepare(z.copy(), z[:,:2], chart, trial['information'], 100)
    t = 11
    assert forecast.origins[0] == 100+t
    np.testing.assert_allclose(forecast.variables[0], [z[t,0], z[:t+1].mean(), np.log1p(z[t,2]**2/3)])
    np.testing.assert_array_equal(forecast.designs['history'][0,-6:], z[[10,9,8],:2].ravel())
    np.testing.assert_allclose(forecast.variables[-1,1], z[-12:].mean())


def test_fish_gate_respects_half_support_and_unsupported_nll(trial):
    def block(curvature):
        return {'probe_mean': {'gains': {'nuisance_mse_gain':0.031, 'curvature_mse_gain':curvature, 'history_mse_gain':0.049}},
                'variance': {'state_variance_gain_given_drift_and_quality':None, 'quality_variance_gain_given_drift':0.08},
                'persistence': {'linear':{'repeat_excess':0.09}, 'nuisance':{'repeat_excess':0.02}, 'full':{'repeat_excess':0.032}}}
    scores = {fish: {'score': {'whole':block(0.035), 'halves':[block(0.02),block(0.02 if i else -0.01)]}}
              for i,fish in enumerate(runner.FISH)}
    flags = runner.adjudicate(scores, trial['decision'])['flags']
    assert flags['curvature_mse_gain']['outcome'] == 'mixed'
    assert flags['history_mse_gain']['outcome'] == 'supported'
    assert flags['state_variance_gain_given_drift_and_quality']['outcome'] == 'unresolved'
    assert flags['nuisance_attenuation']['outcome'] == 'supported'


def test_existing_archive_blocks_before_any_data_access(tmp_path, monkeypatch):
    out = tmp_path / 'result.json'
    out.write_bytes(b'preserve')
    monkeypatch.setattr(contract, 'ROOT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['nl0_zebrafish_dev'])
    monkeypatch.setattr(runner, '_load', lambda: ({'parents': {}, 'artifacts': {'future_result': out.name}}, {}, 'lock',
                                                {'code_sha256': {}, 'runtime': {}, 'synthetic_verification': {}}))
    with pytest.raises(FileExistsError):
        runner.main()
    assert out.read_bytes() == b'preserve'
