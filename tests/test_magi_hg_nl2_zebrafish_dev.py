"""Synthetic NL2 execution checks; empirical trace paths are never opened.

Scale reductions vs the sealed protocol are test-only: shorter phases, latent
dim 3, fewer EM iterations and bootstrap resamples.  The implementation under
test is byte-identical to the sealed run.
"""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import nl2_zebrafish_dev as runner
from experiments.magi_hg_round import nl2_analysis as ana
from experiments.magi_hg_round import nl1_zebrafish_io as io
from experiments.magi_hg_round.nl0_residual_diagnostics import DiagnosticError
from experiments.magi_hg_round.nl0_zebrafish_io import _panel_digest


@pytest.fixture
def trial():
    p = contract.pinned_json(runner.PROTOCOL)
    p['data']['cache_root_relative_to_home'] = 'synthetic-nl2-cache'
    p['information'].update(fit_frames=[0, 220], embargo_frames=[[220, 228], [268, 276]],
                            calibration_frames=[228, 268], score_frames=[276, 396],
                            calibration_prediction_origins=[236, 267],
                            score_prediction_origins=[284, 395],
                            score_origin_halves=[[284, 339], [339, 395]],
                            first_eligible_generation_origin=284,
                            primary_horizon_frames=1, descriptive_horizons_frames=[2, 4])
    p['chart']['latent_dimension'] = 3
    p['analyses']['c2_chart_dimension']['dimensions'] = [3]
    p['estimation']['em']['max_iterations'] = 25
    p['estimation']['em']['initial_noise_fractions'] = [0.5]
    p['execution_preflight']['prefix_cuts_relative_to_calibration_or_score'] = [30, 60]
    p['panels'].update(context_size=8, hidden_probe_size=12)
    return p


def ar1_world(rng, n, d, rho=0.9, noise=0.05):
    A = rho * np.eye(d)
    x = np.zeros((n, d))
    chol = np.sqrt(noise) * np.eye(d)
    for t in range(n - 1):
        x[t + 1] = A @ x[t] + chol @ rng.standard_normal(d)
    return x


def _fixture_file(root, p, index, rng_seed=661):
    rng = np.random.default_rng(rng_seed + index)
    nframes = 396
    d, nprobe = 8, 12
    x = ar1_world(rng, nframes, d)
    readout = rng.standard_normal((d, nprobe)) * 0.7
    y = x @ readout + 0.3 * rng.standard_normal((nframes, nprobe))
    for a, b in p['information']['embargo_frames']:
        x[a:b] = y[a:b] = np.nan
    source = p['data']['fish'][index]
    source['shape'] = [d + nprobe, nframes]
    path = root / source['file']
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as h:
        h['traces'] = np.column_stack((x, y)).T.astype(np.float32)
    source['traces_sha256'] = sha256(path.read_bytes()).hexdigest()
    panels = {'context': list(range(d)), 'probe': list(range(d, d + nprobe))}
    for role, ids in panels.items():
        source[f'{role}_panel_sha256'] = _panel_digest(ids)
    return source, panels


def test_full_replay_slice_ledger_freeze_order(tmp_path, monkeypatch, trial):
    monkeypatch.setattr(runner, 'EVAL_BOOT_RESAMPLES', 8)
    monkeypatch.setattr(runner, 'PB_REPLICATES', 1)
    home = tmp_path.resolve()
    root = home / trial['data']['cache_root_relative_to_home']
    fixtures = [_fixture_file(root, trial, i) for i in range(2)]
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    results, ledger = {}, []
    decision = runner._execute(trial, {s['id']: ids for s, ids in fixtures}, results, ledger)
    freeze = next(i for i, e in enumerate(ledger) if e['event'] == 'all_causal_scores_and_evaluation_bootstrap_frozen')
    assert all(e['event'] == 'trace_admitted' for e in ledger[:2])
    expected = {('fit', 'context'): [0, 220], ('fit', 'probe'): [0, 220],
                ('calibration', 'context'): [228, 268], ('score', 'context'): [276, 396],
                ('score', 'probe'): [276, 396]}
    for fish, result in results.items():
        read = [(i, e) for i, e in enumerate(ledger) if e.get('fish') == fish and e['event'] == 'decode_slice']
        assert {(e['phase'], e['role']): e['frames_half_open'] for _, e in read} == expected
        assert len(read) == 5
        probe_reads = [i for i, e in read if e['role'] == 'probe' and e['phase'] == 'score']
        assert all(i > freeze for i in probe_reads)
        fit_reads = [i for i, e in read if e['phase'] == 'fit' or e['role'] == 'context']
        assert all(i < freeze for i in fit_reads)
        # margins and structure present
        arms = ('m0', 'm0h', 'm1', 'm2', 'm3')
        assert set(result['score']['margins']) == {f'{a}_over_{b}' for a in arms for b in arms if a != b}
        assert result['score']['frame_count'] > 0
        assert len(result['noise_floor_ratio']) == 3
        for true_arm in ('m0', 'm1', 'm2'):
            assert 0.0 <= result['parametric_bootstrap'][true_arm]['correct_fraction'] <= 1.0
    assert 'rows_requiring_both_fish' in decision


def test_admission_denials(tmp_path, trial):
    root = tmp_path.resolve() / 'cache'
    source, panels = _fixture_file(root, trial, 0)
    info = trial['information']
    with io.admit(root, trial['data'], source, panels, info, []) as stream:
        stream.read_fit()
        with pytest.raises(DiagnosticError):
            stream._read('calibration', 'context', 228, 272)
        with pytest.raises(DiagnosticError):
            stream.read_probe_phase('score')
        stream.read_context('calibration')
        stream.read_context('score')
        with pytest.raises(DiagnosticError, match='repeated|unauthorized'):
            stream.read_context('score')
        stream.release_targets()
        probes = stream.read_probe_phase('score')
        assert probes.shape == (120, 12)


def test_repeated_slice_denied_and_release_ordering(tmp_path, trial):
    root = tmp_path.resolve() / 'cache'
    source, panels = _fixture_file(root, trial, 0)
    info = trial['information']
    with io.admit(root, trial['data'], source, panels, info, []) as stream:
        stream.read_fit()
        stream.read_context('calibration')
        stream.read_context('score')
        stream.release_targets()
        stream.read_probe_phase('score')
        with pytest.raises(DiagnosticError):
            stream.read_probe_phase('score')
        with pytest.raises(DiagnosticError):
            stream.read_targets('score')


def test_admission_rejects_layout_violations(tmp_path, trial):
    root = tmp_path.resolve() / 'cache'
    source, panels = _fixture_file(root, trial, 0)
    info = trial['information']
    data = deepcopy(trial['data'])
    bad = deepcopy(source)
    bad['shape'] = [20, 395]
    with pytest.raises(DiagnosticError):
        with io.admit(root, data, bad, panels, info, []):
            pass
    bad2 = deepcopy(source)
    bad2['traces_sha256'] = '0' * 64
    with pytest.raises(DiagnosticError):
        with io.admit(root, data, bad2, panels, info, []):
            pass
    source3, _ = _fixture_file(root, trial, 1)
    path3 = root / source3['file']
    with h5py.File(path3, 'a') as h:
        del h['traces']
        h['traces'] = h5py.ExternalLink('other.h5', 'traces')
    source3['traces_sha256'] = sha256(path3.read_bytes()).hexdigest()
    with pytest.raises(DiagnosticError):
        with io.admit(root, data, source3, panels, info, []):
            pass


def test_overlapping_panels_denied(trial):
    receipt = {'fish': {}}
    for entry in trial['data']['fish']:
        ids_c = list(range(8))
        ids_p = list(range(6, 18))
        receipt['fish'][entry['id']] = {
            'traces_sha256': entry['traces_sha256'],
            'context_roi_indices': ids_c, 'probe_roi_indices': ids_p,
        }
        entry['context_panel_sha256'] = _panel_digest(ids_c)
        entry['probe_panel_sha256'] = _panel_digest(ids_p)
    with pytest.raises(DiagnosticError, match='overlap'):
        io.validate_panels(trial, receipt)


def test_causality_audit_in_runner_passes_on_clean_synthetic(tmp_path, monkeypatch, trial):
    """Per-frame NLL values strictly before each prefix cut must be bitwise identical
    when the score context is truncated.  Uses the real pipeline functions."""
    monkeypatch.setattr(runner, 'EVAL_BOOT_RESAMPLES', 4)
    monkeypatch.setattr(runner, 'PB_REPLICATES', 1)
    home = tmp_path.resolve()
    root = home / trial['data']['cache_root_relative_to_home']
    fixtures = [_fixture_file(root, trial, i) for i in range(2)]
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    results, ledger = {}, []
    runner._execute(trial, {s['id']: ids for s, ids in fixtures}, results, ledger)
    for fish, result in results.items():
        assert result['causality_audit']['bitwise_causal'], f'{fish} failed bitwise causality'
        assert len(result['causality_audit']['cuts']) == 2
        assert all(c['frames_compared'] > 0 for c in result['causality_audit']['cuts'])
