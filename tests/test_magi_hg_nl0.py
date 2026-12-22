"""NL0 information-set, covariance-support and whole-seed decision tests."""
from dataclasses import replace

import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import nl0_residual_diagnostics as diag
from experiments.magi_hg_round import nl0_synthetic as synthetic


def _mini_config():
    cfg = contract.pinned_json(synthetic.PROTOCOL)
    cfg['information'].update(fit_frames=[0,160], embargo_frames=[160,176],
                              development_calibration_frames=[176,320], prefix_perturbation_offsets=[20,56,100])
    cfg['diagnostics']['min_fit_bin_count'] = 8
    return cfg


def _frames():
    rng = np.random.default_rng(239)
    x, q = rng.normal(size=(320,2)), rng.normal(size=320)
    return diag.Frames(x, q, x + .15*rng.normal(size=(320,2)))


def test_audit_preserves_prediction_at_last_released_origin_without_its_probe():
    cfg = _mini_config()
    frames = _frames()
    model = diag.fit(frames[:160], cfg['information'], cfg['diagnostics'])
    cal = frames[176:]
    reference = model.predict(cal)
    cut = 20
    truncated = model.predict(cal[:cut])
    assert truncated.origins[-1] == cut-1
    np.testing.assert_array_equal(truncated.means['full'][-1], reference.means['full'][cut-4])
    result = diag.audit_prefix(model, cal, reference, cfg['information'])
    assert len(result['checks']) == 11 and result['covariance_bin_changes'] == 0
    changed = truncated.means['full'].copy()
    changed[-1,0] += 0.01
    with pytest.raises(diag.DiagnosticError, match='Noncausal'):
        diag._assert_prefix(reference, replace(truncated, means={**truncated.means, 'full':changed}), cut)


def test_embargo_does_not_enter_nl0_diagnostics():
    cfg = _mini_config()
    frames = _frames()
    before = synthetic._measure(cfg, frames)
    for arr in (frames.context, frames.quality, frames.probe):
        arr[160:176] = np.nan
    after = synthetic._measure(cfg, frames)
    assert before == after
    assert after['fit_origins'] == 156 and after['calibration_origins'] == 140


def test_unidentifiable_joint_covariance_cells_are_not_silently_pooled():
    cfg = _mini_config()
    frames = _frames()[:160]
    collinear = replace(frames, quality=frames.context[:,0])
    with pytest.raises(diag.DiagnosticError, match='Covariance bins have inadequate fit support'):
        diag.fit(collinear, cfg['information'], cfg['diagnostics'])


def test_projection_control_differs_only_in_delivery_of_hidden_coordinate():
    worlds = synthetic._worlds(_mini_config(), 112)
    full, reduced = worlds['projection_full'], worlds['projection_reduced']
    np.testing.assert_array_equal(full.context[:,:2], reduced.context)
    np.testing.assert_array_equal(full.probe, reduced.probe)
    np.testing.assert_array_equal(full.quality, reduced.quality)
    assert full.context.shape == (320,3) and reduced.context.shape == (320,2)


def test_gate_uses_seedwise_deltas_not_difference_of_medians():
    cfg = {'decision': {'minimum_seed_passes':2, 'per_world':{
        'null': {'gain':{'at_most':0.5}}, 'candidate': {'gain':{'at_least':0.1}}},
        'paired':[{'world':'candidate','reference':'null','metric':'gain','at_least':0.1}]}}
    replicas = [{'seed':i, 'worlds':{
        world:{'metrics':{'gain':g}, 'prefix':{'pass':True}}
        for world,g in (('null',null),('candidate',candidate))}}
        for i,(null,candidate) in enumerate([(0.01,0.5),(0.20,0.23),(0.41,0.50)])]
    r = synthetic._adjudicate(cfg, replicas)
    assert r['engineering_complete'] and not r['synthetic_gate_pass']
    assert r['paired'][0]['passes'] == 1 and r['per_world']['candidate']['passes'] == 3
