"""Tests for held-out animal inputs and prefix-only population borrowing."""
from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.magi_hg_round import m0_ibl_sources as src, m1_ibl_mean_calibration as mc
from experiments.magi_hg_round import m1_ibl_regional_baseline as m1, m2_ibl_loao as m2


def _toy():
    a = np.diag([.3,.5]); scale = np.array([1.,2.])
    return {"t":m2.Fit(np.array([5.,10.]),scale,a,np.array([[2.,1.],[1.,8.]])),
            "d1":m2.Fit(np.array([9.,2.]),scale,a,np.array([[4.,3.],[3.,9.]])),
            "d2":m2.Fit(np.array([7.,6.]),scale,a,np.array([[1.,-.6],[-.6,9.]]))}


def _config():
    return m1._pinned_json(m2.PROTOCOL,m2.PROTOCOL_SHA256)


def test_population_prior_excludes_target_and_keeps_target_noise_units():
    fits = _toy(); options = _config()["prior"]
    start = m2._prior(fits,"t",options)
    assert start.donors == ('d1','d2')
    np.testing.assert_allclose(start.donor_hz,[8.,4.]); assert start.donor_correlation == pytest.approx(.15)
    np.testing.assert_array_equal(start.mean_z,[1.,-1.]); np.testing.assert_array_equal(np.diag(start.q),[2.,8.])
    assert start.q[0,1] == pytest.approx(.9)
    fits['t'] = m2.Fit(np.array([200.,-400.]),np.array([20.,.4]),np.eye(2),np.diag([16.,1.]))
    again = m2._prior(fits,"t",options)
    np.testing.assert_array_equal(again.donor_hz,start.donor_hz)
    assert again.donor_correlation==start.donor_correlation
    np.testing.assert_array_equal(np.diag(again.q),[16.,1.])


def test_mean_cov_gates_and_joint_guard_use_independent_support():
    good, short_harm, weak = {"1":.01,"30":.06}, {"1":-.021,"30":.12}, {"1":0.,"30":.03}
    gate = _config()["gates"]
    assert m2._choose({m2.MEAN:weak,m2.COV:weak,m2.JOINT:good},gate)["selected_arm"]==m2.LOCAL
    assert m2._choose({m2.MEAN:good,m2.COV:short_harm,m2.JOINT:good},gate)["selected_arm"]==m2.MEAN
    assert m2._choose({m2.MEAN:short_harm,m2.COV:good,m2.JOINT:good},gate)["selected_arm"]==m2.COV
    assert m2._choose({m2.MEAN:good,m2.COV:good,m2.JOINT:good},gate)["selected_arm"]==m2.JOINT
    downgraded = m2._choose({m2.MEAN:good,m2.COV:good,m2.JOINT:short_harm},gate)
    assert downgraded['selected_arm']==m2.COV and downgraded['joint_guard_pass_if_both'] is False


def test_prefix_gate_never_depends_on_held_out_values_and_shapes_stay_matched():
    p = _config(); old = m1._pinned_json(m1.PROTOCOL,m1.PROTOCOL_SHA256)
    fits = _toy(); target = fits['t']; donor = m2._prior(fits,'t',p['prior'])
    cal,t = p['targets'][0]['calibration_s'],p['targets'][0]['evaluation_s']
    noise = np.random.default_rng(908)
    phase = lambda times,rate: {'session_s_half_open':times,'panel_counts_by_bin':noise.poisson(rate,size=(180,2)).tolist()}
    c = phase(cal,[125,180]); e = phase(t,[130,190]); changed = phase(t,[300,400])
    earlier,later = {'windows':[c,e]}, {'windows':[c,changed]}
    m2._assess(earlier,target,donor,p,old); m2._assess(later,target,donor,p,old)
    assert earlier['prefix_gate'] == later['prefix_gate'] and earlier['calibration']==later['calibration']
    assert earlier['evaluation'] != later['evaluation']
    assert earlier['calibration']['origins']['gate']['count']==90
    assert earlier['evaluation']['origins']['primary']['count']==175 and earlier['evaluation']['origins']['secondary']['count']==150
    for h in ('1','5','15','30'):
        s=earlier['evaluation']['scores']
        assert s[m2.LOCAL][h]['rmse_hz_per_unit']==s[m2.COV][h]['rmse_hz_per_unit']
        assert s[m2.MEAN][h]['rmse_hz_per_unit']==s[m2.JOINT][h]['rmse_hz_per_unit']
        a,b=(earlier['conditional_covariance_hz2'][h][name] for name in ('local_q','borrowed_q'))
        np.testing.assert_allclose(np.diag(a),np.diag(b),atol=1e-13)
    assert json.loads(json.dumps(earlier,allow_nan=False))['engineering_pass']


def test_inherited_causal_offsets_match_across_the_prefix_boundary():
    x = np.random.default_rng(822).normal(size=(360,2)); η=1-2**(-1/60)
    b, y = mc._track(x[:180],x[180:],η)
    c = m2._advance(x[:180],np.zeros(2),η)
    np.testing.assert_array_equal(b,c[-1]); np.testing.assert_array_equal(m2._advance(x[180:],c[-1],η),y)


def test_cohort_does_not_credit_abstention_and_adverse_fold_blocks_support():
    def fold(subject,borrowed=False,wins=False,adverse=False):
        return {'subject':subject,'engineering_pass':True,'target_decision':dict(borrowed=borrowed,wins=wins,adverse_evaluation=adverse)}
    cfg=_config()['decision']
    triples=[fold('a'),fold('b'),fold('c')]
    assert m2._verdict(triples,cfg)['status']=='all_abstained'
    assert m2._verdict(triples[:2],cfg)['status']=='incomplete'
    triples[:2]=[fold('a',True,True),fold('b',True,True)]
    assert m2._verdict(triples,cfg)['population_increment_supported']
    triples[-1]=fold('c',True,False,True)
    assert m2._verdict(triples,cfg)['status']=='increment_not_demonstrated'


def test_phases_reject_overlap_or_a_missing_washout():
    p=_config(); t=p['targets'][0]
    assert m2._phases(t,p['panel'])==[[1660,1840],[1840,2020]]
    with pytest.raises(src.IntakeError,match="washout"):
        m2._phases(dict(t,prior_last_evaluation_end_s=1601),p['panel'])
