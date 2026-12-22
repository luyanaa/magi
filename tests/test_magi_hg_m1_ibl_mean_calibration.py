"""Mean calibration tests exercise chronological boundaries without IBL rows."""
from __future__ import annotations

from copy import deepcopy
import json

import numpy as np
import pytest

from experiments.magi_hg_round import m1_ibl_mean_calibration as mc
from experiments.magi_hg_round import m1_ibl_regional_baseline as m1
from experiments.magi_hg_round.m0_ibl_sources import IntakeError


def _configs():
    return m1._pinned_json(mc.PROTOCOL, mc.PROTOCOL_SHA256), m1._pinned_json(m1.PROTOCOL, m1.PROTOCOL_SHA256)


def test_ewma_includes_the_completed_origin_and_excludes_its_future():
    cal = np.array([[1.,0.],[3.,2.]])
    test = np.array([[7.,5.],[2.,1.],[4.,3.]])
    b_init, offsets = mc._track(cal,test,0.5)
    np.testing.assert_array_equal(b_init,[1.75,1.])
    np.testing.assert_array_equal(offsets,[[4.375,3.],[3.1875,2.],[3.59375,2.5]])
    a_h = np.diag([.25,.5])
    base, adaptive = mc._means(test,offsets,a_h)
    np.testing.assert_allclose(adaptive-base,offsets @ (np.eye(2)-a_h))
    later = test.copy()
    later[1:] += 13
    b2, o2 = mc._track(cal,later,0.5)
    np.testing.assert_array_equal(b2,b_init)
    np.testing.assert_array_equal(mc._means(later,o2,a_h)[1][0],adaptive[0])
    assert not np.allclose(o2[1:],offsets[1:])


def test_each_pair_resets_at_the_fit_mean_without_a_previous_state():
    zero = np.zeros((2,2))
    mc._track(np.full((2,2),100.0),np.full((2,2),1000.0),0.5)
    init, offsets = mc._track(zero,zero,0.5)
    np.testing.assert_array_equal(init,[0,0]); np.testing.assert_array_equal(offsets,zero)


def test_window_lock_cannot_overlap_an_old_or_paired_interval():
    p,_ = _configs()
    expect = [[1123,1303],[1303,1483],[1543,1723],[1723,1903],[1963,2143],[2143,2323]]
    lock = p['windows']
    assert mc._new_windows(lock) == expect
    bad = deepcopy(lock)
    bad['pairs'][0]['calibration_s'] = [1100,1303]
    with pytest.raises(IntakeError,match="lengths/gaps"):
        mc._new_windows(bad)
    bad = deepcopy(lock)
    bad['pairs'][1]['evaluation_s'] = [1722,1902]
    with pytest.raises(IntakeError,match="lengths/gaps"):
        mc._new_windows(bad)


def test_open_loop_uses_calibration_endpoint_not_new_evaluation_rows():
    y = np.random.default_rng(87).normal(size=(16,20,2))
    mu,scale = np.array([6.,11.]),np.array([1.5,2.])
    baseline = mu+y*scale
    cfg = {"acf_lags_bins":[1,5,10],"psd_low_cutoff_hz":.1}
    f = m1._features(baseline,cfg,1.)
    cal = np.tile([1.,-2.],(20,1))
    observed = np.tile([4.,20.],(20,1))
    b0,_ = mc._track(cal,observed,0.1)
    d = np.linalg.norm(y[:8]-y[8:], axis=(-2,-1)).mean()
    old = mc._generation_contrast(y,baseline,mu,scale,b0,observed,f,cfg,1,d,0.)
    shuffled = observed + 12
    b2,_ = mc._track(cal,shuffled,0.1)
    new = mc._generation_contrast(y,baseline,mu,scale,b2,shuffled,f,cfg,1,d,0.)
    assert old[mc.CAUSAL]["generating_mean_hz_per_unit"] == new[mc.CAUSAL]["generating_mean_hz_per_unit"]
    assert old[mc.CAUSAL]["abs_mean_error_hz_per_unit"] != new[mc.CAUSAL]["abs_mean_error_hz_per_unit"]
    assert old[mc.CAUSAL]["path_energy_fit_z"] != new[mc.CAUSAL]["path_energy_fit_z"]
    assert max(old["within_path_max_abs_delta"].values()) < 1e-10


def test_mean_only_uses_existing_full_covariance_forecasts_and_never_refits(monkeypatch):
    p,orig = _configs()
    def no_fit(*_a, **_kw):
        pytest.fail("The calibration competitor cannot refit A or Q")
    monkeypatch.setattr(m1,"_fit_models",no_fit)
    mean,scale,a,q = np.array([5.,8.]),np.array([1.,2.]),np.diag([.5,.25]),np.array([[1.,.2],[.2,1.5]])
    fitted = {"fit_mean_hz_per_unit":mean.tolist(),"fit_scale_hz_per_unit":scale.tolist(),
              "fit_models_in_z":{"diag_ar1_full_q":{"a":a.tolist(),"q":q.tolist()}}}
    rng = np.random.default_rng(981)
    data = {"windows":[{"session_s_half_open":interval,"panel_counts_by_bin":rng.poisson([125,170],size=(180,2)).tolist()}
                         for interval in mc._new_windows(p["windows"])]}
    mc._evaluate(data,p,orig,fitted)
    assert data["acceptance"]["engineering_pass"]
    assert len(data["pairs"]) == 3
    for i,pair in enumerate(data["pairs"]):
        y = (np.asarray(data["windows"][2*i+1]["panel_counts_by_bin"])/20-mean)/scale
        reference = m1._forecast(y,scale,{mc.FROZEN:m1.GaussianAR(a,q)},pair["evaluation_s"][0],orig["forecast"],
                                 point_only_arm="persistence")
        for h in ("1","5","15","30"):
            old,new = (arm["by_arm"][mc.FROZEN][h] for arm in (reference,pair["forecast"]))
            np.testing.assert_allclose(old["rmse_hz_per_unit"],new["rmse_hz_per_unit"],atol=1e-13)
            assert new["joint_nll_nats"] == pytest.approx(old["joint_nll_nats"],abs=1e-13)
            assert new["marginal_90_coverage"] == old["marginal_90_coverage"]
    np.testing.assert_allclose(data["shared_covariance_hz2_by_lead"]["1"],q*np.outer(scale,scale))
    assert json.loads(json.dumps(data,allow_nan=False))["acceptance"]["engineering_pass"]


def test_long_gain_and_short_guard_are_both_required():
    p,_ = _configs()
    cut = p['decision']
    base = [{"1":-.02,"30":.06},{"1":.02,"30":.05},{"1":0.,"30":-.1}]
    assert mc._decision(base,p['forecast'],cut)['independent_animal_followup_warranted']
    base[2]['1'] = -.0201
    assert not mc._decision(base,p['forecast'],cut)['independent_animal_followup_warranted']
    base[2]['1'] = 0.; base[1]['30'] = .049
    assert not mc._decision(base,p['forecast'],cut)['independent_animal_followup_warranted']


def test_same_range_in_the_previous_temporal_ledger_must_match():
    old = {"purpose":"clusters","row_group":1,"byte_range_half_open":[4,30],"sha256":"pinned",
           "url":"https://test.invalid/spikes","listed_etag":"tag"}
    row = dict(old)
    mc._verify_temporal_ranges([row],[old]); assert row['matches_prior_temporal_range']
    with pytest.raises(IntakeError,match="range identity"):
        mc._verify_temporal_ranges([dict(old,sha256="wrong")],[old])
