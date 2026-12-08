"""Consumer-visible prelock constraints for the new-animal IBL comparison."""
from copy import deepcopy
import json

import numpy as np
import pytest

from experiments.magi_hg_round import m2_ibl_loao as v1, m2_ibl_loao_v3 as v3
from experiments.magi_hg_round import m2_ibl_loao_v2 as v2, m2_ibl_v3_screen as screen, m2_ibl_v3_replay as replay
from experiments.magi_hg_round.m0_ibl_sources import IntakeError


def _config():
    return json.loads(v3.PROTOCOL.read_bytes())


def _behavior(trials):
    return dict(complete_trials=trials, task_coverage_pass=trials >= 20, wheel_coverage_pass=True)


def test_earliest_grid_choice_requires_all_three_phases_and_bounded_groups():
    cfg = _config()
    windows = screen.candidate_windows(cfg["enrollment"])[:3]
    assert windows == [[[0, 180], [240, 420], [420, 600]],
                       [[30, 210], [270, 450], [450, 630]],
                       [[60, 240], [300, 480], [480, 660]]]
    cover = {tuple(w): _behavior(23) for triple in windows for w in triple}
    cover[tuple(windows[0][0])] = _behavior(19)
    gaps = v2.Layout([(0, 19), (20, 385), (386, 470), (471, 750)], [100]*4, 12)
    attempts, chosen = screen.select_windows(windows, cover, [0, 750], True, gaps, cfg["transport"])
    assert attempts[0]["eligible"] is False and len(attempts) == 2
    assert chosen["windows_s_half_open"] == windows[1]
    assert chosen["projected_bytes"] == 312
    too_many = dict(cfg["transport"], max_projected_row_groups_per_target=2)
    attempts, chosen = screen.select_windows(windows, cover, [0, 750], True, gaps, too_many)
    assert chosen is None and len(attempts) == 3


def test_screen_detects_necessary_fit_activity_without_using_other_phases():
    qc = {"Isocortex": [0, 2, 4], "TH": [1, 3, 5]}
    fit = np.array([2]*10 + [4]*10 + [1]*10 + [5]*10 + [0]*9)
    evaluation_only = np.array([0]*100 + [3]*100)
    selected, audit = replay.fit_panel(fit, qc, list(qc), 2, 10)
    assert selected == [[2, 4], [1, 5]]
    assert replay.fit_panel(np.r_[fit, evaluation_only], qc, list(qc), 2, 10)[0] == [[0, 2], [1, 3]]
    with pytest.raises(IntakeError):
        replay.fit_panel(fit[:-10], qc, list(qc), 2, 10)


def _receipt():
    config = _config()
    ready = []
    ledger = []
    for pin in config["candidates_in_order"][:3]:
        asset = dict(size=1000, etag='"example"', key=f"{pin['pid']}/passingSpikes.table.pqt")
        url = 'https://ibl-brain-wide-map-public.s3.amazonaws.com/'+asset['key']
        basis = dict(url=url, object_bytes=1000, listed_etag='"example"', sha256='0'*64)
        for purpose, lo, hi in [("header", 0, 4), ("trailer", 992, 1000), ("footer", 972, 992)]:
            ledger.append(dict(basis, purpose=purpose, bytes=hi-lo, byte_range_half_open=[lo, hi]))
        phases = screen.candidate_windows(config["enrollment"])[0]
        choice = dict(windows_s_half_open=phases, behavior_coverage=[_behavior(20)]*3, ap_anchors_cover=True,
                      row_groups_per_window=[[0], [0, 1], [1]], projected_bytes=92, eligible=True,
                      planned_ranges=[dict(row_group=i//3, purpose=c, byte_range_half_open=[4+10*i, 14+10*i])
                                      for i,c in enumerate(v3.temporal.SORT_FIELDS*2)])
        row = dict(pin, disposition='eligible', selected=choice, attempts=[choice], bpod=dict(bpod_pass=True),
                   qualified_units={"Isocortex":list(range(20)), "TH":list(range(20,40))}, asset=asset,
                   footer=dict(sha256='0'*64, metadata_bytes=32, upper_bytes=100), sidecars=dict.fromkeys(v3.temporal.SIDECARS, {}))
        ready.append(row)
    return {"schema":v3.SPLIT_SCHEMA, "protocol_sha256":v3.PROTOCOL_SHA256, "runner_sha256":v3._runner_hashes(),
            "complete": True, "screened": ready,
            "transport": dict(http_gets=9, bytes_received=96, objects=ledger, registry=dict(http_gets=0))}


@pytest.mark.parametrize('invalid', ['incomplete', 'skip', 'overlap', 'spike', 'duplicate', 'over_cap'])
def test_manifest_refuses_tampered_screen_before_opening_events(invalid):
    split = deepcopy(_receipt()); cfg = _config()
    assert len(v3._admitted(split, cfg))==3
    if invalid == 'incomplete':
        split['complete']=False
    elif invalid == 'skip':
        split['screened'][0]['selected']['windows_s_half_open']=screen.candidate_windows(cfg['enrollment'])[1]
    elif invalid == 'overlap':
        split['screened'][0]['selected']['planned_ranges'][1]['byte_range_half_open']=[9, 19]
    elif invalid == 'spike':
        split['transport']['objects'][0]['purpose']='times'
    elif invalid == 'duplicate':
        split['screened'][0]['qualified_units']['TH'][0]=0
    elif invalid == 'over_cap':
        cfg['transport']['max_projected_bytes_per_target']=91
    with pytest.raises(IntakeError):
        v3._admitted(split,cfg)


def test_transferred_covariance_keeps_original_target_fit_marginals():
    _, p, m = v3._materials(_config())
    draws = np.random.default_rng(1234)
    rates = [draws.poisson(x,size=(180, 2)) for x in ([40,70],[60,12],[10,35])]
    arm = p['prior']['arm_fit']
    fits = {str(i):v1._make_fit(v3._local_fit({'panel_counts_by_bin':r},p,m), arm) for i,r in enumerate(rates)}
    prior = v1._prior(fits,'0',p['prior'])
    assert prior.donors == ('1','2')
    np.testing.assert_array_equal(prior.q.diagonal(),fits['0'].q.diagonal())
    np.testing.assert_allclose(prior.donor_hz,(np.mean(rates[1],axis=0)+np.mean(rates[2],axis=0))/40)
    with pytest.raises(IntakeError,match='constant'):
        v3._local_fit({'panel_counts_by_bin':np.ones((180,2))},p,m)
