"""Protocol boundaries for the small public IBL alignment/forecast pilot."""
from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.magi_hg_round import m0_ibl
from experiments.magi_hg_round import m0_ibl_sources as src


def test_ccf_and_candidate_gate_require_same_insertion_and_distinct_mice():
    cfg = m0_ibl.load_protocol()["sampling"]
    ancestors = [{"id":"315", "acronym":"Isocortex", "structure_id_path":"/8/315/"},
                 {"id":"549", "acronym":"TH", "structure_id_path":"/8/549/"},
                 {"id":"15", "acronym":"dummy", "structure_id_path":"/8/549/15/"}]
    mapping = src.coarse_atlas(ancestors, cfg["parent_regions"])
    rows, clusters = [], []
    samples = [("same", "p1", "e1", 25,0), ("same", "p2", "e1", 0,25),
               ("m1", "p3", "e2", 20,20), ("m1", "p4", "e3", 10,10), ("m2", "p5", "e4", 10,10)]
    for mouse,pid,eid,cort,th in samples:
        rows.append(dict(subject=mouse,pid=pid,eid=eid,lab="lab",date="2020-01-01",session_number="1"))
        clusters.extend(dict(pid=pid,eid=eid,label=1,atlas_id=loc,cluster_id=i, channels=0,rawInd=0,uuids=str(i),amp_median=6e-5)
                        for i,loc in enumerate([315]*cort + [-15]*th))
    selected, table = src.shortlist(rows, clusters, mapping, cfg, 12)
    assert [row['pid'] for row,_ in selected] == ['p3','p5']
    assert table['10'] == {'resolved_insertions':3,'distinct_mice':2}
    assert src.choose_tier([{'subject':'x','qualified_min':20},{'subject':'x','qualified_min':20},
                            {'subject':'y','qualified_min':10}], cfg)[:2] == (20, False)


def test_ap_noise_proxy_requires_raw_channel_and_counts_missing_separately():
    units = {'TH':[src.Unit(0,0,1,549,'a',60e-6), src.Unit(1,1,0,549,'b',60e-6),
                   src.Unit(2,2,2,549,'c',60e-6)]}
    rms = np.array([[9e-6,9e-6,9e-6],[15e-6,25e-6,0.]])
    passed, audit = src.ap_quality(rms, units, 3.)
    assert [u.cluster for u in passed['TH']] == [1]
    assert audit['TH']['ratio_unchecked'] == 1
    assert audit['TH']['release_units'] == 3


def test_join_catches_cluster_uuid_and_atlas_mismatch():
    member = src.Unit(0,0,1,-315,'correct',60e-6)
    a, ccf, raw = np.array([0]), np.array([315]), np.array([1])
    m0_ibl._join_units({'Isocortex':[member]}, ['correct'], a, ccf, raw)
    with pytest.raises(src.IntakeError, match='disagrees'):
        m0_ibl._join_units({'Isocortex':[member]}, ['other'], a, ccf, raw)
    with pytest.raises(src.IntakeError, match='disagrees'):
        m0_ibl._join_units({'Isocortex':[member]}, ['correct'], a, np.array([549]), raw)


def test_ap_clock_uses_piecewise_map_and_rejects_out_of_span_or_offset():
    cfg = m0_ibl.load_protocol()["clock_gate"]
    fs = m0_ibl._sample_rate('header=ok\nimSampRate=30001.2\nX=1')
    samples = np.arange(0,1000000,500,dtype=np.uint64)
    knots = np.array([[2.,3.],[15.,16.002],[30.,31.003]])
    aligned = np.interp(samples/fs,knots[:,0],knots[:,1])
    assert m0_ibl._ap_alignment(aligned,samples,fs,knots,cfg)['ap_pass']
    assert not m0_ibl._ap_alignment(aligned+.02,samples,fs,knots,cfg)['ap_pass']
    with pytest.raises(src.IntakeError, match='Insufficient'):
        m0_ibl._ap_alignment(aligned[:50], samples[:50], fs, knots, cfg)
    src_times = np.arange(100.)*3.
    intervals = np.c_[src_times, src_times+1.]
    assert m0_ibl._bpod_alignment(src_times*1.0001+10,intervals,cfg)['bpod_pass']
    assert not m0_ibl._bpod_alignment(src_times*1.003+10,intervals,cfg)['bpod_pass']


def test_nullable_released_trials_drop_missing_events_not_the_session(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    starts = np.arange(100.) * 4.
    stimulus = (starts + 1.).tolist()
    stimulus[7] = None
    file = tmp_path / "trials.pqt"
    pq.write_table(pa.table({
        "intervals_0": starts, "intervals_1": starts + 3.5, "stimOn_times": stimulus,
        "feedback_times": starts + 3., "choice": np.ones_like(starts),
    }), file, row_group_size=25)
    t = np.arange(-0.5, 400, 0.5)
    position = t.copy()
    position[t == 1.] = 10000
    edges, delta, events = m0_ibl._window_inputs(
        np.array([-1., 401.]), np.array([[-2., -2.], [401., 401.]]),
        t, position, m0_ibl._read_trials(file), m0_ibl.load_protocol(),
    )
    assert (edges[0], edges[-1]) == (0., 300.)
    assert len(events) == 74 and all(event["start_s"] != starts[7] for event in events)
    assert delta[0] == 1.


def test_counts_bin_boundaries_and_fit_only_unit_selection():
    u = [src.Unit(k,k,k,315,str(k),60e-6) for k in (0,1)]
    p = {"baseline":{"fit_bins": 2,"bin_s":1.},"sampling":{"min_fit_spikes_per_unit":2}}
    t, ids = np.array([0,0.9,1.,2.01,2.2,2.5,3.]), np.array([0,0,0,1,1,1,0])
    rates, panel = m0_ibl._counts(t,ids,{'Isocortex':u},np.arange(4.),1,p)
    np.testing.assert_array_equal(rates[:,0],[2,1,0])
    assert panel['Isocortex']['selected_cluster_ids'] == [0]
    with pytest.raises(src.IntakeError, match='under locked tier'):
        m0_ibl._counts(t,ids,{'Isocortex':u},np.arange(4.),2,p)


def test_baseline_fit_ignores_future_and_scores_only_forward_origins():
    cfg = {**m0_ibl.load_protocol()['baseline'], 'fit_bins': 6, 'unused_gap_bins': 2, 'eval_bins': 8}
    x = np.c_[np.arange(16.)**2, np.ones(16)]
    first = m0_ibl._score(x,cfg)
    y = x.copy()
    y[7:,:1] += 1000
    newer = m0_ibl._score(y,cfg)
    assert first['fit_mean_hz'] == newer['fit_mean_hz'] and first['fit_rho'] == newer['fit_rho']
    assert first['origin_count'] == 3
    np.testing.assert_allclose(first['rmse_hz_by_region']['5']['persistence'],
                               np.sqrt(np.mean((x[8:11]-x[13:16])**2,axis=0)))


def test_protocol_fails_closed_on_mutation(tmp_path):
    f = tmp_path / 'protocol.json'
    f.write_text(json.dumps(m0_ibl.load_protocol()))
    with pytest.raises(src.IntakeError, match='pre-data lock'):
        m0_ibl.load_protocol(f)
