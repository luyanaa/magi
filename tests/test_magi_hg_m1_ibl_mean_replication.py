"""Independent animal replication contracts, using no IBL signals."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from experiments.magi_hg_round import m1_ibl_mean_replication as mr, m1_ibl_regional_baseline as m1
from experiments.magi_hg_round.m0_ibl_sources import IntakeError, PublicSources


def test_replication_requires_both_valid_animals_not_pooled_windows():
    def p(subject, passed):
        return {"subject":subject,"acceptance":{"engineering_pass":True},
                "decision":{"passes_frozen_benefit_gate":passed,"meets_30s_margin_windows":3 if passed else 1}}

    # Four successes pooled across six windows are not two animal passes.
    result = mr._verdict([p("a",True),p("b",False)],2)
    assert result["verdict"] == "mixed" and result["animals_passing"] == ["a"] and not result["replication_pass"]
    assert mr._verdict([p("a",True),p("b",True)],2)["replication_pass"]
    assert mr._verdict([p("a",False),p("b",False)],2)["verdict"] == "not_replicated"
    blocked = {"subject":"b","acceptance":{"engineering_pass":False}}
    assert mr._verdict([p("a",True),blocked],2)["verdict"] == "incomplete"


def test_local_fit_uses_only_the_original_180_bins_and_full_innovations():
    old = m1._pinned_json(m1.PROTOCOL,m1.PROTOCOL_SHA256)
    rng = np.random.default_rng(109)
    common = rng.normal(size=180)
    y = np.column_stack((common + 8.0, 0.7*common + rng.normal(size=180)*0.5 + 11.0))
    mu = y.mean(axis=0)
    first, later = y[:-1]-mu,y[1:]-mu
    pole = np.clip((first*later).sum(axis=0)/(first*first).sum(axis=0),0,0.995)
    identity = dict(subject='local',eid='eid',pid='pid',probe_name='probe00')
    pin = {**identity,"excluded_m0_span_s":[40,340],"local_fit_span_s":[40,220]}
    session = {**identity,"pass":True,"clock":{"ap_pass":True,"bpod_pass":True},"bin_edges_session_s":list(range(40,341)),
               "region_rates_hz_per_unit":y.tolist()+[None]*120,"baseline":{"fit_mean_hz":mu.tolist(),"fit_rho":pole.tolist()}}
    got = mr._local_fit(session,pin,old,'diag_ar1_full_q',1)
    a = got['fit_models_in_z']['diag_ar1_full_q']['a']; q = got['fit_models_in_z']['diag_ar1_full_q']['q']
    np.testing.assert_allclose(a,np.diag(pole))
    z = (y-mu)/y.std(axis=0); e = z[1:]-z[:-1]*pole
    np.testing.assert_allclose(q,e.T@e/len(e)+np.eye(2)*old['model']['q_jitter'])
    session['region_rates_hz_per_unit'][180:]=[[10000.,77.]]*120
    assert mr._local_fit(session,pin,old,'diag_ar1_full_q',1)==got
    with pytest.raises(IntakeError,match="fixed local fit"):
        mr._local_fit(session,dict(pin,local_fit_span_s=[41,221]),old,'diag_ar1_full_q',1)


def test_local_projection_decodes_only_fixed_union_and_preserves_half_open_edges(tmp_path):
    pa = pytest.importorskip('pyarrow')
    pq = pytest.importorskip('pyarrow.parquet')
    t = np.arange(12.)
    labels = np.arange(12,dtype=np.uint16)
    src = tmp_path/'passing.pqt'
    pq.write_table(pa.table({'times':t,'clusters':labels,'samples':(t*30000).astype(np.uint64),'spare':t*t}),src,row_group_size=4)
    with pq.ParquetFile(src) as file:
        phases = [[1,3],[8,11]]
        cols = [file.schema_arrow.get_field_index(k) for k in ('times','clusters','samples')]
        size = sum(file.metadata.row_group(i).column(j).total_compressed_size for i in [0,2] for j in cols)
        plan = {'row_groups_per_window':[[0],[2]],'projected_column_bytes':size}
        groups, decoded = mr._project_local(file,phases,plan)
        assert set(decoded)=={0,2} and groups==[[0],[2]]
        time,sample,cluster = mr.temporal._clip_events([decoded[2]],8,11)
        np.testing.assert_array_equal(time,t[8:11]); np.testing.assert_array_equal(cluster,labels[8:11]); np.testing.assert_array_equal(sample,time*30000)
        with pytest.raises(IntakeError,match="locked footer-only layout"):
            mr._project_local(file,[[1,5],[8,11]],plan)


def test_zero_network_cache_rejects_absent_files_and_wrong_bytes(tmp_path):
    url='https://test.invalid/required.pqt'
    h=hashlib.sha256(url.encode()).hexdigest()
    client=PublicSources(tmp_path,'https://test.invalid/',{"max_http_gets":0,"max_total_bytes":0})
    with pytest.raises(IntakeError,match="request budget"):
        client.fetch(url,4,size=4,sha256='wrong')
    path=tmp_path/(h+'.pqt'); path.write_bytes(b'data')
    with pytest.raises(IntakeError,match="SHA-256 mismatch"):
        client.fetch(url,4,size=4,sha256='wrong')
    assert client.fetch(url,4,size=4,sha256=hashlib.sha256(b'data').hexdigest()) == path
    assert client.request_count == 0 and client.ledger[0]['cached']
