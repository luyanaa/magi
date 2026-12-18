"""Exercise M0-Stim range, time and fit boundaries without remote data."""
from __future__ import annotations

import io
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest

from experiments.magi_hg_round import m0_stim as assay, m0_stim_nwb as nwb


class Reply(io.BytesIO):
    def __init__(self, body, status, fields):
        super().__init__(body)
        self.status, self.fields = status, fields

    def getheader(self, key, default=None):
        return self.fields.get(key,default)


@pytest.mark.parametrize("problem",[None,"disconnect","whole","wrong_etag","wrong_span","short"])
def test_range_reads_fail_closed_and_reuse_verified_bytes(monkeypatch,problem) -> None:
    body = b"0123456789ABCDEFGH"
    requests = []

    class Connection:
        def __init__(self,host,**_):
            assert host=="dandiarchive.s3.amazonaws.com"
        def request(self,method,path,headers):
            assert method=="GET" and path=="/blobs/test" and headers["If-Match"]=='"abc-1"'
            self.bounds = tuple(map(int,headers["Range"].removeprefix("bytes=").split("-")))
            requests.append(self.bounds)
        def getresponse(self):
            if problem=="disconnect" and len(requests)==1:
                raise nwb.http.client.RemoteDisconnected("stale keep-alive")
            s,t = self.bounds
            f = {"ETag":'"other"' if problem=="wrong_etag" else '"abc-1"',
                 "Content-Range":f"bytes {s}-{t if problem!='wrong_span' else t-1}/{len(body)}",
                 "Content-Length":str(t-s+1)}
            return Reply(body[s:t+1-(problem=="short")],200 if problem=="whole" else 206,f)
        def close(self):
            pass

    monkeypatch.setattr(nwb.http.client,"HTTPSConnection",Connection)
    source = {"url":"https://dandiarchive.s3.amazonaws.com/blobs/test","size_bytes":len(body),
              "dandi_etag":"abc-1","transport":{"timeout_s":1,"block_bytes":6,"max_bytes":12,"max_requests":2+(problem=="disconnect")}}
    with nwb.RangeNWB(source) as f:
        f.seek(4)
        if problem not in (None,"disconnect"):
            with pytest.raises(OSError,match="pinned byte range|Truncated"):
                f.read(6)
            assert not f.ledger
        else:
            assert f.read(6)==body[4:10]
            f.seek(5)
            assert f.read(4)==body[5:9]
            expected = ([(0,5)] if problem=="disconnect" else [])+[(0,5),(6,11)]
            assert requests==expected and f.request_count==len(expected) and f.bytes_received==12
            assert [x["sha256"] for x in f.ledger]==[sha256(body[:6]).hexdigest(),sha256(body[6:12]).hexdigest()]
            f.seek(12)
            with pytest.raises(OSError,match="ceiling"):
                f.read(1)
            assert requests==expected


def test_pseudo_center_must_avoid_any_stimulus_even_when_not_in_scored_class() -> None:
    cfg = {**assay.load_protocol()["selection"],"n_pulses":2}
    t = np.array([2.,5.,8.])
    x = nwb.onset_windows(t,np.array([True,False,True]),cfg)
    np.testing.assert_array_equal(x,[[2.,8.],[3.,9.]])
    with pytest.raises(ValueError,match="overlaps a protected released pulse"):
        nwb.onset_windows(np.array([2.,3.12,8.]),np.array([True,False,True]),cfg)


def test_eeg_means_use_native_half_open_bins_and_ignore_guard_values() -> None:
    clock = assay.load_protocol()["clock_gate"]
    t = np.arange(400)/1000
    y = np.column_stack((np.arange(len(t)),3-np.arange(len(t)))).astype(np.int16)
    origin, edges = 0.2, np.array([.02,.03,.04])
    cols = np.arange(2)
    oracle = [y[(t>=origin+a)&(t<origin+b),:].mean(axis=0) for a,b in zip(edges[:-1],edges[1:])]
    base,_ = nwb.eeg_bins(y,t,0,cols,edges,origin,.001,clock)
    np.testing.assert_allclose(base,oracle)
    y[t<origin+edges[0]] = np.iinfo(np.int16).max
    cleaned,_ = nwb.eeg_bins(y,t,0,cols,edges,origin,.001,clock)
    np.testing.assert_array_equal(base,cleaned)
    y[(t>=origin+edges[0])&(t<origin+edges[-1])] = np.iinfo(np.int16).min
    with pytest.raises(ValueError,match="Railed EEG"):
        nwb.eeg_bins(y,t,0,cols,edges,origin,.001,clock)


def test_projected_nwb_extracts_trial_ids_volts_and_sorted_population_counts(tmp_path) -> None:
    h5py = pytest.importorskip("h5py")
    p = deepcopy(assay.load_protocol())
    s,contract = p["selection"],p["schema_contract"]
    s.update(n_pulses=3,n_fit=1,n_embargo=1,n_test=1,eeg_channels=2,min_units_per_region=1,units_per_region=1)
    starts = np.array([2.,5.,8.]); time = np.arange(10001)/1000
    contract.update(trial_rows=3,eeg_shape=[len(time),2],electrode_rows=2,unit_rows=2,flat_spike_times=6)
    path = tmp_path/"sample.nwb"
    with h5py.File(path,"w") as h:
        h["timestamps_reference_time"] = "2021-01-28T01:02:03+00:00"
        trials = h.create_group(contract["trials"])
        trials["id"],trials["start_time"],trials["stop_time"] = [4,8,12],starts,starts+.0004
        trials["is_valid"] = [True]*3
        for field in ("behavioral_epoch","stimulus_type","stimulus_description","estim_target_region","estim_target_depth"):
            trials[field] = [s["trial"][field]]*3
        trials["estim_current"] = ["60"]*3
        e = h.create_group(contract["eeg"])
        native = np.tile(np.array([5,-10],dtype=np.int16),(len(time),1))
        e["data"] = native
        e["data"].attrs.update(unit="volts",conversion=2e-6,offset=1e-6)
        e["timestamps"] = time
        e["timestamps"].attrs["unit"] = "seconds"
        e["electrodes"] = [1,0]
        elec = h.create_group(contract["electrodes"])
        elec["is_data_valid"],elec["id"],elec["location"] = [True,True],[99,101],["a","b"]
        for probe in contract["probe_clock_series"]:
            q = h.create_group(probe)
            q["timestamps"] = [0.,10.]
            q["timestamps"].attrs["unit"] = "seconds"
        u = h.create_group(contract["units"])
        u["id"],u["location"],u["spike_times_index"] = [1,8],["MOs","VAL"],[3,6]
        u["spike_times"] = np.r_[starts+.025,starts+.035]
        u["amplitude_cutoff"],u["presence_ratio"],u["isi_violations"] = [.01,.01],[.97,.95],[.05,.06]
    with h5py.File(path,"r") as h:
        pre,post,center,audit = nwb.extract(h,p)
    assert audit["trials"]["selected_trial_ids"]==[4,8,12] and audit["eeg"]["electrode_ids"]==[101,99]
    np.testing.assert_array_equal(center[1],center[0]+1.)
    assert np.all(pre[...,0]==11.) and np.all(pre[...,1]==-19.)
    np.testing.assert_array_equal(post[0,:,:2,2:],np.tile([[100.,0.],[0.,100.]],(3,1,1)))
    assert not post[1,...,2:].any()


def test_kernel_fit_cannot_read_the_guard_or_test_rows() -> None:
    p = assay.load_protocol()
    s = p["selection"]
    pre = np.ones((2,48,18,10))
    post = np.ones((2,48,28,10))
    post[0,:,::2] += 3
    post[1] += .2
    times = 4*np.arange(48.)
    centers = np.stack((times,times+s["pseudo_shift_s"]))
    first = assay.score_arrays(pre,post,centers,p)
    assert first["readouts"]["MOs"]["response_gate_pass"]
    assert first["readouts"]["EEG"]["true_test"]["pulse_fir"]["rmse"]==0
    changed = post.copy()
    changed[:,s["n_fit"]:] *= 5
    second = assay.score_arrays(pre,changed,centers,p)
    assert second["pulse_kernel_by_output"]==first["pulse_kernel_by_output"]
    assert second["shifted_kernel_by_output"]==first["shifted_kernel_by_output"]
    assert second["readouts"]["EEG"]["true_test"]["pulse_fir"]["mse"]>0
