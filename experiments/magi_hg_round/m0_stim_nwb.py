"""Decode only the locked M0-Stim NWB stimulus/EEG/sorted-spike projection."""
from __future__ import annotations

import http.client
import io
from hashlib import sha256
from urllib.parse import urlsplit

import numpy as np


class RangeNWB(io.RawIOBase):
    """Read-only HDF5 file object; each fetched slab is checked and logged exactly once."""

    def __init__(self, source: dict):
        super().__init__()
        u = urlsplit(source["url"])
        if (u.scheme,u.netloc)!= ("https","dandiarchive.s3.amazonaws.com") or u.query or u.fragment:
            raise ValueError("Expected the immutable public DANDI S3 object")
        self.path, self.size, self.etag = u.path, source["size_bytes"], f'"{source["dandi_etag"]}"'
        self.policy = source["transport"]
        self.connection = http.client.HTTPSConnection(u.netloc,timeout=self.policy["timeout_s"])
        self.pos, self.bytes_received, self.request_count = 0, 0, 0
        self.cache: dict[int,bytes] = {}
        self.ledger: list[dict] = []

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        pos = (0,self.pos,self.size)[whence]+offset
        if pos<0:
            raise ValueError("Negative NWB seek")
        self.pos = pos
        return pos

    def _block(self, a: int) -> bytes:
        if a in self.cache:
            return self.cache[a]
        b = min(a+self.policy["block_bytes"],self.size)
        n = b-a
        if self.bytes_received+n>self.policy["max_bytes"]:
            raise OSError("Locked NWB projection byte ceiling reached")
        span = f"bytes={a}-{b-1}"
        r = None
        for attempt in range(2):
            if self.request_count>=self.policy["max_requests"]:
                raise OSError("Locked NWB projection request ceiling reached")
            self.request_count += 1
            try:
                self.connection.request("GET",self.path,headers={"Range":span,"If-Match":self.etag,"Accept-Encoding":"identity"})
                r = self.connection.getresponse()
            except http.client.RemoteDisconnected:
                # S3 closed a reused socket before giving response headers. No body was read.
                self.connection.close()
                if attempt:
                    raise
            else:
                break
        with r:
            if (r.status!=206 or r.getheader("ETag")!=self.etag
                    or r.getheader("Content-Range")!=f"bytes {a}-{b-1}/{self.size}"
                    or r.getheader("Content-Length")!=str(n) or r.getheader("Content-Encoding","identity")!="identity"):
                raise OSError("DANDI did not honor the exact pinned byte range")
            blob = r.read(n+1)
        if len(blob)!=n:
            raise OSError("Truncated DANDI byte range")
        self.cache[a] = blob
        self.bytes_received += n
        self.ledger.append({"range_half_open":[a,b],"bytes":n,"sha256":sha256(blob).hexdigest()})
        return blob

    def readinto(self, buffer) -> int:
        view = memoryview(buffer).cast("B")
        total = max(0,min(len(view),self.size-self.pos))
        n = 0
        block = self.policy["block_bytes"]
        while n<total:
            base = self.pos//block*block
            part = memoryview(self._block(base))
            start = self.pos-base
            count = min(total-n,len(part)-start)
            view[n:n+count] = part[start:start+count]
            n += count
            self.pos += count
        return n

    def close(self) -> None:
        self.connection.close()
        super().close()


def _array(h, path: str):
    import h5py
    if not isinstance(h.get(path,getlink=True),h5py.HardLink):
        raise ValueError(f"Expected published internal NWB dataset: {path}")
    d = h[path]
    if not isinstance(d,h5py.Dataset) or d.is_virtual or d.external:
        raise ValueError(f"Unexpected NWB dataset layout: {path}")
    return d


def _strings(d) -> np.ndarray:
    return d.asstr()[:]


def onset_windows(start: np.ndarray, chosen: np.ndarray, spec: dict) -> np.ndarray:
    true = np.sort(start[chosen])
    n = spec["n_pulses"]
    if len(true)<n or true[n-1]-true[0]>spec["max_true_span_s"]:
        raise ValueError("Released onset support does not satisfy the locked cohort")
    true = true[:n]
    pseudo = true+spec["pseudo_shift_s"]
    centers = np.stack((true,pseudo))
    lo,hi = spec["baseline_ms"][0]/1000,spec["post_ms"][1]/1000
    if np.any(np.diff(np.sort(centers.ravel()))<hi-lo):
        raise ValueError("True and pseudo extracted windows overlap")
    left,right = spec["pulse_protected_s"]
    if np.any((pseudo[:,None]+lo < start+right) & (pseudo[:,None]+hi > start+left)):
        raise ValueError("A fixed pseudo-center overlaps a protected released pulse")
    return centers


def select_trials(h, contract: dict, spec: dict) -> tuple[np.ndarray,np.ndarray,dict]:
    p = contract["trials"]
    def d(k): return _array(h,f"{p}/{k}")
    starts, stops, ids = d("start_time")[:],d("stop_time")[:],d("id")[:]
    valid = d("is_valid")[:]
    fields = spec["trial"]
    code = {k:_strings(d(k)) for k in ("behavioral_epoch","stimulus_type","stimulus_description","estim_target_region",
                                         "estim_target_depth","estim_current")}
    expected = (contract["trial_rows"],)
    if (any(x.shape!=expected for x in (starts,stops,ids,valid,*code.values())) or valid.dtype.kind!="b"
            or len(np.unique(ids))!=len(ids) or not np.isfinite(starts).all() or not np.isfinite(stops).all()
            or len(np.unique(starts))!=len(starts)):
        raise ValueError("Invalid or duplicate DANDI trial metadata")
    chosen = valid.copy()
    for k,v in code.items():
        chosen &= (v==str(fields["estim_current_uA"] if k=="estim_current" else fields[k]))
    width = stops-starts
    chosen &= ((width>=fields["min_pulse_duration_s"]) & (width<=fields["max_pulse_duration_s"]))
    centers = onset_windows(starts,chosen,spec)
    order = np.argsort(starts)
    take = order[np.searchsorted(starts[order],centers[0])]
    assert np.array_equal(starts[take],centers[0]) and chosen[take].all()
    return centers,ids[take],{"eligible_same_protocol":int(chosen.sum()),"selected_trial_ids":ids[take].tolist(),
                              "trial_width_s":[float(width[take].min()),float(width[take].max())],
                              "selected_true_span_s":float(centers[0,-1]-centers[0,0]),
                              "minimum_recorded_isi_s":float(np.diff(starts[order]).min())}


def lower_bound(values, lo: int, hi: int, x: float) -> int:
    """Search a typed disk vector without materializing it."""
    while lo<hi:
        mid = (lo+hi)//2
        if values[mid]<x:
            lo = mid+1
        else:
            hi = mid
    return lo


def bound_probe_clocks(h, contract: dict, low: float, high: float) -> dict:
    import h5py
    result = {}
    for path in contract["probe_clock_series"]:
        group = h[path]
        if "timestamps" not in group and "starting_time" not in group:
            children = [x for x in group.values() if isinstance(x,h5py.Group) and x.attrs.get("neurodata_type")=="ElectricalSeries"]
            if len(children)!=1:
                raise ValueError(f"No single released probe clock in {path}")
            group = children[0]
        if "timestamps" in group:
            t = _array(h,f"{group.name}/timestamps")
            if t.attrs.get("unit")!="seconds":
                raise ValueError(f"Unexpected probe timestamp unit in {path}")
            limits = [float(t[0]),float(t[-1])]
            how = "explicit_timestamps"
        else:
            t = _array(h,f"{group.name}/starting_time")
            size = _array(h,f"{group.name}/data").shape[0]  # metadata only
            t0, rate = float(t[()]), float(t.attrs["rate"])
            if rate<=0 or t.attrs.get("unit")!="seconds":
                raise ValueError(f"Unexpected probe sampling clock in {path}")
            limits = [t0,t0+(size-1)/rate]
            how = "starting_time_and_rate"
        if not (limits[0]<=low<high<=limits[1]):
            raise ValueError(f"Probe clock does not cover the locked assay in {path}")
        result[path] = {"basis":how,"support_s":limits}
    return result


def _edges(spec: dict, key: str) -> np.ndarray:
    lo,hi = spec[key]
    return np.arange(lo,hi+1,spec["bin_ms"])/1000


def eeg_bins(data, timestamps: np.ndarray, offset: int, cols: np.ndarray, edges: np.ndarray,
             center: float, dt: float, gate: dict) -> tuple[np.ndarray,dict]:
    q = center+edges
    k = np.searchsorted(timestamps,q)
    a,b = k[0],k[-1]
    if not 0<a<b<len(timestamps):
        raise ValueError("EEG clock lacks support brackets")
    steps = np.diff(timestamps[a-1:b+1])
    edge_age = max(float(q[0]-timestamps[a-1]),float(timestamps[b]-q[-1]))
    if (steps.min()<=0 or steps.max()>gate["max_gap_steps"]*dt
            or edge_age>gate["max_edge_age_steps"]*dt
            or abs(np.median(steps)/dt-1)>gate["max_rate_relative_error"]
            or np.diff(k).min()<gate["min_native_samples_per_bin"]):
        raise ValueError("EEG snippet violates the locked time/coverage gate")
    raw = data[offset+a:offset+b,cols]
    limits = np.iinfo(raw.dtype)
    if raw.min()==limits.min or raw.max()==limits.max:
        raise ValueError("Railed EEG inside the fixed assay bins")
    counts = np.diff(k)
    means = np.add.reduceat(raw,k[:-1]-a,axis=0,dtype=np.int64)/counts[:,None]
    return means,{"native_samples":int(counts.sum()),"minimum_bin_samples":int(counts.min()),
                  "maximum_gap_s":float(steps.max()),"maximum_bracket_age_s":edge_age}


def _eeg(h, contract: dict, spec: dict, centers: np.ndarray, gate: dict) -> tuple[np.ndarray,np.ndarray,dict]:
    group, el = contract["eeg"], contract["electrodes"]
    data, t = _array(h,f"{group}/data"),_array(h,f"{group}/timestamps")
    electrode_rows = _array(h,f"{group}/electrodes")[:]
    valid = _array(h,f"{el}/is_data_valid")[:]
    eid = _array(h,f"{el}/id")[:]
    names = _strings(_array(h,f"{el}/location"))
    if (data.shape!=tuple(contract["eeg_shape"]) or data.dtype!=np.int16 or data.attrs["unit"]!="volts"
            or t.attrs["unit"]!="seconds" or t.shape!=(data.shape[0],) or len(valid)!=contract["electrode_rows"]
            or len(eid)!=len(valid) or len(names)!=len(valid) or valid.dtype.kind!="b"
            or electrode_rows.shape!=(data.shape[1],) or len(np.unique(electrode_rows))!=data.shape[1]
            or np.any(electrode_rows<0) or np.any(electrode_rows>=len(valid))):
        raise ValueError("Unexpected EEG channel/clock layout")
    eligible = np.flatnonzero(valid[electrode_rows])
    cap = spec["eeg_channels"]
    if len(eligible)<cap:
        raise ValueError("Insufficient released EEG channel support")
    coll = eligible[np.linspace(0,len(eligible)-1,cap).astype(int)]
    conv = float(data.attrs["conversion"])*1e6
    shift = float(data.attrs["offset"])*1e6
    per = _array(h,f"{group}/channel_conversion")[coll] if "channel_conversion" in h[group] else 1.0
    if not (np.isfinite(conv) and conv>0 and np.isfinite(shift) and np.all(np.isfinite(per)) and np.all(per>0)):
        raise ValueError("Invalid EEG voltage conversion")
    p,q = _edges(spec,"baseline_ms"),_edges(spec,"post_ms")
    a = lower_bound(t,0,len(t),float(centers.min()+p[0]))-1
    b = lower_bound(t,0,len(t),float(centers.max()+q[-1]))+1
    if not (0<=a<b<=len(t)):
        raise ValueError("NWB EEG recording does not bracket all selected windows")
    # Two neighboring samples are available even at the extreme tested query.
    ts = t[max(0,a-1):min(len(t),b+1)]
    offset = max(0,a-1)
    if not np.all(np.isfinite(ts)) or np.any(np.diff(ts)<=0):
        raise ValueError("Non-monotone EEG time axis in the bounded recording span")
    i,j = np.searchsorted(ts,centers[0,0]+p[[0,-1]])
    dt = float(np.median(np.diff(ts[i:j])))
    if not gate["median_step_s"][0]<=dt<=gate["median_step_s"][1]:
        raise ValueError("First selected EEG window has no supported native step")
    pre, post = (np.empty((*centers.shape,len(edges)-1,cap)) for edges in (p,q))
    stats = []
    for k in np.ndindex(centers.shape):
        for out,edges in ((pre,p),(post,q)):
            y,state = eeg_bins(data,ts,offset,coll,edges,centers[k],dt,gate)
            out[k] = y*(conv*per)+shift
            stats.append(state)
    rows = electrode_rows[coll]
    return pre,post,{"columns":coll.tolist(),"electrode_rows":rows.tolist(),"electrode_ids":eid[rows].tolist(),
                     "locations":names[rows].tolist(),"valid_source_channels":len(eligible),"conversion_uv":conv,
                     "offset_uv":shift,"reference_median_step_s":dt,"native_samples_per_channel":sum(s["native_samples"] for s in stats),
                     "minimum_bin_samples":min(s["minimum_bin_samples"] for s in stats),
                     "maximum_gap_s":max(s["maximum_gap_s"] for s in stats),
                     "maximum_bracket_age_s":max(s["maximum_bracket_age_s"] for s in stats)}


def _spikes(h, contract: dict, spec: dict, centers: np.ndarray) -> tuple[np.ndarray,np.ndarray,dict]:
    u = contract["units"]
    def d(k): return _array(h,f"{u}/{k}")
    ids, end, loc = d("id")[:],d("spike_times_index")[:].astype(np.int64),_strings(d("location"))
    flat = d("spike_times")
    presence, cutoff, isi = d("presence_ratio")[:],d("amplitude_cutoff")[:],d("isi_violations")[:]
    n = contract["unit_rows"]
    if (any(x.shape!=(n,) for x in (ids,end,loc,presence,cutoff,isi)) or len(np.unique(ids))!=n
            or flat.shape!=(contract["flat_spike_times"],) or end[0]<0 or np.any(np.diff(end)<0) or end[-1]!=len(flat)):
        raise ValueError("Inconsistent published ragged spike table")
    good = ((presence>=spec["min_presence_ratio"]) & (cutoff<spec["max_amplitude_cutoff_strict"])
            & (isi<spec["max_isi_violations_strict"]) & np.isfinite(presence) & np.isfinite(cutoff) & np.isfinite(isi))
    p,q = _edges(spec,"baseline_ms"),_edges(spec,"post_ms")
    bins = [centers[...,None]+e for e in (p,q)]
    low,high = float(bins[0].min()),float(bins[1].max())
    regions = spec["unit_locations"]
    pre,post = (np.zeros((*centers.shape,len(e)-1,len(regions)),dtype=np.float64) for e in (p,q))
    witness = {}
    for j,name in enumerate(regions):
        rows = np.flatnonzero((loc==name)&good)
        if len(rows)<spec["min_units_per_region"]:
            raise ValueError(f"Too few released QC-qualified units in {name}")
        ordered = rows[np.argsort(ids[rows])]
        take = np.sort(np.random.default_rng([spec["unit_seed"],j]).permutation(ordered)[:spec["units_per_region"]])
        for i in take:
            a,b = (int(end[i-1]) if i else 0),int(end[i])
            left = lower_bound(flat,a,b,low)
            right = lower_bound(flat,left,b,high)
            events = flat[left:right]
            if (not np.isfinite(events).all() or np.any(np.diff(events)<0)
                    or (len(events) and not (low<=events[0]<=events[-1]<high))):
                raise ValueError("Unsorted or out-of-support released spike times")
            for out,edge in zip((pre,post),bins,strict=True):
                out[...,j] += np.diff(np.searchsorted(events,edge,side="left"),axis=-1)
        divisor = len(take)*spec["bin_ms"]/1000
        witness[name] = {"eligible_units":len(rows),"unit_ids":ids[take].tolist(),"unit_rows":take.tolist(),
                         "counted_pre_spikes":int(pre[...,j].sum()),"counted_post_spikes":int(post[...,j].sum())}
        pre[...,j] /= divisor
        post[...,j] /= divisor
    return pre,post,witness


def extract(h, protocol: dict) -> tuple[np.ndarray,np.ndarray,np.ndarray,dict]:
    cfg,spec = protocol["schema_contract"],protocol["selection"]
    centers, _, trials = select_trials(h,cfg,spec)
    low = float(centers.min()+spec["baseline_ms"][0]/1000)
    high = float(centers.max()+spec["post_ms"][1]/1000)
    t0 = _array(h,"/timestamps_reference_time").asstr()[()]
    if not t0:
        raise ValueError("No released NWB time reference")
    probe = bound_probe_clocks(h,cfg,low,high)
    pre,post,eeg = _eeg(h,cfg,spec,centers,protocol["clock_gate"])
    x,y,units = _spikes(h,cfg,spec,centers)
    return np.concatenate((pre,x),axis=-1),np.concatenate((post,y),axis=-1),centers,{
        "clock_reference":t0,"recording_span_s":[low,high],"probe_clock_support":probe,
        "trials":trials,"eeg":eeg,"units":units}
