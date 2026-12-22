"""Two-stage DANDI M0-Stim: bounded NWB projection, then offline fixed-dose FIR scoring."""
from __future__ import annotations

import argparse
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np

from . import m0_stim_nwb

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "results/magi_hg/m0_stim_v1_protocol.json"
PROTOCOL_SHA256 = "5b6676f1a3f97eb37bbfda400a10294cdb5a1c74d6407fef033dcf89121e4c14"
PROTOCOL_COMMIT = "04f68a060c17d331315c1cf88094adc19568d7cd"


def load_protocol() -> dict:
    raw = PROTOCOL.read_bytes()
    if sha256(raw).hexdigest()!=PROTOCOL_SHA256:
        raise ValueError("M0-Stim protocol differs from the pre-response lock")
    return json.loads(raw)


def _require_new(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite the locked M0-Stim artifact: {path.name}")


def _code_hashes() -> dict[str,str]:
    return {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__).resolve(),Path(m0_stim_nwb.__file__).resolve())}


def extract_fragment(cache: Path, protocol: dict) -> Path:
    import h5py

    cache.mkdir(parents=True,exist_ok=True)
    dest = cache / protocol["local_excerpt"]
    _require_new(dest)
    with m0_stim_nwb.RangeNWB(protocol["source"]) as remote:
        with h5py.File(remote,"r",rdcc_nbytes=16*1024**2) as nw:
            pre,post,centers,audit = m0_stim_nwb.extract(nw,protocol)
            nwb_version = str(nw.attrs["nwb_version"])
        audit["transport"] = {"etag":remote.etag,"bytes":remote.bytes_received,"requests":len(remote.ledger),
                              "http_requests_including_disconnects":remote.request_count,
                              "range_ledger":remote.ledger,"full_file_downloaded":False}
    audit.update({"asset_id":protocol["source"]["asset_id"],"protocol_sha256":PROTOCOL_SHA256,
                  "nwb_version":nwb_version,"extractor_sha256":_code_hashes(),
                  "runtime":{"python":sys.version.split()[0],"numpy":np.__version__,"h5py":version("h5py")}})
    with dest.open("xb") as f:
        np.savez_compressed(f,pre=pre,post=post,centers_s=centers,audit=np.array(json.dumps(audit,allow_nan=False)))
    print(f"[M0-Stim extract] saved {len(centers[0])} paired windows, {audit['transport']['bytes']} remote bytes",flush=True)
    return dest


def _shape_gate(pre: np.ndarray, post: np.ndarray, centers: np.ndarray, protocol: dict) -> None:
    s = protocol["selection"]
    n = s["n_pulses"]
    channels = s["eeg_channels"]+len(s["unit_locations"])
    p = (s["baseline_ms"][1]-s["baseline_ms"][0])//s["bin_ms"]
    q = (s["post_ms"][1]-s["post_ms"][0])//s["bin_ms"]
    if (pre.shape!=(2,n,p,channels) or post.shape!=(2,n,q,channels) or centers.shape!=(2,n)
            or not np.isfinite(pre).all() or not np.isfinite(post).all() or not np.isfinite(centers).all()
            or np.any(pre[...,s["eeg_channels"]:]<0) or np.any(post[...,s["eeg_channels"]:]<0)
            or np.any(np.diff(centers[0])<=0) or not np.array_equal(centers[1],centers[0]+s["pseudo_shift_s"])):
        raise ValueError("Invalid locked excerpt shapes, amplitudes or time axes")


def _stats(err: np.ndarray) -> dict:
    mse = float(np.square(err).mean())
    return {"mse":mse,"rmse":mse**0.5,"ensemble_mean_rmse":float(np.sqrt(np.square(err.mean(axis=0)).mean()))}


def _gain(mse: float, base: float) -> float | None:
    return 1.0-mse/base if base>0 else None


def score_arrays(pre: np.ndarray, post: np.ndarray, centers: np.ndarray, protocol: dict) -> dict:
    _shape_gate(pre,post,centers,protocol)
    s = protocol["selection"]
    fit_end = s["n_fit"]
    test_start = fit_end+s["n_embargo"]
    if len(centers[0])-test_start!=s["n_test"]:
        raise ValueError("Invalid score split")
    ant = pre.mean(axis=2,keepdims=True)
    delta = post-ant
    k, shifted_k = delta[:,:fit_end].mean(axis=1)
    locked_mean = ant[0,:fit_end].mean(axis=0)
    delta_test, placebo = delta[:,test_start:]
    truth = post[0,test_start:]
    errs = {"pre_pulse_persistence":delta_test,"fit_constant":truth-locked_mean,
            "pulse_fir":delta_test-k,"shifted_fir":delta_test-shifted_k}
    n_eeg = s["eeg_channels"]
    views = {"EEG":(slice(0,n_eeg),"uV"),**{name:(slice(n_eeg+j,n_eeg+j+1),"spikes/s/unit")
                                           for j,name in enumerate(s["unit_locations"])}}
    acceptance = protocol["acceptance"]
    lag = np.arange(*s["post_ms"],s["bin_ms"])
    held = delta_test.mean(axis=0)
    pseudo_true_err = placebo-k
    results = {}
    for name,(v,unit) in views.items():
        scores = {key:_stats(x[...,v]) for key,x in errs.items()}
        null = {"pre_pulse_persistence":_stats(placebo[...,v]),"true_pulse_fir":_stats(pseudo_true_err[...,v])}
        gains = {key:_gain(scores["pulse_fir"]["mse"],val["mse"]) for key,val in scores.items() if key!="pulse_fir"}
        null_gain = _gain(null["true_pulse_fir"]["mse"],null["pre_pulse_persistence"]["mse"])
        passed = (all(x is not None and x>=acceptance["min_true_relative_mse_gain"] for x in gains.values())
                  and null_gain is not None and null_gain<=acceptance["max_pseudo_relative_mse_gain_vs_persistence"])
        bands = {}
        for label,(a,b) in protocol["analysis"]["subwindows_ms"].items():
            incl = (lag>=a)&(lag<b)
            bands[label] = {"fit_pulse_mean_delta_by_output":k[incl,v].mean(axis=0).tolist(),
                            "heldout_pulse_mean_delta_by_output":held[incl,v].mean(axis=0).tolist(),
                            "heldout_pulse_rms_delta":float(np.sqrt(np.square(held[incl,v]).mean())),
                            "heldout_pseudo_rms_delta":float(np.sqrt(np.square(placebo[:,incl,v].mean(axis=0)).mean()))}
        results[name] = {"unit":unit,"true_test":scores,"true_relative_mse_gains":gains,"pseudo_test":null,
                         "pseudo_gain_vs_persistence":null_gain,"response_gate_pass":passed,"subwindows":bands}
    return {"response_bins_left_ms":lag.tolist(),"split_indices":{"fit":[0,fit_end],"embargo":[fit_end,test_start],
                                                                 "test":[test_start,len(centers[0])]},
            "fit_mean_prestim_by_output":locked_mean[0].tolist(),"pulse_kernel_by_output":k.tolist(),
            "shifted_kernel_by_output":shifted_k.tolist(),"true_heldout_mean_delta_by_output":held.tolist(),
            "pseudo_heldout_mean_delta_by_output":placebo.mean(axis=0).tolist(),"readouts":results}


def score_fragment(cache: Path, protocol: dict) -> None:
    output = ROOT / protocol["out"]
    _require_new(output)
    file = cache / protocol["local_excerpt"]
    if file.is_symlink():
        raise ValueError("The excerpt must be the local frozen projection")
    with np.load(file,allow_pickle=False) as z:
        audit = json.loads(z["audit"].item())
        if (audit["protocol_sha256"]!=PROTOCOL_SHA256 or audit["asset_id"]!=protocol["source"]["asset_id"]
                or audit["transport"]["etag"]!=f'"{protocol["source"]["dandi_etag"]}"'
                or audit["transport"]["bytes"]>protocol["source"]["transport"]["max_bytes"]):
            raise ValueError("Excerpt provenance does not match the frozen study")
        t = z["centers_s"]
        scores = score_arrays(z["pre"],z["post"],t,protocol)
    with file.open("rb") as f:
        digest = file_digest(f,"sha256").hexdigest()
    result = {"schema":"magi_hg.m0_stim.results.v1","protocol_commit":PROTOCOL_COMMIT,
              "protocol_sha256":PROTOCOL_SHA256,"source":{k:protocol["source"][k] for k in
                  ("dandiset","version","doi","asset_id","path","dandi_etag","published_sha256")},
              "excerpt":{"file":file.name,"sha256":digest,"bytes":file.stat().st_size},
              "engineering_pass":True,"ingest":audit,"centers_s":t.tolist(),"score":scores,
              "scorer_sha256":_code_hashes(),"runtime":{"python":sys.version.split()[0],"numpy":np.__version__}}
    with output.open("x",encoding="utf-8") as f:
        f.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("[M0-Stim score]",{k:v["response_gate_pass"] for k,v in scores["readouts"].items()},flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("extract","score"))
    parser.add_argument("--cache",type=Path,required=True)
    args = parser.parse_args()
    p = load_protocol()
    if args.stage=="extract":
        extract_fragment(args.cache.resolve(),p)
    else:
        score_fragment(args.cache.resolve(strict=True),p)


if __name__=="__main__":
    main()
