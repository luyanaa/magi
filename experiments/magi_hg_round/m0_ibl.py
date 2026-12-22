"""Run the locked, development-only M0 IBL public data intake."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import time
from urllib.error import URLError

import numpy as np

from . import m0_ibl_sources as ibl
from .m0_ibl_sources import IntakeError

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "results/magi_hg/m0_ibl_v1_protocol.json"
PROTOCOL_SHA256 = "afbe22e4e8534c23ec0eac3f863922a53a55eaeff02d4bc48ea843658a685a82"
TRIAL_COLS = ["intervals_0", "intervals_1", "stimOn_times", "feedback_times", "choice"]
CLUSTER_COLS = ["pid", "eid", "label", "atlas_id", "cluster_id", "channels", "rawInd", "uuids", "amp_median"]


def load_protocol(path: Path = PROTOCOL) -> dict:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROTOCOL_SHA256:
        raise IntakeError("M0 IBL protocol does not match its pre-data lock")
    return json.loads(raw)


def _registry(sources: ibl.PublicSources, protocol: dict) -> tuple:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    spec, cap = protocol["sources"], protocol["budget"]["max_small_object_bytes"]
    freeze, atlas = (ibl.csv_rows(sources.fetch(spec[key]["url"], cap, sha256=spec[key]["sha256"])) for key in ("freeze", "atlas"))
    anatomy = ibl.coarse_atlas(atlas, protocol["sampling"]["parent_regions"])
    clusters = spec["clusters"]
    path = sources.fetch(spec["bucket"] + clusters["key"], clusters["bytes"], size=clusters["bytes"], md5=clusters["published_md5"])
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != clusters["rows"]:
        raise IntakeError("Published cluster table row count mismatch")
    table = parquet.read(columns=CLUSTER_COLS)
    good = table.filter(pc.greater_equal(table["label"], protocol["sampling"]["good_unit_label_min"]))
    sample, coverage = ibl.shortlist(freeze, good.to_pylist(), anatomy, protocol["sampling"], protocol["budget"]["candidate_mouse_limit"])
    registry = {"resolved_insertions": len(freeze), "eids": len({r["eid"] for r in freeze}),
                "mice": len({r["subject"] for r in freeze}), "published_cluster_rows": parquet.metadata.num_rows,
                "published_good_unit_rows": len(good), "single_insertion_coverage_before_snr": coverage}
    return sample, registry


def _prefix(row: dict) -> str:
    return f'data/{row["lab"]}/Subjects/{row["subject"]}/{row["date"]}/{int(row["session_number"]):03d}/'


def _preflight(row: dict, units: dict, client: ibl.PublicSources, protocol: dict) -> tuple[dict, dict, dict]:
    report = dict(row, coarse_counts={region: len(u) for region,u in units.items()}, qualified_min=0)
    prefix = _prefix(row)
    try:
        objects = ibl.session_assets(row, prefix, client.manifest(prefix), protocol["sources"], protocol["budget"])
        rms = np.load(client.asset(objects["rms"]), allow_pickle=False)
        qualified, ap = ibl.ap_quality(rms, units, protocol["sampling"]["ap_snr_proxy_min"])
        report.update(ap=ap, ap_quality_complete=not any(row["ratio_unchecked"] for row in ap.values()))
        if report["ap_quality_complete"]:
            report["qualified_min"] = min(map(len, qualified.values()))
        return report, objects, qualified
    except (IntakeError, URLError, TimeoutError) as exc:
        report["preflight_issue"] = str(exc)
        return report, {}, {}


def _join_units(units: dict, uuids: list[str], cluster_channels: np.ndarray, ccfs: np.ndarray, raw: np.ndarray) -> None:
    for members in units.values():
        for u in members:
            if not (0 <= u.cluster < len(uuids) and u.cluster < len(cluster_channels)
                    and 0 <= u.channel < len(ccfs) and u.channel < len(raw)
                    and uuids[u.cluster] == u.uuid and int(cluster_channels[u.cluster]) == u.channel
                    and abs(int(ccfs[u.channel])) == abs(u.ccf) and int(raw[u.channel]) == u.raw_channel):
                raise IntakeError("Aggregate/ALF disagrees on selected cluster UUID, channel, CCF or rawInd")


def _monotonic(t: np.ndarray) -> bool:
    return t.ndim == 1 and len(t) > 1 and bool(np.isfinite(t).all() and np.all(t[:-1] <= t[1:]))


def _sample_rate(text: str) -> float:
    match = re.search(r"(?m)^imSampRate=([\deE.+-]+)\s*$", text)
    if match is None or not 0 < float(match[1]) < math.inf:
        raise IntakeError("Missing finite AP imSampRate")
    return float(match[1])


def _ap_alignment(t: np.ndarray, samples: np.ndarray, fs: float, knots: np.ndarray, gate: dict) -> dict:
    if (not _monotonic(t) or len(t) != len(samples) or not _monotonic(samples)
            or knots.ndim != 2 or knots.shape[0] < 2 or knots.shape[1] != 2
            or not np.isfinite(knots).all() or (np.diff(knots, axis=0) <= 0).any()):
        raise IntakeError("Invalid ALF spike axis or AP sync anchors")
    left = int(np.searchsorted(samples, np.ceil(knots[0,0]*fs), side="left"))
    right = int(np.searchsorted(samples, np.floor(knots[-1,0]*fs), side="right"))
    checked = min(gate["ap_map_checks"], right-left)
    if checked < gate["min_ap_map_checks"]:
        raise IntakeError("Insufficient spike/sample matches inside the published AP anchors")
    i = np.linspace(left, right-1, checked, dtype=int)
    error = np.abs(np.interp(samples[i]/fs, knots[:,0], knots[:,1]) - t[i])
    return {"ap_checks": checked, "ap_knots": len(knots), "ap_sample_rate_hz": fs,
            "ap_p99_s": float(np.quantile(error,0.99)), "ap_max_s": float(error.max()),
            "ap_pass": bool(np.quantile(error,0.99) <= gate["max_ap_map_p99_error_s"] and error.max() <= gate["max_ap_map_worst_s"])}


def _bpod_alignment(trial_starts: np.ndarray, intervals: np.ndarray, cfg: dict) -> dict:
    if intervals.shape != (len(trial_starts),2):
        raise IntakeError("Bpod interval rows do not match the fixed trials revision")
    valid = np.isfinite(intervals[:,0]) & np.isfinite(trial_starts)
    src, dst = intervals[valid,0], trial_starts[valid]
    if len(src) < cfg["min_bpod_matches"] or not _monotonic(src) or not _monotonic(dst) or src[-1] <= src[0]:
        raise IntakeError("Too few ordered matched Bpod and session trial starts")
    x, y = src-src.mean(), dst-dst.mean()
    rate = float(x@y/(x@x))
    residual = float(np.quantile(np.abs(y-rate*x),0.95))
    return {"bpod_rows": len(src), "bpod_rate": rate, "bpod_p95_s": residual,
            "bpod_pass": abs(rate-1) <= cfg["max_bpod_affine_rate_error"] and residual <= cfg["max_bpod_affine_p95_residual_s"]}


def _window_inputs(spike_t: np.ndarray, knots: np.ndarray, wheel_t: np.ndarray, wheel_x: np.ndarray,
                   trials: dict, protocol: dict) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    if not _monotonic(wheel_t) or wheel_t.shape != wheel_x.shape or not np.isfinite(wheel_x).all():
        raise IntakeError("Wheel time and position must be finite and aligned")
    a, b, stim, feedback, choice = (trials[key] for key in TRIAL_COLS)
    clean = np.isfinite(a+b+stim+feedback+choice) & (a <= stim) & (stim <= feedback) & (feedback <= b) & (a < b)
    if not _monotonic(a[clean]):
        raise IntakeError("No ordered complete session-axis trials")
    config = protocol["baseline"]
    n = sum(config[key] for key in ("fit_bins", "unused_gap_bins", "eval_bins"))
    dt = config["bin_s"]
    start = math.ceil(max(spike_t[0], knots[0,1], a[clean][0], wheel_t[0])/dt)*dt
    end = min(spike_t[-1], knots[-1,1], b[clean].max(), wheel_t[-1])
    edges = start + dt*np.arange(n+1)
    if edges[-1] > end:
        raise IntakeError("Asserted sources do not overlap for a complete 300 s common window")
    keep = np.flatnonzero(clean & (a >= start) & (b <= edges[-1]))
    if len(keep) < protocol["clock_gate"]["min_scored_window_trials"]:
        raise IntakeError("Insufficient valid trial events within the common window")
    events = [{"start_s": float(a[i]), "stim_on_s": float(stim[i]), "feedback_s": float(feedback[i]),
               "end_s": float(b[i]), "choice": float(choice[i])} for i in keep]
    # At each edge, only take the most recent event strictly before the edge.
    asof = np.searchsorted(wheel_t, edges, side="left") - 1
    if asof[0] < 0:
        raise IntakeError("Missing causal wheel sample before the first bin")
    return edges, np.diff(wheel_x[asof]), events


def _counts(t: np.ndarray, ids: np.ndarray, units: dict, edges: np.ndarray, tier: int, protocol: dict) -> tuple:
    base, sample = protocol["baseline"], protocol["sampling"]
    lo, hi = np.searchsorted(t, [edges[0], edges[-1]], side="left")
    indices = np.searchsorted(edges, t[lo:hi], side="right") - 1
    clusters = ids[lo:hi].astype(np.intp, copy=False)
    seen = np.bincount(clusters[indices < base["fit_bins"]])
    rates, panel = [], {}
    for region, members in units.items():
        active = [u for u in members if u.cluster < len(seen) and seen[u.cluster] >= sample["min_fit_spikes_per_unit"]]
        if len(active) < tier:
            raise IntakeError(f"{region} has {len(active)} supported fit units, under locked tier {tier}")
        chosen = [u.cluster for u in active[:tier]]
        counts = np.bincount(indices[np.isin(clusters, chosen)], minlength=len(edges)-1)
        rates.append(counts / (tier * base["bin_s"]))
        panel[region] = {"q_ap_pass_units": len(members), "fit_supported_units": len(active), "selected_cluster_ids": chosen}
    return np.column_stack(rates), panel


def _score(rates: np.ndarray, cfg: dict) -> dict:
    fit = rates[:cfg["fit_bins"]]
    mean = fit.mean(axis=0)
    x, y = fit[:-1]-mean, fit[1:]-mean
    energy = np.einsum("td,td->d", x, x)
    cross = np.einsum("td,td->d", x, y)
    rho = np.clip(np.divide(cross, energy, out=np.zeros_like(cross), where=energy>0), 0, cfg["maximum_rho"])
    eval_first = cfg["fit_bins"] + cfg["unused_gap_bins"]
    starts = np.arange(eval_first, len(rates)-max(cfg["lead_bins"]))
    forecasts = {}
    def rmse(predicted, target):
        return np.sqrt(np.mean((predicted-target)**2, axis=0)).tolist()
    for h in cfg["lead_bins"]:
        truth, now = rates[starts+h], rates[starts]
        forecasts[str(h)] = {"fit_mean": rmse(mean, truth), "persistence": rmse(now, truth),
                             "diag_ar1": rmse(mean + (now-mean)*rho**h, truth)}
    return {"fit_mean_hz": mean.tolist(), "fit_rho": rho.tolist(), "eval_first_bin": eval_first,
            "origin_count": len(starts), "rmse_hz_by_region": forecasts}


def _read_trials(path: Path) -> dict[str, np.ndarray]:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=TRIAL_COLS)
    # Missing released events remain NaN and are filtered by the clock/window audit.
    return {key: table[key].to_numpy() for key in TRIAL_COLS}


def _run_session(client: ibl.PublicSources, objects: dict, units: dict, tier: int, protocol: dict) -> dict:
    import pyarrow.parquet as pq

    def arr(key):
        return np.load(client.asset(objects[key]), allow_pickle=False)

    _join_units(units, [r["uuids"] for r in ibl.csv_rows(client.asset(objects["uuids"]))],
                arr("cluster_channels"), arr("ccf"), arr("raw_ind"))
    path = client.asset(objects["passing"])
    spikes = pq.read_table(path, columns=["samples", "times", "clusters"])
    t, samples, ids = (spikes[key].combine_chunks().to_numpy() for key in ("times", "samples", "clusters"))
    fs = _sample_rate(client.asset(objects["ap_meta"]).read_text(encoding="utf-8"))
    knots = arr("sync")
    clock = _ap_alignment(t, samples, fs, knots, protocol["clock_gate"])
    trials = _read_trials(client.asset(objects["trial"]))
    clock.update(_bpod_alignment(trials["intervals_0"], arr("bpod"), protocol["clock_gate"]))
    if not clock["ap_pass"] or not clock["bpod_pass"]:
        return {"pass": False, "stage": "clock", "issue": "Published clock consistency gate failed", "clock": clock}
    edges, wheel_delta, events = _window_inputs(t, knots, arr("wheel_t"), arr("wheel_x"), trials, protocol)
    rates, panel = _counts(t, ids, units, edges, tier, protocol)
    return {"pass": True, "stage": "baseline", "clock": clock, "selected_panel": panel,
            "bin_edges_session_s": edges.tolist(), "region_rates_hz_per_unit": rates.tolist(),
            "wheel_delta_rad": wheel_delta.tolist(), "overlap_trials": events, "baseline": _score(rates, protocol["baseline"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, help="Private cache for public, pinned IBL assets")
    args = parser.parse_args()
    protocol = load_protocol()
    output = ROOT / protocol["output"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite the locked M0 IBL result: {output.name}")
    stamp, begin = datetime.now(timezone.utc).isoformat(), time.monotonic()
    client = ibl.PublicSources(args.cache, protocol["sources"]["bucket"], protocol["budget"])
    candidates, registry = _registry(client, protocol)
    preflight = [_preflight(row, units, client, protocol) for row,units in candidates]
    tier, breadth, coverage = ibl.choose_tier([line for line,_,_ in preflight], protocol["sampling"])
    sessions = []
    if tier is not None:
        ready = ((line, objects, units) for line,objects,units in preflight if line["qualified_min"] >= tier)
        for line, objects, units in list(ready)[:protocol["budget"]["max_trace_sessions"]]:
            info = {field: line[field] for field in ("pid", "eid", "subject", "lab", "date", "probe_name")}
            try:
                result = _run_session(client, objects, units, tier, protocol)
            except (IntakeError, URLError, TimeoutError) as exc:
                result = {"pass": False, "stage": "intake", "issue": str(exc)}
            sessions.append({**info, **result})
    passed = len({item["subject"] for item in sessions if item["pass"]})
    deps = (Path(__file__).resolve(), Path(ibl.__file__).resolve())
    result = {"schema": "magi_hg.m0_ibl.results.v1", "protocol_sha256": PROTOCOL_SHA256,
              "source_sha256": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in deps},
              "started_at_utc": stamp, "elapsed_s": time.monotonic()-begin,
              "versions": {key: version(key) for key in ("numpy", "pyarrow")},
              "regions_in_column_order": protocol["sampling"]["parent_regions"],
              "registry": registry, "shortlist": [line for line,_,_ in preflight],
              "shortlist_distinct_mice_by_snr_tier": coverage, "chosen_units_per_region": tier,
              "three_mouse_support_before_traces": breadth, "sessions": sessions,
              "passed_distinct_mice": passed, "coverage_verified": passed >= protocol["sampling"]["target_distinct_mice"],
              "remote": {"get_count": client.request_count, "bytes_received": client.bytes_received, "objects": client.ledger}}
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with output.open("x", encoding="utf-8") as file:
        file.write(text)
    print(f"[M0 IBL] {passed} successful sessions; wrote {output.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
