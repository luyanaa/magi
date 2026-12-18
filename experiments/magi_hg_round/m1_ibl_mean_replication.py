"""Replicate the locked M1 mean-only procedure with two independent local fits."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np

from . import m0_ibl as m0, m0_ibl_sources as src
from . import m1_ibl_mean_calibration as calibration, m1_ibl_regional_baseline as m1, m1_ibl_temporal as temporal
from .m0_ibl_sources import IntakeError

PROTOCOL = m1.ROOT / "results/magi_hg/m1_ibl_mean_replication_v1_protocol.json"
PROTOCOL_SHA256 = "d6add1021a7ba6a3638d0ba36d56cb015cdb1357bba943109a192b703a63e506"
IDENTITY = ("subject", "eid", "pid", "probe_name")


def _pinned_inputs(config: dict) -> tuple[dict, dict, dict]:
    pins = config["sources"]
    m0_evidence = temporal._load_pin(pins["m0_results"])
    discovery = temporal._load_pin(pins["discovery_results"])
    if (m0_evidence["protocol_sha256"] != m0.PROTOCOL_SHA256
            or any(temporal._sha(m1.ROOT / path) != sha for path,sha in m0_evidence["source_sha256"].items())):
        raise IntakeError("M0 intake code and data pins differ from the accepted cohort")
    if (not discovery["acceptance"]["engineering_pass"] or not discovery["decision"]["independent_animal_followup_warranted"]
            or discovery["protocol_sha256"] != calibration.PROTOCOL_SHA256
            or discovery["runner_sha256"] != temporal._sha(Path(calibration.__file__))):
        raise IntakeError("Unqualified or changed discovery protocol/scorer")
    if (pins["baseline_protocol_sha256"] != m1.PROTOCOL_SHA256 or pins["baseline_runner_sha256"] != temporal._sha(Path(m1.__file__))
            or pins["temporal_reader_sha256"] != temporal._sha(Path(temporal.__file__))):
        raise IntakeError("Inherited M1 fitting/scoring code differs from the lock")
    preceding = m1._pinned_json(calibration.PROTOCOL, calibration.PROTOCOL_SHA256)
    original = m1._pinned_json(m1.PROTOCOL, m1.PROTOCOL_SHA256)
    panel = config["panel"]
    if (m0_evidence["regions_in_column_order"] != panel["region_order"] or m0_evidence["chosen_units_per_region"] != panel["units_per_region"]
            or any(panel[k] != preceding["windows"][k] for k in ("region_order", "units_per_region", "bin_s"))
            or panel["min_gap_s"] != preceding["windows"]["minimum_gap_s"]):
        raise IntakeError("Replication observation scheme differs from the M0/source comparison panels")
    accepted = {s["subject"] for s in m0_evidence["sessions"] if s["pass"]}
    bound = {a["subject"] for a in config["animals"]}
    if (len(config["animals"]) != len(bound) or len(bound) != config["acceptance"]["required_animals"] or bound != accepted
            or discovery["identity"]["subject"] in bound or len({a["eid"] for a in config["animals"]}) != len(bound)):
        raise IntakeError("Replication animals do not match the two fixed independent M0 sessions")
    return m0_evidence, original, preceding


def _local_fit(session: dict, animal: dict, original: dict, arm: str, dt: int) -> dict:
    start, end = animal["excluded_m0_span_s"]
    observed_edges = np.asarray(session["bin_edges_session_s"])
    n = original["data"]["fit"][1] - original["data"]["fit"][0]
    if (any(session[k] != animal[k] for k in IDENTITY) or not session["pass"]
            or not all(session["clock"][k] for k in ("ap_pass", "bpod_pass"))
            or not np.array_equal(observed_edges, np.arange(start, end+dt, dt))
            or animal["local_fit_span_s"] != [start, start+n*dt]):
        raise IntakeError("M0 session identity or fixed local fit time window mismatch")
    fit = np.asarray(session["region_rates_hz_per_unit"][:n], dtype=np.float64)
    mean, scale, models = m1._fit_models(fit, dict(original["model"],gaussian_arms=[arm]))
    model = models[arm]
    frozen = session["baseline"]
    parity = max(float(np.abs(mean-frozen["fit_mean_hz"]).max()), float(np.abs(np.diag(model.a)-frozen["fit_rho"]).max()))
    if parity > original["acceptance"]["numeric_abs_tol"]:
        raise IntakeError("Local mean/poles fail reproduction of the original M0 fit")
    return {"fit_mean_hz_per_unit": mean.tolist(), "fit_scale_hz_per_unit": scale.tolist(),
            "m0_mean_and_pole_max_abs_delta": parity,
            "fit_models_in_z": {arm:{"a": model.a.tolist(), "q": model.q.tolist()}}}


def _locked_cache(client: src.PublicSources, release: dict, old_ledger: list[dict], prior: dict) -> dict[str, Path]:
    prefix = m0._prefix(release)
    known = {}
    for entry in old_ledger:
        path = unquote(urlparse(entry["url"]).path[1:])
        if entry.get("listed_etag") and path.startswith(prefix):
            known[path] = entry
    listed = {name:src.Asset(name, entry["bytes"], entry["listed_etag"]) for name,entry in known.items()}
    assets = src.session_assets(release,prefix,listed,prior["sources"],prior["budget"])
    chosen = {}
    for name in ("passing", *temporal.SIDECARS):
        asset = assets[name]
        entry = known[asset.key]
        # Reuse the original cache naming and checksum implementation. No HTTP budget.
        chosen[name] = client.fetch(entry["url"],asset.size,size=asset.size,etag=asset.etag,sha256=entry["sha256"])
    return chosen


def _project_local(parquet, windows: list, animal: dict) -> tuple[list[list[int]], dict]:
    md = parquet.metadata
    schema = parquet.schema_arrow
    columns = {name:schema.get_field_index(name) for name in temporal.SORT_FIELDS}
    if min(columns.values()) < 0:
        raise IntakeError("Original local sorting object lacks the required three columns")
    stats = [md.row_group(i).column(columns["times"]).statistics for i in range(md.num_row_groups)]
    if (not stats or any(s is None or not s.has_min_max or s.null_count != 0 for s in stats)
            or any(x.max > y.min for x,y in zip(stats,stats[1:]))
            or any(not stats[0].min <= lo < hi <= stats[-1].max for lo,hi in windows)):
        raise IntakeError("Locked phases are unsupported by the local sorted timestamp index")
    plan = [[i for i,s in enumerate(stats) if s.max >= lo and s.min < hi] for lo,hi in windows]
    required = sorted({i for row in plan for i in row})
    size = sum(md.row_group(i).column(j).total_compressed_size for i in required for j in columns.values())
    if not all(plan) or plan != animal["row_groups_per_window"] or size != animal["projected_column_bytes"]:
        raise IntakeError("Local Parquet projection differs from the locked footer-only layout")
    loaded = {}
    for i in required:
        table = parquet.read_row_group(i,columns=list(temporal.SORT_FIELDS),use_threads=False)
        if any(table[key].null_count for key in temporal.SORT_FIELDS):
            raise IntakeError("Unexpected null spike entries in a pinned local row group")
        loaded[i] = tuple(table[k].to_numpy() for k in temporal.SORT_FIELDS)
    return plan, loaded


def _read_phases(files: dict[str, Path], windows: list, animal: dict, ids: list, dt: int, gate: dict, evidence: dict) -> None:
    import pyarrow.parquet as pq

    def arr(name):
        return np.load(files[name],allow_pickle=False)

    trials = m0._read_trials(files["trial"])
    bpod = m0._bpod_alignment(trials["intervals_0"],arr("bpod"),gate)
    fs, knots = m0._sample_rate(files["ap_meta"].read_text(encoding="utf-8")), arr("sync")
    covers = temporal._windows_cover_behavior(trials,arr("wheel_t"),arr("wheel_x"),windows,gate["min_scored_window_trials"])
    evidence["bpod"] = bpod
    evidence["windows"] = phases = [{"session_s_half_open": w, **c, "coverage_pass": False} for w,c in zip(windows,covers)]
    with pq.ParquetFile(files["passing"],pre_buffer=False) as parquet:
        plan, data = _project_local(parquet,windows,animal)
    for (left,right), layout, phase in zip(windows,plan,phases):
        phase["row_groups"] = layout
        try:
            if not (bpod["bpod_pass"] and phase["wheel_coverage_pass"] and phase["task_coverage_pass"]):
                raise IntakeError("Fixed interval lacks compatible session-clock behavior coverage")
            t, samples, label = temporal._clip_events([data[i] for i in layout],left,right)
            ap = m0._ap_alignment(t,samples,fs,knots,gate)
            phase["ap_clock"] = ap
            if not (ap["ap_pass"] and ap["ap_checks"] == gate["ap_map_checks"] and knots[0,1] <= left < right <= knots[-1,1]):
                raise IntakeError("Fixed interval fails the inherited full AP anchor check")
            counts = temporal._panel_counts(t,label,np.arange(left,right+dt,dt),ids)
            phase.update(coverage_pass=True,sorted_window_rows=len(t),panel_counts_by_bin=counts.tolist())
        except IntakeError as exc:
            phase["issue"] = str(exc)


def _animal(config: dict, pin: dict, session: dict, release: dict, archive: dict, prior: dict,
            original: dict, inherited: dict, client: src.PublicSources, evidence: dict) -> None:
    panel = config["panel"]
    dt, tier = panel["bin_s"], panel["units_per_region"]
    ids = [session["selected_panel"][r]["selected_cluster_ids"] for r in panel["region_order"]]
    if any(len(x) != tier for x in ids) or len({i for x in ids for i in x}) != tier*len(ids):
        raise IntakeError("Fixed original M0 panels are incomplete or overlap")
    windows = dict(panel,pairs=pin["pairs"],excluded_temporal_windows_s=[pin["excluded_m0_span_s"]],minimum_gap_s=panel["min_gap_s"])
    phases = calibration._new_windows(windows)
    frozen = _local_fit(session,pin,original,inherited["forecast"]["model_arm"],dt)
    evidence.update(fitted_local=frozen,local_fit_span_s=pin["local_fit_span_s"],panel_cluster_ids_by_region=ids)
    files = _locked_cache(client,release,archive["remote"]["objects"],prior)
    _read_phases(files,phases,pin,ids,dt,prior["clock_gate"],evidence)
    if not all(b["coverage_pass"] for b in evidence["windows"]):
        return
    eval_config = dict(inherited,windows=windows)
    calibration._evaluate(evidence,eval_config,original,frozen)
    if evidence["acceptance"]["engineering_pass"]:
        decision = evidence["decision"]
        decision["passes_frozen_benefit_gate"] = decision.pop("independent_animal_followup_warranted")


def _verdict(animals: list[dict], required: int) -> dict:
    evaluated = [a for a in animals if a["acceptance"]["engineering_pass"]]
    passes = [a["subject"] for a in evaluated if a["decision"]["passes_frozen_benefit_gate"]]
    complete = len(evaluated) == required
    verdict = "incomplete" if not complete else ("replicated" if len(passes) == required else ("mixed" if passes else "not_replicated"))
    return {"engineering_complete": complete,"replication_pass": verdict=="replicated","verdict": verdict,
            "animals_expected":required,"animals_evaluated":[a["subject"] for a in evaluated],"animals_passing":passes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True,type=Path)
    args = parser.parse_args()
    config = m1._pinned_json(PROTOCOL,PROTOCOL_SHA256)
    output = m1.ROOT / config["output"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite the locked M1 independent replication: {output.name}")

    from pyarrow import ArrowInvalid

    started = datetime.now(timezone.utc).isoformat()
    archive, original, inherited = _pinned_inputs(config)
    prior = m0.load_protocol()
    client = src.PublicSources(args.cache,prior["sources"]["bucket"],dict(prior["budget"],max_http_gets=0,max_total_bytes=0))
    sessions = {row["subject"]:row for row in archive["sessions"] if row["pass"]}
    releases = {row["pid"]:row for row in archive["shortlist"]}
    animals = []
    for pin in config["animals"]:
        animal = {**{key:pin[key] for key in IDENTITY},"acceptance":{"engineering_pass":False,"model_refit":False}}
        animals.append(animal)
        try:
            _animal(config,pin,sessions[pin["subject"]],releases[pin["pid"]],archive,prior,original,inherited,client,animal)
        except (IntakeError, ArrowInvalid, FileNotFoundError) as exc:
            animal["issue"] = str(exc)
    verdict = _verdict(animals,config["acceptance"]["required_animals"])
    runner = Path(__file__).resolve()
    result = {"schema": "magi_hg.m1_ibl.mean_replication.results.v1", "protocol_sha256":PROTOCOL_SHA256,
              "runner_path":str(runner.relative_to(m1.ROOT)),"runner_sha256":temporal._sha(runner),
              "started_at_utc":started,"versions":{k:version(k) for k in ("numpy", "pyarrow")},
              "sources":config["sources"],"panel":config["panel"],"animals":animals,"acceptance":verdict,
              "offline_inputs":{"http_gets":client.request_count,"bytes_received":client.bytes_received,"verified_files":client.ledger}}
    text = json.dumps(result,indent=2,allow_nan=False) + "\n"
    with output.open("x",encoding="utf-8") as file:
        file.write(text)
    print(f"[M1 independent] {verdict['verdict']}; {output.relative_to(m1.ROOT)}")
    if not verdict["engineering_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
