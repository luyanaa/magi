"""Check frozen M1 dynamics on three later windows from the same insertion."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
from tempfile import TemporaryFile
from urllib.error import URLError
from urllib.parse import quote

import numpy as np

from . import m0_ibl as m0, m0_ibl_ranges as ranges, m0_ibl_sources as src
from . import m1_ibl_regional_baseline as m1
from .m0_ibl_sources import IntakeError

PROTOCOL = m1.ROOT / "results/magi_hg/m1_ibl_temporal_v1_protocol.json"
PROTOCOL_SHA256 = "022abc185840b7935fffbf8eba44b8e60182c6a80f567720fd4171327e3565d8"
SORT_FIELDS = ("times", "samples", "clusters")
SIDECARS = ("ap_meta", "sync", "trial", "bpod", "wheel_t", "wheel_x")
DEFICITS = ("isocortex_mean_high", "th_acf1_negative", "th_low_band_low")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_pin(pin: dict) -> dict:
    return m1._pinned_json(m1.ROOT / pin["path"], pin["sha256"])


def _frozen_inputs(cfg: dict) -> tuple:
    v1 = m1._pinned_json(m1.PROTOCOL, m1.PROTOCOL_SHA256)
    fitted = _load_pin(cfg["sources"]["m1_results"])
    data, lock = v1["data"], cfg["windows"]
    if (fitted["protocol_sha256"] != m1.PROTOCOL_SHA256 or not fitted["acceptance"]["engineering_baseline_pass"]
            or fitted["runner_sha256"] != _sha(Path(m1.__file__)) or fitted["data"] != data
            or any(data[key] != lock[key] for key in ("subject", "units_per_region", "region_order", "bin_s"))
            or data["session_window_s"] != lock["excluded_prior_span_s"]):
        raise IntakeError("M1 frozen artifact, parameters or panel does not match the replication lock")
    archive = _load_pin(data)
    if (fitted["source_archive_sha256"] != data["sha256"] or not archive["supplement_acceptance"]
            or any(_sha(m1.ROOT / path) != digest for path, digest in archive["source_sha256"].items())):
        raise IntakeError("M0 range evidence or inherited reader code differs from the original intake")
    session = archive["session"]
    if (not session["pass"] or not session["clock"]["ap_pass"] or not session["clock"]["bpod_pass"]
            or any(session[k] != data[k] for k in ("eid", "pid", "subject"))
            or session["probe_name"] != data["probe"] or archive["regions_in_column_order"] != data["region_order"]
            or archive["units_per_region"] != data["units_per_region"]):
        raise IntakeError("Unqualified or different M0 session in the M1 lock")
    ids = [session["selected_panel"][region]["selected_cluster_ids"] for region in data["region_order"]]
    if any(len(region) != lock["units_per_region"] for region in ids) or len({i for region in ids for i in region}) != sum(map(len, ids)):
        raise IntakeError("Original M1 observation panel is not a fixed pair of disjoint unit sets")
    range_pin = cfg["sources"]["m0_range_protocol"]
    range_protocol = _load_pin(range_pin)
    if archive["protocol_sha256"] != range_pin["sha256"] or range_protocol["parent"]["protocol_sha256"] != m0.PROTOCOL_SHA256:
        raise IntakeError("M0 AP and Range protocols do not match their qualified release")
    asset_pin, = [row for row in range_protocol["metadata_feasibility"]["eligible_in_order"] if row["pid"] == data["pid"]]
    return v1, fitted, archive, ids, asset_pin, range_protocol["transport"]


def _plan_groups(view: ranges.SpikeProjection, windows: list, cfg: dict) -> list[list[int]]:
    clock_column = view.metadata.schema.to_arrow_schema().get_field_index("times")
    stats = [view.metadata.row_group(g).column(clock_column).statistics for g in range(len(view.groups))]
    if any(not stats[0].min <= lo < hi <= stats[-1].max for lo, hi in windows):
        raise IntakeError("Locked temporal window exceeds sorted recording support")
    plans = [[g for g, stat in enumerate(stats) if stat.max >= lo and stat.min < hi] for lo, hi in windows]
    union = {g for plan in plans for g in plan}
    projected = view.received + sum(end - start for g in union for start, end in view.groups[g].values())
    if (not all(plans) or plans != cfg["row_groups_per_window"]
            or not projected == cfg["sorted_projected_bytes"] <= cfg["max_sorted_projected_bytes"]):
        raise IntakeError("Locked windows do not match the bounded row-group plan")
    return plans


def _check_range_digests(received: list[dict], old: dict) -> None:
    for row in received:
        field, group = row["purpose"], row["row_group"]
        prior = old.get((field, group))
        if prior is None and field != "clusters":
            raise IntakeError("Required AP/Parquet range has no prior M0 hash")
        if prior is not None and any(row[key] != prior[key] for key in ("url", "listed_etag", "byte_range_half_open", "sha256")):
            raise IntakeError(f"M0 range identity mismatch for {field}/{group}")
        row["matches_archived_m0_range"] = prior is not None


def _read_groups(client: src.PublicSources, asset: src.Asset, pin: dict, transport: dict,
                 followup: dict, windows: list, ledger: list[dict]) -> tuple[list[list[int]], dict]:
    prior = {(row["purpose"], row["row_group"]): row for row in ledger if "byte_range_half_open" in row}
    begin = len(client.ledger)
    with TemporaryFile(dir=client.root) as spool:
        view = ranges.SpikeProjection(client, asset, spool, transport, pin["footer_sha256"], pin["upper_bytes"])
        plans = _plan_groups(view, windows, followup)
        _check_range_digests(client.ledger[begin:], prior)
        signal_begin = len(client.ledger)
        required = sorted({i for plan in plans for i in plan})
        for g in required:
            for field in SORT_FIELDS:
                view._fetch(*view.groups[g][field], purpose=field, group=g)
        _check_range_digests(client.ledger[signal_begin:], prior)
        parquet = view._parquet()
        loaded = {}
        for g in required:
            table = parquet.read_row_group(g, columns=list(SORT_FIELDS), use_threads=False)
            if any(table[key].null_count for key in SORT_FIELDS):
                raise IntakeError("Null event fields in the locked sorted projection")
            loaded[g] = tuple(table[key].to_numpy() for key in SORT_FIELDS)
    return plans, loaded


def _windows_cover_behavior(trials: dict, wheel_t: np.ndarray, wheel_x: np.ndarray,
                            windows: list, minimum_trials: int) -> list[dict]:
    a, b, stim, back, choice = (trials[key] for key in m0.TRIAL_COLS)
    valid = np.isfinite(a+b+stim+back+choice) & (a <= stim) & (stim <= back) & (back <= b) & (a < b)
    left, right = a[valid], b[valid]
    if (not m0._monotonic(left) or not m0._monotonic(wheel_t)
            or wheel_t.shape != wheel_x.shape or not np.isfinite(wheel_x).all()):
        raise IntakeError("Published task/behavior coverage sidecars are malformed")
    task_end = right.max()
    result = []
    for start, end in windows:
        trials_in = int(np.count_nonzero((left >= start) & (right <= end)))
        wheel = bool(wheel_t[0] < start and end <= wheel_t[-1])
        task = bool(left[0] <= start and end <= task_end and trials_in >= minimum_trials)
        result.append({"complete_trials": trials_in, "wheel_coverage_pass": wheel, "task_coverage_pass": task})
    return result


def _clip_events(groups: list[tuple], start: int, end: int) -> tuple[np.ndarray, ...]:
    chunks = []
    for times, samples, clusters in groups:
        lo, hi = np.searchsorted(times, (start, end), side="left")
        if lo < hi:
            chunks.append((times[lo:hi], samples[lo:hi], clusters[lo:hi]))
    if not chunks:
        raise IntakeError("No sorted rows inside the locked window")
    return chunks[0] if len(chunks) == 1 else tuple(np.concatenate(col) for col in zip(*chunks))


def _panel_counts(times: np.ndarray, clusters: np.ndarray, edges: np.ndarray, panel: list) -> np.ndarray:
    ns = len(edges) - 1
    indices = np.searchsorted(edges, times, side="right") - 1
    if len(indices) and (indices[0] < 0 or indices[-1] >= ns):
        raise IntakeError("Outside-window spikes reached the fixed panel counter")
    return np.column_stack([np.bincount(indices[np.isin(clusters, ids)], minlength=ns) for ids in panel])


def _intake(client: src.PublicSources, protocol: dict, archive: dict, panel: list,
            pin: dict, old_transport: dict, prior: dict, evidence: dict) -> None:
    obj = src.Asset(**pin["passing"])
    prefix, _ = obj.key.split("/alf/", 1)
    prefix += "/"
    limit = dict(prior["budget"], max_passing_spikes_bytes=obj.size)  # Listing cap, not fetch cap.
    assets = src.session_assets(archive["session"], prefix, client.manifest(prefix), prior["sources"], limit)
    if assets["passing"] != obj:
        raise IntakeError("Listed sorted events do not match the pinned insertion ETag/size")
    old_ledger = archive["remote"]["objects"]
    files = {entry["url"]: entry for entry in old_ledger if entry.get("listed_etag") and "byte_range_half_open" not in entry}
    local = {}
    for name in SIDECARS:
        item = assets[name]
        url = client.bucket + quote(item.key, safe="/")
        known = files.get(url)
        if known is None or (known["bytes"], known["listed_etag"]) != (item.size, item.etag):
            raise IntakeError(f"Clock sidecar {name} is not the pinned M0 file")
        local[name] = client.fetch(url, item.size, size=item.size, etag=item.etag, sha256=known["sha256"])

    def array(name):
        return np.load(local[name], allow_pickle=False)

    windows = protocol["windows"]["session_axis_half_open_s"]
    gate = prior["clock_gate"]
    trials = m0._read_trials(local["trial"])
    fs = m0._sample_rate(local["ap_meta"].read_text(encoding="utf-8"))
    knots = array("sync")
    evidence["bpod"] = m0._bpod_alignment(trials["intervals_0"], array("bpod"), gate)
    cover = _windows_cover_behavior(trials, array("wheel_t"), array("wheel_x"), windows, gate["min_scored_window_trials"])
    evidence["windows"] = [{"session_s_half_open": w, **audit, "coverage_pass": False} for w, audit in zip(windows, cover)]
    plans, loaded = _read_groups(client, obj, pin, old_transport, protocol["transport"], windows, old_ledger)
    dt = protocol["windows"]["bin_s"]
    for (start, end), plan, block in zip(windows, plans, evidence["windows"]):
        block["row_groups"] = plan
        try:
            if not (evidence["bpod"]["bpod_pass"] and block["task_coverage_pass"] and block["wheel_coverage_pass"]):
                raise IntakeError("Bpod/wheel/task gate failed for the fixed window")
            times, samples, clusters = _clip_events([loaded[i] for i in plan], start, end)
            ap = m0._ap_alignment(times, samples, fs, knots, gate)
            block["ap_clock"] = ap
            if not (ap["ap_pass"] and ap["ap_checks"] == gate["ap_map_checks"] and knots[0,1] <= start < end <= knots[-1,1]):
                raise IntakeError("Fixed window did not pass the complete published AP map gate")
            counts = _panel_counts(times, clusters, np.arange(start, end+dt, dt), panel)
            block.update(coverage_pass=True, sorted_window_rows=len(times), panel_counts_by_bin=counts.tolist())
        except IntakeError as exc:
            block["issue"] = str(exc)


def _generation(blocks: np.ndarray, center: np.ndarray, scale: np.ndarray, models: dict,
                generation: dict, new: dict, dt: float) -> tuple[dict, list[dict]]:
    draws = new["generation_draws"]
    _, steps, dim = blocks.shape
    rng = np.random.Generator(np.random.PCG64(new["generation_seed"]))
    eps0 = rng.standard_normal((draws, dim))
    eps = rng.standard_normal((draws, steps-1, dim))
    observed_z = (blocks - center) / scale
    ensemble, per_block = {}, [dict() for _ in blocks]
    half = draws // 2
    for name, model in models.items():
        covariance = m1._stationary(model)
        paths = m1._unconditional_paths(model, covariance, eps0, eps)
        self_distance = np.linalg.norm(paths[:half] - paths[half:], axis=(-2,-1)).mean() * 0.5
        for observed, out in zip(observed_z, per_block):
            distance = np.linalg.norm(paths - observed, axis=(-2,-1)).mean()
            out[name] = float((distance - self_distance) / math.sqrt(observed.size))
        paths *= scale
        paths += center
        summaries = m1._features(paths, generation, dt)
        ensemble[name] = {"envelope": {k: np.quantile(v, generation["envelope_quantiles"], axis=0).tolist()
                                      for k,v in summaries.items()},
                          "negative_rate_fraction": float((paths < 0).mean()),
                          "stationary_lyapunov_max_abs_error": float(np.abs(covariance-model.a@covariance@model.a.T-model.q).max())}
    return ensemble, per_block


def _diagnose(features: dict, reference: dict, center: np.ndarray, forecast: dict, spec: dict) -> dict:
    delta = float(features["mean_hz_per_unit"][0] - center[0])
    acf, low = float(features["acf_lag_by_region"][0][1]), float(features["psd_low_fraction_by_region"][1])
    mean_up = delta > 0
    acf_neg = acf < 0
    low_dir = low < reference["psd_low_fraction_by_region"][1][1]
    rows = {"isocortex_mean_high": {"direction": mean_up, "tail_and_direction": mean_up and float(features["mean_hz_per_unit"][0]) > reference["mean_hz_per_unit"][2][0]},
            "th_acf1_negative": {"direction": acf_neg, "tail_and_direction": acf_neg and acf < reference["acf_lag_by_region"][0][0][1]},
            "th_low_band_low": {"direction": low_dir, "tail_and_direction": low < reference["psd_low_fraction_by_region"][0][1]}}
    gain = {lead: forecast[spec["independent_q_control"]][lead]["joint_nll_nats"]
                  - forecast[spec["reference_arm"]][lead]["joint_nll_nats"] for lead in ("1", "5")}
    return {"isocortex_mean_offset_hz": delta, "deficits": rows, "full_q_nll_gain_nats": gain,
            "full_q_improves_both_short_leads": all(x > 0 for x in gain.values())}


def _recurrence(diagnostics: list[dict], required: int) -> dict:
    counts = {key: {"direction_windows": sum(item["deficits"][key]["direction"] for item in diagnostics),
                    "tail_windows": sum(item["deficits"][key]["tail_and_direction"] for item in diagnostics)} for key in DEFICITS}
    for row in counts.values():
        row["replicates_in_this_session"] = row["tail_windows"] >= required
    flags = {k: row["replicates_in_this_session"] for k,row in counts.items()}
    return {"deficits": counts, "n_windows": len(diagnostics),
            "full_q_improves_both_short_leads_windows": sum(d["full_q_improves_both_short_leads"] for d in diagnostics),
            "combined_slow_fast_comparison_warranted": flags[DEFICITS[0]] and (flags[DEFICITS[1]] or flags[DEFICITS[2]])}


def _evaluate(evidence: dict, fitted: dict, original: dict, cfg: dict) -> None:
    w = cfg["windows"]
    spec, dt = cfg["model_and_scores"], w["bin_s"]
    center = np.asarray(fitted["fit_mean_hz_per_unit"])
    scale = np.asarray(fitted["fit_scale_hz_per_unit"])
    models = {name: m1.GaussianAR(np.asarray(fitted["fit_models_in_z"][name]["a"]), np.asarray(fitted["fit_models_in_z"][name]["q"]))
              for name in original["model"]["gaussian_arms"]}
    data = np.asarray([b["panel_counts_by_bin"] for b in evidence["windows"]]) / (dt * w["units_per_region"])
    if np.any(np.ptp(data, axis=1) == 0):
        raise IntakeError("A fixed regional window is constant; generation diagnostics are undefined")
    gen = original["generation"]
    sims, energies = _generation(data, center, scale, models, gen, spec, dt)
    evidence["simulation"] = sims
    diagnostics = []
    for block, observed, energies_for_window in zip(evidence["windows"], data, energies):
        start = block["session_s_half_open"][0]
        forecast = m1._forecast((observed-center)/scale, scale, models, start, original["forecast"],
                                point_only_arm=original["model"]["point_only_arm"])
        tr = m1._features(observed, gen, dt)
        diagnostic = _diagnose(tr, sims[spec["reference_arm"]]["envelope"], center, forecast["by_arm"], spec)
        diagnostics.append(diagnostic)
        block.update(forecast=forecast, observed={k:v.tolist() for k,v in tr.items()},
                     path_energy_fit_z=energies_for_window, diagnostic=diagnostic)
    tol = original["acceptance"]["numeric_abs_tol"]
    stationary_ok = all(s["stationary_lyapunov_max_abs_error"] <= tol for s in sims.values())
    expected = {"primary": original["forecast"]["primary_leads_bins"], "secondary": original["forecast"]["secondary_leads_bins"]}
    origins_ok = all(block["forecast"]["origin_groups"][group]["count"] == len(block["panel_counts_by_bin"]) - max(leads)
                     and block["forecast"]["origin_groups"][group]["first_origin_bin"] == block["session_s_half_open"][0]
                     for block in evidence["windows"] for group, leads in expected.items())
    evidence["acceptance"] = {"engineering_pass": stationary_ok and origins_ok, "model_refit": False,
                              "origin_contract_pass": origins_ok, "n_scored_windows": len(diagnostics)}
    if evidence["acceptance"]["engineering_pass"]:
        evidence["recurrence"] = _recurrence(diagnostics, cfg["decision"]["required_windows"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    config = m1._pinned_json(PROTOCOL, PROTOCOL_SHA256)
    output = m1.ROOT / config["output"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite the locked temporal M1 results: {output.name}")

    from pyarrow import ArrowInvalid

    prior, transport = m0.load_protocol(), config["transport"]
    original, fitted, archive, panel, pin, old_transport = _frozen_inputs(config)
    budget = dict(prior["budget"], max_http_gets=transport["max_http_gets"], max_total_bytes=transport["max_total_bytes"])
    client = src.PublicSources(args.cache, prior["sources"]["bucket"], budget)
    path = Path(__file__).resolve()
    out = {"schema": "magi_hg.m1_ibl.temporal.results.v1", "protocol_sha256": PROTOCOL_SHA256,
           "runner_sha256": _sha(path), "runner_path": str(path.relative_to(m1.ROOT)),
           "m1_results_sha256": config["sources"]["m1_results"]["sha256"], "m0_results_sha256": original["data"]["sha256"],
           "started_at_utc": datetime.now(timezone.utc).isoformat(), "versions": {k:version(k) for k in ("numpy", "pyarrow")},
           "identity": {k: archive["session"][k] for k in ("subject", "eid", "pid", "probe_name")},
           "window_lock": config["windows"], "acceptance": {"engineering_pass": False, "model_refit": False}}
    try:
        _intake(client, config, archive, panel, pin, old_transport, prior, out)
        if all(block["coverage_pass"] for block in out["windows"]):
            _evaluate(out, fitted, original, config)
    except (IntakeError, URLError, TimeoutError, ArrowInvalid) as exc:
        out["issue"] = str(exc)
    out["remote"] = {"get_count": client.request_count, "bytes_received": client.bytes_received, "objects": client.ledger,
                     "sorted_bytes": sum(o["bytes"] for o in client.ledger if "byte_range_half_open" in o)}
    text = json.dumps(out, indent=2, allow_nan=False) + "\n"
    with output.open("x", encoding="utf-8") as file:
        file.write(text)
    print(f"[M1 temporal] engineering pass={out['acceptance']['engineering_pass']}; {output.relative_to(m1.ROOT)}")
    if not out["acceptance"]["engineering_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
