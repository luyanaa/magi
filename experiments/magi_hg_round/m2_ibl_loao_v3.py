"""Enroll unused IBL mice without spike rows; score only the sealed new-animal split."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote

import numpy as np

from . import m0_ibl as m0, m0_ibl_sources as src
from . import m1_ibl_regional_baseline as m1, m1_ibl_temporal as temporal
from . import m2_ibl_loao as v1, m2_ibl_loao_v2 as v2
from . import m2_ibl_v3_replay as replay, m2_ibl_v3_screen as admission
from .m0_ibl_sources import IntakeError

ROOT = m1.ROOT
PROTOCOL = ROOT / "results/magi_hg/m2_ibl_loao_v3_protocol.json"
PROTOCOL_SHA256 = "e46a03f5140c74ddd37dc53d7d57a24966b5fcfd8ed4ca0c8d0140d76816cf11"
SPLIT_SCHEMA = "magi_hg.m2_ibl.loao.split.v3"
IDENTITY = ("rank", "subject", "eid", "pid", "lab", "probe_name")


def _runner_hashes() -> dict[str, str]:
    paths = [Path(p).resolve() for p in (__file__, admission.__file__, replay.__file__)]
    return {str(p.relative_to(ROOT)): temporal._sha(p) for p in paths}


def _materials(config: dict) -> tuple[dict, dict, dict]:
    sources = config["sources"]
    if any(temporal._sha(ROOT / path) != sha for path, sha in sources["code_sha256"].items()):
        raise IntakeError("An inherited scorer or release reader is no longer frozen")
    m0_archive, range_archive, v2_split = (temporal._load_pin(sources[k]) for k in ("m0", "m0_range", "m2_v2_split"))
    previous = {s["subject"] for s in m0_archive["sessions"]}
    previous.add(range_archive["session"]["subject"])
    previous.update(t["subject"] for t in v2_split["targets"])
    enroll = config["enrollment"]
    if previous != set(enroll["excluded_previous_subjects"]):
        raise IntakeError("Previous animal exclusions do not reconcile against immutable evidence")
    base = m0.load_protocol()
    scoring, model = (temporal._load_pin(sources[k]) for k in ("scoring_policy", "model_policy"))
    panel, sampling = scoring["panel"], base["sampling"]
    inherited = (panel["region_order"], panel["units_per_region"], panel["phase_duration_s"],
                 scoring["decision"]["required_targets"], base["clock_gate"]["min_scored_window_trials"],
                 sampling["good_unit_label_min"], sampling["ap_snr_proxy_min"], sampling["min_fit_spikes_per_unit"],
                 base["baseline"]["unused_gap_bins"])
    keys = ("regions", "units_per_region", "phase_s", "required_targets", "min_complete_trials_per_phase",
            "good_label_min", "ap_amplitude_rms_proxy_min", "fit_min_spikes_per_unit", "fit_gap_s")
    if tuple(enroll[k] for k in keys) != inherited or model["data"]["fit"] != [0, enroll["phase_s"]] or panel["bin_s"] != 1:
        raise IntakeError("V3 protocol conflicts with the inherited sampling and analysis contracts")
    return base, scoring, model


def _client(cache: Path, base: dict, calls: int, limit: int) -> src.PublicSources:
    return src.PublicSources(cache, base["sources"]["bucket"], dict(base["budget"], max_http_gets=calls, max_total_bytes=limit))


def _registry(config: dict, base: dict, client: src.PublicSources) -> tuple[list, dict]:
    enroll = config["enrollment"]
    candidates = config["candidates_in_order"]
    budget = dict(base["budget"], candidate_mouse_limit=enroll["registry_distinct_mouse_rank_limit"])
    ranked, registry = m0._registry(client, dict(base, budget=budget))
    unused = set(enroll["excluded_previous_subjects"])
    available = [(dict(row, rank=i), units) for i, (row, units) in enumerate(ranked, 1)
                 if row["subject"] not in unused and min(map(len, units.values())) >= enroll["units_per_region"]]
    roster = available[:len(candidates)]
    if [{k: row[k] for k in IDENTITY} for row, _ in roster] != candidates or client.request_count:
        raise IntakeError("Released candidate order or offline registry provenance differs from prelock")
    return roster, registry


def _validate_projection(choice: dict, row: dict, budget: dict) -> None:
    groups = sorted({g for phase in choice["row_groups_per_window"] for g in phase})
    planned = choice["planned_ranges"]
    spans = sorted(entry["byte_range_half_open"] for entry in planned)
    file_bytes = row["asset"]["size"]
    metadata_bytes = row["footer"]["metadata_bytes"]
    if (len(choice["row_groups_per_window"]) != 3 or not all(choice["row_groups_per_window"])
            or any(phase != sorted(set(phase)) for phase in choice["row_groups_per_window"])
            or not 1 <= len(groups) <= budget["max_projected_row_groups_per_target"] or groups[0] < 0
            or [(entry["row_group"], entry["purpose"]) for entry in planned] != [(g, k) for g in groups for k in temporal.SORT_FIELDS]
            or any(not 4 <= a < b <= file_bytes-8 for a, b in spans)
            or any(a[1] > b[0] for a, b in zip(spans, spans[1:]))
            or sum(b-a for a, b in spans) + metadata_bytes != choice["projected_bytes"]
            or not 0 < choice["projected_bytes"] <= min(budget["max_projected_bytes_per_target"], row["footer"]["upper_bytes"])
            or not 0 < metadata_bytes <= budget["max_footer_bytes"]+4
            or not 0 < file_bytes <= budget["max_sort_logical_object_bytes"]):
        raise IntakeError("Invalid or unbounded frozen v3 range plan")


def _admitted(split: dict, config: dict) -> list[dict]:
    enroll, budget = config["enrollment"], config["transport"]
    roster = config["candidates_in_order"]
    if (split["schema"] != SPLIT_SCHEMA or split["protocol_sha256"] != PROTOCOL_SHA256
            or split["runner_sha256"] != _runner_hashes() or not split["complete"]):
        raise IntakeError("V3 cannot open events without a complete split from the frozen runner")
    rows = split["screened"]
    selected = [row for row in rows if row["disposition"] == "eligible"]
    if (len(selected) != enroll["required_targets"] or rows[-1] != selected[-1]
            or [{k: row[k] for k in IDENTITY} for row in rows] != roster[:len(rows)]
            or len({row["subject"] for row in selected}) != len(selected)):
        raise IntakeError("Screen does not select the first three qualified unused animals")
    transport = split["transport"]
    registry = transport["registry"]
    ranged = [o for o in transport["objects"] if "byte_range_half_open" in o]
    if (registry["http_gets"] != 0 or not 0 < transport["http_gets"] <= budget["screen_max_http_gets"]
            or not 0 < transport["bytes_received"] <= budget["screen_max_total_bytes"]
            or any(o["purpose"] not in ("header", "trailer", "footer") for o in ranged)
            or any("passingSpikes.table" in o["url"] and "byte_range_half_open" not in o for o in transport["objects"])):
        raise IntakeError("Screen included a non-metadata sorting read or exceeded its budget")
    grid = admission.candidate_windows(enroll)
    for row in selected:
        choice, attempts = row["selected"], row["attempts"]
        if (not attempts or [a["windows_s_half_open"] for a in attempts] != grid[:len(attempts)]
                or choice != attempts[-1] or not choice["eligible"] or any(a["eligible"] for a in attempts[:-1])
                or not row["bpod"]["bpod_pass"] or not choice["ap_anchors_cover"]
                or len(choice["behavior_coverage"]) != 3
                or not all(b["task_coverage_pass"] and b["wheel_coverage_pass"]
                           and b["complete_trials"] >= enroll["min_complete_trials_per_phase"] for b in choice["behavior_coverage"])
                or set(row["sidecars"]) != set(temporal.SIDECARS)):
            raise IntakeError(f"Screen does not preserve the first qualified split for {row['subject']}")
        ids = [row["qualified_units"][region] for region in enroll["regions"]]
        if (any(len(g) < enroll["units_per_region"] or g != sorted(set(g)) or g[0] < 0 for g in ids)
                or set(ids[0]).intersection(ids[1])):
            raise IntakeError("Frozen eligible unit pool is incomplete or overlaps")
        footer = [o for o in ranged if o["url"].endswith(quote(row["asset"]["key"], safe="/"))]
        if ([o["purpose"] for o in footer] != ["header", "trailer", "footer"]
                or any(o["object_bytes"] != row["asset"]["size"] or o["listed_etag"] != row["asset"]["etag"] for o in footer)
                or sum(o["bytes"] for o in footer) != row["footer"]["metadata_bytes"]):
            raise IntakeError("Frozen sorted asset has no complete metadata-only receipt")
        _validate_projection(choice, row, budget)
    return selected


def _screen(config: dict, base: dict, cache: Path, registry_cache: Path) -> dict:
    if cache.resolve() == registry_cache.resolve():
        raise IntakeError("V3 data cache must be separate from the original registry cache")
    before = v2._now()
    registry = _client(registry_cache, base, 0, 0)
    roster, released_counts = _registry(config, base, registry)
    budget = config["transport"]
    public = _client(cache, base, budget["screen_max_http_gets"], budget["screen_max_total_bytes"])
    rows = admission.screen(config, base, roster, public)
    out = {"schema": SPLIT_SCHEMA, "protocol_sha256": PROTOCOL_SHA256, "runner_sha256": _runner_hashes(),
           "started_at_utc": before, "versions": {k: version(k) for k in ("numpy", "pyarrow")},
           "complete": sum(r["disposition"] == "eligible" for r in rows) == config["enrollment"]["required_targets"],
           "screened": rows, "transport": {"http_gets": public.request_count, "bytes_received": public.bytes_received,
                                          "objects": public.ledger,
                                          "registry": {"counts": released_counts, "objects": registry.ledger, "http_gets": registry.request_count}}}
    if out["complete"]:
        _admitted(out, config)
    return out


def _local_fit(fit_phase: dict, scoring: dict, model: dict) -> dict:
    panel = scoring["panel"]
    y = np.asarray(fit_phase["panel_counts_by_bin"], dtype=np.float64) / (panel["units_per_region"] * panel["bin_s"])
    if y.shape != (panel["phase_duration_s"], len(panel["region_order"])):
        raise IntakeError("Wrong number of bins or regions in the original v3 fit phase")
    if not np.isfinite(y).all() or np.any(np.ptp(y, axis=0) == 0):
        raise IntakeError("Nonfinite or constant region in the original v3 fit phase")
    arm = scoring["prior"]["arm_fit"]
    center, scale, models = m1._fit_models(y, dict(model["model"], gaussian_arms=[arm]))
    fit = models[arm]
    return {"fit_mean_hz_per_unit": center.tolist(), "fit_scale_hz_per_unit": scale.tolist(),
            "fit_models_in_z": {arm: {"a": fit.a.tolist(), "q": fit.q.tolist()}}}


def _run(config: dict, base: dict, scoring: dict, model: dict, selected: list, split_sha: str, cache: Path) -> dict:
    from pyarrow import ArrowInvalid

    before, budget = v2._now(), config["transport"]
    remote = _client(cache, base, budget["run_max_http_gets"], budget["run_max_total_bytes"])
    offline = _client(cache, base, 0, 0)
    folds, fit_records = [], {}
    for row in selected:
        name = row["subject"]
        fold = {**{k: row[k] for k in IDENTITY}, "engineering_pass": False,
                "fit_span_s": row["selected"]["windows_s_half_open"][0]}
        folds.append(fold)
        try:
            decoded = replay.decode_target(row, config, base, remote, offline)
            fold.update(decoded)
            fit_records[name] = _local_fit(decoded["fit_phase"], scoring, model)
        except (IntakeError, ArrowInvalid, URLError, TimeoutError, FileNotFoundError) as exc:
            fold["issue"] = str(exc)
    if len(fit_records) == config["enrollment"]["required_targets"]:
        arm = scoring["prior"]["arm_fit"]
        fits = {name: v1._make_fit(row, arm) for name, row in fit_records.items()}
        for fold in folds:
            name = fold["subject"]
            donor = v1._prior(fits, name, scoring["prior"])
            fold["donor_prior"] = v1._prior_record(donor)
            v1._assess(fold, fits[name], donor, scoring, model)
    return {"schema": "magi_hg.m2_ibl.loao.results.v3", "protocol_sha256": PROTOCOL_SHA256, "split_sha256": split_sha,
            "runner_sha256": _runner_hashes(), "started_at_utc": before, "versions": {k: version(k) for k in ("numpy", "pyarrow")},
            "panel": scoring["panel"], "local_fits": fit_records, "folds": folds,
            "acceptance": v1._verdict(folds, scoring["decision"]),
            "transport": {"http_gets": remote.request_count, "bytes_received": remote.bytes_received, "ranges": remote.ledger,
                          "offline_gets": offline.request_count, "sidecars": offline.ledger}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    screen, run = (actions.add_parser(action) for action in ("screen", "run"))
    for cmd in (screen, run):
        cmd.add_argument("--cache", required=True, type=Path)
    screen.add_argument("--registry-cache", required=True, type=Path)
    run.add_argument("--split-sha256", required=True)
    args = parser.parse_args()
    config = m1._pinned_json(PROTOCOL, PROTOCOL_SHA256)
    output = ROOT / config["split_output" if args.action == "screen" else "results_output"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite the locked v3 artifact: {output.name}")
    base, scoring, model = _materials(config)
    if args.action == "screen":
        out = _screen(config, base, args.cache, args.registry_cache)
        complete = out["complete"]
        status = "admission_complete" if complete else "admission_incomplete"
    else:
        split = m1._pinned_json(ROOT / config["split_output"], args.split_sha256)
        admitted = _admitted(split, config)
        out = _run(config, base, scoring, model, admitted, args.split_sha256, args.cache)
        complete = out["acceptance"]["engineering_complete"]
        status = out["acceptance"]["status"]
    v2._write_new(output, out)
    print(f"[M2 v3 {args.action}] {status}; {output.relative_to(ROOT)}")
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
