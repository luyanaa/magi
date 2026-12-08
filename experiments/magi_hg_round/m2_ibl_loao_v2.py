"""Screen later M2 windows without spike rows, then score only the frozen split."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import struct
from tempfile import TemporaryFile
from urllib.error import URLError
from urllib.parse import quote, unquote, urlparse

import numpy as np

from . import m0_ibl as m0, m0_ibl_ranges as ranges, m0_ibl_sources as src
from . import m1_ibl_mean_calibration as mc, m1_ibl_mean_replication as mr
from . import m1_ibl_regional_baseline as m1, m1_ibl_temporal as temporal
from . import m2_ibl_loao as v1
from .m0_ibl_sources import IntakeError

ROOT = m1.ROOT
PROTOCOL = ROOT / "results/magi_hg/m2_ibl_loao_v2_protocol.json"
PROTOCOL_SHA256 = "51295be3dc49ba699e6327b81a911146746c3476a24f07f1186c25b1a3ada28d"
SPLIT_SCHEMA = "magi_hg.m2_ibl.loao.split.v2"
RUNNER = Path(__file__).resolve()


@dataclass(frozen=True)
class FrozenSources:
    local: dict
    ranged: dict
    forecast: dict
    earlier_calibration: dict
    sessions: dict
    ranged_asset: dict
    ranged_reader_policy: dict


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_new(path: Path, result: dict) -> None:
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as file:
        file.write(text)


def _bound_v1(config: dict) -> tuple[dict, dict]:
    source = config["inherited"]
    proto = temporal._load_pin(source["protocol"])
    previous = temporal._load_pin(source["archive"])
    pin = source["runner"]
    if (source["protocol"]["sha256"] != v1.PROTOCOL_SHA256
            or ROOT / pin["path"] != Path(v1.__file__).resolve()
            or temporal._sha(Path(v1.__file__)) != pin["sha256"]
            or previous["runner_sha256"] != pin["sha256"]
            or previous["protocol_sha256"] != v1.PROTOCOL_SHA256):
        raise IntakeError("The frozen M2 v1 model or archive changed")
    return proto, previous


def _pin_targets(cfg: dict, proto: dict, previous: dict, sessions: dict) -> list[dict]:
    enroll = cfg["enrollment"]
    targets = proto["targets"]
    names = enroll["targets_in_order"]
    if ([t["subject"] for t in targets] != names or [f["subject"] for f in previous["folds"]] != names
            or len(set(names)) != proto["decision"]["required_targets"]):
        raise IntakeError("The original selected M2 animals changed")
    tier, regions = proto["panel"]["units_per_region"], proto["panel"]["region_order"]
    pinned = []
    for pin, fold in zip(targets, previous["folds"], strict=True):
        name = pin["subject"]
        end = enroll["excluded_through_session_s"][name]
        session = sessions[name]
        ids = [session["selected_panel"][r]["selected_cluster_ids"] for r in regions]
        if (pin["evaluation_s"][1] != end or fold["windows"][-1]["session_s_half_open"][1] != end
                or any(session[k] != pin[k] or fold[k] != pin[k] for k in mr.IDENTITY)
                or fold["fixed_panel"] != ids or any(len(group) != tier for group in ids)
                or len({i for group in ids for i in group}) != tier * len(regions)):
            raise IntakeError(f"Panel, identity or previously attempted endpoint differs for {name}")
        pinned.append(dict(pin, fixed_panel=ids))
    return pinned


def _candidate_windows(enroll: dict, subject: str) -> list[list[list[int]]]:
    start = enroll["excluded_through_session_s"][subject] + enroll["min_gap_after_v1_s"]
    step, phase = enroll["candidate_step_s"], enroll["phase_s"]
    return [[[s, s+phase], [s+phase, s+2*phase]]
            for s in range(start, start+step*enroll["max_candidates_per_target"], step)]


@dataclass(frozen=True)
class Layout:
    bounds: list[tuple[float, float]]
    column_bytes: list[int]
    overhead_bytes: int

    def project(self, windows: list[list[int]]) -> tuple[list[list[int]], int | None]:
        groups = [[i for i, (a, b) in enumerate(self.bounds) if b >= lo and a < hi] for lo, hi in windows]
        if not all(groups) or any(not self.bounds[0][0] <= lo < hi <= self.bounds[-1][1] for lo, hi in windows):
            return groups, None
        needed = {i for group in groups for i in group}
        return groups, self.overhead_bytes + sum(self.column_bytes[i] for i in needed)


def _layout(meta, overhead: int) -> Layout:
    schema = meta.schema.to_arrow_schema()
    cols = [schema.get_field_index(key) for key in temporal.SORT_FIELDS]
    if min(cols) < 0 or meta.num_row_groups == 0:
        raise IntakeError("The sorted footer lacks indexed event columns")
    groups = [meta.row_group(i) for i in range(meta.num_row_groups)]
    stats = [g.column(cols[0]).statistics for g in groups]
    if (any(s is None or not s.has_min_max or s.null_count != 0 or not math.isfinite(s.min) or not math.isfinite(s.max)
            or s.min > s.max for s in stats) or any(a.max > b.min for a, b in zip(stats, stats[1:]))):
        raise IntakeError("Sorted time statistics cannot support an auditable split")
    return Layout([(s.min, s.max) for s in stats],
                  [sum(g.column(c).total_compressed_size for c in cols) for g in groups], overhead)


def _local_footer(path: Path, expected_size: int, cap: int) -> tuple[Layout, dict]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    with path.open("rb", buffering=0) as file:
        size = file.seek(0, 2)
        if size != expected_size or size < 13:
            raise IntakeError("Wrong size for the pinned cached sorting object")
        file.seek(0)
        head = file.read(4)
        file.seek(size-8)
        trailer = file.read(8)
        length, magic = struct.unpack("<I4s", trailer)
        offset = size-8-length
        if head != b"PAR1" or magic != head or offset < 4 or not 0 < length <= cap-8:
            raise IntakeError("Missing or over-budget plain local Parquet footer")
        file.seek(offset)
        data = file.read(length)
    header_footer = head + data + trailer
    return _layout(pq.read_metadata(pa.BufferReader(header_footer)), 0), {
        "bytes_read": len(header_footer), "footer_sha256": hashlib.sha256(header_footer[4:]).hexdigest(),
        "file_bytes": size,
    }


def _fetch_sidecars(client: src.PublicSources, session: dict, prefix: str, ledger: list[dict],
                    base: dict, sorted_pin: src.Asset | None = None) -> tuple[dict, str, src.Asset]:
    # Local admission must not use _locked_cache: that helper hashes the full sorting file.
    known = {unquote(urlparse(row["url"]).path[1:]): row for row in ledger
             if row.get("listed_etag") and "byte_range_half_open" not in row and row["url"].startswith(client.bucket+prefix)}
    listed = {key: src.Asset(key, row["bytes"], row["listed_etag"]) for key, row in known.items()}
    budget = base["budget"]
    if sorted_pin is not None:
        listed[sorted_pin.key] = sorted_pin
        budget = dict(budget, max_passing_spikes_bytes=sorted_pin.size)
    assets = src.session_assets(session, prefix, listed, base["sources"], budget)
    sidecars = {}
    for key in temporal.SIDECARS:
        row = known[assets[key].key]
        sidecars[key] = client.fetch(row["url"], row["bytes"], size=row["bytes"],
                                     etag=row["listed_etag"], sha256=row["sha256"])
    passing = assets["passing"]
    if sorted_pin is not None and passing != sorted_pin:
        raise IntakeError("Screen sorting identity does not match the pinned ranged asset")
    url = known[passing.key]["url"] if sorted_pin is None else client.bucket + quote(passing.key, safe="/")
    return sidecars, url, passing


def _clock_screen(files: dict, gate: dict, candidates: list, min_trials: int) -> tuple[dict, dict, list[float]]:
    def arr(key):
        return np.load(files[key], allow_pickle=False)

    trials = m0._read_trials(files["trial"])
    bpod = m0._bpod_alignment(trials["intervals_0"], arr("bpod"), gate)
    knots = arr("sync")
    m0._sample_rate(files["ap_meta"].read_text(encoding="utf-8"))
    if (knots.ndim != 2 or knots.shape[1] != 2 or len(knots) < 2
            or not np.isfinite(knots).all() or (np.diff(knots, axis=0) <= 0).any()):
        raise IntakeError("Malformed published AP synchronization anchors")
    windows = sorted({tuple(w) for pair in candidates for w in pair})
    cover = temporal._windows_cover_behavior(trials, arr("wheel_t"), arr("wheel_x"), windows, min_trials)
    return bpod, dict(zip(windows, cover, strict=True)), knots[[0, -1], 1].tolist()


def _select(candidates: list, cover: dict, anchors: list[float], bpod_pass: bool,
            layout: Layout, byte_limit: int) -> tuple[list[dict], dict | None]:
    attempts = []
    for pair in candidates:
        audits = [cover[tuple(w)] for w in pair]
        groups, size = layout.project(pair)
        anchor_ok = anchors[0] <= pair[0][0] < pair[-1][1] <= anchors[-1]
        passed = (bpod_pass and anchor_ok and size is not None and size <= byte_limit
                  and all(a["wheel_coverage_pass"] and a["task_coverage_pass"] for a in audits))
        item = {"windows_s_half_open": pair, "behavior_coverage": audits, "ap_anchors_cover": anchor_ok,
                "row_groups_per_window": groups, "projected_bytes": size, "eligible": passed}
        attempts.append(item)
        if passed:
            return attempts, item
    return attempts, None


def _clients(base: dict, cache: Path, calls: int, byte_limit: int) -> tuple[src.PublicSources, src.PublicSources]:
    def build(n, size):
        return src.PublicSources(cache, base["sources"]["bucket"],
                                 dict(base["budget"], max_http_gets=n, max_total_bytes=size))
    return build(0, 0), build(calls, byte_limit)


def _screen(cfg: dict, targets: list, sources: FrozenSources, base: dict, cache: Path) -> dict:
    started = _now()
    gate, limits, enroll = base["clock_gate"], cfg["transport"], cfg["enrollment"]
    local, remote = _clients(base, cache, limits["screen_remote_max_http_gets"], limits["screen_remote_max_bytes"])
    release = {r["pid"]: r for r in sources.local["shortlist"]}
    declared_range = sources.ranged_asset
    asset = src.Asset(**declared_range["passing"])
    matches_m0 = {(o["purpose"], o["row_group"]): o for o in sources.ranged["remote"]["objects"]
                  if "byte_range_half_open" in o}
    targets_screen = []
    for pin in targets:
        name = pin["subject"]
        row = {**{k: pin[k] for k in mr.IDENTITY}, "fixed_panel": pin["fixed_panel"]}
        targets_screen.append(row)
        is_local = pin["source_kind"] == "cache_m0_v1"
        candidates = _candidate_windows(enroll, name)
        source = sources.local if is_local else sources.ranged
        prefix = m0._prefix(release[pin["pid"]]) if is_local else asset.key.split("/alf/", 1)[0] + "/"
        files, url, passing = _fetch_sidecars(local, pin, prefix, source["remote"]["objects"], base, None if is_local else asset)
        bpod, cover, anchors = _clock_screen(files, gate, candidates, enroll["minimum_complete_trials_per_phase"])
        if is_local:
            cached = local.root / (hashlib.sha256(url.encode()).hexdigest() + Path(urlparse(url).path).suffix)
            layout, footer = _local_footer(cached, passing.size, sources.ranged_reader_policy["max_footer_bytes"])
            byte_limit = limits["max_local_projected_column_bytes_per_target"]
        else:
            with TemporaryFile(dir=remote.root) as spool:
                view = ranges.SpikeProjection(remote, passing, spool, sources.ranged_reader_policy,
                                              declared_range["footer_sha256"], declared_range["upper_bytes"])
                temporal._check_range_digests(remote.ledger, matches_m0)
                layout = _layout(view.metadata, view.received)
                footer = {"bytes_read": view.received, "footer_sha256": declared_range["footer_sha256"],
                          "file_bytes": passing.size}
            byte_limit = limits["run_remote_max_sorted_bytes"]
        attempts, choice = _select(candidates, cover, anchors, bpod["bpod_pass"], layout, byte_limit)
        row.update(sorted_footer=dict(footer, url=url, etag=passing.etag), ap_anchor_span_s=anchors,
                   bpod=bpod, candidates=attempts, selected=choice)
    return {"schema": SPLIT_SCHEMA, "protocol_sha256": PROTOCOL_SHA256, "runner_sha256": temporal._sha(RUNNER),
            "started_at_utc": started, "complete": all(row["selected"] is not None for row in targets_screen),
            "targets": targets_screen, "sidecars": local.ledger, "local_http_gets": local.request_count,
            "screen_http_gets": remote.request_count, "screen_remote_bytes": remote.bytes_received,
            "screen_remote_objects": remote.ledger}


def _admitted(split: dict, cfg: dict, targets: list) -> list:
    if (split["schema"] != SPLIT_SCHEMA or split["protocol_sha256"] != PROTOCOL_SHA256
            or split["runner_sha256"] != temporal._sha(RUNNER)
            or not split["complete"] or len(split["targets"]) != len(targets)):
        raise IntakeError("The exact split is incomplete or differs from the locked protocol/runner")
    limits, enroll = cfg["transport"], cfg["enrollment"]
    remote_objects = split["screen_remote_objects"]
    if (split["local_http_gets"] != 0 or [o["purpose"] for o in remote_objects] != ["header", "trailer", "footer"]
            or len(remote_objects) != split["screen_http_gets"] or split["screen_http_gets"] > limits["screen_remote_max_http_gets"]
            or sum(o["bytes"] for o in remote_objects) != split["screen_remote_bytes"]
            or split["screen_remote_bytes"] > limits["screen_remote_max_bytes"]):
        raise IntakeError("Screen transport was not metadata-only")
    for pin, row in zip(targets, split["targets"], strict=True):
        attempt = row["candidates"]
        choice = row["selected"]
        expected_windows = _candidate_windows(enroll, pin["subject"])[:len(attempt)]
        byte_limit = limits["max_local_projected_column_bytes_per_target" if pin["source_kind"] == "cache_m0_v1"
                            else "run_remote_max_sorted_bytes"]
        if (any(row[k] != pin[k] for k in (*mr.IDENTITY, "fixed_panel"))
                or not attempt or [a["windows_s_half_open"] for a in attempt] != expected_windows
                or choice != attempt[-1] or not choice["eligible"] or any(a["eligible"] for a in attempt[:-1])
                or not row["bpod"]["bpod_pass"] or not choice["ap_anchors_cover"]
                or not (0 < choice["projected_bytes"] <= byte_limit) or not all(choice["row_groups_per_window"])
                or len(choice["row_groups_per_window"]) != 2 or len(choice["behavior_coverage"]) != 2
                or not all(b["wheel_coverage_pass"] and b["task_coverage_pass"]
                           and b["complete_trials"] >= enroll["minimum_complete_trials_per_phase"] for b in choice["behavior_coverage"])):
            raise IntakeError(f"Split is not the first qualified candidate for {pin['subject']}")
    return split["targets"]


def _verify_recheck(fold: dict, frozen: dict) -> None:
    choice = frozen["selected"]
    if (fold["bpod"] != frozen["bpod"] or len(fold["windows"]) != 2
            or any(w["session_s_half_open"] != span or w["row_groups"] != groups
                   or any(w[key] != value for key, value in audit.items())
                   for w, span, groups, audit in zip(fold["windows"], choice["windows_s_half_open"],
                                                     choice["row_groups_per_window"], choice["behavior_coverage"], strict=True))):
        raise IntakeError("The admitted sidecar coverage or row-group plan changed at execution")


def _run(cfg: dict, proto: dict, previous: dict, targets: list, receipt: list, split_sha: str, base: dict,
         cache: Path, sources: FrozenSources) -> dict:
    from pyarrow import ArrowInvalid

    stamp = _now()
    panel, limits = proto["panel"], cfg["transport"]
    dt, arm = panel["bin_s"], proto["prior"]["arm_fit"]
    fit_records = {p["subject"]: mr._local_fit(sources.sessions[p["subject"]], p, sources.forecast, arm, dt)
                   for p in targets}
    fits = {name: v1._make_fit(record, arm) for name, record in fit_records.items()}
    local, remote = _clients(base, cache, limits["run_remote_max_http_gets"], limits["run_remote_max_bytes"])
    release = {r["pid"]: r for r in sources.local["shortlist"]}
    folds = []
    for pin, frozen in zip(targets, receipt, strict=True):
        name, ids = pin["subject"], pin["fixed_panel"]
        pop = v1._prior(fits, name, proto["prior"])
        fold = {**{k: pin[k] for k in (*mr.IDENTITY, "fixed_panel", "local_fit_span_s")},
                "engineering_pass": False, "donor_prior": v1._prior_record(pop), "transport_kind": pin["source_kind"]}
        folds.append(fold)
        choose = frozen["selected"]
        windows, groups, size = (choose[k] for k in ("windows_s_half_open", "row_groups_per_window", "projected_bytes"))
        try:
            if pin["source_kind"] == "cache_m0_v1":
                files = mr._locked_cache(local, release[pin["pid"]], sources.local["remote"]["objects"], base)
                locked = dict(pin, row_groups_per_window=groups, projected_column_bytes=size)
                mr._read_phases(files, windows, locked, ids, dt, base["clock_gate"], fold)
            else:
                transport = {"row_groups_per_window": groups, "sorted_projected_bytes": size,
                             "max_sorted_projected_bytes": limits["run_remote_max_sorted_bytes"]}
                acq = {"windows": dict(panel, session_axis_half_open_s=windows), "transport": transport}
                temporal._intake(remote, acq, sources.ranged, ids, sources.ranged_asset,
                                 sources.ranged_reader_policy, base, fold)
                for label, ledger in (("m1_mean_calibration", sources.earlier_calibration["remote"]["objects"]),
                                      ("m2_v1", previous["transport"]["range_objects"])):
                    mc._verify_temporal_ranges(remote.ledger, ledger)
                    for entry in remote.ledger:
                        if "matches_prior_temporal_range" in entry:
                            entry[f"matches_{label}_range"] = entry.pop("matches_prior_temporal_range")
            _verify_recheck(fold, frozen)
            if all(w["coverage_pass"] for w in fold["windows"]):
                v1._assess(fold, fits[name], pop, proto, sources.forecast)
        except (IntakeError, ArrowInvalid, URLError, TimeoutError, FileNotFoundError) as exc:
            fold["issue"] = str(exc)
    return {"schema": "magi_hg.m2_ibl.loao.results.v2", "protocol_sha256": PROTOCOL_SHA256, "split_sha256": split_sha,
            "runner_sha256": temporal._sha(RUNNER), "scorer_sha256": cfg["inherited"]["runner"]["sha256"],
            "started_at_utc": stamp, "versions": {k: version(k) for k in ("numpy", "pyarrow")},
            "panel": panel, "local_fits": fit_records, "folds": folds, "acceptance": v1._verdict(folds, proto["decision"]),
            "transport": {"local_http_gets": local.request_count, "local_objects": local.ledger,
                          "range_http_gets": remote.request_count, "range_bytes_received": remote.bytes_received,
                          "range_sorted_bytes": sum(o["bytes"] for o in remote.ledger if "byte_range_half_open" in o),
                          "range_objects": remote.ledger}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("screen", "run"):
        p = actions.add_parser(action)
        p.add_argument("--cache", required=True, type=Path)
        if action == "run":
            p.add_argument("--split-sha256", required=True)
    args = parser.parse_args()
    cfg = m1._pinned_json(PROTOCOL, PROTOCOL_SHA256)
    output = ROOT / cfg["split_output" if args.action == "screen" else "result_output"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite locked M2 v2 artifact: {output.name}")
    proto, previous = _bound_v1(cfg)
    sources = FrozenSources(*v1._pinned_inputs(proto))
    base = m0.load_protocol()
    if (cfg["enrollment"]["phase_s"] != proto["panel"]["phase_duration_s"]
            or cfg["enrollment"]["min_gap_after_v1_s"] != proto["panel"]["min_gap_after_previous_s"]
            or cfg["enrollment"]["minimum_complete_trials_per_phase"] != base["clock_gate"]["min_scored_window_trials"]):
        raise IntakeError("M2 v2 changes the v1 clock/phase requirements")
    targets = _pin_targets(cfg, proto, previous, sources.sessions)
    if args.action == "screen":
        out = _screen(cfg, targets, sources, base, args.cache)
        complete = out["complete"]
    else:
        split = m1._pinned_json(ROOT / cfg["split_output"], args.split_sha256)
        receipt = _admitted(split, cfg, targets)
        out = _run(cfg, proto, previous, targets, receipt, args.split_sha256, base, args.cache, sources)
        complete = out["acceptance"]["engineering_complete"]
    _write_new(output, out)
    status = out["acceptance"]["status"] if "acceptance" in out else "complete" if complete else "incomplete"
    print(f"[M2 v2 {args.action}] {status}; {output.relative_to(ROOT)}")
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
