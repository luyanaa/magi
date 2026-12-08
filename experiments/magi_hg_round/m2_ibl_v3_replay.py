"""Decode only the three admitted exact ranges and fix the fit-time panel."""
from __future__ import annotations

from tempfile import TemporaryFile
from urllib.parse import quote

import numpy as np

from . import m0_ibl as m0, m0_ibl_ranges as ranges, m0_ibl_sources as src
from . import m1_ibl_temporal as temporal
from . import m2_ibl_loao_v2 as v2
from .m0_ibl_sources import IntakeError

BIN_S = 1


def _sidecar_files(record: dict, offline: src.PublicSources) -> dict:
    files = {}
    for slot in temporal.SIDECARS:
        row = record["sidecars"][slot]
        url, size, sha, etag = (row["url"], row["bytes"], row["sha256"], row["listed_etag"])
        files[slot] = offline.fetch(url, size, size=size, etag=etag, sha256=sha)
        fetched = offline.ledger[-1]
        if (fetched["url"] != url or fetched["bytes"] != size or fetched["sha256"] != sha
                or fetched["listed_etag"] != etag):
            raise IntakeError(f"Offline client returned a different {slot} object")
        if fetched.get("cached") is not True:
            raise IntakeError(f"Sidecar {slot} was not reopened from the pinned offline cache")
    return files


def _clock_recheck(record: dict, cfg: dict, base: dict, files: dict) -> dict:
    enroll, selected = cfg["enrollment"], record["selected"]
    windows = selected["windows_s_half_open"]
    bpod, cover, anchors = v2._clock_screen(files, base["clock_gate"], [windows],
                                            enroll["min_complete_trials_per_phase"])
    audited = [cover[tuple(w)] for w in windows]
    if (bpod != record["bpod"] or anchors != record["ap_anchor_span_s"]
            or audited != selected["behavior_coverage"]):
        raise IntakeError("The reopened clock/behavior receipt differs from the admission")
    if (not bpod["bpod_pass"] or not selected["ap_anchors_cover"]
            or not anchors[0] <= windows[0][0] < windows[-1][1] <= anchors[-1]
            or any(a["complete_trials"] < enroll["min_complete_trials_per_phase"]
                   or not a["wheel_coverage_pass"] or not a["task_coverage_pass"] for a in audited)):
        raise IntakeError("The admission clock, behavior or anchor gate no longer passes")
    return bpod


def _check_ranges(view: ranges.SpikeProjection, footer: dict, plans: list[list[int]],
                  selected: dict, transport: dict, asset: src.Asset) -> list[dict]:
    required = sorted({g for plan in plans for g in plan})
    expected = [{"row_group": g, "purpose": field,
                 "byte_range_half_open": list(view.groups[g][field])}
                for g in required for field in temporal.SORT_FIELDS]
    if selected["planned_ranges"] != expected:
        raise IntakeError("The selected exact ranges differ from the locked footer projection")
    payload = sum(row["byte_range_half_open"][1] - row["byte_range_half_open"][0] for row in expected)
    if view.received != footer["metadata_bytes"] or view.received + payload != selected["projected_bytes"]:
        raise IntakeError("The selected projection does not include exactly its Parquet metadata")
    length = footer["metadata_bytes"] - 12
    footer_start = asset.size - 8 - length
    if (length < 1 or length > transport["max_footer_bytes"] - 8 or footer_start < 4
            or any(row["byte_range_half_open"][0] < 4
                   or row["byte_range_half_open"][1] > footer_start for row in expected)):
        raise IntakeError("The selected data ranges overlap the header, footer or trailer scope")
    return expected


def _fetch_ranges(view: ranges.SpikeProjection, remote: src.PublicSources,
                  expected: list[dict], asset: src.Asset) -> None:
    begin = len(remote.ledger)
    for row in expected:
        view._fetch(*row["byte_range_half_open"], purpose=row["purpose"], group=row["row_group"])
    received = remote.ledger[begin:]
    if len(received) != len(expected):
        raise IntakeError("Payload transport did not fetch exactly the selected ranges")
    url = remote.bucket + quote(asset.key, safe="/")
    for got, want in zip(received, expected, strict=True):
        if (got["url"] != url or got["listed_etag"] != asset.etag
                or got["purpose"] != want["purpose"] or got["row_group"] != want["row_group"]
                or got["byte_range_half_open"] != want["byte_range_half_open"]):
            raise IntakeError("Payload transport diverged from the selected exact ranges")


def _ordered(values: np.ndarray) -> bool:
    return len(values) > 0 and bool(np.isfinite(values).all() and np.all(values[:-1] <= values[1:]))


def _load_events(view: ranges.SpikeProjection, plans: list[list[int]]) -> dict:
    required = sorted({g for plan in plans for g in plan})
    parquet = view._parquet()
    loaded, previous = {}, None
    for group in required:
        table = parquet.read_row_group(group, columns=list(temporal.SORT_FIELDS), use_threads=False)
        if any(table[name].null_count for name in temporal.SORT_FIELDS):
            raise IntakeError("Null event fields in the locked sorted projection")
        rows = view.row_edges[group + 1] - view.row_edges[group]
        if any(len(table[name]) != rows for name in temporal.SORT_FIELDS):
            raise IntakeError("Decoded row counts differ from the locked footer")
        times, samples, clusters = (table[name].to_numpy() for name in temporal.SORT_FIELDS)
        if (not _ordered(times) or not _ordered(samples) or clusters.min() < 0
                or (previous is not None and (times[0] < previous[0] or samples[0] < previous[1]))):
            raise IntakeError("Decoded times/samples are not finite and ordered")
        previous = (times[-1], samples[-1])
        loaded[group] = (times, samples, clusters)
    return loaded


def _clip_phase(loaded: dict, plan: list[int], span: list[int], gate: dict,
                fs: float, knots: np.ndarray, anchors: list[float]) -> tuple:
    start, end = span
    times, samples, clusters = temporal._clip_events([loaded[g] for g in plan], start, end)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or samples.shape != times.shape or not m0._monotonic(times) or not m0._monotonic(samples)
            or clusters.shape != times.shape or not np.isfinite(clusters).all()
            or not (anchors[0] <= start < end <= anchors[-1])):
        raise IntakeError("Clipped phase rows violate the sorted times/samples or anchor contract")
    ap = m0._ap_alignment(times, samples, fs, knots, gate)
    if not ap["ap_pass"] or ap["ap_checks"] != gate["ap_map_checks"]:
        raise IntakeError("Clipped phase did not pass the inherited complete AP map check")
    return times, samples, clusters, ap


def fit_panel(fit_labels, qualified_units: dict, regions: list[str], units_per_region: int,
              min_fit_spikes: int) -> tuple[list[list[int]], dict]:
    """Choose the first supported qualified unit IDs from fit-window labels only."""
    labels = np.asarray(fit_labels)
    if labels.ndim != 1 or (len(labels) and not np.issubdtype(labels.dtype, np.integer)):
        raise IntakeError("Fit labels are not a one-dimensional integer array")
    counts = np.bincount(labels.astype(np.int64, copy=False))
    panel, support = [], {}
    for region in regions:
        ids = qualified_units[region]
        supported = [i for i in ids if i < len(counts) and counts[i] >= min_fit_spikes]
        if len(supported) < units_per_region:
            raise IntakeError(f"{region} has {len(supported)} fit-supported units, under the frozen tier")
        chosen = supported[:units_per_region]
        panel.append(chosen)
        support[region] = {"qualified_units": len(ids), "supported_units": len(supported),
                           "selected_cluster_ids": chosen,
                           "selected_fit_events": [int(counts[i]) for i in chosen],
                           "fit_events": int(counts[chosen].sum())}
    return panel, support


def _bin_edges(span: list[int]) -> np.ndarray:
    start, end = span
    edges = np.arange(start, end + BIN_S, BIN_S)
    if len(edges) - 1 != end - start:
        raise IntakeError("The selected phase cannot be binned at the frozen resolution")
    return edges


def _evidence(span: list[int], plan: list[int], audit: dict, ap: dict, rows: int,
              counts: np.ndarray) -> dict:
    if counts.shape != (span[1] - span[0], 2):
        raise IntakeError("Fixed-panel counts do not match the exact 180 by 2 shape")
    return {"session_s_half_open": list(span), "row_groups": list(plan), "bin_s": BIN_S,
            "complete_trials": audit["complete_trials"],
            "wheel_coverage_pass": audit["wheel_coverage_pass"],
            "task_coverage_pass": audit["task_coverage_pass"],
            "ap_clock": ap, "coverage_pass": True, "sorted_window_rows": rows,
            "panel_counts_by_bin": counts.tolist()}


def decode_target(record: dict, cfg: dict, base: dict, remote: src.PublicSources,
                  offline: src.PublicSources) -> dict:
    """Open the admitted exact ranges, replay clocks, and freeze the fit panel."""
    enroll, transport, selected = cfg["enrollment"], cfg["transport"], record["selected"]
    asset, footer = src.Asset(**record["asset"]), record["footer"]
    windows, plans = selected["windows_s_half_open"], selected["row_groups_per_window"]
    files = _sidecar_files(record, offline)
    bpod = _clock_recheck(record, cfg, base, files)
    gate, anchors = base["clock_gate"], record["ap_anchor_span_s"]
    fs = m0._sample_rate(files["ap_meta"].read_text(encoding="utf-8"))
    knots = np.load(files["sync"], allow_pickle=False)
    policy = {"max_sorted_range_bytes": transport["max_sort_logical_object_bytes"],
              "max_footer_bytes": transport["max_footer_bytes"]}
    followup = {"row_groups_per_window": plans, "sorted_projected_bytes": selected["projected_bytes"],
                "max_sorted_projected_bytes": transport["max_projected_bytes_per_target"]}
    with TemporaryFile(dir=remote.root) as spool:
        view = ranges.SpikeProjection(remote, asset, spool, policy, footer["sha256"], footer["upper_bytes"])
        locked = temporal._plan_groups(view, windows, followup)
        expected = _check_ranges(view, footer, locked, selected, transport, asset)
        _fetch_ranges(view, remote, expected, asset)
        loaded = _load_events(view, locked)
    phases = []
    for span, plan in zip(windows, plans, strict=True):
        times, samples, clusters, ap = _clip_phase(loaded, plan, span, gate, fs, knots, anchors)
        phases.append((times, clusters, ap))
    panel, support = fit_panel(phases[0][1], record["qualified_units"], enroll["regions"],
                               enroll["units_per_region"], enroll["fit_min_spikes_per_unit"])
    blocks = [_evidence(span, plan, audit, ap, len(times),
                        temporal._panel_counts(times, clusters, _bin_edges(span), panel))
              for span, plan, audit, (times, clusters, ap) in
              zip(windows, plans, selected["behavior_coverage"], phases, strict=True)]
    return {"fit_phase": blocks[0], "windows": blocks[1:], "fixed_panel": panel,
            "fit_panel_support": support, "bpod": bpod}
