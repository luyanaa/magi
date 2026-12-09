"""Certify a physical fit projection and check the panel without opening holdout events."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryFile
from urllib.parse import quote

import numpy as np
from pyarrow import ArrowInvalid

from . import launch_contract as contract
from . import m0_ibl as m0, m0_ibl_ranges as ranges, m0_ibl_sources as src
from . import m1_ibl_temporal as temporal, m2_ibl_loao_v2 as layout_api
from . import m2_ibl_v3_replay as replay, m2_ibl_v3_screen as screening
from . import m3_ibl_short_replication as ingress, m4_ibl_multiscale as baseline

PROTOCOL = {"path": "results/magi_hg/m4_ibl_fit_first_v1_protocol.json",
            "sha256": "87ecfe5b419d9e9285b6df50c978ea952c37c34a5939ef4fdc9234504470da61",
            "commit": "45515392a02b2d12f28ce9e890808ff1356129eb"}
RESULT = "magi_hg.m4_ibl.fit_first.admission.v1"
IDS = ("subject", "eid", "pid")


def require(check, reason):
    if not check:
        raise src.IntakeError(reason)


def roster(lock, parent, base, directory):
    require(directory.is_dir() and not directory.is_symlink(), "Locked registry cache unavailable")
    offline = src.PublicSources(directory, base["sources"]["bucket"],
                                {"max_http_gets": 0, "max_total_bytes": 0, "http_timeout_s": 1})
    enrolled = parent["enrollment"]
    exposure = {k: {r[k] for r in (*parent["excluded_identities"], *parent["candidates_in_order"])} for k in IDS}
    entries, coverage = m0._registry(offline, {**base, "budget": {**base["budget"],
                                     "candidate_mouse_limit": enrolled["registry_distinct_mouse_rank_limit"]}})
    require(coverage["mice"] == 139 and len(entries) == 62 and len(exposure["subject"]) == 30
            and offline.request_count == offline.bytes_received == 0 and all(r["cached"] for r in offline.ledger)
            and [r["sha256"] for r in offline.ledger] == lock["inputs"]["registry_receipt_sha256"],
            "Registry snapshot, offline boundary, or exclusion set differs from the lock")
    pool = [(dict(r, rank=i), units) for i, (r, units) in enumerate(entries, start=1)
            if not any(r[k] in exposure[k] for k in IDS) and min(map(len, units.values())) >= enrolled["units_per_region"]]
    records = [{**{k: r[k] for k in ingress.ID_FIELDS},
                "gross_units": [len(u[k]) for k in enrolled["regions"]]} for r, u in pool]
    require(records == lock["candidates"] and len(pool) == enrolled["required_targets"] == lock["admission"]["required_mice"],
            "Remaining official candidates do not match the freeze")
    return pool, {"coverage": coverage, "excluded_subjects": sorted(exposure["subject"]),
                  "remaining_gross_candidates": len(pool), "GETs": 0, "received_bytes": 0, "objects": offline.ledger}


class FooterProbe(screening._ScreenProjection):
    """A separate reader which cannot fetch a signal range during screening."""
    def _fetch(self, start, end, *, purpose, group=None):
        size = self.asset.size
        exact = {"header": (0, 4), "trailer": (size - 8, size)}
        if purpose == "footer":
            self.file.seek(size - 8)
            length, magic = struct.unpack("<I4s", self.file.read(8))
            require(magic == b"PAR1" and 0 < length <= 65536 - 8 and size - 8 - length >= 4,
                    "Invalid plain-Parquet footer bounds")
            exact["footer"] = (size - 8 - length, size - 8)
        require(group is None and exact.get(purpose) == (start, end), "The screening transport is metadata only")
        super()._fetch(start, end, purpose=purpose, group=None)


def projections(layout, grid, limits):
    accepted = []
    projected = crosses = shared = 0
    first = None
    for windows in grid:
        groups, extent = layout.project(windows)
        if (extent is None or not 0 < extent <= limits["max_projected_bytes_per_target"]
                or len(set().union(*groups)) > limits["max_projected_row_groups_per_target"]):
            continue
        projected += 1
        plan = {"windows_s_half_open": windows, "row_groups_per_window": groups, "projected_bytes": extent}
        if first is None:
            first = plan
        future = any(layout.bounds[g][1] >= windows[0][1] for g in groups[0])
        overlap = not set(groups[0]).isdisjoint(set().union(*groups[1:]))
        crosses += int(future)
        shared += int(overlap)
        if not future and not overlap:
            accepted.append(plan)
    return accepted, {"grid_points": len(grid), "otherwise_projectable": projected,
                      "fit_groups_cross_fit_stop": crosses, "fit_groups_share_calibration_or_evaluation": shared,
                      "isolated_complete_fit_plans": len(accepted), "first_otherwise_projectable": first}


def _metadata_view(view, layout):
    # Discover only whether the publisher wrote page indexes; never follow page offsets here.
    meta = view.metadata
    rows = []
    for i, (lo, hi) in enumerate(layout.bounds):
        g = meta.row_group(i)
        index = {col.path_in_schema: {"column_index": bool(col.has_column_index),
                                     "offset_index": bool(col.has_offset_index)}
                 for j in range(g.num_columns) if (col := g.column(j)).path_in_schema in temporal.SORT_FIELDS}
        rows.append({"row_group": i, "time_bounds_s_inclusive": [lo, hi], "num_rows": g.num_rows,
                     "projection_column_bytes": layout.column_bytes[i], "page_index_flags": index})
    return rows


def _transport(client):
    return {"GETs": client.request_count, "received_bytes": client.bytes_received,
            "objects": client.ledger, "opens": client.opens}


def _capabilities(url, etag, spans):
    spans = [tuple(span) for span in spans]
    ordered = sorted(spans)
    require(all(a < b for a, b in spans) and all(b <= c for (_, b), (c, _) in zip(ordered, ordered[1:])),
            "Duplicate or overlapping byte capabilities")
    return {(url, f"bytes={a}-{b-1}"): etag for a, b in spans}


def _fit_only(row, base, parent, limits, backup, cache, files, fit):
    selected, footer = row["selected"], row["footer"]
    phases = selected["windows_s_half_open"]
    asset = src.Asset(**row["sorted_asset"])
    url = base["sources"]["bucket"] + quote(asset.key, safe="/")
    meta_only = _capabilities(url, asset.etag, [r["byte_range_half_open"] for r in backup])
    client = ingress.IBLClient(cache, base, limits, limits["max_fit_gets_per_mouse"],
                               limits["max_projected_bytes_per_target"], allowed=meta_only)
    try:
        with TemporaryFile(dir=cache) as spool:
            policy = {"max_sorted_range_bytes": limits["max_sort_logical_object_bytes"],
                      "max_footer_bytes": limits["max_footer_bytes"]}
            view = ranges.SpikeProjection(client, asset, spool, policy, footer["sha256"], footer["upper_bytes"])
            require(client.ledger == backup, "A re-opened Parquet metadata receipt differs from screening")
            plan_again, _ = projections(layout_api._layout(view.metadata, view.received), [phases], limits)
            require(len(plan_again) == 1 and all(selected[k] == v for k, v in plan_again[0].items()),
                    "Physical fit-side certificate does not replay")
            groups = selected["row_groups_per_window"]
            everything = replay._check_ranges(view, footer, groups, selected, limits, asset)
            allowed = [chunk for chunk in everything if chunk["row_group"] in groups[0]]
            client.allowed = _capabilities(url, asset.etag, [chunk["byte_range_half_open"] for chunk in allowed])
            fit["permitted_training_extents"] = allowed
            replay._fetch_ranges(view, client, allowed, asset)
            decoded = replay._load_events(view, [groups[0]])
            n_post_fit = sum(int(np.count_nonzero(d[0] >= phases[0][1])) for d in decoded.values())
            fit.update(decoded_spike_rows=sum(len(d[0]) for d in decoded.values()),
                       decoded_at_or_after_fit_stop=n_post_fit,
                       decoded_last_time_s=max(float(d[0][-1]) for d in decoded.values()))
            require(n_post_fit == 0, "Decoded times contradict the pre-read fit-side bounds")
        replay._clock_recheck(row, parent, base, files)
        fs = m0._sample_rate(files["ap_meta"].read_text(encoding="utf-8"))
        times, _, clusters, alignment = replay._clip_phase(decoded, groups[0], phases[0], base["clock_gate"],
                                                           fs, np.load(files["sync"], allow_pickle=False),
                                                           row["ap_anchor_span_s"])
        fit.update(counted_half_open_fit_rows=len(times), discarded_earlier_rows=fit["decoded_spike_rows"] - len(times),
                   ap_alignment=alignment)
        e = parent["enrollment"]
        panel, support = replay.fit_panel(clusters, row["qualified_units"], e["regions"],
                                        e["units_per_region"], e["fit_min_spikes_per_unit"])
        fit.update(panel=panel, support=support)
    finally:
        fit["transport"] = _transport(client)


def inspect(release, units, base, parent, limits, cache):
    prefix = m0._prefix(release)
    client = ingress.IBLClient(cache, base, limits, limits["max_metadata_gets_per_mouse"],
                               limits["max_metadata_bytes_per_mouse"], prefixes=(prefix,))
    row = {k: release[k] for k in ingress.ID_FIELDS}
    row.update(status="not_admitted", stage="catalog")
    fit = None
    try:
        assets = src.session_assets(release, prefix, client.manifest(prefix), base["sources"],
                                    {**base["budget"], "max_passing_spikes_bytes": limits["max_sort_logical_object_bytes"]})
        asset = assets["passing"]
        row.update(sorted_asset=asdict(asset), stage="footer")
        policy = {"max_sorted_range_bytes": limits["max_sort_logical_object_bytes"],
                  "max_footer_bytes": limits["max_footer_bytes"]}
        with TemporaryFile(dir=cache) as spool:
            view = FooterProbe(client, asset, spool, policy)
            backup = [r for r in client.ledger if r.get("purpose") in ingress.META]
            require([r["purpose"] for r in backup] == list(ingress.META), "Unexpected metadata-only read receipt")
            e = parent["enrollment"]
            layout = layout_api._layout(view.metadata, view.received)
            viable, audit = projections(layout, screening.candidate_windows(e), limits)
            row.update(footer={"sha256": view.footer_sha256, "upper_bytes": view.upper_bytes,
                               "metadata_bytes": view.metadata_bytes},
                       row_groups=_metadata_view(view, layout), physical_screen=audit)
            if not viable:
                row["status"] = ("no_isolated_fit_projection" if audit["otherwise_projectable"]
                                 else "no_projectable_phase_triple")
                return row
            row["stage"] = "quality_and_clock_sidecars"
            qualified, ap = screening._ap_gate(client.asset(assets["rms"]), units, e["ap_amplitude_rms_proxy_min"],
                                                e["units_per_region"], e["regions"])
            row["ap_quality"] = ap
            if qualified is None:
                row["status"] = "ap_quality_support_insufficient"
                return row
            files, receipts = screening._fetch_sidecars(client, assets)
            windows = [plan["windows_s_half_open"] for plan in viable]
            bpod, cover, anchors = layout_api._clock_screen(files, base["clock_gate"], windows,
                                                           e["min_complete_trials_per_phase"])
            attempts, choice = screening.select_windows(windows, cover, anchors, bpod["bpod_pass"], layout, limits)
            row.update(bpod=bpod, ap_anchor_span_s=anchors, sidecars=receipts, clock_attempts=attempts)
            if choice is None:
                row["status"] = "no_isolated_window_passed_clock_and_task_coverage"
                return row
            identity = {slot: client.asset(assets[slot]) for slot in screening.IDENTITY_SIDECARS}
            m0._join_units(qualified, [x["uuids"] for x in src.csv_rows(identity["uuids"])],
                           *(np.load(identity[k], allow_pickle=False) for k in ("cluster_channels", "ccf", "raw_ind")))
            row["qualified_units"] = {r: sorted({u.cluster for u in v}) for r, v in qualified.items()}
            choice["planned_ranges"] = screening._planned_ranges(view, choice["row_groups_per_window"])
            row["selected"] = choice
        fit = row["fit"] = {"decoded_spike_rows": 0, "decoded_at_or_after_fit_stop": 0}
        row["stage"] = "fit_support"
        _fit_only(row, base, parent, limits, backup, cache, files, fit)
        row["status"] = "fit_admitted"
    except (src.IntakeError, ArrowInvalid, OSError) as exc:
        row["status"] = ("fit_support_insufficient" if fit is not None and "fit-supported units" in str(exc)
                         else "intake_or_integrity_block")
        row["issue"] = str(exc)
    finally:
        row["metadata_transport"] = _transport(client)
    return row


def decision(rows, required):
    fit = [r["subject"] for r in rows if r["status"] == "fit_admitted"]
    return {"fit_admitted_subjects": fit, "required_mice": required,
            "status": "ready_to_lock_outcome_split" if len(fit) == required else "unscored_incomplete_fit_admission",
            "outcome_split_created": False, "calibration_or_test_capability_granted": False,
            "prediction_scores": None, "automatic_promotion": "none"}


def main():
    lock = contract.pinned_json(PROTOCOL)
    parent = contract.pinned_json(lock["inputs"]["parent"])
    output = contract.ROOT / lock["artifacts"]["admission"]
    require(not output.exists() and not output.is_symlink(), "A fit-first admission receipt cannot be overwritten")
    for path, digest in {**parent["sources"]["code_sha256"],
                         str(Path(baseline.__file__).relative_to(contract.ROOT)): lock["inputs"]["baseline_runner_sha256"],
                         str(Path(baseline.assay.__file__).relative_to(contract.ROOT)): lock["inputs"]["baseline_assay_sha256"]}.items():
        require(temporal._sha(contract.ROOT / path) == digest, "Frozen source contract changed")
    base = contract.pinned_json(parent["sources"]["base"])
    limits = {**parent["transport"], **lock["transport"]}
    root = Path.home() / "Library/Caches/magi-hg"
    pool, registry = roster(lock, parent, base, root / lock["inputs"]["registry_cache_name"])
    cache = root / limits["cache_dir_name"]
    require(not cache.is_symlink(), "Private fit-first cache must not be a link")
    cache.mkdir(mode=0o700, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    rows = []
    for r, units in pool:
        result = inspect(r, units, base, parent, limits, cache)
        rows.append(result)
        print(f'[M4 fit-first] rank {result["rank"]}: {result["status"]}', flush=True)
    report = {"schema": RESULT, "protocol": PROTOCOL, "reader_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "started_at_utc": started, "registry": registry, "candidates": rows,
              "decision": decision(rows, lock["admission"]["required_mice"])}
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f'[M4 fit-first] {report["decision"]["status"]}', flush=True)


if __name__ == "__main__":
    main()
