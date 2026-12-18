"""Metadata-only admission of unused mice for the frozen M2 v3 repeat.

The screen never reads sorted spike rows. It admits a target only from the
listed ALF revisions, published AP RMS/clock/behavior sidecars, and the
conditional header/trailer/footer of the sorted insertion.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import struct
from tempfile import TemporaryFile
from urllib.parse import quote

import numpy as np

from . import m0_ibl as m0, m0_ibl_ranges as ranges, m0_ibl_sources as src
from . import m1_ibl_temporal as temporal, m2_ibl_loao_v2 as v2
from .m0_ibl_sources import IntakeError

IDENTITY_SIDECARS = ("uuids", "cluster_channels", "ccf", "raw_ind")


def candidate_windows(enroll: dict) -> list[list[list[int]]]:
    """Return the frozen phase triple at every locked session start."""
    phase, gap, step = enroll["phase_s"], enroll["fit_gap_s"], enroll["grid_step_s"]
    return [[[start, start + phase],
             [start + phase + gap, start + 2 * phase + gap],
             [start + 2 * phase + gap, start + 3 * phase + gap]]
            for start in range(0, enroll["max_start_positions"] * step, step)]


def _behavior_pass(pair: list[list[int]], cover: dict) -> bool:
    return all(cover[tuple(span)]["wheel_coverage_pass"] and cover[tuple(span)]["task_coverage_pass"]
               for span in pair)


def _anchor_pass(pair: list[list[int]], anchors: list[float]) -> bool:
    return bool(anchors[0] <= pair[0][0] < pair[-1][1] <= anchors[-1])


def select_windows(windows: list[list[list[int]]], cover: dict, anchors: list[float], bpod_pass: bool,
                   layout: v2.Layout, transport: dict) -> tuple[list[dict], dict | None]:
    """Return every scanned triple up to the first legal one, plus that triple."""
    byte_cap = transport["max_projected_bytes_per_target"]
    group_cap = transport["max_projected_row_groups_per_target"]
    attempts = []
    for pair in windows:
        if (len(pair) != 3 or any(len(span) != 2 or not span[0] < span[1] for span in pair)
                or pair[0][1] > pair[1][0] or pair[1][1] > pair[2][0]):
            raise IntakeError("Candidate window is not an ordered phase triple")
        audits = [cover[tuple(span)] for span in pair]
        groups, size = layout.project(pair)
        needed = len({group for window in groups for group in window})
        anchor_ok = _anchor_pass(pair, anchors)
        passed = bool(bpod_pass and anchor_ok
                      and all(audit["wheel_coverage_pass"] and audit["task_coverage_pass"] for audit in audits)
                      and size is not None and 0 < size <= byte_cap and needed <= group_cap)
        item = {"windows_s_half_open": pair, "behavior_coverage": audits, "ap_anchors_cover": anchor_ok,
                "row_groups_per_window": groups, "projected_bytes": size, "eligible": passed}
        attempts.append(item)
        if passed:
            return attempts, item
    return attempts, None


class _ScreenProjection(ranges.SpikeProjection):
    """Discover a sorted footer digest and upper projection without signal pages."""

    def __init__(self, client: src.PublicSources, asset: src.Asset, file, policy: dict):
        import pyarrow as pa
        import pyarrow.parquet as pq

        self.client, self.asset, self.file = client, asset, file
        self.url = client.bucket + quote(asset.key, safe="/")
        self.limit, self.received = policy["max_sorted_range_bytes"], 0
        file.truncate(asset.size)
        self._fetch(0, 4, purpose="header")
        self._fetch(asset.size - 8, asset.size, purpose="trailer")
        file.seek(0)
        header = file.read(4)
        file.seek(asset.size - 8)
        trailer = file.read(8)
        length, magic = struct.unpack("<I4s", trailer)
        offset = asset.size - 8 - length
        if header != b"PAR1" or magic != header or offset < 4 or not 0 < length <= policy["max_footer_bytes"] - 8:
            raise IntakeError("Missing or over-budget plain Parquet footer")
        self._fetch(offset, asset.size - 8, purpose="footer")
        file.seek(offset)
        footer = file.read(length + 8)
        self.footer_sha256 = hashlib.sha256(footer).hexdigest()
        self.metadata = pq.read_metadata(pa.BufferReader(header + footer))
        self.groups, self.row_edges = self._layout(offset)
        self.metadata_bytes = self.received
        self.upper_bytes = self.received + sum(end - start for cols in self.groups for start, end in cols.values())
        if self.upper_bytes > self.limit:
            raise IntakeError("Sorted projection exceeds the logical object cap")


def _ap_gate(rms_path, units: dict, floor: float, minimum: int, regions: list[str]) -> tuple[dict | None, dict]:
    if set(units) != set(regions):
        raise IntakeError("Registry units do not cover the frozen parent regions")
    qualified, audit = src.ap_quality(np.load(rms_path, allow_pickle=False), units, floor)
    unchecked = sum(group["ratio_unchecked"] for group in audit.values())
    complete = not unchecked and all(len(members) >= minimum for members in qualified.values())
    return (qualified if complete else None), audit


def _fetch_sidecars(client: src.PublicSources, assets: dict) -> tuple[dict, dict]:
    files, receipts = {}, {}
    for slot in temporal.SIDECARS:
        begin = len(client.ledger)
        files[slot] = client.asset(assets[slot])
        entry = client.ledger[begin:]
        if len(entry) != 1 or entry[0]["url"] != client.bucket + quote(assets[slot].key, safe="/"):
            raise IntakeError(f"Sidecar {slot} did not produce one declared ledger receipt")
        receipts[slot] = dict(entry[0])
    return files, receipts


def _planned_ranges(view: _ScreenProjection, groups: list[list[int]]) -> list[dict]:
    union = sorted({group for window in groups for group in window})
    return [{"row_group": group, "purpose": field, "byte_range_half_open": list(view.groups[group][field])}
            for group in union for field in temporal.SORT_FIELDS]


def _admit(row: dict, release: dict, units: dict, config: dict, base: dict,
           client: src.PublicSources) -> bool:
    enroll, transport = config["enrollment"], config["transport"]
    prefix = m0._prefix(release)
    logical = dict(base["budget"], max_passing_spikes_bytes=transport["max_sort_logical_object_bytes"])
    assets = src.session_assets(release, prefix, client.manifest(prefix), base["sources"], logical)

    qualified, ap = _ap_gate(client.asset(assets["rms"]), units, enroll["ap_amplitude_rms_proxy_min"],
                             enroll["units_per_region"], enroll["regions"])
    row["ap"] = ap
    if qualified is None:
        counts = {region: group["ratio_qualified"] for region, group in ap.items()}
        unchecked = sum(group["ratio_unchecked"] for group in ap.values())
        row["disposition"] = f"ap_rms_proxy_insufficient: qualified={counts}, unchecked={unchecked}"
        return False

    windows = candidate_windows(enroll)
    files, sidecars = _fetch_sidecars(client, assets)
    row["sidecars"] = sidecars
    bpod, cover, anchors = v2._clock_screen(files, base["clock_gate"], windows,
                                            enroll["min_complete_trials_per_phase"])
    row.update(bpod=bpod, ap_anchor_span_s=anchors,
               phase_receipts=[{"session_s_half_open": list(span), **audit}
                               for span, audit in sorted(cover.items())])
    if not bpod["bpod_pass"]:
        row["disposition"] = "bpod_gate_fail"
        return False
    if not any(_behavior_pass(pair, cover) and _anchor_pass(pair, anchors) for pair in windows):
        row["disposition"] = "behavior_or_anchor_gate_fail"
        return False

    policy = {"max_sorted_range_bytes": transport["max_sort_logical_object_bytes"],
              "max_footer_bytes": transport["max_footer_bytes"]}
    with TemporaryFile(dir=client.root) as spool:
        view = _ScreenProjection(client, assets["passing"], spool, policy)
        layout = v2._layout(view.metadata, view.received)
    attempts, choice = select_windows(windows, cover, anchors, bpod["bpod_pass"], layout, transport)
    if choice is None:
        row["attempts"] = attempts
        row["disposition"] = "no_eligible_window"
        return False
    planned = _planned_ranges(view, choice["row_groups_per_window"])
    payload = sum(row["byte_range_half_open"][1] - row["byte_range_half_open"][0] for row in planned)
    if payload + view.metadata_bytes != choice["projected_bytes"]:
        raise IntakeError("Sorted byte plan disagrees with the locked projection")
    row["attempts"] = attempts

    paths = {slot: client.asset(assets[slot]) for slot in IDENTITY_SIDECARS}
    m0._join_units(qualified, [item["uuids"] for item in src.csv_rows(paths["uuids"])],
                   np.load(paths["cluster_channels"], allow_pickle=False),
                   np.load(paths["ccf"], allow_pickle=False),
                   np.load(paths["raw_ind"], allow_pickle=False))

    choice["planned_ranges"] = planned
    row.update(qualified_units={region: sorted({member.cluster for member in members})
                                for region, members in qualified.items()},
               asset=asdict(assets["passing"]),
               footer={"sha256": view.footer_sha256, "upper_bytes": view.upper_bytes,
                       "metadata_bytes": view.metadata_bytes},
               selected=choice, disposition="eligible")
    return True


def _budget_depleted(client: src.PublicSources) -> bool:
    return (client.request_count >= client.budget["max_http_gets"]
            or client.bytes_received >= client.budget["max_total_bytes"])


def _failure(exc: Exception) -> str:
    if "budget" in str(exc).lower():
        return f"budget_exhausted: {exc}"
    if isinstance(exc, OSError):
        return f"io: {exc}"
    return f"intake: {exc}"


def screen(config: dict, base: dict, candidates: list[tuple[dict, dict]],
           client: src.PublicSources) -> list[dict]:
    """Screen candidates in listed order and return only the attempted rows."""
    from pyarrow import ArrowInvalid

    rows, admitted = [], 0
    for release, units in candidates:
        if admitted >= config["enrollment"]["required_targets"] or _budget_depleted(client):
            break
        row = {"subject": release["subject"], "eid": release["eid"], "pid": release["pid"],
               "lab": release["lab"], "probe_name": release["probe_name"], "rank": release["rank"],
               "disposition": "attempted", "selected": None, "attempts": []}
        try:
            passed = _admit(row, release, units, config, base, client)
        except (IntakeError, ArrowInvalid, OSError) as exc:
            row["disposition"] = _failure(exc)
            rows.append(row)
            if "budget" in str(exc).lower() or _budget_depleted(client):
                break
            continue
        rows.append(row)
        if passed:
            admitted += 1
        elif _budget_depleted(client):
            break
    return rows
