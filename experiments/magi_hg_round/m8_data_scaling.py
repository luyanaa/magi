"""M8 data scaling phase A: geometry, extended-window spike pull, validation,
binning/features, G-CONS sanity, and timing measurement.

Actions:
  geometry  metadata-only per-animal window geometry -> results/magi_hg/m8_geometry_recon.json
  plan      footer-metadata byte projection for the extended pull (written BEFORE payload fetch)
  pull      sequential extended-window spike pull into a content-addressed cache, clock/AP/Bpod
            and wheel validation, per-window bin counts + F/U features, conservation, G-CONS
  timing    two representative wall-clock measurements for the protocol freeze (GLM I1, PLDS I2)

Phase A only: no model fitting at scale and no scoring beyond the timing measurements.
Never edits frozen M7/M6 code; imports its pure machines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryFile
from urllib.error import URLError
from urllib.parse import quote

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import m0_ibl as m0  # noqa: E402
from experiments.magi_hg_round import m0_ibl_sources as src  # noqa: E402
from experiments.magi_hg_round import m0_ibl_ranges as ranges  # noqa: E402
from experiments.magi_hg_round import m1_ibl_temporal as temporal  # noqa: E402
from experiments.magi_hg_round import m2_ibl_loao_v2 as v2  # noqa: E402
from experiments.magi_hg_round import m2_ibl_v3_replay as replay  # noqa: E402
from experiments.magi_hg_round import m2_ibl_v3_screen as v3screen  # noqa: E402
from experiments.magi_hg_round import m6_count_lds_v3 as v3  # noqa: E402
from experiments.magi_hg_round import m6_plds  # noqa: E402
from experiments.magi_hg_round import m7_input_driven as m70  # noqa: E402
from experiments.magi_hg_round.m0_ibl_sources import IntakeError  # noqa: E402

COHORT = ["CSH_ZAD_025", "PL050", "KS043", "UCLA048", "DY_016", "PL033", "DY_009"]
T_GRID = [110, 220, 440, 880, 1760]
EVAL_S = 180.0
GAP_S = 60.0
DT = 0.05
BIN_MS = 50
MARGIN_S = 10.0
MAX_PULL_BYTES = 4 * 1024 ** 3
WHEEL_MAX_GAP_S = float(m70.WHEEL_MAX_GAP_S)
NESTED_SEED = 888001
N_GRID = [8, 16, 32]

CACHE = Path.home() / "Library/Caches/magi-hg/ibl-m8-v1"
M7_CACHE = Path.home() / "Library/Caches/magi-hg/ibl-m7-v1"
GEO_OUT = ROOT / "results/magi_hg/m8_geometry_recon.json"
TIMING_OUT = ROOT / "results/magi_hg/m8_timing.json"
ART = ROOT / "artifacts/magi_hg/m8"
M7_ART = ROOT / "artifacts/magi_hg/m7_v1"
M7_CUSTODIAN = ROOT / "results/magi_hg/m7_v1_custodian.json"
M0_PROTOCOL = ROOT / "results/magi_hg/m0_ibl_v1_protocol.json"
M7_PROTOCOL = ROOT / "results/magi_hg/m7_v1_protocol.json"
M7_1_PROTOCOL = ROOT / "results/magi_hg/m7_1_protocol.json"
COVERAGE_RECON = ROOT / "results/magi_hg/m8_coverage_recon.json"
DESIGN_DOC = ROOT / "docs/MAGI_HG_M8_DATA_SCALING_DESIGN.zh-CN.md"
MANIFEST_OUT = ART / "manifest.json"
PULL_PLAN_OUT = ART / "pull_plan.json"


# ------------------------------------------------------------------ small utilities

def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(cond, msg):
    if not cond:
        raise IntakeError(msg)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def save_npz_atomic(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def _jf(x) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


def _nested_order(unit_ids: list[int]) -> list[int]:
    order = np.random.default_rng(NESTED_SEED).permutation(len(unit_ids))
    return [int(unit_ids[i]) for i in order]


def _unit_table(pin: dict) -> tuple[list[int], dict]:
    regions = pin["qualified_units"]
    unit_ids = sorted({int(c) for members in regions.values() for c in members})
    return unit_ids, {region: [int(c) for c in members] for region, members in regions.items()}


# ------------------------------------------------------------------ sidecar cache

def ensure_sidecars() -> None:
    """Copy verified M7-cached sidecars into the M8 cache (content verified by SHA/size)."""
    pins = m70.load_pins()
    for subject in COHORT:
        pin = pins[subject]
        for slot, spin in pin["sidecars"].items():
            dst = m70.cache_path(CACHE, spin["url"])
            if not dst.is_file():
                source = m70.open_sidecar(M7_CACHE, spin)
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".tmp")
                shutil.copyfile(source, tmp)
                os.replace(tmp, dst)
            m70.open_sidecar(CACHE, spin)


def sidecar(subject: str, slot: str) -> Path:
    pins = m70.load_pins()
    return m70.open_sidecar(CACHE, pins[subject]["sidecars"][slot])


# ------------------------------------------------------------------ geometry

def _window_record(start: float, end: float, a: np.ndarray, b: np.ndarray,
                   wt: np.ndarray, knots: np.ndarray, anchors: list[float]) -> dict:
    span = float(end - start)
    require(span > 0, "window span must be positive")
    contained = int(np.count_nonzero((a >= start) & (b <= end)))
    onset_in = int(np.count_nonzero((a >= start) & (a < end)))
    overlapping = int(np.count_nonzero((a < end) & (b > start)))
    gap = m70.wheel_max_gap(wt, start, end)
    wheel_cov = bool(wt[0] < start and end <= wt[-1])
    sync_cov = bool(knots[0, 1] <= start and end <= knots[-1, 1])
    anchor_cov = bool(anchors[0] <= start and end <= anchors[-1])
    task_span = bool(a.min() <= start and end <= b.max())
    causes = [name for name, ok in (
        ("wheel_coverage", wheel_cov), ("sync_knots", sync_cov),
        ("ap_anchor_span", anchor_cov), ("task_span", task_span)) if not ok]
    return {
        "window_s_half_open": [float(start), float(end)],
        "span_s": span,
        "n_bins": int(round(span / DT)),
        "complete_trials_contained": contained,
        "complete_trials_onset_in": onset_in,
        "complete_trials_overlapping": overlapping,
        "trial_density_per_min": float(contained / (span / 60.0)),
        "wheel_max_gap_s": round(float(gap), 6),
        "wheel_coverage_pass": wheel_cov,
        "sync_knots_cover_pass": sync_cov,
        "ap_anchors_cover_pass": anchor_cov,
        "task_span_pass": task_span,
        "geometry_feasible": bool(not causes),
        "geometry_fail_causes": causes,
    }


def action_geometry() -> dict:
    ensure_sidecars()
    pins = m70.load_pins()
    m7_cust = read_json(M7_CUSTODIAN)
    m7_t0 = {a["subject"]: float(a["t0"]) for a in m7_cust["animals"] if a.get("custodian_pass")}
    cov_rows = {r["subject"]: r for r in read_json(COVERAGE_RECON)["rows"]}
    animals = {}
    summary = []
    for subject in COHORT:
        pin = pins[subject]
        tr = m70.read_trials(sidecar(subject, "trial"))
        valid = m70.complete_mask(tr)
        v_idx = np.flatnonzero(valid)
        a = tr["intervals_0"][valid]
        b = tr["intervals_1"][valid]
        fb = tr["feedback_times"][valid]
        require(len(a) > 0, f"{subject}: no complete trials")
        require(bool(np.all(np.diff(a) >= 0)), f"{subject}: complete trial starts not ordered")
        last_pos = int(np.argmax(fb))
        last_row = v_idx[last_pos]
        eval_end = float(fb[last_pos])
        eval_start = eval_end - EVAL_S
        fit_end = eval_start - GAP_S
        knots = np.load(sidecar(subject, "sync"), allow_pickle=False)
        wt = np.load(sidecar(subject, "wheel_t"), allow_pickle=False)
        wx = np.load(sidecar(subject, "wheel_x"), allow_pickle=False)
        require(np.all(np.diff(wt) >= 0) and wt.shape == wx.shape and np.isfinite(wx).all(),
                f"{subject}: malformed wheel sidecar")
        anchors = [float(x) for x in pin["ap_anchor_span_s"]]
        unit_ids, unit_regions = _unit_table(pin)
        eval_rec = _window_record(eval_start, eval_end, a, b, wt, knots, anchors)
        fit_windows = {}
        for T in T_GRID:
            fs = fit_end - float(T)
            rec = _window_record(fs, fit_end, a, b, wt, knots, anchors)
            rec["T_s"] = int(T)
            fit_windows[str(T)] = rec
        feasible_Ts = [T for T in T_GRID if fit_windows[str(T)]["geometry_feasible"]]
        max_feasible = max(feasible_Ts) if feasible_Ts else None
        cov_start = fit_end - float(max(T_GRID)) - MARGIN_S
        cov_end = eval_end
        cov_gap = m70.wheel_max_gap(wt, cov_start, cov_end)
        m7_window = [m7_t0[subject], m7_t0[subject] + EVAL_S] if subject in m7_t0 else None
        min_start = min(w["window_s_half_open"][0] for w in fit_windows.values()) if fit_windows else None
        animals[subject] = {
            "subject": subject,
            "eid": pin["eid"],
            "pid": pin["pid"],
            "lab": pin["lab"],
            "probe_name": pin["probe_name"],
            "n_units": len(unit_ids),
            "unit_ids": unit_ids,
            "unit_regions": unit_regions,
            "asset": pin["asset"],
            "footer_pin": pin["footer"],
            "sidecar_slots": sorted(pin["sidecars"]),
            "trials": {
                "n_trials_total": int(len(valid)),
                "n_complete": int(valid.sum()),
                "first_complete_onset_s": float(a.min()),
                "last_complete_feedback_s": eval_end,
                "max_complete_interval_end_s": float(b.max()),
                "last_complete_trial": {
                    "intervals_0": _jf(tr["intervals_0"][last_row]),
                    "intervals_1": _jf(tr["intervals_1"][last_row]),
                    "stimOn_times": _jf(tr["stimOn_times"][last_row]),
                    "feedback_times": _jf(tr["feedback_times"][last_row]),
                    "goCue_times": _jf(tr["goCue_times"][last_row]),
                    "choice": _jf(tr["choice"][last_row]),
                    "contrastLeft": _jf(tr["contrastLeft"][last_row]),
                    "contrastRight": _jf(tr["contrastRight"][last_row]),
                },
                "eval_tail_eps_s": 0.0,
                "eval_tail_rule": "eval window ends at max feedback time among complete trials (last complete trial feedback)",
            },
            "sync_knots_span_s": [float(knots[0, 1]), float(knots[-1, 1])],
            "ap_anchor_span_s": anchors,
            "wheel_span_s": [float(wt[0]), float(wt[-1])],
            "behavior_trial_span_s": [float(a.min()), float(b.max())],
            "m8_coverage_recon_t0_s": float(cov_rows[subject]["t0"]) if subject in cov_rows else None,
            "m7_archive_window_s_half_open": m7_window,
            "eval_window": eval_rec,
            "fit_windows": fit_windows,
            "fit_end_anchor_s": fit_end,
            "geometry_feasible_T_list": feasible_Ts,
            "geometry_max_feasible_T_s": max_feasible,
            "longest_window_margin": {
                "T": int(max(T_GRID)),
                "fit_start_s": fit_end - float(max(T_GRID)),
                "margin_above_first_complete_onset_s": float((fit_end - float(max(T_GRID))) - a.min()),
                "margin_above_sync_knots_start_s": float((fit_end - float(max(T_GRID))) - knots[0, 1]),
                "margin_above_ap_anchor_start_s": float((fit_end - float(max(T_GRID))) - anchors[0]),
                "margin_below_eval_start_s": float(eval_start - fit_end),
            },
            "coverage_span_s_half_open": [float(cov_start), float(cov_end)],
            "coverage_span_length_s": float(cov_end - cov_start),
            "coverage_span_wheel_max_gap_s": round(float(cov_gap), 6),
            "coverage_span_wheel_coverage_pass": bool(wt[0] < cov_start and cov_end <= wt[-1]),
            "coverage_span_sync_cover_pass": bool(knots[0, 1] <= cov_start and cov_end <= knots[-1, 1]),
            "coverage_span_ap_anchors_cover_pass": bool(anchors[0] <= cov_start and cov_end <= anchors[-1]),
        }
        summary.append({
            "subject": subject,
            "n_units": len(unit_ids),
            "eval_window_s_half_open": eval_rec["window_s_half_open"],
            "eval_complete_trials": eval_rec["complete_trials_contained"],
            "eval_trial_density_per_min": eval_rec["trial_density_per_min"],
            "eval_wheel_max_gap_s": eval_rec["wheel_max_gap_s"],
            "fit_end_s": fit_end,
            "fit_windows_s_half_open": {str(T): fit_windows[str(T)]["window_s_half_open"] for T in T_GRID},
            "complete_trials_contained": {str(T): fit_windows[str(T)]["complete_trials_contained"] for T in T_GRID},
            "trial_density_per_min": {str(T): fit_windows[str(T)]["trial_density_per_min"] for T in T_GRID},
            "wheel_max_gap_s": {str(T): fit_windows[str(T)]["wheel_max_gap_s"] for T in T_GRID},
            "geometry_feasible_T_list": feasible_Ts,
            "geometry_max_feasible_T_s": max_feasible,
        })
    out = {
        "schema": "magi_hg.m8.geometry_recon.v1",
        "generated_at_utc": now_utc(),
        "phase": "A_data_preparation",
        "scored": False,
        "promotion": "none",
        "design_doc": str(DESIGN_DOC.relative_to(ROOT)),
        "inputs": {
            "m8_coverage_recon_sha256": sha256_file(COVERAGE_RECON),
            "m7_v1_custodian_sha256": sha256_file(M7_CUSTODIAN),
            "m0_ibl_v1_protocol_sha256": sha256_file(M0_PROTOCOL),
            "m7_v1_protocol_sha256": sha256_file(M7_PROTOCOL),
        },
        "parameters": {
            "T_grid_s": list(T_GRID),
            "eval_window_s": EVAL_S,
            "fit_eval_gap_s": GAP_S,
            "dt_s": DT,
            "bin_ms": BIN_MS,
            "pull_margin_s": MARGIN_S,
            "wheel_max_gap_gate_s": WHEEL_MAX_GAP_S,
            "eval_tail_rule": "eval_end = max feedback time among complete trials; eps=0",
            "fit_window_rule": "fit_end = eval_start - 60 s; fit window = [fit_end - T, fit_end)",
            "feasibility_rule": "geometry feasibility requires wheel coverage, sync knot coverage, AP anchor coverage and task trial span coverage; wheel max-gap is re-verified as a G-PULL validation gate",
        },
        "cohort": list(COHORT),
        "animals": animals,
        "summary": summary,
        "cohort_geometry_all_T_feasible": bool(all(s["geometry_max_feasible_T_s"] == max(T_GRID) for s in summary)),
    }
    write_json_atomic(GEO_OUT, out)
    print("geometry:", {s["subject"]: s["geometry_max_feasible_T_s"] for s in summary})
    return out


# ------------------------------------------------------------------ content-addressed range cache

class RangeCache:
    """Content-addressed byte-range cache persisted across M8 runs.

    Payload files are named by the SHA-256 of their bytes.  An index maps
    (url, half-open byte range) to the content SHA and the pinned object ETag,
    so a reopened range can be verified without touching the network.
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self.content = self.root / "content"
        self.content.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "spike_range_index.json"
        self.index = read_json(self.index_path) if self.index_path.is_file() else {}

    @staticmethod
    def key(url: str, start: int, end: int) -> str:
        return f"{url}|{start}-{end}"

    def load(self, url: str, start: int, end: int):
        rec = self.index.get(self.key(url, start, end))
        if not rec:
            return None
        p = self.content / (rec["sha256"] + ".bin")
        if not p.is_file():
            return None
        raw = p.read_bytes()
        if len(raw) != end - start or sha256_bytes(raw) != rec["sha256"]:
            return None
        return rec, raw

    def store(self, url: str, start: int, end: int, raw: bytes, rec: dict) -> None:
        require(len(raw) == end - start, "cached range length mismatch")
        require(sha256_bytes(raw) == rec["sha256"], "cached range content SHA mismatch")
        p = self.content / (rec["sha256"] + ".bin")
        if p.is_file():
            if p.stat().st_size != len(raw) or sha256_bytes(p.read_bytes()) != rec["sha256"]:
                tmp = p.with_name(p.name + ".tmp")
                tmp.write_bytes(raw)
                os.replace(tmp, p)
        else:
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_bytes(raw)
            os.replace(tmp, p)
        entry = {
            "url": url, "start": int(start), "end": int(end), "bytes": int(len(raw)),
            "sha256": rec["sha256"], "listed_etag": rec.get("listed_etag"),
        }
        self.index[self.key(url, start, end)] = entry
        self._save()

    def _save(self) -> None:
        tmp = self.index_path.with_name(self.index_path.name + ".tmp")
        tmp.write_text(json.dumps(self.index, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, self.index_path)


class CachedSpikeProjection(v3screen._ScreenProjection):
    """Metadata-discovering spike projection whose _fetch reuses the content-addressed cache."""

    def __init__(self, client, asset, file, policy, cache: RangeCache):
        self.range_cache = cache
        super().__init__(client, asset, file, policy)

    def _fetch(self, start: int, end: int, *, purpose: str, group: int | None = None):
        size = end - start
        if not (0 <= start < end <= self.asset.size and self.received + size <= self.limit):
            raise IntakeError("Invalid or over-budget sorted object range")
        hit = self.range_cache.load(self.url, start, end)
        if hit is not None:
            rec, raw = hit
            if rec.get("listed_etag") in (None, self.asset.etag) and len(raw) == size:
                self.file.seek(start)
                self.file.write(raw)
                self.received += size
                self.client.ledger.append({
                    "url": self.url, "listed_etag": self.asset.etag, "object_bytes": self.asset.size,
                    "bytes": size, "byte_range_half_open": [start, end], "purpose": purpose,
                    "row_group": group, "sha256": rec["sha256"], "cached": True,
                })
                return
        snapshot = self.received
        last_exc = None
        for attempt in range(3):
            try:
                super()._fetch(start, end, purpose=purpose, group=group)
                last_exc = None
                break
            except (URLError, TimeoutError, OSError) as exc:
                self.received = snapshot
                last_exc = exc
                if attempt < 2:
                    time.sleep(2 ** (attempt + 1))
        if last_exc is not None:
            raise last_exc
        self.file.flush()
        self.file.seek(start)
        raw = self.file.read(size)
        entry = self.client.ledger[-1]
        require(len(raw) == size and sha256_bytes(raw) == entry["sha256"],
                "fetched range failed content verification")
        self.range_cache.store(self.url, start, end, raw, entry)


# ------------------------------------------------------------------ footer projection planning

def _spike_client(subject: str, pin: dict, base: dict, proto: dict, calls: int, size: int):
    prefix = pin["asset"]["key"].rsplit("/alf/", 1)[0] + "/"
    return m70.make_client(CACHE, base, proto, prefix, calls, size)


def _open_cached_view(client, pin: dict, spool, logical: dict, cache: RangeCache):
    asset = src.Asset(**pin["asset"])
    view = CachedSpikeProjection(client, asset, spool, logical, cache)
    require(view.footer_sha256 == pin["footer"]["sha256"], "footer SHA drift from M6 pin")
    require(view.upper_bytes == pin["footer"]["upper_bytes"], "upper_bytes drift from M6 pin")
    require(view.metadata_bytes == pin["footer"]["metadata_bytes"], "metadata_bytes drift from M6 pin")
    return asset, view


def _plan_one(subject: str, pin: dict, cov_window: list[float], base: dict, proto: dict,
              cache: RangeCache) -> dict:
    asset = src.Asset(**pin["asset"])
    logical = {"max_sorted_range_bytes": proto["transport"]["max_sort_logical_object_bytes"],
               "max_footer_bytes": proto["transport"]["max_footer_bytes"]}
    client = _spike_client(subject, pin, base, proto, 40, 32 * 1024 ** 2)
    with TemporaryFile(dir=CACHE) as spool:
        asset2, view = _open_cached_view(client, pin, spool, logical, cache)
        require(asset2 == asset, "asset pin mismatch")
        layout = v2._layout(view.metadata, view.received)
        lo, hi = float(cov_window[0]), float(cov_window[1])
        groups, size = layout.project([[lo, hi]])
        groups = groups[0]
        inside = bool(layout.bounds[0][0] <= lo < hi <= layout.bounds[-1][1])
        require(inside and bool(groups), f"{subject}: coverage span outside sorted spike support or empty row groups")
        planned = [{"row_group": int(g), "purpose": field,
                    "byte_range_half_open": [int(x) for x in view.groups[g][field]]}
                   for g in sorted(groups) for field in temporal.SORT_FIELDS]
        payload = sum(row["byte_range_half_open"][1] - row["byte_range_half_open"][0] for row in planned)
        projected = int(view.received + payload)
        require(size is not None and projected == int(size), f"{subject}: projection size disagrees with layout.project")
        selected = {"planned_ranges": planned, "projected_bytes": projected,
                    "row_groups": sorted(int(g) for g in groups)}
        footer_pin = {"sha256": pin["footer"]["sha256"], "upper_bytes": pin["footer"]["upper_bytes"],
                      "metadata_bytes": pin["footer"]["metadata_bytes"]}
        transport_pin = {"max_footer_bytes": proto["transport"]["max_footer_bytes"]}
        expected = replay._check_ranges(view, footer_pin, [selected["row_groups"]], selected,
                                        transport_pin, asset)
        require(expected == planned, f"{subject}: planned ranges differ from _check_ranges projection")
        bounds = [[float(a), float(b)] for a, b in layout.bounds]
        return {
            "subject": subject,
            "asset_key": pin["asset"]["key"],
            "asset_etag": pin["asset"]["etag"],
            "asset_size": int(pin["asset"]["size"]),
            "footer_sha256": view.footer_sha256,
            "footer_upper_bytes": int(view.upper_bytes),
            "metadata_bytes": int(view.metadata_bytes),
            "n_row_groups": int(view.metadata.num_row_groups),
            "row_group_time_bounds_s": bounds,
            "coverage_window_s_half_open": [lo, hi],
            "row_groups": sorted(int(g) for g in groups),
            "planned_ranges": planned,
            "payload_bytes": int(payload),
            "projected_bytes": int(projected),
            "transport_metadata": {"GETs": int(client.request_count), "bytes": int(client.bytes_received)},
        }


def action_plan() -> dict:
    ensure_sidecars()
    geo = read_json(GEO_OUT)
    pins = m70.load_pins()
    base = read_json(M0_PROTOCOL)
    proto = read_json(M7_PROTOCOL)
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = RangeCache(CACHE)
    plan_animals = {}
    for subject in COHORT:
        plan_animals[subject] = _plan_one(subject, pins[subject],
                                          geo["animals"][subject]["coverage_span_s_half_open"],
                                          base, proto, cache)
    total_payload = sum(r["payload_bytes"] for r in plan_animals.values())
    total_meta = sum(r["metadata_bytes"] for r in plan_animals.values())
    total_projected = sum(r["projected_bytes"] for r in plan_animals.values())
    gate_pass = bool(total_projected <= MAX_PULL_BYTES)
    plan = {
        "schema": "magi_hg.m8.pull_plan.v1",
        "generated_at_utc": now_utc(),
        "written_before_payload_fetch": True,
        "note": "byte projection computed from the pinned Parquet footer metadata only; written before any spike payload range is fetched",
        "coverage_rule": f"row groups covering [max_fit_start - {MARGIN_S}s, eval_end]",
        "byte_gate": int(MAX_PULL_BYTES),
        "byte_gate_pass": gate_pass,
        "totals": {
            "payload_bytes": int(total_payload),
            "metadata_bytes": int(total_meta),
            "projected_bytes": int(total_projected),
            "projected_gib": float(total_projected / (1024 ** 3)),
        },
        "animals": plan_animals,
    }
    require(gate_pass, f"projected pull bytes {total_projected} exceed the 4 GiB gate")
    geo["projection_plan"] = plan
    write_json_atomic(GEO_OUT, geo)
    write_json_atomic(PULL_PLAN_OUT, plan)
    print(f"plan: projected {total_projected} bytes ({total_projected/1024**2:.1f} MiB) payload={total_payload} meta={total_meta} gate_pass={gate_pass}")
    return plan


# ------------------------------------------------------------------ pull + validate + build

def _fetch_expected(view, client, expected: list[dict], asset: src.Asset) -> dict:
    begin = len(client.ledger)
    t0 = time.monotonic()
    for row in expected:
        view._fetch(*row["byte_range_half_open"], purpose=row["purpose"], group=row["row_group"])
    elapsed = time.monotonic() - t0
    received = client.ledger[begin:]
    require(len(received) == len(expected), "payload transport did not fetch exactly the selected ranges")
    url = client.bucket + quote(asset.key, safe="/")
    for got, want in zip(received, expected, strict=True):
        require(got["url"] == url and got["listed_etag"] == asset.etag
                and got["purpose"] == want["purpose"] and got["row_group"] == want["row_group"]
                and got["byte_range_half_open"] == want["byte_range_half_open"],
                "payload transport diverged from the selected exact ranges")
    return {
        "network_ranges": int(sum(1 for r in received if not r.get("cached"))),
        "cached_ranges": int(sum(1 for r in received if r.get("cached"))),
        "network_bytes": int(sum(r["bytes"] for r in received if not r.get("cached"))),
        "cached_bytes": int(sum(r["bytes"] for r in received if r.get("cached"))),
        "fetch_wall_s": float(elapsed),
        "ledger": [{"row_group": r["row_group"], "purpose": r["purpose"],
                    "byte_range_half_open": r["byte_range_half_open"], "bytes": r["bytes"],
                    "sha256": r["sha256"], "cached": bool(r.get("cached", False))} for r in received],
    }


def _slice_sorted(times, samples, clusters, start: float, end: float):
    lo, hi = np.searchsorted(times, (start, end), side="left")
    return times[lo:hi], samples[lo:hi], clusters[lo:hi]


def _clip_events_from_chunks(chunks, start, end):
    return temporal._clip_events(chunks, start, end)


def _validate_window(subject: str, name: str, start: float, end: float, cov_times, cov_samples,
                     cov_clusters, fs: float, knots: np.ndarray, anchors: list[float],
                     gate: dict, wt: np.ndarray, tr: dict, valid: np.ndarray, a: np.ndarray,
                     b: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    tw, sw, cw = _slice_sorted(cov_times, cov_samples, cov_clusters, start, end)
    require(len(tw) >= 2, f"{subject}/{name}: no spikes inside the window")
    require(bool(np.all(np.diff(tw) >= 0)), f"{subject}/{name}: clipped times not ordered")
    ap = m0._ap_alignment(tw, sw, fs, knots, gate)
    sync_cov = bool(knots[0, 1] <= start and end <= knots[-1, 1])
    anchor_cov = bool(anchors[0] <= start and end <= anchors[-1])
    wheel_cov = bool(wt[0] < start and end <= wt[-1])
    gap = m70.wheel_max_gap(wt, start, end)
    contained = int(np.count_nonzero((a >= start) & (b <= end)))
    onset_in = int(np.count_nonzero((a >= start) & (a < end)))
    ap_pass_complete = bool(ap["ap_pass"] and ap["ap_checks"] == gate["ap_map_checks"])
    wheel_gap_pass = bool(gap <= WHEEL_MAX_GAP_S)
    gate_pass = bool(ap_pass_complete and sync_cov and anchor_cov and wheel_cov and wheel_gap_pass)
    causes = []
    if not ap["ap_pass"]:
        causes.append("ap_alignment_fail")
    if ap["ap_checks"] != gate["ap_map_checks"]:
        causes.append("ap_checks_incomplete")
    if not sync_cov:
        causes.append("sync_knots_coverage")
    if not anchor_cov:
        causes.append("ap_anchor_coverage")
    if not wheel_cov:
        causes.append("wheel_coverage")
    if not wheel_gap_pass:
        causes.append("wheel_max_gap")
    rec = {
        "window_name": name,
        "window_s_half_open": [float(start), float(end)],
        "span_s": float(end - start),
        "n_bins": int(round((end - start) / DT)),
        "n_events": int(len(tw)),
        "ap_gate": {
            "ap_pass": bool(ap["ap_pass"]), "ap_checks": int(ap["ap_checks"]),
            "ap_checks_required": int(gate["ap_map_checks"]),
            "ap_p99_s": float(ap["ap_p99_s"]), "ap_max_s": float(ap["ap_max_s"]),
            "ap_knots": int(ap["ap_knots"]), "ap_sample_rate_hz": float(ap["ap_sample_rate_hz"]),
            "ap_pass_complete": ap_pass_complete,
        },
        "sync_knots_cover_pass": sync_cov,
        "ap_anchors_cover_pass": anchor_cov,
        "wheel_coverage_pass": wheel_cov,
        "wheel_max_gap_s": round(float(gap), 6),
        "wheel_max_gap_gate_s": WHEEL_MAX_GAP_S,
        "wheel_max_gap_pass": wheel_gap_pass,
        "complete_trials_contained": contained,
        "complete_trials_onset_in": onset_in,
        "trial_density_per_min": float(contained / ((end - start) / 60.0)),
        "gate_pass": gate_pass,
        "gate_fail_causes": causes,
    }
    return rec, tw, cw


def _counts_and_conservation(times: np.ndarray, clusters: np.ndarray, start: float, end: float,
                             unit_ids: list[int], name: str, subject: str) -> tuple[np.ndarray, dict]:
    rel_t = times - start
    require(rel_t.size == 0 or bool(rel_t[0] >= 0.0 and rel_t[-1] < (end - start)),
            f"{subject}/{name}: clipped events outside window")
    span = float(end - start)
    counts = v3.bin_counts(rel_t, clusters, unit_ids, [0.0, span], BIN_MS)
    n_bins = int(round(span / DT))
    require(counts.shape == (n_bins, len(unit_ids)), f"{subject}/{name}: count shape wrong")
    per_unit_events = [int(np.count_nonzero(clusters == u)) for u in unit_ids]
    per_unit_sums = [int(counts[:, j].sum()) for j in range(len(unit_ids))]
    require(per_unit_events == per_unit_sums, f"{subject}/{name}: per-unit conservation failure")
    require(int(counts.sum()) == int(np.isin(clusters, unit_ids).sum()),
            f"{subject}/{name}: total unit count conservation failure")
    matched = np.isin(clusters, unit_ids)
    evidence = {
        "events_in_window": int(len(times)),
        "events_matching_unit_table": int(matched.sum()),
        "events_outside_unit_table": int(len(times) - matched.sum()),
        "count_sum": int(counts.sum()),
        "per_unit_events": per_unit_events,
        "per_unit_count_sums": per_unit_sums,
        "per_unit_conservation_exact": True,
        "count_dtype": str(counts.dtype),
        "count_shape": [int(counts.shape[0]), int(counts.shape[1])],
    }
    return counts, evidence


def _gcons_check(subject: str, unit_ids: list[int], windows: dict[str, tuple[float, float, np.ndarray]],
                 m7_animal: dict) -> dict:
    t0 = float(m7_animal["t0"])
    m7_end = t0 + EVAL_S
    m7_units = [int(x) for x in m7_animal["unit_ids"]]
    fit_p = M7_ART / f"{subject}_fit_counts.npy"
    eval_p = M7_ART / f"{subject}_eval_counts.npy"
    m7_counts = np.vstack([np.load(fit_p), np.load(eval_p)])
    require(m7_counts.shape[0] == int(round(EVAL_S / DT)), "M7 archived counts do not span 180 s")
    unit_match = (m7_units == unit_ids)
    if not unit_match and set(m7_units) == set(unit_ids):
        m7_counts = m7_counts[:, [m7_units.index(u) for u in unit_ids]]
    results = {}
    any_overlap = False
    for name, (start, end, counts) in windows.items():
        lo = max(float(start), t0)
        hi = min(float(end), m7_end)
        overlap_s = max(0.0, hi - lo)
        if overlap_s <= 0.0:
            results[name] = {
                "status": "skipped_no_overlap",
                "m7_window_s_half_open": [t0, m7_end],
                "window_s_half_open": [float(start), float(end)],
                "overlap_s": 0.0,
                "separation_s": float(float(start) - m7_end) if float(start) >= m7_end else float(t0 - float(end)),
            }
            continue
        any_overlap = True
        align = (float(start) - t0) / DT
        if abs(align - round(align)) > 1e-6:
            results[name] = {
                "status": "skipped_bin_grid_unaligned",
                "overlap_s": float(overlap_s),
                "bin_offset_float": float(align),
            }
            continue
        k0 = int(round((lo - float(start)) / DT))
        k1 = int(round((hi - float(start)) / DT))
        j0 = int(round((lo - t0) / DT))
        j1 = int(round((hi - t0) / DT))
        if not unit_match and set(m7_units) != set(unit_ids):
            results[name] = {"status": "failed_unit_table_mismatch", "overlap_s": float(overlap_s)}
            continue
        eq = bool(np.array_equal(counts[k0:k1], m7_counts[j0:j1]))
        results[name] = {
            "status": "pass" if eq else "fail",
            "overlap_s": float(overlap_s),
            "n_bins_compared": int(k1 - k0),
            "unit_table_match": bool(unit_match),
            "bitwise_equal": eq,
        }
    overlaps = [k for k, v in results.items() if v["status"] not in ("skipped_no_overlap",)]
    status = "no_overlap_all_windows" if not any_overlap else ("overlap_checked" if all(
        v["status"] != "fail" for v in results.values()) else "fail")
    return {
        "subject": subject,
        "m7_window_s_half_open": [t0, m7_end],
        "m7_unit_ids_match": bool(unit_match),
        "m7_unit_ids_mismatch_columns_remapped": bool(not unit_match and set(m7_units) == set(unit_ids)),
        "windows": results,
        "overlap_windows": overlaps,
        "status": status,
    }


def _atomic_artifacts_for_animal(subject: str, unit_ids: list[int], valid: np.ndarray, tr: dict,
                                 ev, stim_c, c_sorted, wheel_t, wheel_x, counts_by_T: dict,
                                 eval_counts: np.ndarray, windows_meta: dict, validation: dict,
                                 conservation_by_name: dict, pull_info: dict, gcons: dict) -> dict:
    artifacts = {}

    def record(name: str, kind: str, path: Path, obj_desc: dict):
        artifacts[name] = {
            "path": str(path.relative_to(ROOT)),
            "kind": kind,
            "sha256": sha256_file(path),
            **obj_desc,
        }

    edges_eval = windows_meta["eval"]["window_s_half_open"][0] + np.arange(eval_counts.shape[0]) * DT
    F_eval, U_eval = m70.build_features(wheel_t, wheel_x, ev, stim_c, c_sorted, edges_eval)
    require(bool(np.all(np.isfinite(F_eval)) and np.all(np.isfinite(U_eval))), f"{subject}: non-finite eval features")
    meta = m70.rollout_metadata(ev, stim_c, c_sorted, wheel_t, wheel_x, edges_eval)
    meta_blob = json.dumps(meta, sort_keys=True).encode()
    eval_counts_path = ART / f"{subject}_eval_counts.npy"
    save_npy_atomic(eval_counts_path, eval_counts.astype(np.int32, copy=False))
    record("eval_counts", "npy", eval_counts_path,
           {"shape": list(eval_counts.shape), "dtype": "int32", "sum": int(eval_counts.sum())})
    eval_inputs_path = ART / f"{subject}_eval_inputs.npz"
    save_npz_atomic(eval_inputs_path, F=F_eval, U=U_eval,
                    channels=np.array(m70.F_CHANNELS), u_channels=np.array(m70.U_CHANNELS),
                    rollout=np.frombuffer(meta_blob, dtype=np.uint8))
    record("eval_inputs", "npz", eval_inputs_path,
           {"F_shape": list(F_eval.shape), "U_shape": list(U_eval.shape),
            "channels": list(m70.F_CHANNELS), "u_channels": list(m70.U_CHANNELS),
            "rollout_sha256": sha256_bytes(meta_blob)})
    for T in T_GRID:
        key = f"fit_T{T}"
        if key not in counts_by_T:
            continue
        counts = counts_by_T[key]
        w = windows_meta[key]
        start = w["window_s_half_open"][0]
        edges = start + np.arange(counts.shape[0]) * DT
        F, U = m70.build_features(wheel_t, wheel_x, ev, stim_c, c_sorted, edges)
        require(bool(np.all(np.isfinite(F)) and np.all(np.isfinite(U))), f"{subject}/T{T}: non-finite fit features")
        cp = ART / f"{subject}_fit_counts_T{T}.npy"
        save_npy_atomic(cp, counts.astype(np.int32, copy=False))
        record(f"fit_counts_T{T}", "npy", cp,
               {"shape": list(counts.shape), "dtype": "int32", "sum": int(counts.sum()),
                "window_s_half_open": w["window_s_half_open"], "T_s": int(T)})
        ip = ART / f"{subject}_fit_inputs_T{T}.npz"
        save_npz_atomic(ip, F=F, U=U,
                        channels=np.array(m70.F_CHANNELS), u_channels=np.array(m70.U_CHANNELS))
        record(f"fit_inputs_T{T}", "npz", ip,
               {"F_shape": list(F.shape), "U_shape": list(U.shape),
                "channels": list(m70.F_CHANNELS), "u_channels": list(m70.U_CHANNELS),
                "window_s_half_open": w["window_s_half_open"], "T_s": int(T)})
    return artifacts


def action_pull() -> dict:
    ensure_sidecars()
    geo = read_json(GEO_OUT)
    plan = geo.get("projection_plan") or read_json(PULL_PLAN_OUT)
    require(plan.get("byte_gate_pass"), "projection byte gate did not pass")
    require(plan.get("written_before_payload_fetch") is True, "pull plan was not written before fetch")
    pins = m70.load_pins()
    base = read_json(M0_PROTOCOL)
    proto = read_json(M7_PROTOCOL)
    gate = base["clock_gate"]
    m7_cust = read_json(M7_CUSTODIAN)
    m7_by_subject = {a["subject"]: a for a in m7_cust["animals"] if a.get("custodian_pass")}
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = RangeCache(CACHE)
    logical = {"max_sorted_range_bytes": proto["transport"]["max_sort_logical_object_bytes"],
               "max_footer_bytes": proto["transport"]["max_footer_bytes"]}
    footer_transport_pin = {"max_footer_bytes": proto["transport"]["max_footer_bytes"]}
    manifest = {
        "schema": "magi_hg.m8.pull_manifest.v1",
        "generated_at_utc": now_utc(),
        "phase": "A_data_preparation",
        "scored": False,
        "promotion": "none",
        "design_doc": str(DESIGN_DOC.relative_to(ROOT)),
        "parameters": {
            "T_grid_s": list(T_GRID), "dt_s": DT, "bin_ms": BIN_MS,
            "eval_window_s": EVAL_S, "fit_eval_gap_s": GAP_S, "pull_margin_s": MARGIN_S,
            "wheel_max_gap_gate_s": WHEEL_MAX_GAP_S,
            "nested_unit_permutation_seed": NESTED_SEED,
            "nested_unit_rule": "deterministic permutation of sorted custodian unit ids with seed 888001; nested subsets are prefixes of that order",
        },
        "clock_gate": gate,
        "geometry_recon_sha256": sha256_file(GEO_OUT),
        "pull_plan_sha256": sha256_file(PULL_PLAN_OUT),
        "animals": {},
    }
    for subject in COHORT:
        t_animal = time.monotonic()
        pin = pins[subject]
        g = geo["animals"][subject]
        p = plan["animals"][subject]
        unit_ids, unit_regions = _unit_table(pin)
        asset = src.Asset(**pin["asset"])
        cov_lo, cov_hi = g["coverage_span_s_half_open"]
        projected = int(p["projected_bytes"])
        client = _spike_client(subject, pin, base, proto, 400,
                               max(projected + 256 * 1024 ** 2, 512 * 1024 ** 2))
        with TemporaryFile(dir=CACHE) as spool:
            asset2, view = _open_cached_view(client, pin, spool, logical, cache)
            footer_pin = {"sha256": pin["footer"]["sha256"], "upper_bytes": pin["footer"]["upper_bytes"],
                          "metadata_bytes": pin["footer"]["metadata_bytes"]}
            selected = {"planned_ranges": p["planned_ranges"], "projected_bytes": projected,
                        "row_groups": p["row_groups"]}
            expected = replay._check_ranges(view, footer_pin, [p["row_groups"]], selected,
                                            footer_transport_pin, asset)
            require(expected == p["planned_ranges"], f"{subject}: pull plan ranges drifted from locked plan")
            transport = _fetch_expected(view, client, expected, asset)
            loaded = replay._load_events(view, [p["row_groups"]])
        chunks = [loaded[gidx] for gidx in sorted(p["row_groups"])]
        times, samples, clusters = _clip_events_from_chunks(chunks, cov_lo, cov_hi)
        require(len(times) >= 2 and bool(np.all(np.diff(times) >= 0)), f"{subject}: extended events invalid")
        require(bool(np.all(np.diff(samples) >= 0)), f"{subject}: extended samples not ordered")
        # sidecars / clocks
        ap_meta_txt = sidecar(subject, "ap_meta").read_text(encoding="utf-8")
        fs = m0._sample_rate(ap_meta_txt)
        knots = np.load(sidecar(subject, "sync"), allow_pickle=False)
        tr = m70.read_trials(sidecar(subject, "trial"))
        valid = m70.complete_mask(tr)
        a = tr["intervals_0"][valid]
        b = tr["intervals_1"][valid]
        bpod_arr = np.load(sidecar(subject, "bpod"), allow_pickle=False)
        bpod = m0._bpod_alignment(tr["intervals_0"], bpod_arr, gate)
        m6b = pin.get("bpod") or {}
        bpod_bitwise = bool(m6b) and all(
            abs(float(bpod.get(k, np.nan)) - float(m6b.get(k, np.inf))) < 1e-12
            for k in ("bpod_rate", "bpod_p95_s")) and bool(bpod["bpod_pass"]) == bool(m6b.get("bpod_pass"))
        require(bool(bpod["bpod_pass"]), f"{subject}: Bpod gate failed on extended recheck")
        require(bpod_bitwise, f"{subject}: Bpod receipt drifted from the carried-forward M6 receipt")
        wheel_t = np.load(sidecar(subject, "wheel_t"), allow_pickle=False)
        wheel_x = np.load(sidecar(subject, "wheel_x"), allow_pickle=False)
        require(np.all(np.diff(wheel_t) >= 0) and wheel_t.shape == wheel_x.shape and np.isfinite(wheel_x).all(),
                f"{subject}: wheel sidecar malformed")
        anchors = [float(x) for x in pin["ap_anchor_span_s"]]
        # extended span clock/AP gate
        require(bool(knots[0, 1] <= cov_lo and cov_hi <= knots[-1, 1]), f"{subject}: sync knots do not cover extended span")
        require(bool(anchors[0] <= cov_lo and cov_hi <= anchors[-1]), f"{subject}: AP anchors do not cover extended span")
        ap_ext = m0._ap_alignment(times, samples, fs, knots, gate)
        ap_ext_pass = bool(ap_ext["ap_pass"] and ap_ext["ap_checks"] == gate["ap_map_checks"])
        cov_gap = m70.wheel_max_gap(wheel_t, cov_lo, cov_hi)
        cov_wheel_cover = bool(wheel_t[0] < cov_lo and cov_hi <= wheel_t[-1])
        require(ap_ext_pass, f"{subject}: extended-span AP gate failed")
        require(cov_wheel_cover, f"{subject}: extended-span wheel coverage failed")
        # windows
        windows_meta = {}
        counts_by_T = {}
        conservation = {}
        eval_range = g["eval_window"]["window_s_half_open"]
        fit_end = g["fit_end_anchor_s"]
        # eval window first (shared)
        eval_rec, ev_t, ev_c = _validate_window(
            subject, "eval", eval_range[0], eval_range[1], times, samples, clusters,
            fs, knots, anchors, gate, wheel_t, tr, valid, a, b)
        eval_rec["complete_trials_contained"] = g["eval_window"]["complete_trials_contained"]
        eval_rec["complete_trials_onset_in"] = g["eval_window"]["complete_trials_onset_in"]
        eval_rec["trial_density_per_min"] = g["eval_window"]["trial_density_per_min"]
        windows_meta["eval"] = eval_rec
        eval_counts, ev_cons = _counts_and_conservation(ev_t, ev_c, eval_range[0], eval_range[1],
                                                         unit_ids, "eval", subject)
        conservation["eval"] = ev_cons
        # fit windows for every T (artifacts built for all T; gates recorded per window)
        window_counts_for_gcons = {"eval": (eval_range[0], eval_range[1], eval_counts)}
        for T in T_GRID:
            key = f"fit_T{T}"
            win = g["fit_windows"][str(T)]["window_s_half_open"]
            rec, wt_, wc_ = _validate_window(
                subject, key, win[0], win[1], times, samples, clusters,
                fs, knots, anchors, gate, wheel_t, tr, valid, a, b)
            # preserve exact geometry trial counts from recon (same definitions)
            rec["complete_trials_contained"] = g["fit_windows"][str(T)]["complete_trials_contained"]
            rec["complete_trials_onset_in"] = g["fit_windows"][str(T)]["complete_trials_onset_in"]
            rec["trial_density_per_min"] = g["fit_windows"][str(T)]["trial_density_per_min"]
            windows_meta[key] = rec
            cT, consT = _counts_and_conservation(wt_, wc_, win[0], win[1],
                                                  unit_ids, key, subject)
            counts_by_T[key] = cT
            conservation[key] = consT
            window_counts_for_gcons[key] = (win[0], win[1], cT)
        # features / events (from full-session trial sidecar, causal construction)
        ev, stim_c, c_sorted = m70.trial_event_streams(tr, valid)
        # per-T validation gate + degradation
        fit_gate_by_T = {str(T): bool(windows_meta[f"fit_T{T}"]["gate_pass"]) for T in T_GRID}
        valid_Ts = [T for T in T_GRID if fit_gate_by_T[str(T)]]
        max_validated_T = max(valid_Ts) if valid_Ts else None
        eval_gate = bool(windows_meta["eval"]["gate_pass"])
        cause_by_T = {str(T): windows_meta[f"fit_T{T}"]["gate_fail_causes"] for T in T_GRID}
        # G-CONS
        gcons = _gcons_check(subject, unit_ids, window_counts_for_gcons, m7_by_subject[subject])
        # artifacts (atomic; only after full validation/conservation passed)
        artifacts = _atomic_artifacts_for_animal(
            subject, unit_ids, valid, tr, ev, stim_c, c_sorted, wheel_t, wheel_x,
            counts_by_T, eval_counts, windows_meta, None, conservation, transport, gcons)
        nested_order = _nested_order(unit_ids)
        nested_subsets = {str(n): [int(u) for u in nested_order[:n]] for n in N_GRID if n <= len(unit_ids)}
        nested_subsets["all"] = [int(u) for u in unit_ids]
        extended_span = {
            "window_s_half_open": [float(cov_lo), float(cov_hi)],
            "span_s": float(cov_hi - cov_lo),
            "n_events": int(len(times)),
            "ap_gate": {
                "ap_pass": bool(ap_ext["ap_pass"]), "ap_checks": int(ap_ext["ap_checks"]),
                "ap_checks_required": int(gate["ap_map_checks"]),
                "ap_p99_s": float(ap_ext["ap_p99_s"]), "ap_max_s": float(ap_ext["ap_max_s"]),
                "ap_pass_complete": ap_ext_pass,
            },
            "sync_knots_cover_pass": bool(knots[0, 1] <= cov_lo and cov_hi <= knots[-1, 1]),
            "ap_anchors_cover_pass": bool(anchors[0] <= cov_lo and cov_hi <= anchors[-1]),
            "wheel_coverage_pass": cov_wheel_cover,
            "wheel_max_gap_s": round(float(cov_gap), 6),
            "wheel_max_gap_gate_s": WHEEL_MAX_GAP_S,
            "wheel_max_gap_pass": bool(cov_gap <= WHEEL_MAX_GAP_S),
            "bpod": bpod,
            "bpod_bitwise_vs_m6": bool(bpod_bitwise),
            "gate_pass": bool(ap_ext_pass and cov_wheel_cover and bpod["bpod_pass"] and bpod_bitwise),
        }
        manifest["animals"][subject] = {
            "subject": subject,
            "eid": pin["eid"],
            "pid": pin["pid"],
            "lab": pin["lab"],
            "probe_name": pin["probe_name"],
            "n_units": len(unit_ids),
            "unit_ids": unit_ids,
            "unit_regions": unit_regions,
            "nested_unit_order": nested_order,
            "nested_subsets": nested_subsets,
            "geometry": {
                "eval_window_s_half_open": eval_range,
                "fit_windows_s_half_open": {str(T): g["fit_windows"][str(T)]["window_s_half_open"] for T in T_GRID},
                "fit_end_anchor_s": fit_end,
                "coverage_span_s_half_open": [cov_lo, cov_hi],
            },
            "windows": windows_meta,
            "validation": {
                "extended_span": extended_span,
                "fit_gate_pass_by_T": fit_gate_by_T,
                "fit_gate_fail_causes_by_T": cause_by_T,
                "validated_T_list": valid_Ts,
                "degraded_max_T_s": max_validated_T,
                "eval_window_gate_pass": eval_gate,
                "eval_window_gate_fail_causes": windows_meta["eval"]["gate_fail_causes"],
                "bpod_pass": bool(bpod["bpod_pass"]),
                "bpod_bitwise_vs_m6": bool(bpod_bitwise),
                "wheel_max_gap_gate_s": WHEEL_MAX_GAP_S,
                "note": "longer T window superset of shorter T window; a failing gate records a degraded T ceiling for this animal without discarding data",
            },
            "conservation": conservation,
            "gcons": gcons,
            "spike_pull": {
                "footer_sha256": pin["footer"]["sha256"],
                "footer_upper_bytes": int(pin["footer"]["upper_bytes"]),
                "metadata_bytes": int(p["metadata_bytes"]),
                "row_groups": p["row_groups"],
                "planned_ranges": p["planned_ranges"],
                "payload_bytes": int(p["payload_bytes"]),
                "projected_bytes": projected,
                "footer_pin_match": True,
                "projection_checked_by_replay_check_ranges": True,
                "transport": {
                    "network_get_range_requests": transport["network_ranges"],
                    "cached_get_range_hits": transport["cached_ranges"],
                    "network_bytes_received": transport["network_bytes"],
                    "cached_bytes_reused": transport["cached_bytes"],
                    "client_http_gets": int(client.request_count),
                    "client_bytes_received": int(client.bytes_received),
                    "fetch_wall_s": float(transport["fetch_wall_s"]),
                },
                "range_ledger": transport["ledger"],
                "extended_span_events": int(len(times)),
            },
            "artifacts": artifacts,
            "build_wall_s": float(time.monotonic() - t_animal),
        }
        write_json_atomic(MANIFEST_OUT, manifest)
        print(f"pull {subject}: units={len(unit_ids)} validated_T={valid_Ts} eval_gate={eval_gate} "
              f"gcons={gcons['status']} net_bytes={transport['network_bytes']} cached_bytes={transport['cached_bytes']}")
    gcons_status = {s: manifest["animals"][s]["gcons"]["status"] for s in COHORT}
    manifest["gcons_summary"] = {
        "status_by_animal": gcons_status,
        "all_no_overlap": bool(all(v == "no_overlap_all_windows" for v in gcons_status.values())),
        "note": "M7 archive window is anchored at the behavior-area start; M8 windows are anchored at the evaluation-window end (evaluation end - 180 s - 60 s - T). When no window intersects the M7 [t0, t0+180) window the check is skipped and reported as no overlap.",
    }
    manifest["cohort_summary"] = {
        s: {
            "n_units": manifest["animals"][s]["n_units"],
            "degraded_max_T_s": manifest["animals"][s]["validation"]["degraded_max_T_s"],
            "validated_T_list": manifest["animals"][s]["validation"]["validated_T_list"],
            "eval_window_gate_pass": manifest["animals"][s]["validation"]["eval_window_gate_pass"],
            "eval_window_gate_fail_causes": manifest["animals"][s]["validation"]["eval_window_gate_fail_causes"],
            "fit_gate_fail_causes_by_T": manifest["animals"][s]["validation"]["fit_gate_fail_causes_by_T"],
            "gcons_status": manifest["animals"][s]["gcons"]["status"],
        } for s in COHORT
    }
    manifest["generated_at_utc"] = now_utc()
    write_json_atomic(MANIFEST_OUT, manifest)
    print("pull done:", json.dumps(manifest["cohort_summary"], indent=1))
    return manifest


# ------------------------------------------------------------------ timing

def _load_timing_pl050():
    manifest = read_json(MANIFEST_OUT)
    animal = manifest["animals"]["PL050"]
    counts = np.load(ROOT / animal["artifacts"]["fit_counts_T440"]["path"])
    z = np.load(ROOT / animal["artifacts"]["fit_inputs_T440"]["path"])
    F = z["F"]
    unit_ids = animal["unit_ids"]
    order = animal["nested_unit_order"][:32]
    idx = [unit_ids.index(u) for u in order]
    return animal, counts[:, idx], F, order, manifest


def action_timing() -> dict:
    require(MANIFEST_OUT.is_file(), "pull manifest missing; run pull first")
    animal, Y, F, sel_units, manifest = _load_timing_pl050()
    require(Y.shape == (int(round(440 / DT)), 32), f"unexpected timing count shape {Y.shape}")
    require(F.shape == (int(round(440 / DT)), len(m70.F_CHANNELS)), f"unexpected timing feature shape {F.shape}")
    os_info = {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "machine": os.uname().machine,
        "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "wall_clock_note": "single-threaded BLAS/OpenMP environment; wall clock approximates CPU time",
    }
    # (a) GLM I1 T=440 N=32 (PL050), full lambda grid + 5 folds, v1 machine
    t0 = time.perf_counter()
    panel = m70.fit_glm_panel(F, Y.astype(np.float64), sel_units)
    glm_wall = time.perf_counter() - t0
    glm_lambdas = [u["lambda"] for u in panel["units"]]
    # extrapolation: fit_glm_panel cost is ~per-unit [5 folds x 6 lambdas on fixed 1000..1800-bin
    # training rows] + [final refit on all T/DT rows].  Approximate per-row equivalent of the
    # fold grid as 6 * sum(tr1-tr0) = 42000 rows (equal cost per row and lambda assumed).
    fold_row_equiv = len(m70.LAMBDA_GRID) * sum(t1 - t0 for (t0, t1, _v1) in m70.FOLDS)
    rows_440 = Y.shape[0]
    measured_row_equiv = fold_row_equiv + rows_440
    unit_ids_by_subject = {s: manifest["animals"][s]["unit_ids"] for s in COHORT}
    glm_cells = []
    glm_total = 0.0
    for s in COHORT:
        n_total = len(unit_ids_by_subject[s])
        for T in T_GRID:
            rows_T = int(round(T / DT))
            for N in [8, 16, 32, n_total]:
                if N > n_total:
                    continue
                factor = (N / 32.0) * ((fold_row_equiv + rows_T) / measured_row_equiv)
                cell = glm_wall * factor
                glm_cells.append({"subject": s, "T": int(T), "N": int(N), "predicted_wall_s": float(cell)})
                glm_total += cell
    # simpler linear-in-T,N alternative (omits the fixed fold floor; reported for transparency)
    glm_total_rows_linear = 0.0
    for s in COHORT:
        n_total = len(unit_ids_by_subject[s])
        for T in T_GRID:
            for N in [8, 16, 32, n_total]:
                glm_total_rows_linear += glm_wall * (T / 440.0) * (N / 32.0)
    glm_gl = {
        "machine": "experiments.magi_hg_round.m7_input_driven.fit_glm_panel (v1 frozen machine)",
        "reference_cell": {"subject": "PL050", "T_fit_s": 440, "N_units": 32, "selected_unit_ids": sel_units,
                           "n_rows": int(Y.shape[0]), "n_channels": int(F.shape[1]),
                           "lambda_grid": list(m70.LAMBDA_GRID), "n_folds": len(m70.FOLDS)},
        "wall_s": float(glm_wall),
        "per_unit_wall_s": float(glm_wall / 32.0),
        "selected_lambdas": glm_lambdas,
        "extrapolation": {
            "total_cells": len(glm_cells),
            "rule": "per-unit cost ~ (fixed fold-grid rows + final-refit rows); fixed fold-row equivalent = |lambda_grid| * sum(fold train rows) = %d; final refit rows = T/DT" % fold_row_equiv,
            "fold_row_equivalent": int(fold_row_equiv),
            "measured_row_equivalent_at_T440": int(measured_row_equiv),
            "total_cpu_s": float(glm_total),
            "total_cpu_hours": float(glm_total / 3600.0),
            "total_wall_s": float(glm_total),
            "decision_rule_hours": 4.0,
            "decision_rule_exceeded": bool(glm_total / 3600.0 > 4.0),
            "alternative_naive_rows_linear_total_cpu_hours": float(glm_total_rows_linear / 3600.0),
            "caveat": "one representative fit; extrapolation assumes per-unit cost proportional to N and to row counts with a constant per-row cost; Newton iteration counts may vary with lambda/T",
            "cells": glm_cells,
        },
    }
    # (b) PLDS I2 k=4 T=440 N=32 PL050, m6_plds.fit_plds via m7_1 protocol config (2 inits)
    proto = read_json(M7_1_PROTOCOL)
    est = proto["estimation"]
    cfg = {
        "max_iterations": int(est["em_max_iterations"]),
        "rel_tol": float(est["em_rel_tol"]),
        "ridge": float(est["ridge"]),
        "spectral_cap": float(est["spectral_cap"]),
        "m_inner": int(est["m_inner"]),
        "m_tol": float(est["m_tol"]),
        "max_newton": int(est["max_newton"]),
        "newton_tol": float(est["newton_tol"]),
    }
    k = 4
    jb = int(est["jitter_seed_base"])
    n_inits = int(est["n_inits"])
    Y64 = Y.astype(np.float64)
    plds_inits = []
    plds_wall = 0.0
    for init_idx in range(n_inits):
        rng = np.random.default_rng(jb + init_idx) if init_idx else None
        t0 = time.perf_counter()
        res = m6_plds.fit_plds(Y64, k, DT, "poisson", cfg, rng)
        wall = time.perf_counter() - t0
        plds_wall += wall
        plds_inits.append({
            "init_index": int(init_idx),
            "init_rule": "moment" if init_idx == 0 else f"jitter(seed={jb + init_idx})",
            "wall_s": float(wall),
            "em_iterations": int(res["em_iterations"]),
            "converged": bool(res["converged"]),
            "fit_loglik_laplace": float(res["fit_loglik_laplace"]),
        })
    plds_cells = []
    plds_total_t3 = 0.0
    plds_total_k1 = 0.0
    for s in COHORT:
        for T in [440, 1760]:
            for kk in [2, 4]:
                factor_t3 = (T / 440.0) * ((kk / 4.0) ** 3)
                factor_k1 = (T / 440.0) * (kk / 4.0)
                plds_cells.append({
                    "subject": s, "T": int(T), "k": int(kk),
                    "predicted_wall_s_t3_scaling": float(plds_wall * factor_t3),
                    "predicted_wall_s_k_linear_scaling": float(plds_wall * factor_k1),
                })
                plds_total_t3 += plds_wall * factor_t3
                plds_total_k1 += plds_wall * factor_k1
    plds_json = {
        "machine": "experiments.magi_hg_round.m6_plds.fit_plds (I2 input-free arm as called by m7_1_conditional.fit_one_animal; fit_plds_input is the I3 B=0 path and is not the I2 machine)",
        "reference_cell": {"subject": "PL050", "T_fit_s": 440, "N_units": 32, "k": 4, "dt_s": DT,
                           "selected_unit_ids": sel_units, "cfg": cfg, "n_inits": n_inits},
        "inits": plds_inits,
        "cell_wall_s": float(plds_wall),
        "extrapolation": {
            "cells": len(plds_cells),
            "T_grid_s": [440, 1760], "k_grid": [2, 4], "n_animals": len(COHORT),
            "rule_t3": "per-cell CPU ~ measured cell_wall_s * (T/440) * (k/4)^3 (design §7 T*k^3 relation)",
            "total_cpu_s_t3_scaling": float(plds_total_t3),
            "total_cpu_hours_t3_scaling": float(plds_total_t3 / 3600.0),
            "rule_k_linear_sensitivity": "same with k-linear emission scaling (k/4)",
            "total_cpu_s_k_linear_scaling": float(plds_total_k1),
            "total_cpu_hours_k_linear_scaling": float(plds_total_k1 / 3600.0),
            "decision_rule_hours": 6.0,
            "decision_rule_exceeded_t3_scaling": bool(plds_total_t3 / 3600.0 > 6.0),
            "decision_rule_exceeded_k_linear_scaling": bool(plds_total_k1 / 3600.0 > 6.0),
            "caveat": "one representative cell (2 initializations, m7_1 protocol config); per-iteration cost linear in T, EM iteration count assumed stable with T; k scaling follows the design's T*k^3 statement with a k-linear sensitivity",
            "cells": plds_cells,
        },
    }
    out = {
        "schema": "magi_hg.m8.timing.v1",
        "generated_at_utc": now_utc(),
        "phase": "A_data_preparation",
        "scored": False,
        "promotion": "none",
        "design_doc": str(DESIGN_DOC.relative_to(ROOT)),
        "environment": os_info,
        "reference_animal": "PL050",
        "glm_i1": glm_gl,
        "plds_i2": plds_json,
        "summary": {
            "glm_i1_reference_wall_s": float(glm_wall),
            "glm_i1_extrapolated_total_cpu_hours": float(glm_total / 3600.0),
            "glm_i1_4h_rule_exceeded": bool(glm_total / 3600.0 > 4.0),
            "plds_i2_reference_cell_wall_s": float(plds_wall),
            "plds_i2_extrapolated_total_cpu_hours_t3": float(plds_total_t3 / 3600.0),
            "plds_i2_6h_rule_exceeded_t3": bool(plds_total_t3 / 3600.0 > 6.0),
        },
    }
    write_json_atomic(TIMING_OUT, out)
    print("timing:", json.dumps(out["summary"], indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["geometry", "plan", "pull", "timing"])
    args = ap.parse_args()
    ART.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    {"geometry": action_geometry, "plan": action_plan, "pull": action_pull,
     "timing": action_timing}[args.action]()


if __name__ == "__main__":
    main()
